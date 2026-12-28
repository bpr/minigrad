"""A persistent thread pool (`minigrad.runtime.pool`).

`run_parallel[f](ctx, n)` runs `f(ctx, i)` for `i` in `0..n` on the
pool's threads and the calling thread, and returns when all are done.
The threads are started on first use. Between jobs they spin briefly,
then sleep on a futex, so an idle process uses no CPU and a burst of
small jobs pays no wake-up latency. At exit the Mojo runtime destroys
the pool, which stops and joins the threads: under `mojo run` the
program's code is unmapped after that, and a thread still spinning in it
would crash the process.

Other programs that keep the processors busy make threads wait for a turn,
and a job waits for its last thread. So the calling thread and the pool's
ask for short turns (`_ask_short_slices`), and a job runs on fewer threads
if that gets more done (`_account`): eight threads on a machine with four
processors to spare are slower than four.

Tasks are claimed with a compare-and-swap on a counter tagged with the
job's generation, so a thread that wakes late cannot claim a task of a
job that has already moved on.

`MINIGRAD_THREADS` caps the threads, the caller included (1: no pool).
"""

from std.atomic import Atomic
from std.ffi import _get_global, external_call
from std.memory import OpaquePointer
from std.memory.alloc import unsafe_alloc
from std.os import abort, getenv
from std.sys import num_physical_cores
from std.time import perf_counter_ns

comptime TaskFn = def(Int, Int) thin -> None
"""A task: `f(ctx, i)` for task index `i`."""

comptime _SPIN_NS = 2_000_000
"""How long a thread polls for the next job before it sleeps. Waking a
sleeping thread can take most of a millisecond, longer than many jobs,
and the gaps between a program's jobs (building the next graph) are
often a few hundred microseconds."""

comptime _WAIT_NS = 50_000
"""How long the caller polls for the last tasks before it sleeps."""

comptime _SLICE_NS = 100_000
"""How long a thread asks to run at a time, the least Linux grants. The
usual 3 ms mean a thread can also wait 3 ms for its turn, far longer than
most jobs take."""

comptime _WINDOW_NS = 10_000_000
"""How long jobs run on a number of threads before their speed is judged."""
comptime _TRY_EVERY = 6
"""One in this many windows tries another number of threads than the best."""
comptime _STALE = 24
"""After this many windows, the speed on a number of threads is out of date."""


def _noop(ctx: Int, i: Int):
    pass


struct _State:
    """The memory the threads share. Allocated once and never freed:
    threads read it until the process ends."""

    var gen: Int32
    """The current job; changes when a job is posted."""
    var sleepers: Int32
    """Threads asleep on `gen`."""
    var _pad0: SIMD[DType.int64, 8]
    var next: Int64
    """`gen << 32 | the next task to claim`."""
    var _pad1: SIMD[DType.int64, 8]
    var done: Int64
    """Tasks of the current job completed."""
    var _pad2: SIMD[DType.int64, 8]
    var waiting: Int32
    """Whether the caller sleeps, or is about to, on `done`."""
    var ntasks: Int64
    var ctx: Int
    var task: TaskFn
    var stop: Int32
    """Set at exit: threads return."""
    var workers: Int
    var started: Int32
    """Threads that have taken their number."""
    var _pad3: SIMD[DType.int64, 8]
    var limit: Int32
    """The most threads a job runs on, the caller included. The others are
    asleep on it."""
    var _pad4: SIMD[DType.int64, 8]
    # Only the caller uses these: see `_account`.
    var busy_ns: Int
    """How long the jobs of this window took..."""
    var work_ns: Int
    """...how long one undisturbed thread would have taken..."""
    var lost_ns: Int
    """...and how long the caller waited for others at their ends."""
    var window: Int
    """The number of windows so far in which other programs were in the way;
    0 if they are not."""
    var speeds: Pointer[Int, MutUnsafeUntrackedOrigin]
    """For each number of threads, the average work per time, in
    thousandths; 0 if not known."""
    var judged: Pointer[Int, MutUnsafeUntrackedOrigin]
    """For each number of threads, the last window on so many."""
    var best: Int
    """The number of threads that gets the most done."""
    var tids: Pointer[UInt64, MutUnsafeUntrackedOrigin]


comptime _StatePtr = Pointer[_State, MutUnsafeUntrackedOrigin]


def _futex(addr: Pointer[Int32, MutUnsafeUntrackedOrigin], op: Int, val: Int):
    _ = external_call["syscall", Int, num_fixed_args=1](
        202, Int(addr), op, val, 0, 0, 0
    )


def _ask_short_slices():
    """Asks the system to run this thread, and those it starts from now on,
    in short turns. Its share of the processors stays the same. Linux before
    6.12 ignores this."""
    # A `sched_attr`: its size, the policy, the flags (8 bytes), the nice
    # value, the priority, the turn's length (8 bytes), then two more
    # numbers of 8 bytes.
    # SAFETY: `attr` has the 48 bytes the first call may fill and the second
    # reads, and lives until after both.
    var attr = List[UInt32](length=12, fill=0)
    var got = external_call["syscall", Int, num_fixed_args=1](
        315, 0, attr.unsafe_ptr(), 48, 0
    )  # sched_getattr
    # Only under the normal policy; for others the number means another thing.
    if got == 0 and attr[1] == 0:
        attr[6] = _SLICE_NS
        attr[7] = 0
        _ = external_call["syscall", Int, num_fixed_args=1](
            314, 0, attr.unsafe_ptr(), 0
        )  # sched_setattr


def _done_word(s: _StatePtr) -> Pointer[Int32, MutUnsafeUntrackedOrigin]:
    """The low half of `done`, which a futex can wait for."""
    # SAFETY: the first 4 of the 8 bytes of `done` are its low half on the
    # little-endian machines this runs on, and are aligned for an `Int32`.
    return Pointer(to=s[].done).unsafe_bitcast[Int32]()


def _wait(s: _StatePtr, n: Int64):
    """Waits until `n` tasks are done. If that takes long, a thread with a
    task is likely waiting for a processor, so this one gives up its own."""
    var spins = 0
    var deadline = 0
    while Atomic[Int64].load(Pointer(to=s[].done)) < n:
        spins += 1
        if (spins & 255) != 0:
            continue
        var now = Int(perf_counter_ns())
        if deadline == 0:
            deadline = now + _WAIT_NS
        elif now > deadline:
            Atomic[Int32].store(Pointer(to=s[].waiting), 1)
            var done = Atomic[Int64].load(Pointer(to=s[].done))
            if done < n:
                _futex(_done_word(s), 128, Int(done))  # FUTEX_WAIT_PRIVATE
            Atomic[Int32].store(Pointer(to=s[].waiting), 0)


struct _Typical(Movable):
    """The average time of a job's tasks on one thread, without those during
    which the thread was suspended."""

    var sum: Int
    var count: Int
    var least: Int

    def __init__(out self):
        self.sum = 0
        self.count = 0
        self.least = 0

    def add(mut self, ns: Int):
        if self.count == 0 or 4 * ns + _WAIT_NS < self.least:
            # The first, or it shows that those before were interrupted.
            self.sum = ns
            self.count = 1
            self.least = ns
        elif ns <= 4 * self.least + _WAIT_NS:
            self.sum += ns
            self.count += 1
            self.least = min(self.least, ns)

    def time(self) -> Int:
        return self.sum // max(self.count, 1)


def _set_limit(s: _StatePtr, limit: Int):
    """Has jobs run on `limit` threads from now on."""
    var more = limit > Int(s[].limit)
    Atomic[Int32].store(Pointer(to=s[].limit), Int32(limit))
    if more:
        _futex(Pointer(to=s[].limit), 129, 1 << 30)  # FUTEX_WAKE_PRIVATE


def _account(s: _StatePtr, busy: Int, work: Int, lost: Int):
    """Adapts the number of threads to the machine, given how long a job
    took, how long one undisturbed thread would have taken, and how long the
    caller waited for the others at its end.

    If other programs keep the processors busy, the system suspends threads
    for milliseconds, and a job lasts until its last task is done. With
    thousands of short jobs that can cost far more than doing without some
    of the threads; but not if the other programs have a low priority. So
    when jobs lose time, the numbers of threads next to the best one are
    tried now and then, and the best is what gets the most done on average.
    """
    s[].busy_ns += busy
    s[].work_ns += work
    s[].lost_ns += lost
    if s[].busy_ns < _WINDOW_NS:
        return
    var most = s[].workers + 1
    var limit = Int(s[].limit)
    var speed = 1000 * s[].work_ns // s[].busy_ns
    var smooth = 10 * s[].lost_ns < s[].busy_ns
    s[].busy_ns = 0
    s[].work_ns = 0
    s[].lost_ns = 0
    # If fewer threads were best so far, one smooth window may be chance: its
    # speed decides, below.
    if limit == most and smooth and (s[].window == 0 or s[].best == most):
        s[].window = 0
        return
    if s[].window == 0:
        # The start of a disturbance: forget the last one.
        # SAFETY: `speeds` has `workers + 2` entries, one more than `most`.
        for t in range(most + 1):
            s[].speeds.unsafe_offset(t)[] = 0
        s[].best = most
    s[].window += 1
    # SAFETY: for all that follows, `speeds` and `judged` have `workers + 2`
    # entries. `limit`, `best`, and `t` are from 1 to `most`, which is
    # `workers + 1`, and so are the neighbors `below` and `above`. Only the
    # caller of `run_parallel` uses them.
    ref average = s[].speeds.unsafe_offset(limit)[]
    ref judged = s[].judged.unsafe_offset(limit)[]
    if average == 0:
        average = speed
    elif s[].window - judged > _STALE:
        average = (average + speed) // 2
    else:
        average = (3 * average + speed) // 4
    judged = s[].window
    for t in range(1, most + 1):
        if s[].speeds.unsafe_offset(t)[] > s[].speeds.unsafe_offset(s[].best)[]:
            s[].best = t
    var next = s[].best
    if s[].window % _TRY_EVERY == 0 or s[].window < _TRY_EVERY:
        # The neighbor of the best not tried for longest.
        var below = max(1, next - max(1, next // 4))
        var above = min(most, next + max(1, next // 3))
        var known_below = s[].speeds.unsafe_offset(below)[] > 0
        var known_above = s[].speeds.unsafe_offset(above)[] > 0
        if below == next or (known_below and not known_above):
            next = above
        elif above == next or (known_above and not known_below):
            next = below
        elif (
            s[].judged.unsafe_offset(above)[]
            < s[].judged.unsafe_offset(below)[]
        ):
            next = above
        else:
            next = below
    if next != limit:
        _set_limit(s, next)


def _run_tasks(s: _StatePtr, gen: Int64) -> Int:
    """Claims and runs tasks of job `gen` until none are left. Returns how
    long one takes, in nanoseconds, or 0 if there were none."""
    var f = s[].task
    var ctx = s[].ctx
    var n = s[].ntasks
    var typical = _Typical()
    var before = Int(perf_counter_ns())
    while True:
        var v = Atomic[Int64].load(Pointer(to=s[].next))
        if (v >> 32) != gen or (v & 0xFFFFFFFF) >= n:
            return typical.time()
        if Atomic[Int64].compare_exchange(Pointer(to=s[].next), v, v + 1):
            f(ctx, Int(v & 0xFFFFFFFF))
            var done = Atomic[Int64].fetch_add(Pointer(to=s[].done), 1) + 1
            if done == n and Atomic[Int32].load(Pointer(to=s[].waiting)) != 0:
                _futex(_done_word(s), 129, 1)  # FUTEX_WAKE_PRIVATE
            var now = Int(perf_counter_ns())
            typical.add(now - before)
            before = now


def _worker(arg: OpaquePointer[MutAnyOrigin]) -> OpaquePointer[MutAnyOrigin]:
    # SAFETY: `_pool_init` passes the address of the `_State`, which is
    # initialized before the thread starts and never freed.
    var s = _StatePtr(unsafe_from_address=Int(arg))
    # The caller is thread 0.
    var me = Atomic[Int32].fetch_add(Pointer(to=s[].started), 1) + 1
    var seen = Atomic[Int32].load(Pointer(to=s[].gen))
    while True:
        var limit = Atomic[Int32].load(Pointer(to=s[].limit))
        while me >= limit:
            if Atomic[Int32].load(Pointer(to=s[].stop)) != 0:
                return arg
            _futex(Pointer(to=s[].limit), 128, Int(limit))
            limit = Atomic[Int32].load(Pointer(to=s[].limit))
        var spins = 0
        var deadline = Int(perf_counter_ns()) + _SPIN_NS
        var g = Atomic[Int32].load(Pointer(to=s[].gen))
        if Atomic[Int32].load(Pointer(to=s[].stop)) != 0:
            return arg
        while g == seen:
            spins += 1
            if (spins & 1023) == 0 and Int(perf_counter_ns()) > deadline:
                _ = Atomic[Int32].fetch_add(Pointer(to=s[].sleepers), 1)
                # Sleeps only if the generation is still `seen`.
                _futex(
                    Pointer(to=s[].gen), 128, Int(seen)
                )  # FUTEX_WAIT_PRIVATE
                _ = Atomic[Int32].fetch_add(Pointer(to=s[].sleepers), -1)
                deadline = Int(perf_counter_ns()) + _SPIN_NS
            g = Atomic[Int32].load(Pointer(to=s[].gen))
        seen = g
        if Atomic[Int32].load(Pointer(to=s[].stop)) != 0:
            return arg
        _ = _run_tasks(s, Int64(g))


comptime _Opaque = Optional[Pointer[NoneType, MutUnsafeUntrackedOrigin]]


def _threads() -> Int:
    var threads = num_physical_cores()
    var env = getenv("MINIGRAD_THREADS")
    if env:
        try:
            var n = atol(env)
            if n > 0:
                threads = n
        except:
            pass
    return threads


def _pool_init() -> _Opaque:
    """Starts the threads; the global's value is the `_State`."""
    var workers = max(0, _threads() - 1)
    # SAFETY: no size is 0. Every field but the padding is written before a
    # thread starts, and none has a value to destroy first. `t` and `w` are
    # inside the arrays of `workers + 2` and `workers` entries. The memory is
    # never freed, so the pointer returned, and the threads', stay valid.
    var s = unsafe_alloc[_State](1, alignment=64)
    s[].gen = 0
    s[].sleepers = 0
    s[].next = 0
    s[].done = 0
    s[].waiting = 0
    s[].ntasks = 0
    s[].ctx = 0
    s[].task = _noop
    s[].stop = 0
    s[].workers = workers
    s[].started = 0
    s[].limit = Int32(workers + 1)
    s[].busy_ns = 0
    s[].work_ns = 0
    s[].lost_ns = 0
    s[].window = 0
    s[].speeds = unsafe_alloc[Int](workers + 2)
    s[].judged = unsafe_alloc[Int](workers + 2)
    for t in range(workers + 2):
        s[].speeds.unsafe_offset(t)[] = 0
        s[].judged.unsafe_offset(t)[] = 0
    s[].best = workers + 1
    s[].tids = unsafe_alloc[UInt64](max(1, workers))
    if workers > 0:
        _ask_short_slices()
    var entry = _worker
    var running = 0
    for w in range(workers):
        var failed = external_call["pthread_create", Int32](
            s[].tids.unsafe_offset(w),
            Int(0),
            entry,
            OpaquePointer[MutAnyOrigin](unsafe_from_address=Int(s)),
        )
        if failed != 0:
            break
        running += 1
    if running < workers:
        # The system allows no more threads: do with those there are. They do
        # not read `workers` or `best`.
        s[].workers = running
        s[].best = running + 1
        Atomic[Int32].store(Pointer(to=s[].limit), Int32(running + 1))
    return s.unsafe_bitcast[NoneType]()


def _pool_destroy(p: _Opaque):
    """Stops and joins the threads. The `_State` is left allocated."""
    if case .some(state) = p:
        # SAFETY: `state` is what `_pool_init` returned, and `w` is inside
        # `tids`, whose first `workers` entries are the threads it started.
        var s = _StatePtr(unsafe_from_address=Int(state))
        Atomic[Int32].store(Pointer(to=s[].stop), 1)
        _ = Atomic[Int32].fetch_add(Pointer(to=s[].gen), 1)
        _futex(Pointer(to=s[].gen), 129, 1 << 30)  # FUTEX_WAKE_PRIVATE
        # A changed value, as a thread may be about to sleep on it.
        Atomic[Int32].store(Pointer(to=s[].limit), Int32(s[].workers + 2))
        _futex(Pointer(to=s[].limit), 129, 1 << 30)
        for w in range(s[].workers):
            _ = external_call["pthread_join", Int32](
                s[].tids.unsafe_offset(w)[], Int(0)
            )


@inline(.always)
def _state() -> _StatePtr:
    guard case .some(p) = _get_global[
        "minigrad_pool", _pool_init, _pool_destroy
    ]() else:
        abort("minigrad: cannot start the thread pool")
    # SAFETY: `p` is what `_pool_init` returned: a `_State` never freed.
    return _StatePtr(unsafe_from_address=Int(p))


def pool_threads() -> Int:
    """The threads a job runs on, the caller included.

    Returns:
        The size of the pool and 1 more: the physical cores, unless
        `MINIGRAD_THREADS` says otherwise. A job may use fewer
        (`threads_in_use`).
    """
    return _state()[].workers + 1


def threads_in_use() -> Int:
    """The threads the next job runs on.

    Returns:
        `pool_threads()`, or fewer while other programs keep the processors
        busy.
    """
    return Int(_state()[].limit)


def run_parallel[task: TaskFn](ctx: Int, n: Int):
    """Runs `task(ctx, i)` for `i` in `0..n`, in parallel, and waits.

    Not reentrant: `task` must not call `run_parallel`. Call it from one
    thread at a time.

    Parameters:
        task: The task.

    Args:
        ctx: Passed to every task (an address, typically).
        n: The number of tasks.
    """
    if n <= 0:
        return
    if n == 1:
        task(ctx, 0)
        return
    var s = _state()
    if s[].workers == 0:
        for i in range(n):
            task(ctx, i)
        return
    var start = Int(perf_counter_ns())
    if s[].limit == 1:
        var typical = _Typical()
        var before = start
        for i in range(n):
            task(ctx, i)
            var now = Int(perf_counter_ns())
            typical.add(now - before)
            before = now
        _account(s, before - start, n * typical.time(), 0)
        return
    var gen = Int64(s[].gen) + 1
    # First of all, nothing can be claimed: a thread still looking for a task
    # of the last job could take its count for one of this job's.
    Atomic[Int64].store(
        Pointer(to=s[].next), (gen & 0x7FFFFFFF) << 32 | 0xFFFFFFFF
    )
    s[].task = task
    s[].ctx = ctx
    s[].ntasks = Int64(n)
    Atomic[Int64].store(Pointer(to=s[].done), 0)
    Atomic[Int64].store(Pointer(to=s[].next), (gen & 0x7FFFFFFF) << 32)
    var g32 = Int32(gen & 0x7FFFFFFF)
    Atomic[Int32].store(Pointer(to=s[].gen), g32)
    if Atomic[Int32].load(Pointer(to=s[].sleepers)) > 0:
        _futex(Pointer(to=s[].gen), 129, 1 << 30)  # FUTEX_WAKE_PRIVATE
    var each = _run_tasks(s, Int64(g32))
    var alone = Int(perf_counter_ns())
    _wait(s, Int64(n))
    var end = Int(perf_counter_ns())
    # Of the work, no more than the threads can have done: if the caller was
    # suspended during its only task, that says nothing about the others.
    var work = min(n * each, Int(s[].limit) * (end - start))
    # The others may just have begun a task when the caller finds none left,
    # on a processor that is slow because it shares a core.
    _account(s, end - start, work, max(0, end - alone - 2 * each))
