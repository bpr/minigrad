"""The thread pool: every task runs once, whatever the number of threads."""

from std.atomic import Atomic
from std.testing import TestSuite, assert_equal, assert_true
from std.time import perf_counter_ns, sleep

from minigrad.runtime.pool import (
    _SLICE_NS,
    pool_threads,
    run_parallel,
    threads_in_use,
)


def _count(ctx: Int, i: Int):
    """Adds 1 to the number at `ctx` for task `i`."""
    # SAFETY: `ctx` is the address of a list with an element for each task,
    # which the caller of `run_parallel()` keeps; the additions are atomic.
    var counts = Pointer[Int64, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    )
    _ = Atomic[Int64].fetch_add(counts.unsafe_offset(i), 1)


def _uneven(ctx: Int, i: Int):
    """`_count`, where the last task takes far longer than the others."""
    if i == 63:
        sleep(0.004)
    _count(ctx, i)


def _busy(ctx: Int, i: Int):
    """`_count` after some microseconds of work."""
    var end = perf_counter_ns() + 5_000
    while perf_counter_ns() < end:
        pass
    _count(ctx, i)


def _check_counts(var counts: List[Int64], n: Int, times: Int) raises:
    for i in range(len(counts)):
        assert_equal(counts[i], Int64(times if i < n else 0))


def test_every_task_runs_once() raises:
    # Jobs that follow each other at once, of sizes that go up and down, so
    # that a thread late for one job meets the next.
    for n in range(65):
        var counts = List[Int64](length=66, fill=0)
        var few = List[Int64](length=66, fill=0)
        for _ in range(300):
            run_parallel[_count](Int(counts.unsafe_ptr()), n)
            run_parallel[_count](Int(few.unsafe_ptr()), 2)
        _check_counts(counts^, n, 300)
        _check_counts(few^, 2, 300)


def test_fewer_threads_when_waiting() raises:
    """Jobs that keep waiting for one task get fewer threads, and every task
    still runs once."""
    if pool_threads() == 1:
        return
    var counts = List[Int64](length=64, fill=0)
    var least = pool_threads()
    for _ in range(60):
        run_parallel[_uneven](Int(counts.unsafe_ptr()), 64)
        least = min(least, threads_in_use())
    assert_true(least < pool_threads(), String(least))
    assert_true(least >= 1)
    _check_counts(counts^, 64, 60)
    # Even jobs bring threads back.
    var even = List[Int64](length=64, fill=0)
    var before = threads_in_use()
    var most = before
    var times = 0
    while most == before and before < pool_threads() and times < 50_000:
        run_parallel[_busy](Int(even.unsafe_ptr()), 64)
        times += 1
        most = max(most, threads_in_use())
    assert_true(most > before or before == pool_threads())
    _check_counts(even^, 64, times)


def _slice_ns() -> Int:
    """How long this thread may run at a time according to the system, in
    nanoseconds; 0 if it does not say."""
    try:
        var text = open("/proc/thread-self/sched", "r").read()
        for line in text.split("\n"):
            if line.startswith("se.slice"):
                return atol(String(List(line.split(":"))[1]).strip())
    except:
        pass
    return 0


def _store_slice(ctx: Int, i: Int):
    """Stores how long this thread may run at a time as number `i`."""
    sleep(0.001)  # So that other threads get tasks too.
    # SAFETY: `ctx` is the address of a list with an element for each task,
    # which `test_short_slices()` keeps, and only this task writes number `i`.
    var slices = Pointer[Int64, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    )
    slices.unsafe_offset(i)[] = Int64(_slice_ns())


def test_short_slices() raises:
    """The caller and the pool's threads ask for short turns."""
    var usual = _slice_ns()
    if pool_threads() == 1 or usual == 0:
        return  # No pool, or the system does not tell.
    var slices = List[Int64](length=16, fill=0)
    run_parallel[_store_slice](Int(slices.unsafe_ptr()), 16)
    for ns in slices:
        assert_equal(ns, Int64(_SLICE_NS))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
