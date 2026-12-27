"""The lazy operation graph (`minigrad.graph`).

Every tensor operation appends a `Node` to one process-wide arena, the
`Graph`. Nodes are addressed by integer id, name their inputs by id, and
are hash-consed: building the same operation on the same inputs twice
returns the same id, so common subexpressions are shared as they are
built. The exceptions are `BUFFER` and `CONTIGUOUS` nodes, each of which
is its own array: `contiguous()` is how to get a tensor that is distinct
from every other tensor with the same value. Reference counts (held by `UOp` handles and by parent nodes) free
a node's slot for reuse when nothing refers to it.

Realizing a node rewrites it in place into a `BUFFER` node that owns
memory; nodes that used it as an input then read the buffer, with no
substitution pass. A buffer's contents never change after that, which is
what makes sharing nodes sound: there is no in-place assignment.
"""

from std.ffi import _Global
from std.memory import unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from std.os import abort

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.runtime.cuda import cuda

comptime BytePtr = Pointer[Byte, MutUnsafeUntrackedOrigin]

# ---- operation codes

comptime OP_BUFFER = 0
"""A realized array; `arg[0]` is its buffer id."""
comptime OP_CONST = 1
"""A scalar constant; `arg[0]` holds the value's bits, and `arg[1]` the
device it is for."""

comptime OP_RESHAPE = 2
comptime OP_PERMUTE = 3
comptime OP_EXPAND = 4
comptime OP_PAD = 5
comptime OP_SHRINK = 6
comptime OP_FLIP = 7
comptime OP_WINDOW = 8
"""Sliding windows over the last dimensions; `arg` is the number of
window dimensions, then their kernel sizes, strides, and dilations."""

comptime OP_NEG = 10
comptime OP_EXP = 11
comptime OP_LOG = 12
comptime OP_SIN = 13
comptime OP_SQRT = 14
comptime OP_RECIP = 15
comptime OP_TRUNC = 16
comptime OP_CAST = 17

comptime OP_ADD = 20
comptime OP_SUB = 21
comptime OP_MUL = 22
comptime OP_DIV = 23
comptime OP_MAX = 24
comptime OP_MOD = 25
comptime OP_POW = 26
comptime OP_CMPLT = 27
comptime OP_CMPNE = 28
comptime OP_CMPEQ = 29
comptime OP_AND = 30
comptime OP_OR = 31
comptime OP_XOR = 32

comptime OP_WHERE = 40

comptime OP_REDUCE = 50
"""A reduction keeping dimensions; `arg[0]` is `REDUCE_SUM` or
`REDUCE_MAX` and `arg[1:]` are the reduced axes."""

comptime OP_CONTIGUOUS = 60
comptime OP_DETACH = 62
comptime OP_CONV = 63
"""The value of `s0`, which other operations compute as the convolution
of `s1` by the weight `s2`; `arg` is the groups, stride, dilation, and
padding. The scheduler looks through it. It exists for `gradient`, which
differentiates it as a convolution instead of differentiating `s0`."""

comptime OP_COPY = 64
"""The input, on the device whose code is `arg[0]`."""
comptime OP_GATHER = 65
"""Elements of `s0` at the indices `s1` along dimension `arg[0]`; the
result has the shape of the indices."""
comptime OP_SCATTER_ADD = 66
"""Zeros of size `arg[1]` along dimension `arg[0]`, to which each element
of `s0` is added at its index in `s1` along that dimension."""
comptime OP_GELU = 67
"""The value of `s0`, which other operations compute as `gelu` of `s1`. A
marker for `gradient`, like `OP_CONV`."""
comptime OP_MAX_POOL = 69
"""The value of `s0`, which other operations compute as the maximum over
windows of the last two dimensions of `s1`; `arg` is the size of a window
and the step between windows. A marker for `gradient`, like `OP_CONV`."""
comptime OP_ROUND_GRAD = 70
"""The value of `s0`, whose gradient `gradient` rounds to the type with code
`arg[0]`. A marker, like `OP_CONV`, for which `s1` is `s0` again."""
comptime OP_DROPPED = 68
"""A value whose buffer was given up to save memory. The schedule that did
so computes it again before anything reads it."""

comptime REDUCE_SUM = 0
comptime REDUCE_MAX = 1


def is_movement(op: Int) -> Bool:
    """Whether `op` only re-indexes its input."""
    return op >= OP_RESHAPE and op <= OP_WINDOW


def is_unary(op: Int) -> Bool:
    """Whether `op` is an elementwise operation of one input."""
    return op >= OP_NEG and op <= OP_CAST


def is_binary(op: Int) -> Bool:
    """Whether `op` is an elementwise operation of two inputs."""
    return op >= OP_ADD and op <= OP_XOR


def is_elementwise(op: Int) -> Bool:
    """Whether `op` computes each output element from the same element of
    its inputs."""
    return (op >= OP_NEG and op <= OP_WHERE) or op == OP_DETACH


def is_marker(op: Int) -> Bool:
    """Tells whether `op` only marks its first input for `gradient`.

    Args:
        op: The operation code.

    Returns:
        Whether a node of this operation has the value of its first input,
        and its other inputs are there only for `gradient`.
    """
    return (
        op == OP_CONV
        or op == OP_GELU
        or op == OP_MAX_POOL
        or op == OP_ROUND_GRAD
    )


def op_name(op: Int) -> String:
    """The name of an operation code, for printing."""
    var names: List[String] = [
        "BUFFER",
        "CONST",
        "RESHAPE",
        "PERMUTE",
        "EXPAND",
        "PAD",
        "SHRINK",
        "FLIP",
        "WINDOW",
        "?",
        "NEG",
        "EXP",
        "LOG",
        "SIN",
        "SQRT",
        "RECIP",
        "TRUNC",
        "CAST",
        "?",
        "?",
        "ADD",
        "SUB",
        "MUL",
        "DIV",
        "MAX",
        "MOD",
        "POW",
        "CMPLT",
        "CMPNE",
        "CMPEQ",
        "AND",
        "OR",
        "XOR",
    ]
    if op >= 0 and op <= OP_XOR:
        return names[op]
    if op == OP_WHERE:
        return "WHERE"
    if op == OP_REDUCE:
        return "REDUCE"
    if op == OP_CONTIGUOUS:
        return "CONTIGUOUS"
    if op == OP_DETACH:
        return "DETACH"
    if op == OP_CONV:
        return "CONV"
    if op == OP_COPY:
        return "COPY"
    if op == OP_GATHER:
        return "GATHER"
    if op == OP_SCATTER_ADD:
        return "SCATTER_ADD"
    if op == OP_GELU:
        return "GELU"
    if op == OP_MAX_POOL:
        return "MAX_POOL"
    if op == OP_ROUND_GRAD:
        return "ROUND_GRAD"
    if op == OP_DROPPED:
        return "DROPPED"
    return "?"


# ---- nodes and buffers


struct Node(Movable):
    """One operation in the graph."""

    var op: Int
    """An `OP_*` code; -1 for a free slot."""
    var dtype: DT
    """The element type of the result."""
    var rc: Int
    """References from `UOp` handles and from parent nodes."""
    var s0: Int
    """The first input's id, or -1."""
    var s1: Int
    """The second input's id, or -1."""
    var s2: Int
    """The third input's id, or -1."""
    var shape: List[Int]
    """The shape of the result."""
    var arg: List[Int]
    """Operation-specific integers (axes, padding, constant bits, ...)."""
    var device: Device
    """Where the result is."""

    def __init__(
        out self,
        op: Int,
        dtype: DT,
        var shape: List[Int],
        s0: Int,
        s1: Int,
        s2: Int,
        var arg: List[Int],
        device: Device,
    ):
        self.op = op
        self.dtype = dtype
        self.rc = 0
        self.s0 = s0
        self.s1 = s1
        self.s2 = s2
        self.shape = shape^
        self.arg = arg^
        self.device = device


struct NodeKey(Copyable, Equatable, Hashable):
    """The identity of a node for hash-consing: its operation, element
    type, inputs, and argument, flattened."""

    var data: List[Int]

    def __init__(out self, var data: List[Int]):
        self.data = data^


struct Buffer(Movable):
    """A block of memory holding a realized array."""

    var ptr: BytePtr
    """The first byte. On a GPU it is an address the CPU must not read:
    see `Graph.buffer_ptr`."""
    var device: Device
    """Whose memory it is."""
    var nbytes: Int
    """The size in bytes (0 for a free slot)."""
    var rc: Int
    """References: `BUFFER` nodes that share this memory, plus holds."""
    var held: Int
    """References from `MiniJit` captures, which replay into the buffer
    (counted in `rc` too)."""

    def __init__(out self, ptr: BytePtr, nbytes: Int, device: Device):
        self.ptr = ptr
        self.device = device
        self.nbytes = nbytes
        self.rc = 0
        self.held = 0


struct GradSlot(Movable):
    """A tensor that requires a gradient, as `backward` sees it."""

    var node: Int
    """The tensor's current node id, or -1 for a free slot."""
    var grad: Int
    """The node id of the accumulated gradient, or -1."""

    def __init__(out self, node: Int):
        self.node = node
        self.grad = -1


struct Stats(Copyable):
    """Counters for inspecting what the engine did."""

    var nodes_created: Int
    """Nodes appended to the graph (hash-cons misses)."""
    var nodes_reused: Int
    """Hash-cons hits."""
    var kernels_run: Int
    """Kernels executed, including those a `MiniJit` replays."""
    var kernels_repeated: Int
    """Kernels run a second time, because their output had been dropped to
    save memory."""
    var kernels_compiled: Int
    """Kernels lowered to an execution plan (plan cache misses)."""
    var schedules: Int
    """Calls to the scheduler."""
    var gemm_kernels: Int
    """Kernels run by the tuned matrix-multiply kernel."""
    var kernels_staged: Int
    """Kernels on GPU tensors that the CPU ran, on copies of their
    inputs."""
    var device_copies: Int
    """Buffers copied between the CPU and the GPU, those for
    `kernels_staged` included."""
    var schedule_hits: Int
    """Calls to the scheduler answered from the schedule cache."""
    var bytes_peak: Int
    """The most memory all buffers together held at once, on any device,
    not counting freed memory kept for reuse."""
    var ns_group: Int
    """Nanoseconds spent sorting the graph and choosing kernel roots."""
    var ns_build: Int
    """Nanoseconds spent building kernels from the graph."""
    var ns_execute: Int
    """Nanoseconds spent running kernels (including plan lookups), and
    `MiniJit` replays (with their gathers, scatters, and copies)."""

    def __init__(out self):
        self.nodes_created = 0
        self.nodes_reused = 0
        self.kernels_run = 0
        self.kernels_repeated = 0
        self.kernels_compiled = 0
        self.schedules = 0
        self.gemm_kernels = 0
        self.kernels_staged = 0
        self.device_copies = 0
        self.schedule_hits = 0
        self.bytes_peak = 0
        self.ns_group = 0
        self.ns_build = 0
        self.ns_execute = 0


comptime POOL_LIMIT_BYTES = 1 << 31
"""Freed buffer memory kept for reuse before it goes back to the system."""

comptime POOL_KEEP_BYTES = 1 << 28
"""Freed buffer memory that is always kept for reuse. More is kept only
while it and the buffers in use are together no larger than the buffers in
use have been at their peak."""


def _padded(nbytes: Int) -> Int:
    """Whole cache lines, plus one the SIMD loops may read or write past
    the last element."""
    return ((nbytes + 63) // 64) * 64 + 64


struct Graph(Movable):
    """The arena of nodes and buffers behind every tensor."""

    var nodes: List[Node]
    var free_nodes: List[Int]
    var table: Dict[NodeKey, Int]
    var buffers: List[Buffer]
    var free_buffers: List[Int]
    var pool: Dict[Int, List[BytePtr]]
    """Freed allocations by size, reused by `alloc_buffer`."""
    var pool_used: Dict[Int, Int]
    """For each size in `pool`, when memory of it was last taken or given
    back, by `pool_clock`."""
    var pool_clock: Int
    """How often memory was taken or given back so far."""
    var pool_bytes: Int
    var live_bytes: Int
    """The memory all buffers together hold (see `Stats.bytes_peak`)."""
    var stamp: List[Int]
    """Per-node visit marks for traversals; see `next_epoch`."""
    var epoch: Int
    var pos: List[Int]
    """Per-node index into the last `toposort` result; valid for nodes
    whose `stamp` is the current `epoch`."""
    var grad_slots: List[GradSlot]
    var free_slots: List[Int]
    var training: Bool
    """Whether layers such as dropout are in training mode."""
    var autocast: DT
    """The type `minigrad.autocast` computes products in; `float32` if it is
    off."""
    var rng_state: UInt64
    var stats: Stats

    def __init__(out self):
        self.nodes = List[Node]()
        self.free_nodes = List[Int]()
        self.table = Dict[NodeKey, Int]()
        self.buffers = List[Buffer]()
        self.free_buffers = List[Int]()
        self.pool = Dict[Int, List[BytePtr]]()
        self.pool_used = Dict[Int, Int]()
        self.pool_clock = 0
        self.pool_bytes = 0
        self.live_bytes = 0
        self.stamp = List[Int]()
        self.epoch = 0
        self.pos = List[Int]()
        self.grad_slots = List[GradSlot]()
        self.free_slots = List[Int]()
        self.training = False
        self.autocast = DT.float32
        self.rng_state = 0x9E3779B97F4A7C15
        self.stats = Stats()

    # ---- nodes

    @staticmethod
    def _key(
        op: Int, dtype: DT, s0: Int, s1: Int, s2: Int, arg: List[Int]
    ) -> NodeKey:
        var data = List[Int](capacity=5 + len(arg))
        data.append(op)
        data.append(dtype.code)
        data.append(s0)
        data.append(s1)
        data.append(s2)
        for a in arg:
            data.append(a)
        return NodeKey(data^)

    def add(
        mut self,
        op: Int,
        dtype: DT,
        var shape: List[Int],
        s0: Int,
        s1: Int,
        s2: Int,
        var arg: List[Int],
    ) -> Int:
        """Returns the id of the node for this operation, creating it if
        no identical node is alive.

        The result's reference count is not incremented: wrap it in a
        `UOp` at once.

        Args:
            op: The operation code.
            dtype: The element type of the result.
            shape: The shape of the result.
            s0: The first input's id, or -1.
            s1: The second input's id, or -1.
            s2: The third input's id, or -1.
            arg: Operation-specific integers.

        Returns:
            The node id.
        """
        var device = self._device_of(op, s0, s1, s2, arg)
        if op != OP_BUFFER and op != OP_CONTIGUOUS:
            var key = Self._key(op, dtype, s0, s1, s2, arg)
            var found = self.table.get(key)
            if found:
                self.stats.nodes_reused += 1
                return found.value()
            var id = self._new_slot(
                Node(op, dtype, shape^, s0, s1, s2, arg^, device)
            )
            self.table[key^] = id
            return id
        return self._new_slot(Node(op, dtype, shape^, s0, s1, s2, arg^, device))

    def _device_of(
        self, op: Int, s0: Int, s1: Int, s2: Int, arg: List[Int]
    ) -> Device:
        """Where a node's result is: with its inputs. The builders in
        `UOp` have checked that the inputs agree."""
        if op == OP_BUFFER:
            return self.buffers[arg[0]].device
        if op == OP_CONST:
            return Device(arg[1])
        if op == OP_COPY:
            return Device(arg[0])
        var code = Device.ANY.code
        if s0 >= 0:
            code = self.nodes[s0].device.code
        if s1 >= 0:
            code = max(code, self.nodes[s1].device.code)
        if s2 >= 0:
            code = max(code, self.nodes[s2].device.code)
        if op == OP_CONTIGUOUS:
            return Device(code).or_cpu()
        return Device(code)

    def _new_slot(mut self, var node: Node) -> Int:
        self.stats.nodes_created += 1
        if node.s0 >= 0:
            self.nodes[node.s0].rc += 1
        if node.s1 >= 0:
            self.nodes[node.s1].rc += 1
        if node.s2 >= 0:
            self.nodes[node.s2].rc += 1
        if len(self.free_nodes) > 0:
            var id = self.free_nodes.pop()
            self.nodes[id] = node^
            return id
        self.nodes.append(node^)
        self.stamp.append(0)
        self.pos.append(0)
        return len(self.nodes) - 1

    def incref(mut self, id: Int):
        """Adds a reference to node `id`."""
        self.nodes[id].rc += 1

    def decref(mut self, id: Int):
        """Drops a reference to node `id`, freeing it and any inputs that
        become unreferenced."""
        self.nodes[id].rc -= 1
        if self.nodes[id].rc > 0:
            return
        var stack = List[Int]()
        stack.append(id)
        while len(stack) > 0:
            var n = stack.pop()
            self._unlink(n, stack)
            self.nodes[n].op = -1
            self.nodes[n].shape.clear()
            self.nodes[n].arg.clear()
            self.free_nodes.append(n)

    def _unlink(mut self, n: Int, mut dead: List[Int]):
        """Removes node `n` from the hash-cons table and drops what it
        refers to, appending inputs that died to `dead`."""
        var op = self.nodes[n].op
        if op == OP_BUFFER:
            self.release_buffer(self.nodes[n].arg[0])
        elif op != OP_CONTIGUOUS:
            var key = Self._key(
                op,
                self.nodes[n].dtype,
                self.nodes[n].s0,
                self.nodes[n].s1,
                self.nodes[n].s2,
                self.nodes[n].arg,
            )
            _ = self.table.pop(key, -1)
        for k in range(3):
            var s = self.nodes[n].s0
            if k == 1:
                s = self.nodes[n].s1
            elif k == 2:
                s = self.nodes[n].s2
            if s >= 0:
                self.nodes[s].rc -= 1
                if self.nodes[s].rc == 0:
                    dead.append(s)
        self.nodes[n].s0 = -1
        self.nodes[n].s1 = -1
        self.nodes[n].s2 = -1

    def become_buffer(mut self, n: Int, buffer: Int):
        """Rewrites node `n` in place into a `BUFFER` node sharing
        `buffer`: the node has been realized."""
        var dead = List[Int]()
        self._unlink(n, dead)
        self.buffers[buffer].rc += 1
        self.nodes[n].op = OP_BUFFER
        self.nodes[n].device = self.buffers[buffer].device
        self.nodes[n].arg.clear()
        self.nodes[n].arg.append(buffer)
        while len(dead) > 0:
            var d = dead.pop()
            self._unlink(d, dead)
            self.nodes[d].op = -1
            self.nodes[d].shape.clear()
            self.nodes[d].arg.clear()
            self.free_nodes.append(d)

    def drop_buffer(mut self, n: Int):
        """Releases the buffer of a node, which becomes a `DROPPED` node
        until `become_buffer` gives it another.

        Args:
            n: The id of the node, a `BUFFER`.
        """
        self.release_buffer(self.nodes[n].arg[0])
        self.nodes[n].op = OP_DROPPED
        self.nodes[n].arg.clear()

    def unmark(mut self, n: Int):
        """Drops the inputs a marker (`is_marker`) has for `gradient`, which
        can no longer be asked to differentiate through it, so that they
        need not outlive the kernels that read them.

        Args:
            n: The id of the marker.
        """
        var node = self.nodes[n].s0
        # Only what the marker refers to dies, not `s0`, which it keeps.
        self.nodes[node].rc += 1
        var dead = List[Int]()
        self._unlink(n, dead)
        self.nodes[n].s0 = node
        for d in dead:
            self.nodes[d].rc += 1
            self.decref(d)

    def next_epoch(mut self) -> Int:
        """Starts a traversal: returns a mark no entry of `stamp` holds."""
        self.epoch += 1
        return self.epoch

    def toposort(mut self, roots: List[Int]) -> List[Int]:
        """The nodes reachable from `roots`, each after its inputs.

        Until the next traversal, `pos[n]` is the index of node `n` in
        the result, for the nodes `n` with `stamp[n] == epoch`.

        Args:
            roots: The node ids to start from.

        Returns:
            Node ids in topological order.
        """
        var e = self.next_epoch()
        var order = List[Int]()
        var stack = List[Int]()
        for r in roots:
            if self.stamp[r] == e:
                continue
            stack.append(r)
            while len(stack) > 0:
                var n = stack[len(stack) - 1]
                if self.stamp[n] == e:
                    _ = stack.pop()
                    continue
                # Push unvisited inputs; emit the node once all are done.
                var pending = False
                for k in range(3):
                    var s = self.nodes[n].s0
                    if k == 1:
                        s = self.nodes[n].s1
                    elif k == 2:
                        s = self.nodes[n].s2
                    if s >= 0 and self.stamp[s] != e:
                        stack.append(s)
                        pending = True
                if not pending:
                    self.stamp[n] = e
                    self.pos[n] = len(order)
                    order.append(n)
                    _ = stack.pop()
        return order^

    # ---- buffers

    def alloc_buffer(mut self, nbytes: Int) -> Int:
        """Allocates at least `nbytes` of uninitialized, 64-byte-aligned
        memory on the CPU, padded by 64 bytes.

        Returns:
            The buffer id, with a reference count of zero.
        """
        var size = _padded(nbytes)
        var pooled: Optional[BytePtr] = None
        self.pool_clock += 1
        self.pool_used[size] = self.pool_clock
        if size in self.pool:
            try:
                ref bucket = self.pool[size]
                if len(bucket) > 0:
                    pooled = bucket.pop()
                    self.pool_bytes -= size
            except:
                pass
        if not pooled:
            self._trim_pool(size)
        var ptr = pooled.value() if pooled else unsafe_alloc[Byte](
            size, alignment=64
        )
        return self._new_buffer(ptr, size, Device.CPU)

    def alloc_buffer(mut self, nbytes: Int, device: Device) raises -> Int:
        """Allocates a buffer like `alloc_buffer(nbytes)` on `device`.

        Raises:
            If the device has not enough memory.
        """
        if device.or_cpu() == Device.CPU:
            return self.alloc_buffer(nbytes)
        var size = _padded(nbytes)
        var address = cuda()[].alloc(size)
        return self._new_buffer(
            BytePtr(unsafe_from_address=Int(address)), size, device
        )

    def _trim_pool(mut self, size: Int):
        """Gives freed memory back to the system, that of the sizes used
        least recently first, so that `size` new bytes do not add to the
        most this process has needed."""
        var room = max(
            POOL_KEEP_BYTES, self.stats.bytes_peak - self.live_bytes - size
        )
        while self.pool_bytes > room:
            var oldest = -1
            var when = 0
            for entry in self.pool.items():
                if len(entry.value) == 0:
                    continue
                var used = self.pool_used.get(entry.key, 0)
                if oldest < 0 or used < when:
                    oldest = entry.key
                    when = used
            try:
                self.pool[oldest].pop().unsafe_free()
            except:
                return
            self.pool_bytes -= oldest

    def _new_buffer(mut self, ptr: BytePtr, size: Int, device: Device) -> Int:
        self.live_bytes += size
        self.stats.bytes_peak = max(self.stats.bytes_peak, self.live_bytes)
        if len(self.free_buffers) > 0:
            var id = self.free_buffers.pop()
            self.buffers[id].ptr = ptr
            self.buffers[id].device = device
            self.buffers[id].nbytes = size
            self.buffers[id].rc = 0
            self.buffers[id].held = 0
            return id
        self.buffers.append(Buffer(ptr, size, device))
        return len(self.buffers) - 1

    def release_buffer(mut self, id: Int):
        """Drops a reference to buffer `id`, recycling its memory when it
        was the last."""
        self.buffers[id].rc -= 1
        if self.buffers[id].rc > 0:
            return
        var size = self.buffers[id].nbytes
        var ptr = self.buffers[id].ptr
        self.live_bytes -= size
        self.buffers[id].nbytes = 0
        self.free_buffers.append(id)
        if self.buffers[id].device == Device.CUDA:
            try:
                cuda()[].free(UInt64(Int(ptr)), size)
            except e:
                # Only a driver that cannot move pages is asked at all, and
                # it refuses only after a failure it has already reported.
                print("minigrad: GPU memory not freed:", e)
            return
        if self.pool_bytes + size > POOL_LIMIT_BYTES:
            ptr.unsafe_free()
            return
        self.pool_bytes += size
        self.pool_clock += 1
        self.pool_used[size] = self.pool_clock
        if size not in self.pool:
            self.pool[size] = List[BytePtr]()
        try:
            self.pool[size].append(ptr)
        except:
            ptr.unsafe_free()

    def hold(mut self, id: Int):
        """Keeps buffer `id` alive for a capture."""
        self.buffers[id].rc += 1
        self.buffers[id].held += 1

    def unhold(mut self, id: Int):
        """Drops a capture's hold on buffer `id`."""
        self.buffers[id].held -= 1
        self.release_buffer(id)

    def copy_buffer(mut self, src: Int, dst: Int, count: Int) raises:
        """Copies the first `count` bytes of buffer `src` into `dst`,
        whichever devices they are on."""
        ref s = self.buffers[src]
        ref d = self.buffers[dst]
        if s.device == Device.CPU and d.device == Device.CPU:
            unsafe_memcpy(dest=d.ptr, src=s.ptr, count=count)
            return
        var gpu = cuda()
        if s.device == Device.CPU:
            gpu[].upload(UInt64(Int(d.ptr)), s.ptr, count)
        elif d.device == Device.CPU:
            gpu[].download(d.ptr, UInt64(Int(s.ptr)), count)
        else:
            gpu[].copy(UInt64(Int(d.ptr)), UInt64(Int(s.ptr)), count)
            return
        self.stats.device_copies += 1

    def buffer_ptr(self, node: Int) -> BytePtr:
        """The memory of `BUFFER` node `node`, which must be on the CPU."""
        ref buffer = self.buffers[self.nodes[node].arg[0]]
        if buffer.device != Device.CPU:
            # A caller that can raise checks first; reading on would be a
            # segmentation fault with no explanation.
            abort("minigrad: the CPU cannot read a tensor on the GPU")
        return buffer.ptr

    # ---- gradient slots

    def new_grad_slot(mut self, node: Int) -> Int:
        """Registers a tensor that requires a gradient."""
        if len(self.free_slots) > 0:
            var s = self.free_slots.pop()
            self.grad_slots[s].node = node
            self.grad_slots[s].grad = -1
            return s
        self.grad_slots.append(GradSlot(node))
        return len(self.grad_slots) - 1

    def free_grad_slot(mut self, slot: Int):
        """Unregisters a gradient slot, dropping its gradient."""
        var g = self.grad_slots[slot].grad
        self.grad_slots[slot].node = -1
        self.grad_slots[slot].grad = -1
        self.free_slots.append(slot)
        if g >= 0:
            self.decref(g)

    def live_nodes(self) -> Int:
        """The number of nodes in use."""
        return len(self.nodes) - len(self.free_nodes)

    def live_buffers(self) -> Int:
        """The number of buffers in use."""
        return len(self.buffers) - len(self.free_buffers)


def _init_graph() -> Graph:
    return Graph()


comptime _GRAPH = _Global["minigrad_graph", _init_graph]


@always_inline
def graph() -> Pointer[Graph, MutUnsafeUntrackedOrigin]:
    """The process-wide graph. Not thread safe: build tensors on one
    thread."""
    try:
        return _GRAPH.get_or_create_ptr()
    except:
        abort("minigrad: cannot create the graph")
