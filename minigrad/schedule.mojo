"""Turning the lazy graph into kernels and running them
(`minigrad.schedule`).

`realize` takes the nodes whose values are wanted and:

1. sorts the unrealized graph below them;
2. decides which nodes get their own buffer (*kernel roots*): the
   requested nodes, every reduction, `CONTIGUOUS` nodes, the operands of
   a contraction (so the tuned matrix-multiply kernel can run it), and
   any elementwise node that more than one kernel would read (computed
   once, not once per reader);
3. builds one `Kernel` per root by walking down from it. Elementwise
   nodes fuse into the kernel's program. Movement nodes are collected on
   the way down and applied, innermost first, to the identity view of the
   buffer at the bottom, so every load is one strided view;
4. runs the kernels in an order that needs little memory, each through
   its cached plan, into a new buffer; where memory is short, it drops
   values that are cheap to compute and computes them again when they are
   read next;
5. rewrites each root in place into a `BUFFER` node.

A reshape that is not expressible as one strided view of what lies below
it (see `View.reshape`), or sliding windows over a padded view (see
`View.window`), cannot fuse: the input of that movement is added to the
roots and scheduling starts again.

A `GATHER` fuses like an elementwise operation: its index is part of the
kernel's program, and what it reads is a buffer (a root, if it was not
one) seen through one view, moved by the index. A `SCATTER_ADD` is a root,
like a reduction; its values and its index are computed in its kernel.
"""

from std.time import perf_counter_ns

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import (
    BytePtr,
    NodeKey,
    OP_BUFFER,
    OP_CAST,
    OP_CMPEQ,
    OP_CONST,
    OP_CONTIGUOUS,
    OP_COPY,
    OP_DETACH,
    OP_DIV,
    OP_DROPPED,
    OP_EXP,
    OP_EXPAND,
    OP_FLIP,
    OP_GATHER,
    OP_LOG,
    OP_MOD,
    OP_MUL,
    OP_PAD,
    OP_PERMUTE,
    OP_POW,
    OP_RECIP,
    OP_REDUCE,
    OP_RESHAPE,
    OP_SCATTER_ADD,
    OP_SHRINK,
    OP_SIN,
    OP_SQRT,
    OP_WINDOW,
    REDUCE_SUM,
    graph,
    is_elementwise,
    is_marker,
    is_movement,
)
from minigrad.runtime.blockops import fill_block
from minigrad.runtime.cuda import cuda
from minigrad.runtime.gpu import can_run, run_on_gpu
from minigrad.runtime.kernel import (
    CachedKernel,
    Instr,
    JitStep,
    K_CONST,
    K_GATHER,
    K_LOAD,
    K_SCATTER,
    Kernel,
    Load,
    SCHEDULE_CACHE_LIMIT,
    STEP_KERNEL,
    make_plan,
    run_plan,
    runtime,
)
from minigrad.uop import UOp
from minigrad.view import View, prod


comptime _MULTI = -2
"""Owner mark: read by more than one kernel."""

comptime RECOMPUTE_ELEMENTS = 1 << 12
"""Elements from which a value that several kernels read may be computed by
each of them rather than stored. Below it there is little memory to save."""

comptime _SMALL_FACTOR = 64
"""How many times larger a value is than those that count as small."""

comptime RECOMPUTE_OPS = 4
"""The most operations per element that are repeated to save a buffer."""

comptime RECOMPUTE_INSTRS = 32
"""The longest program of a kernel that runs a second time to save memory."""

comptime RECOMPUTE_GAP = 32
"""A value that is read again within this many kernels stays in memory."""

comptime RECOMPUTE_DEPTH = 3
"""How many kernels in a row run again for the sake of another."""


def _breaks_zeros(op: Int) -> Bool:
    """Whether elementwise `op` can be nonzero (or trap) when its inputs
    are all zero. A pad cannot be moved below such an operation."""
    return (
        op == OP_EXP
        or op == OP_LOG
        or op == OP_RECIP
        or op == OP_DIV
        or op == OP_MOD
        or op == OP_POW
        or op == OP_CMPEQ
    )


def _is_cheap(op: Int) -> Bool:
    """Whether elementwise `op` takes about as long as reading its inputs
    from memory."""
    return is_elementwise(op) and not (
        op == OP_EXP
        or op == OP_LOG
        or op == OP_SIN
        or op == OP_SQRT
        or op == OP_RECIP
        or op == OP_DIV
        or op == OP_MOD
        or op == OP_POW
    )


def _looks_through(op: Int) -> Bool:
    """Whether `op` computes nothing: it moves its first input or marks
    it for `gradient`."""
    return is_movement(op) or op == OP_DETACH or is_marker(op)


def _widens(node: Int) -> Bool:
    """Whether `node` converts a 16-bit float to `float32`. Kernels do that
    as they read it, rather than have the wider values stored for them."""
    var g = graph()
    return (
        g[].nodes[node].op == OP_CAST
        and g[].nodes[node].dtype == DT.float32
        and g[].nodes[g[].nodes[node].s0].dtype.is_half()
    )


def _widens_or_narrows(node: Int) -> Bool:
    """Whether `node` converts between `float32` and a 16-bit float, which
    is part of reading or writing the latter."""
    var g = graph()
    if g[].nodes[node].op != OP_CAST:
        return False
    return _widens(node) or (
        g[].nodes[node].dtype.is_half()
        and g[].nodes[g[].nodes[node].s0].dtype == DT.float32
    )


struct _Scheduler(Movable):
    var order: List[Int]
    """The unrealized graph below the roots, inputs first."""
    var is_root: List[Bool]
    var owner: List[Int]
    var chain_parent: List[Int]
    """Movement chains as a tree: chain `c` applies the movement node
    `chain_node[c]` first, then chain `chain_parent[c]`. Chain 0 is
    empty."""
    var chain_node: List[Int]
    var chain_padded: List[Bool]
    """Whether chain `c` pads: values it reads outside the original
    bounds must be zero."""
    var chain_index: Dict[Int, Int]
    var memo: Dict[Int, Int]
    var kernels: List[Kernel]
    var sequence: List[Int]
    """The indices of `kernels`, in the order to run them."""
    var repeats: List[List[Int]]
    """For each place in `sequence`, the kernels to run again before that
    one; empty if there are none at all."""
    var keep: List[UOp]
    """Buffers created for padded constants, alive until execution."""
    var fail_node: Int
    """The node to force as a root after a reshape failed to fuse, or an
    operation that does not keep zeros zero was found under a pad."""

    def __init__(out self):
        self.order = List[Int]()
        self.is_root = List[Bool]()
        self.owner = List[Int]()
        self.chain_parent = List[Int]()
        self.chain_node = List[Int]()
        self.chain_padded = List[Bool]()
        self.chain_index = Dict[Int, Int]()
        self.memo = Dict[Int, Int]()
        self.kernels = List[Kernel]()
        self.sequence = List[Int]()
        self.repeats = List[List[Int]]()
        self.keep = List[UOp]()
        self.fail_node = -1
        self.chain_parent.append(-1)
        self.chain_node.append(-1)
        self.chain_padded.append(False)

    def group(mut self, roots: List[Int], forced: List[Int]):
        """Sorts the graph below `roots` and marks the kernel roots."""
        var g = graph()
        self.order = g[].toposort(roots)
        var n = len(self.order)
        self.is_root = List[Bool](length=n, fill=False)
        self.owner = List[Int](length=n, fill=-1)
        for r in roots:
            self.is_root[g[].pos[r]] = True
        for f in forced:
            self.is_root[g[].pos[f]] = True
        for i in range(n):
            var op = g[].nodes[self.order[i]].op
            if (
                op == OP_REDUCE
                or op == OP_SCATTER_ADD
                or op == OP_CONTIGUOUS
                or op == OP_COPY
            ):
                self.is_root[i] = True
        # A sum of products whose operands each skip an output dimension
        # is a contraction: give both operands buffers, so the kernel is
        # two loads (each perhaps converted) and the tuned gemm can run it.
        for i in range(n):
            var node = self.order[i]
            if g[].nodes[node].op != OP_REDUCE or (
                g[].nodes[node].arg[0] != REDUCE_SUM
            ):
                continue
            var m = g[].nodes[node].s0
            if g[].nodes[m].op != OP_MUL or not g[].nodes[m].dtype.is_float():
                continue
            if not self._is_contraction(node, m):
                continue
            for j in range(2):
                var s = g[].nodes[m].s0 if j == 0 else g[].nodes[m].s1
                # `gemm` reads no masked view: what is padded is copied.
                self._store_padded(s)
                while is_movement(g[].nodes[s].op):
                    s = g[].nodes[s].s0
                if g[].nodes[s].op == OP_CAST:
                    # What is converted from a type that products read as it
                    # is (bfloat16 weights, say) gets a buffer of that type
                    # (`_multiplies_loads` in the planner).
                    var t = g[].nodes[s].s0
                    self._store_padded(t)
                    while is_movement(g[].nodes[t].op):
                        t = g[].nodes[t].s0
                    if (
                        g[].nodes[s].dtype == DT.float32
                        and g[].nodes[t].dtype.is_product_operand()
                    ):
                        s = t
                var sop = g[].nodes[s].op
                if sop != OP_BUFFER and sop != OP_CONST:
                    self.is_root[g[].pos[s]] = True
        self._store_narrow(roots, forced)
        # What a gather reads, below its movements, needs a buffer. (A
        # constant too: its one element.)
        for i in range(n):
            if g[].nodes[self.order[i]].op != OP_GATHER:
                continue
            var s = g[].nodes[self.order[i]].s0
            while not self.is_root[g[].pos[s]] and _looks_through(
                g[].nodes[s].op
            ):
                s = g[].nodes[s].s0
            if g[].nodes[s].op != OP_BUFFER:
                self.is_root[g[].pos[s]] = True
        # Parents before inputs: each node learns which kernel reads it.
        for ii in range(n):
            var i = n - 1 - ii
            var node = self.order[i]
            var op = g[].nodes[node].op
            if op == OP_BUFFER or op == OP_CONST:
                continue
            if not self.is_root[i]:
                # Movements, markers, and what is computed again pass the
                # mark on to what they are made from.
                if (
                    self.owner[i] == _MULTI
                    and not is_movement(op)
                    and not is_marker(op)
                    and not _widens(node)
                    and not self._recompute(node)
                ):
                    self.is_root[i] = True
            var c = i if self.is_root[i] else self.owner[i]
            # A marker's other inputs are for the gradient only.
            for j in range(1 if is_marker(op) else 3):
                var s = g[].nodes[node].s0
                if j == 1:
                    s = g[].nodes[node].s1
                elif j == 2:
                    s = g[].nodes[node].s2
                if s < 0:
                    continue
                var sop = g[].nodes[s].op
                if sop == OP_BUFFER or sop == OP_CONST:
                    continue
                var p = g[].pos[s]
                if self.is_root[p]:
                    continue
                if self.owner[p] == -1:
                    self.owner[p] = c
                elif self.owner[p] != c:
                    self.owner[p] = _MULTI

    def _store_padded(mut self, node: Int):
        """Makes the first `PAD` among the movements from `node` down, if
        there is one, a root."""
        var g = graph()
        var s = node
        while is_movement(g[].nodes[s].op):
            if g[].nodes[s].op == OP_PAD:
                self.is_root[g[].pos[s]] = True
                return
            s = g[].nodes[s].s0

    def _store_narrow(mut self, roots: List[Int], forced: List[Int]):
        """Has reductions in `float32` that are only converted to a 16-bit
        float store that: the conversion is the root, not the reduction."""
        var g = graph()
        var n = len(self.order)
        var reads = List[Int](length=n, fill=0)
        for node in self.order:
            for j in range(3):
                var s = g[].nodes[node].s0
                if j == 1:
                    s = g[].nodes[node].s1
                elif j == 2:
                    s = g[].nodes[node].s2
                if s >= 0:
                    reads[g[].pos[s]] += 1
        for i in range(n):
            var node = self.order[i]
            if self._narrowed(node) < 0:
                continue
            var reduction = g[].nodes[node].s0
            if (
                reads[g[].pos[reduction]] == 1
                and reduction not in roots
                and reduction not in forced
            ):
                self.is_root[g[].pos[reduction]] = False
                self.is_root[i] = True

    def _narrowed(self, node: Int) -> Int:
        """The `float32` reduction that `node` converts to a 16-bit float, or
        -1 if it is something else."""
        var g = graph()
        if g[].nodes[node].op != OP_CAST or not g[].nodes[node].dtype.is_half():
            return -1
        var s = g[].nodes[node].s0
        if g[].nodes[s].op != OP_REDUCE or g[].nodes[s].dtype != DT.float32:
            return -1
        return s

    def _recompute(self, root: Int) -> Bool:
        """Whether each kernel that reads elementwise node `root` should
        compute it, rather than one kernel store it for all.

        So it is when `root` is large and a few cheap operations away from
        buffers that are together no larger. A training step then keeps
        those for its backward pass, and nothing else: of a batch
        normalization its input, but not the centered input or the
        output."""
        var g = graph()
        var elements = prod(g[].nodes[root].shape)
        if elements < RECOMPUTE_ELEMENTS:
            return False
        var nbytes = elements * g[].nodes[root].dtype.itemsize()
        var ops = 0
        var read = 0
        var seen: List[Int] = [root]
        var at = 0
        while at < len(seen):
            var node = seen[at]
            at += 1
            var op = g[].nodes[node].op
            if op == OP_CONST:
                continue
            var size = prod(g[].nodes[node].shape)
            # A small value (one per channel, say) is stored if several
            # kernels read it, whatever computes it.
            if (
                op == OP_BUFFER
                or self.is_root[g[].pos[node]]
                or size * _SMALL_FACTOR <= elements
            ):
                read += size * g[].nodes[node].dtype.itemsize()
                if read > nbytes + nbytes // 8:
                    return False
                continue
            if not _looks_through(op) and not _widens_or_narrows(node):
                ops += 1
                if ops > RECOMPUTE_OPS or not _is_cheap(op):
                    return False
            for j in range(1 if is_marker(op) else 3):
                var s = g[].nodes[node].s0
                if j == 1:
                    s = g[].nodes[node].s1
                elif j == 2:
                    s = g[].nodes[node].s2
                if s >= 0 and s not in seen:
                    seen.append(s)
        return True

    def _broadcast_dims(self, node: Int) -> List[Bool]:
        """For each dimension of `node`, whether it is broadcast: every
        element along it is the same. Looks through permutations to the
        first `EXPAND`."""
        var g = graph()
        var n = len(g[].nodes[node].shape)
        var flags = List[Bool](length=n, fill=False)
        var op = g[].nodes[node].op
        if op == OP_EXPAND:
            var s = g[].nodes[node].s0
            for d in range(n):
                flags[d] = g[].nodes[s].shape[d] == 1 and (
                    g[].nodes[node].shape[d] != 1
                )
        elif op == OP_PERMUTE:
            var inner = self._broadcast_dims(g[].nodes[node].s0)
            for d in range(n):
                flags[d] = inner[g[].nodes[node].arg[d]]
        return flags^

    def _is_contraction(self, reduce: Int, mul: Int) -> Bool:
        """Whether `reduce`, a sum of the product `mul`, has the shape
        `C[b,i,j] = sum_k A[b,i,k] B[b,k,j]`: some output dimension is
        broadcast in exactly one operand. With a single row (`i` empty)
        it is a matrix-vector product; dimensions neither operand
        broadcasts (`b`) make a batch of products."""
        var g = graph()
        var bx = self._broadcast_dims(g[].nodes[mul].s0)
        var by = self._broadcast_dims(g[].nodes[mul].s1)
        var n = len(g[].nodes[mul].shape)
        var reduced = List[Bool](length=n, fill=False)
        for j in range(1, len(g[].nodes[reduce].arg)):
            reduced[g[].nodes[reduce].arg[j]] = True
        var only_x = False
        var only_y = False
        for d in range(n):
            if reduced[d] or g[].nodes[mul].shape[d] == 1:
                continue
            if bx[d] and not by[d]:
                only_y = True
            elif by[d] and not bx[d]:
                only_x = True
        # Dimensions neither operand broadcasts are a batch of products.
        return only_x or only_y

    def _chain(mut self, parent: Int, node: Int) -> Int:
        """The chain that applies movement `node`, then chain `parent`."""
        var key = (parent << 32) | node
        if case .some(found) = self.chain_index.get(key):
            return found
        self.chain_parent.append(parent)
        self.chain_node.append(node)
        self.chain_padded.append(
            self.chain_padded[parent] or graph()[].nodes[node].op == OP_PAD
        )
        var c = len(self.chain_node) - 1
        self.chain_index[key] = c
        return c

    def _leaf_view(mut self, leaf: Int, chain: Int) -> Optional[View]:
        """The view through which a kernel reads `leaf` after the
        movements of `chain`, or `None` (setting `fail_node`) when a
        reshape does not fuse."""
        return self._through(View.identity(graph()[].nodes[leaf].shape), chain)

    def _through(mut self, var v: View, chain: Int) -> Optional[View]:
        """The view `v` after the movements of `chain`, or `None`
        (setting `fail_node`) when a reshape does not fuse."""
        var g = graph()
        var c = chain
        while c != 0:
            var m = self.chain_node[c]
            match g[].nodes[m].op:
                case == OP_RESHAPE:
                    guard case .some(var r) = v.reshape(
                        g[].nodes[m].shape
                    ) else:
                        self.fail_node = g[].nodes[m].s0
                        return None
                    v = r^
                case == OP_PERMUTE:
                    v = v.permute(g[].nodes[m].arg)
                case == OP_EXPAND:
                    v = v.expand(g[].nodes[m].shape)
                case == OP_PAD:
                    v = v.pad(g[].nodes[m].arg)
                case == OP_SHRINK:
                    v = v.shrink(g[].nodes[m].arg)
                case == OP_FLIP:
                    v = v.flip(g[].nodes[m].arg)
                case == OP_WINDOW:
                    var nk = g[].nodes[m].arg[0]
                    var kernel = List[Int]()
                    var stride = List[Int]()
                    var dilation = List[Int]()
                    for j in range(nk):
                        kernel.append(g[].nodes[m].arg[1 + j])
                        stride.append(g[].nodes[m].arg[1 + nk + j])
                        dilation.append(g[].nodes[m].arg[1 + 2 * nk + j])
                    guard case .some(var r) = v.window(
                        kernel, stride, dilation
                    ) else:
                        self.fail_node = g[].nodes[m].s0
                        return None
                    v = r^
                case _:
                    pass
            c = self.chain_parent[c]
        return v^

    def _load(
        mut self, mut k: Kernel, node: Int, var view: View, dt: DT
    ) -> Int:
        """Appends (or finds) the instruction loading `node` through
        `view`."""
        for i in range(len(k.instrs)):
            if k.instrs[i].op == K_LOAD:
                ref l = k.loads[k.instrs[i].a]
                if l.node == node and l.view == view:
                    return i
        k.loads.append(Load(node, view^, dt))
        k.instrs.append(Instr(K_LOAD, dt, dt, len(k.loads) - 1, -1, -1))
        return len(k.instrs) - 1

    def _emit_gather(mut self, mut k: Kernel, node: Int, chain: Int) -> Int:
        """Appends the instructions of the `GATHER` `node` seen through
        `chain`, as `_emit` does.

        The load's view gives the position read at index zero: what is
        gathered from, with its dimension cut to the first element and
        repeated for every index, then the movements of `chain`. Each
        step of the index adds the stride that dimension had."""
        var g = graph()
        var x = g[].nodes[node].s0
        var index = g[].nodes[node].s1
        var d = g[].nodes[node].arg[0]
        var leaf = x
        var below = 0
        while g[].nodes[leaf].op != OP_BUFFER and (
            not self.is_root[g[].pos[leaf]]
        ):
            if is_movement(g[].nodes[leaf].op):
                below = self._chain(below, leaf)
            leaf = g[].nodes[leaf].s0
        guard case .some(source) = self._leaf_view(leaf, below) else:
            return -1
        if source.has_mask():
            # A load has one mask, and this one's belongs to the pads in
            # `chain`, where the index means nothing. Pad a buffer.
            self.fail_node = x
            return -1
        var first = List[Int]()
        for i in range(len(g[].nodes[x].shape)):
            first.append(0)
            first.append(1 if i == d else g[].nodes[x].shape[i])
        var scale = source.strides[d]
        guard case .some(var view) = self._through(
            source.shrink(first).expand(g[].nodes[index].shape), chain
        ) else:
            return -1
        var limit = g[].nodes[x].shape[d]
        var dt = g[].nodes[node].dtype
        var index_dt = g[].nodes[index].dtype
        var at = self._emit(k, index, chain, False)
        if at < 0:
            return -1
        k.loads.append(Load(leaf, view^, dt, scale, limit))
        k.instrs.append(Instr(K_GATHER, dt, index_dt, at, len(k.loads) - 1, -1))
        return len(k.instrs) - 1

    def _emit(mut self, mut k: Kernel, node: Int, chain: Int, top: Bool) -> Int:
        """Appends the instructions computing `node` seen through `chain`
        and returns the index of its value, or -1 if a reshape does not
        fuse."""
        var g = graph()
        var key = (node << 24) | chain
        if not top:
            if case .some(found) = self.memo.get(key):
                return found
        var op = g[].nodes[node].op
        var dt = g[].nodes[node].dtype
        var idx = -1
        if op == OP_BUFFER or (not top and self.is_root[g[].pos[node]]):
            guard case .some(var v) = self._leaf_view(node, chain) else:
                return -1
            idx = self._load(k, node, v^, dt)
        elif op == OP_CONST:
            guard case .some(var v) = self._leaf_view(node, chain) else:
                return -1
            var bits = g[].nodes[node].arg[0]
            if v.has_mask():
                # A padded constant: read it from a one-element buffer
                # through the masked view.
                var buf = UOp.new_buffer(dt, List[Int]())
                fill_block(dt, graph()[].buffer_ptr(buf.id), bits, 1)
                idx = self._load(k, buf.id, v^, dt)
                self.keep.append(buf)
            else:
                for i in range(len(k.instrs)):
                    if (
                        k.instrs[i].op == K_CONST
                        and k.instrs[i].a == bits
                        and k.instrs[i].dtype == dt
                    ):
                        idx = i
                if idx < 0:
                    k.instrs.append(Instr(K_CONST, dt, dt, bits, -1, -1))
                    idx = len(k.instrs) - 1
        elif is_movement(op):
            idx = self._emit(
                k, g[].nodes[node].s0, self._chain(chain, node), False
            )
        elif (
            op == OP_CONTIGUOUS
            or op == OP_COPY
            or op == OP_DETACH
            or op == OP_REDUCE
            or is_marker(op)
        ):
            idx = self._emit(k, g[].nodes[node].s0, chain, False)
        elif op == OP_GATHER:
            idx = self._emit_gather(k, node, chain)
        elif op == OP_SCATTER_ADD:
            # Always a root, so there is no chain. The instruction that
            # adds to the output comes last.
            var index = g[].nodes[node].s1
            var a = self._emit(k, g[].nodes[node].s0, chain, False)
            if a < 0:
                return -1
            var b = self._emit(k, index, chain, False)
            if b < 0:
                return -1
            k.instrs.append(
                Instr(K_SCATTER, dt, graph()[].nodes[index].dtype, a, b, -1)
            )
            idx = len(k.instrs) - 1
        else:
            if self.chain_padded[chain] and _breaks_zeros(op):
                # A pad moved onto the loads leaves zeros where it pads;
                # `exp(0)` is not zero, so the padded value must be
                # computed first and padded as a buffer.
                self.fail_node = node
                return -1
            var s0 = g[].nodes[node].s0
            var s1 = g[].nodes[node].s1
            var s2 = g[].nodes[node].s2
            var a = self._emit(k, s0, chain, False)
            if a < 0:
                return -1
            var b = -1
            var c = -1
            if s1 >= 0:
                b = self._emit(k, s1, chain, False)
                if b < 0:
                    return -1
            if s2 >= 0:
                c = self._emit(k, s2, chain, False)
                if c < 0:
                    return -1
            k.instrs.append(Instr(op, dt, graph()[].nodes[s0].dtype, a, b, c))
            idx = len(k.instrs) - 1
        if idx >= 0 and not top:
            self.memo[key] = idx
        return idx

    def build(mut self) -> Bool:
        """Builds a kernel for every root. Returns False, with
        `fail_node` set, if a reshape did not fuse or a pad lies over an
        operation that does not keep zeros zero."""
        var g = graph()
        for i in range(len(self.order)):
            if not self.is_root[i]:
                continue
            var root = self.order[i]
            var node = root
            var reduction = self._narrowed(root)
            if reduction >= 0 and not self.is_root[g[].pos[reduction]]:
                node = reduction
            var op = g[].nodes[node].op
            var dt = g[].nodes[node].dtype
            var shape = g[].nodes[node].shape.copy()
            if op == OP_REDUCE or op == OP_SCATTER_ADD:
                shape = g[].nodes[g[].nodes[node].s0].shape.copy()
            var k = Kernel(root, shape^, dt)
            k.stored = g[].nodes[root].dtype
            if op == OP_SCATTER_ADD:
                k.reduce_op = REDUCE_SUM
                k.reduce_axes.append(g[].nodes[node].arg[0])
                k.scatter_size = g[].nodes[node].arg[1]
            if op == OP_REDUCE:
                k.reduce_op = g[].nodes[node].arg[0]
                for j in range(1, len(g[].nodes[node].arg)):
                    k.reduce_axes.append(g[].nodes[node].arg[j])
            self.memo.clear()
            if self._emit(k, node, 0, True) < 0:
                return False
            self.kernels.append(k^)
        return True

    def order_kernels(mut self, roots: List[Int]):
        """Decides in which order to run the kernels (`sequence`): that of
        the graph, but one that frees memory, or needs next to none, comes
        right after the last kernel it depends on.

        The graph's own order computes the gradient of every layer before
        that of any weight, so that all the activations and all their
        gradients are in memory at once. Moved up, the gradient of a weight
        releases those of its layer.

        Args:
            roots: The nodes `realize` was asked for, which stay.
        """
        var g = graph()
        var n = len(self.kernels)
        # Of each kernel: the kernels whose outputs it reads, those that
        # read its output, how many of either have not run, and the bytes
        # of its output.
        var sources = List[List[Int]](capacity=n)
        var readers = List[List[Int]](capacity=n)
        var waiting = List[Int](length=n, fill=0)
        var unread = List[Int](length=n, fill=0)
        var nbytes = List[Int](length=n, fill=0)
        var read = List[Int](length=n, fill=0)
        var kernel_of = List[Int](length=len(self.order), fill=-1)
        for i in range(n):
            ref k = self.kernels[i]
            sources.append(List[Int]())
            readers.append(List[Int]())
            nbytes[i] = k.out_size() * k.stored.itemsize()
            kernel_of[g[].pos[k.root]] = i
            for l in k.loads:
                if g[].stamp[l.node] != g[].epoch:
                    continue  # a padded constant's buffer
                var s = kernel_of[g[].pos[l.node]]
                if s >= 0 and s not in sources[i]:
                    sources[i].append(s)
                    readers[s].append(i)
                    waiting[i] += 1
                    unread[s] += 1
                    read[i] += nbytes[s]
        for r in roots:
            var i = kernel_of[g[].pos[r]]
            if i >= 0:
                unread[i] += 1  # never freed
        var order = List[Int](capacity=n)
        var done = List[Bool](length=n, fill=False)
        for first in range(n):
            var next: List[Int] = [first]
            while len(next) > 0:
                var i = next.pop()
                if done[i] or waiting[i] > 0:
                    continue
                if i != first:
                    var freed = 0
                    for s in sources[i]:
                        if unread[s] == 1:
                            freed += nbytes[s]
                    if nbytes[i] > max(freed, read[i] // _SMALL_FACTOR):
                        continue
                done[i] = True
                order.append(i)
                # What this may have made ready, or the last to read
                # something.
                for r in readers[i]:
                    waiting[r] -= 1
                    next.append(r)
                for s in sources[i]:
                    unread[s] -= 1
                    if unread[s] == 1:
                        for r in readers[s]:
                            next.append(r)
        self.sequence = order^

    def plan_recomputation(mut self, roots: List[Int]):
        """Decides which kernels to run twice (`repeats`), so that their
        outputs need not stay in memory in between.

        A training step keeps values from the forward pass for the backward
        pass. Many are a few cheap operations away from others that it keeps
        too: a normalized and rectified activation, and the padded copy a
        convolution reads, follow from the output of the convolution before,
        which the gradient of the normalization needs. Such a value is
        dropped after the forward pass and computed again, by the same
        kernel from the same inputs, when the backward pass comes to it.

        Args:
            roots: The nodes `realize` was asked for.
        """
        var life = _Lifetimes(self, roots)
        var n = len(self.sequence)
        var before = life.profile(n)
        var peak = 0
        for m in before:
            peak = max(peak, m)
        if peak < runtime()[].recompute_above:
            return
        # Kernels are numbered by when they run from here on.
        for k in range(n):
            if not life.cheap[k]:
                continue
            var last = k
            for c in life.reads[k].copy():
                if c - last > RECOMPUTE_GAP:
                    var most = 0
                    for t in range(last + 1, c):
                        most = max(most, before[t])
                    # Elsewhere there is memory to spare.
                    if 2 * most > peak and life.can_repeat(k, c, 0):
                        life.cut(k, last, c)
                        life.repeat_inputs(k, c)
                last = c
        var after = 0
        for m in life.profile(n):
            after = max(after, m)
        if after * 10 > peak * 9:
            return
        for t in range(n):
            var again = List[Int]()
            for k in range(t):
                for i in range(1, len(life.alive[k])):
                    if life.alive[k][i].start == t:
                        again.append(self.sequence[k])
            self.repeats.append(again^)

    def lower(mut self) raises TensorError -> List[CachedKernel]:
        """Plans the kernels, in the order they are to run.

        Returns:
            The schedule, for `_execute` and for the cache.
        """
        var schedule = List[CachedKernel]()
        for t in range(len(self.sequence)):
            if len(self.repeats) > 0:
                for ki in self.repeats[t]:
                    schedule.append(self._lower(ki, True))
            schedule.append(self._lower(self.sequence[t], False))
        if len(self.repeats) == 0:
            return schedule^
        # Drop what is computed again after the last kernel that reads it
        # before that, and keep it, and what it is computed from, until the
        # last one that reads it at all.
        var pinned = List[Bool](length=len(self.order), fill=False)
        for ck in schedule:
            if ck.again:
                pinned[ck.root] = True
                for p in ck.inputs:
                    if p >= 0:
                        pinned[p] = True
        var used = List[Int](length=len(self.order), fill=-1)
        for i in range(len(schedule)):
            var root = schedule[i].root
            if schedule[i].again:
                schedule[used[root]].drops.append(root)
            used[root] = i
            for p in schedule[i].inputs:
                if p >= 0:
                    used[p] = i
        for p in range(len(pinned)):
            if pinned[p]:
                schedule[used[p]].unpins.append(p)
        return schedule^

    def _lower(self, ki: Int, again: Bool) raises TensorError -> CachedKernel:
        """Plans one kernel."""
        var g = graph()
        var rt = runtime()
        ref k = self.kernels[ki]
        var plan_id = -1
        if prod(k.shape) > 0:
            var key = k.key()
            plan_id = rt[].index.get(key, -1)
            if plan_id < 0:
                rt[].plans.append(make_plan(k))
                plan_id = len(rt[].plans) - 1
                rt[].index[key^] = plan_id
                g[].stats.kernels_compiled += 1
        var inputs = List[Int]()
        for l in k.loads:
            if g[].stamp[l.node] == g[].epoch:
                inputs.append(g[].pos[l.node])
            else:  # a padded constant's buffer, not in the graph
                inputs.append(-1 - g[].nodes[l.node].arg[0])
        var label = String("")
        if rt[].debug >= 2:
            var red = String("")
            if k.reduce_op >= 0:
                red = String(t" reduce {k.reduce_axes}")
            var types = String(k.dtype)
            if k.stored != k.dtype:
                types += String(t" as {k.stored}")
            label = String(
                t"{types} {k.shape}{red}  loads {len(k.loads)} instrs"
                t" {len(k.instrs)}"
            )
            if again:
                label += " again"
        return CachedKernel(
            plan_id,
            g[].pos[k.root],
            inputs^,
            k.out_size() * k.stored.itemsize(),
            k.instrs.copy(),
            label^,
            again,
        )


@fieldwise_init
struct _Interval(ImplicitlyCopyable):
    """The kernels, numbered by when they run, from the one that computes a
    value to the last one that reads it before it is dropped."""

    var start: Int
    var end: Int


struct _Lifetimes(Movable):
    """When each kernel's output is in memory. Kernels are numbered by when
    they run."""

    var nbytes: List[Int]
    """The size of the output."""
    var cheap: List[Bool]
    """Whether running the kernel again takes little time and saves
    memory."""
    var sources: List[List[Int]]
    """The kernels whose outputs it reads."""
    var leaves: List[Int]
    """The bytes it reads of values that were there before, and that no
    kernel reads later."""
    var reads: List[List[Int]]
    """The kernels that read its output, in order."""
    var alive: List[List[_Interval]]
    """When the output is in memory: from the first run, then from each
    repeated one."""

    def __init__(out self, s: _Scheduler, roots: List[Int]):
        var g = graph()
        var n = len(s.sequence)
        self.nbytes = List[Int](capacity=n)
        self.cheap = List[Bool](capacity=n)
        self.sources = List[List[Int]](capacity=n)
        self.leaves = List[Int](length=n, fill=0)
        self.reads = List[List[Int]](capacity=n)
        self.alive = List[List[_Interval]](capacity=n)
        # Per node: the kernel that computes it, and the last that reads it.
        var number = List[Int](length=len(s.order), fill=-1)
        var last = List[Int](length=len(s.order), fill=-1)
        for t in range(n):
            ref k = s.kernels[s.sequence[t]]
            number[g[].pos[k.root]] = t
            self.nbytes.append(k.out_size() * k.stored.itemsize())
            self.reads.append(List[Int]())
            var sources = List[Int]()
            for l in k.loads:
                if g[].stamp[l.node] != g[].epoch:
                    continue  # a padded constant's buffer
                last[g[].pos[l.node]] = t
                var i = number[g[].pos[l.node]]
                if i >= 0 and i not in sources:
                    sources.append(i)
                    self.reads[i].append(t)
            self.sources.append(sources^)
        for t in range(n):
            ref k = s.kernels[s.sequence[t]]
            var cheap = (
                k.reduce_op < 0
                and g[].nodes[k.root].op != OP_COPY
                and k.root not in roots
                and prod(k.shape) >= RECOMPUTE_ELEMENTS
                and len(k.instrs) <= RECOMPUTE_INSTRS
            )
            for ins in k.instrs:
                cheap = cheap and (
                    ins.op == K_LOAD or ins.op == K_CONST or _is_cheap(ins.op)
                )
            self.cheap.append(cheap)
            for l in k.loads:
                if g[].stamp[l.node] == g[].epoch:
                    var p = g[].pos[l.node]
                    if number[p] < 0 and last[p] == t:
                        self.leaves[t] += (
                            prod(g[].nodes[l.node].shape) * l.dtype.itemsize()
                        )
            var end = t
            if k.root in roots:
                end = n - 1
            elif len(self.reads[t]) > 0:
                end = self.reads[t][len(self.reads[t]) - 1]
            self.alive.append([_Interval(t, end)])

    def profile(self, n: Int) -> List[Int]:
        """The bytes the outputs hold together while each of the `n`
        kernels runs."""
        var out = List[Int](length=n + 1, fill=0)
        for k in range(n):
            for i in self.alive[k]:
                out[i.start] += self.nbytes[k]
                out[i.end + 1] -= self.nbytes[k]
        for t in range(1, n + 1):
            out[t] += out[t - 1]
        return out^

    def _has(self, k: Int, t: Int) -> Bool:
        """Whether the output of `k` is in memory while `t` runs."""
        for i in self.alive[k]:
            if i.start <= t and t <= i.end:
                return True
        return False

    def can_repeat(self, k: Int, t: Int, depth: Int) -> Bool:
        """Whether `k` can run again right before `t`, reading what is in
        memory then, small values, and what can be repeated itself."""
        if depth > RECOMPUTE_DEPTH or self.leaves[k] > self.nbytes[k]:
            return False
        for s in self.sources[k]:
            if self._has(s, t) or self._is_small(s, k):
                continue
            if not self.cheap[s] or not self.can_repeat(s, t, depth + 1):
                return False
        return True

    def _is_small(self, s: Int, k: Int) -> Bool:
        """Whether keeping the output of `s` costs next to nothing beside
        that of `k`."""
        return self.nbytes[s] * _SMALL_FACTOR <= self.nbytes[k]

    def cut(mut self, k: Int, last: Int, t: Int):
        """Drops the output of `k` after `last`, to compute it again right
        before `t`."""
        for j in range(len(self.alive[k])):
            var i = self.alive[k][j]
            if i.start <= last and t <= i.end:
                self.alive[k][j].end = last
                self.alive[k].insert(j + 1, _Interval(t, i.end))
                return

    def repeat_inputs(mut self, k: Int, t: Int):
        """Has the inputs of `k` in memory while `t` runs."""
        for s in self.sources[k].copy():
            if self._has(s, t):
                continue
            var j = 0  # the interval after `t`
            while j < len(self.alive[s]) and self.alive[s][j].start < t:
                j += 1
            if (
                self._is_small(s, k)
                or t - self.alive[s][j - 1].end <= RECOMPUTE_GAP
            ):
                self.alive[s][j - 1].end = t
                continue
            if (
                j < len(self.alive[s])
                and self.alive[s][j].start - t <= RECOMPUTE_GAP
            ):
                self.alive[s][j].start = t
            else:
                self.alive[s].insert(j, _Interval(t, t))
            self.repeat_inputs(s, t)


def run_kernel(
    plan_id: Int, out_buf: Int, in_bufs: List[Int], instrs: List[Instr]
) raises TensorError:
    """Runs a plan from buffers into a buffer, on any device.

    A kernel runs where its output is. Inputs elsewhere (computed from
    constants alone, see `Device.ANY`) are copied there first. A kernel
    the GPU cannot run is run by the CPU, on copies
    (`Stats.kernels_staged`).

    Args:
        plan_id: The plan, an index into `runtime().plans`.
        out_buf: The buffer to fill.
        in_bufs: The buffer each of the plan's loads reads.
        instrs: The kernel's program, for the values of its constants.

    Raises:
        TensorError: If the kernel gathers or scatters by an index that is out
            of range, or the GPU runs out of memory or its driver refuses. For a
            kernel run by the GPU, a bad index is raised by the next copy from
            the GPU.
    """
    var g = graph()
    ref plan = runtime()[].plans[plan_id]
    g[].stats.kernels_run += 1
    if plan.gemm:
        g[].stats.gemm_kernels += 1
    var on_cpu = g[].buffers[out_buf].device == Device.CPU
    var ins = List[BytePtr](capacity=len(in_bufs))
    for b in in_bufs:
        on_cpu = on_cpu and g[].buffers[b].device == Device.CPU
        ins.append(g[].buffers[b].ptr)
    if not on_cpu:
        if plan.copies:
            var count = plan.out_size * plan.dtype.itemsize()
            g[].copy_buffer(in_bufs[0], out_buf, count)
        elif g[].buffers[out_buf].device == Device.CUDA and can_run(plan_id):
            _run_on_gpu(plan_id, out_buf, in_bufs, instrs)
        else:
            _run_staged(plan_id, out_buf, in_bufs, instrs)
        return
    run_plan(plan, g[].buffers[out_buf].ptr, ins, instrs)


def _run_on_gpu(
    plan_id: Int, out_buf: Int, in_bufs: List[Int], instrs: List[Instr]
) raises TensorError:
    var g = graph()
    var bufs = in_bufs.copy()
    var copied = List[Int]()
    try:
        for i in range(len(bufs)):
            if g[].buffers[bufs[i]].device == Device.CUDA:
                continue
            var size = g[].buffers[bufs[i]].nbytes
            var there = g[].alloc_buffer(size, Device.CUDA)
            g[].buffers[there].rc = 1
            copied.append(there)
            g[].copy_buffer(bufs[i], there, size)
            bufs[i] = there
        run_on_gpu(plan_id, out_buf, bufs, instrs)
    finally:
        for b in copied:
            g[].release_buffer(b)


def _run_staged(
    plan_id: Int, out_buf: Int, in_bufs: List[Int], instrs: List[Instr]
) raises TensorError:
    """Runs a plan on the CPU, on copies of the buffers that are not
    there."""
    var g = graph()
    ref plan = runtime()[].plans[plan_id]
    g[].stats.kernels_staged += 1
    var staged = List[Int]()

    def stage(b: Int) raises TensorError {mut staged, g} -> Int:
        var s = g[].alloc_buffer(g[].buffers[b].nbytes)
        g[].buffers[s].rc = 1
        staged.append(s)
        return s

    try:
        var ins = List[BytePtr](capacity=len(in_bufs))
        for i in range(len(in_bufs)):
            var b = in_bufs[i]
            if g[].buffers[b].device == Device.CPU:
                ins.append(g[].buffers[b].ptr)
                continue
            var seen = 0
            while in_bufs[seen] != b:
                seen += 1
            if seen < i:
                ins.append(ins[seen])
                continue
            var s = stage(b)
            g[].copy_buffer(b, s, g[].buffers[b].nbytes)
            ins.append(g[].buffers[s].ptr)
        var result = out_buf
        if g[].buffers[out_buf].device != Device.CPU:
            result = stage(out_buf)
        run_plan(plan, g[].buffers[result].ptr, ins, instrs)
        if result != out_buf:
            var count = plan.out_size * plan.stored.itemsize()
            g[].copy_buffer(result, out_buf, count)
    finally:
        for s in staged:
            g[].release_buffer(s)


def _run(ck: CachedKernel, root: Int, in_bufs: List[Int]) raises TensorError:
    """Runs one kernel, reading buffers `in_bufs`, into a new buffer, and
    makes `root` that buffer. A `MiniJit` capture records it."""
    var g = graph()
    var rt = runtime()
    if ck.again:
        g[].stats.kernels_repeated += 1
    var out_buf = g[].alloc_buffer(ck.nbytes, g[].nodes[root].device)
    if rt[].recording:
        for b in in_bufs:
            g[].hold(b)
        g[].hold(out_buf)
        rt[].tape.append(
            JitStep(
                STEP_KERNEL, ck.plan, ck.instrs.copy(), in_bufs.copy(), out_buf
            )
        )
    if ck.plan >= 0:
        var t0 = perf_counter_ns() if rt[].debug >= 2 else 0
        try:
            run_kernel(ck.plan, out_buf, in_bufs, ck.instrs)
        except e:
            # Nothing refers to the output yet: `root` stays as it was.
            g[].buffers[out_buf].rc += 1
            g[].release_buffer(out_buf)
            raise e^
        if rt[].debug >= 2:
            ref plan = rt[].plans[ck.plan]
            if g[].buffers[out_buf].device == Device.CUDA:
                cuda()[].wait()  # time the kernel, not its launch
            var kind = String("gemm  ") if plan.gemm else String("blocks")
            print(
                t"{kind} {Float64(perf_counter_ns() - t0) / 1e3} us "
                t" {ck.label}  loops {plan.sizes}"
            )
    g[].become_buffer(root, out_buf)


def _signature(order: List[Int], roots: List[Int]) -> NodeKey:
    """The structure of the graph `order` (a topological order) holds:
    each node's operation, element type, shape, argument, and inputs by
    position, without the identity of its buffers. Graphs with equal
    signatures get the same schedule."""
    var g = graph()
    var d = List[Int](capacity=12 * len(order))
    for n in order:
        ref node = g[].nodes[n]
        d.append(node.op)
        d.append(node.dtype.code)
        d.append(node.device.code)
        d.append(g[].pos[node.s0] if node.s0 >= 0 else -1)
        d.append(g[].pos[node.s1] if node.s1 >= 0 else -1)
        d.append(g[].pos[node.s2] if node.s2 >= 0 else -1)
        d.append(len(node.shape))
        for s in node.shape:
            d.append(s)
        if node.op == OP_BUFFER:
            d.append(-1)  # which buffer does not matter
        else:
            d.append(len(node.arg))
            for a in node.arg:
                d.append(a)
    d.append(-2)
    for r in roots:
        d.append(g[].pos[r])
    return NodeKey(d^)


def _drop_marks(order: List[Int], is_root: List[Bool]):
    """Unmarks the markers in `order` that `gradient` can no longer reach.

    The inputs a marker has for `gradient` would otherwise stay in memory
    until the last kernel that reads its value. It can be reached only from
    a handle outside the schedule, through nodes that stay as they are:
    those that become buffers cut the way.

    Args:
        order: The nodes about to be computed, each after its inputs, as
            the last `toposort` returned them.
        is_root: Which of them become buffers.
    """
    var g = graph()
    var n = len(order)
    var marked = False
    for node in order:
        marked = marked or is_marker(g[].nodes[node].op)
    if not marked:
        return
    # Of each node: the references from within the schedule, and whether a
    # handle outside it leads there.
    var inner = List[Int](length=n, fill=0)
    var reached = List[Bool](length=n, fill=False)
    var drop = List[Int]()
    for ii in range(n):
        var i = n - 1 - ii
        var node = order[i]
        if is_root[i]:
            reached[i] = False
        elif g[].nodes[node].rc > inner[i]:
            reached[i] = True
        for j in range(3):
            var s = g[].nodes[node].s0
            if j == 1:
                s = g[].nodes[node].s1
            elif j == 2:
                s = g[].nodes[node].s2
            if s >= 0:
                inner[g[].pos[s]] += 1
                if reached[i]:
                    reached[g[].pos[s]] = True
        if is_marker(g[].nodes[node].op) and not reached[i] and not is_root[i]:
            drop.append(node)
    for node in drop:
        # Unmarking one may have freed another.
        if g[].nodes[node].op >= 0:
            g[].unmark(node)


def _execute(order: List[Int], schedule: List[CachedKernel]) raises TensorError:
    """Runs a schedule and turns the nodes it computes into buffers.

    Args:
        order: The graph the schedule is for: positions in the schedule
            index it.
        schedule: The kernels, in order.
    """
    var g = graph()
    # A capture keeps every buffer, so dropping them would save nothing.
    var recording = runtime()[].recording
    # A node whose `op` is negative was freed, by `_drop_marks`: nothing
    # needs its value.
    for ck in schedule:
        for p in ck.unpins:
            if g[].nodes[order[p]].op >= 0:
                g[].incref(order[p])
    var at = 0
    try:
        var ins = List[Int]()
        while at < len(schedule):
            ref ck = schedule[at]
            var root = order[ck.root]
            if g[].nodes[root].op >= 0 and not (ck.again and recording):
                ins.clear()
                for p in ck.inputs:
                    ins.append(g[].nodes[order[p]].arg[0] if p >= 0 else -1 - p)
                _run(ck, root, ins)
            if not recording:
                for p in ck.drops:
                    if g[].nodes[order[p]].op == OP_BUFFER:
                        g[].drop_buffer(order[p])
            _unpin(order, ck)
            at += 1
    except e:
        for i in range(at, len(schedule)):
            _unpin(order, schedule[i])
        raise e^


def _unpin(order: List[Int], ck: CachedKernel):
    """Lets go of what a schedule keeps no longer after kernel `ck`."""
    var g = graph()
    for p in ck.unpins:
        if g[].nodes[order[p]].op >= 0:
            g[].decref(order[p])


def realize(roots: List[UOp]) raises TensorError:
    """Computes the values of `roots`: afterwards each is a buffer.

    Args:
        roots: The nodes to realize.

    Raises:
        TensorError: If a kernel fails (see `run_kernel()`) or there is no
            memory for its output, or if a value `roots` depend on was lost when
            that happened before.
    """
    var g = graph()
    var ids = List[Int]()
    for r in roots:
        if not r.is_realized() and r.id not in ids:
            ids.append(r.id)
    if len(ids) == 0:
        return
    g[].stats.schedules += 1
    var rt = runtime()
    var t0 = perf_counter_ns()
    # A graph of a structure scheduled before replays that schedule:
    # only which buffers it reads differs.
    var key: Optional[NodeKey] = None
    var order = g[].toposort(ids)
    for n in order:
        if g[].nodes[n].op == OP_DROPPED:
            raise TensorError(
                .lost,
                (
                    "a value this one is computed from was lost when computing"
                    " failed: compute it anew"
                ),
            )
    if rt[].cache_schedules:
        var sig = _signature(order, ids)
        var found = rt[].schedule_index.get(sig, -1)
        if found >= 0:
            var t1 = perf_counter_ns()
            g[].stats.ns_group += Int(t1 - t0)
            g[].stats.schedule_hits += 1
            var is_root = List[Bool](length=len(order), fill=False)
            for i in range(len(rt[].schedules[found])):
                is_root[rt[].schedules[found][i].root] = True
            _drop_marks(order, is_root)
            _execute(order, rt[].schedules[found])
            g[].stats.ns_execute += Int(perf_counter_ns() - t1)
            return
        key = sig^
    var forced = List[Int]()
    while True:
        var s = _Scheduler()
        var t1 = perf_counter_ns()
        s.group(ids, forced)
        var t2 = perf_counter_ns()
        var built = s.build()
        var t3 = perf_counter_ns()
        g[].stats.ns_group += Int(t2 - t0)
        g[].stats.ns_build += Int(t3 - t2)
        if built:
            s.order_kernels(ids)
            s.plan_recomputation(ids)
            var cached = s.lower()
            _drop_marks(s.order, s.is_root)
            _execute(s.order, cached)
            g[].stats.ns_execute += Int(perf_counter_ns() - t3)
            if case .some(k) = key:
                if len(rt[].schedules) >= SCHEDULE_CACHE_LIMIT:
                    for buf in rt[].schedule_constants:
                        g[].unhold(buf)
                    rt[].schedule_constants.clear()
                    rt[].schedules.clear()
                    rt[].schedule_index.clear()
                for u in s.keep:
                    var buf = g[].nodes[u.id].arg[0]
                    g[].hold(buf)
                    rt[].schedule_constants.append(buf)
                rt[].schedules.append(cached^)
                rt[].schedule_index[k.copy()] = len(rt[].schedules) - 1
            return
        forced.append(s.fail_node)
        t0 = t1
