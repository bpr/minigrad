"""Kernels, their execution plans, and the CPU executor
(`minigrad.runtime.kernel`).

A `Kernel` is what the scheduler fuses out of the graph: one elementwise
expression over strided loads, optionally reduced, written to one output
buffer. It is a short program in SSA form and knows nothing about loops.

`make_plan` lowers a kernel to a `Plan`: it drops size-1 dimensions,
merges dimensions that every load walks contiguously, picks what to
vectorize over (one long dimension, or several short trailing ones
flattened through offset tables, whichever a cost estimate prefers), and
assigns block temporaries to instructions. A kernel shaped like a
contraction is planned for `minigrad.runtime.gemm` instead. Plans depend
only on the kernel's structure, not on which buffers it reads, so they
are cached by `Kernel.key()` and a training loop lowers each kernel once.

`run_plan` executes a plan: an odometer over the outer dimensions, and
for each position the instructions run block by block along the vector
dimension (see `minigrad.runtime.blockops`).

A `K_GATHER` instruction is a load whose position includes an index the
kernel computed, and a `K_SCATTER`, which ends a sum, adds to a position
of the output that does. An index out of range reads as zero or adds
nothing, and `run_plan` raises when its threads are done (on the GPU,
`Cuda.download` does).
"""

from std.ffi import _Global
from std.memory import unsafe_memcpy, unsafe_memset_zero
from std.memory.alloc import unsafe_alloc
from std.os import abort, getenv

from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import (
    BytePtr,
    NodeKey,
    OP_CAST,
    OP_CMPEQ,
    OP_CMPLT,
    OP_CMPNE,
    OP_MUL,
    OP_WHERE,
    REDUCE_SUM,
    is_binary,
    is_unary,
)
from minigrad.runtime.blockops import (
    BLOCK,
    MASKED,
    PAD_BYTES,
    accumulate_block,
    add_compensated_block,
    binary_block,
    cast_block,
    compare_block,
    copy_block,
    fill_block,
    fill_identity,
    gather_block,
    gather_indexed_block,
    gather_table_block,
    index_element,
    reduce_into_block,
    scatter_block,
    segment_reduce_block,
    splat_block,
    unary_block,
    where_block,
)
from minigrad.runtime.gemm import gemm, gemm_threads
from minigrad.runtime.pool import run_parallel
from minigrad.view import View, prod


comptime K_LOAD = 100
"""Instruction: read load `a` of the kernel."""
comptime K_CONST = 101
"""Instruction: the constant whose `CONST` argument is `a`."""
comptime K_GATHER = 102
"""Instruction: read load `b` of the kernel, moved by the index that
instruction `a` computes."""
comptime K_SCATTER = 103
"""Instruction, the last of its kernel: add the value of `a` to the
output, moved by the index that instruction `b` computes."""

comptime SLOT_BYTES = 2176
"""Bytes per block temporary: `BLOCK` 8-byte elements plus padding,
rounded up to a multiple of 64."""


struct Instr(Copyable):
    """One instruction of a kernel, in SSA form: operands are the indices
    of earlier instructions."""

    var op: Int
    """An elementwise `OP_*` code or a `K_*` one."""
    var dtype: DT
    """The element type of the result."""
    var src_dtype: DT
    """The element type of the first operand (it differs from `dtype`
    for casts and comparisons)."""
    var a: Int
    """The first operand, or what the `K_*` codes say."""
    var b: Int
    """The second operand, or as for `a`; -1 if there is none."""
    var c: Int
    """The third operand, or -1 if there is none."""

    def __init__(
        out self, op: Int, dtype: DT, src_dtype: DT, a: Int, b: Int, c: Int
    ):
        """Initializes every field.

        Args:
            op: An elementwise `OP_*` code or a `K_*` one.
            dtype: The element type of the result.
            src_dtype: The element type of the first operand.
            a: The first operand, or what the `K_*` codes say.
            b: The second operand, or -1.
            c: The third operand, or -1.
        """
        self.op = op
        self.dtype = dtype
        self.src_dtype = src_dtype
        self.a = a
        self.b = b
        self.c = c

    def operand(self, j: Int) -> Int:
        """Finds the instruction whose value is an operand of this one.

        The fields `a`, `b`, and `c` can also hold a load's number or a
        constant, which are not operands.

        Args:
            j: Which operand: 0, 1, or 2.

        Returns:
            The index of the instruction, or -1 if there is none.
        """
        if self.op == K_LOAD or self.op == K_CONST:
            return -1
        if self.op == K_GATHER:
            return self.a if j == 0 else -1
        if j == 0:
            return self.a
        return self.b if j == 1 else self.c


struct Load(Copyable):
    """A read of a buffer through a view whose shape is the kernel's
    iteration shape."""

    var node: Int
    """The graph node to read: a `BUFFER` by the time the kernel runs."""
    var view: View
    """Where each element of the iteration shape is in the buffer."""
    var dtype: DT
    """The type of the buffer's elements."""
    var scale: Int
    """For a load a `K_GATHER` reads, the buffer elements per step of the
    index, which add to the position the view gives."""
    var limit: Int
    """For a load a `K_GATHER` reads, the number of indices there are."""

    def __init__(
        out self,
        node: Int,
        var view: View,
        dtype: DT,
        scale: Int = 0,
        limit: Int = 0,
    ):
        """Initializes every field.

        Args:
            node: The graph node to read.
            view: The view, whose shape is the kernel's iteration shape.
            dtype: The type of the buffer's elements.
            scale: For a load a `K_GATHER` reads, the buffer elements per
                step of the index (defaults to 0).
            limit: For a load a `K_GATHER` reads, the number of indices
                (defaults to 0).
        """
        self.node = node
        self.view = view^
        self.dtype = dtype
        self.scale = scale
        self.limit = limit


struct Kernel(Movable):
    """A fused computation with one output buffer."""

    var root: Int
    """The graph node this kernel realizes."""
    var shape: List[Int]
    """The iteration shape: the output shape before any reduction."""
    var reduce_op: Int
    """`REDUCE_SUM`, `REDUCE_MAX`, or -1 for no reduction."""
    var reduce_axes: List[Int]
    """The dimensions of `shape` that are reduced."""
    var scatter_size: Int
    """For a kernel that ends in a `K_SCATTER`, the output's size in the
    dimension its index is for, which is the one in `reduce_axes`; else
    -1."""
    var dtype: DT
    """The element type of the value."""
    var stored: DT
    """The element type of the output: `dtype`, or the 16-bit float a
    `float32` reduction ends in."""
    var loads: List[Load]
    """The reads, which `K_LOAD` and `K_GATHER` instructions number."""
    var instrs: List[Instr]
    """The program; the last instruction is the value."""

    def __init__(out self, root: Int, var shape: List[Int], dtype: DT):
        """Initializes a kernel without loads, instructions, or a reduction.

        Args:
            root: The graph node it realizes.
            shape: The iteration shape.
            dtype: The element type of the value and, until `stored` is
                set, of the output.
        """
        self.root = root
        self.shape = shape^
        self.reduce_op = -1
        self.reduce_axes = List[Int]()
        self.scatter_size = -1
        self.dtype = dtype
        self.stored = dtype
        self.loads = List[Load]()
        self.instrs = List[Instr]()

    def out_size(self) -> Int:
        """The number of elements in the output.

        Returns:
            The product of the dimensions that are not reduced, and of
            `scatter_size` for a scatter.
        """
        var n = prod(self.shape)
        for a in self.reduce_axes:
            n //= self.shape[a]
        return n if self.scatter_size < 0 else n * self.scatter_size

    def key(self) -> NodeKey:
        """The kernel's structure, without the identity of the buffers it
        reads or the values of its constants: kernels with equal keys
        share one plan, so a constant that changes every step (a decayed
        learning rate, say) does not build a new plan every step.

        Returns:
            A key for `Runtime.index`.
        """
        var d = List[Int]()
        d.append(len(self.shape))
        for s in self.shape:
            d.append(s)
        d.append(self.reduce_op)
        d.append(len(self.reduce_axes))
        for a in self.reduce_axes:
            d.append(a)
        d.append(self.scatter_size)
        d.append(self.dtype.code)
        d.append(self.stored.code)
        d.append(len(self.loads))
        for l in self.loads:
            d.append(l.dtype.code)
            d.append(l.scale)
            d.append(l.limit)
            d.append(l.view.offset)
            for s in l.view.strides:
                d.append(s)
            d.append(len(l.view.mask))
            for m in l.view.mask:
                d.append(m)
        d.append(len(self.instrs))
        for i in self.instrs:
            d.append(i.op)
            d.append(i.dtype.code)
            d.append(i.src_dtype.code)
            d.append(0 if i.op == K_CONST else i.a)
            d.append(i.b)
            d.append(i.c)
        return NodeKey(d^)


struct PlanLoad(Copyable):
    """A load, re-expressed over the plan's loop dimensions."""

    var dtype: DT
    """The type of the buffer's elements."""
    var offset: Int
    """The buffer element read at loop index zero."""
    var strides: List[Int]
    """Elements per step of each loop dimension; the vector dimension is
    last."""
    var mask: List[Int]
    """Empty, or `(lo, hi)` per loop dimension."""
    var zero: Bool
    """Whether nothing is valid: the load reads as zeros."""
    var persistent: Bool
    """Whether the load is constant along the vector dimension, so its
    block is filled once per outer position."""
    var table: List[Int]
    """Empty, or (when the vector dimension is several dimensions
    flattened) the offset of each of its elements from the element at
    its start, `MASKED` where masked."""
    var scale: Int
    """As in `Load`."""
    var limit: Int
    """As in `Load`."""
    var row: Bool
    """For a load a `K_GATHER` reads, whether the index is constant along
    the vector dimension: the load then walks one row of its buffer, as
    an ordinary load does."""

    def __init__(out self, load: Load):
        """Copies what does not depend on the loops; `make_plan` sets the
        rest.

        Args:
            load: The kernel's load.
        """
        self.dtype = load.dtype
        self.offset = load.view.offset
        self.scale = load.scale
        self.limit = load.limit
        self.row = False
        self.strides = List[Int]()
        self.mask = List[Int]()
        self.zero = False
        self.persistent = False
        self.table = List[Int]()


struct Dims(Copyable):
    """A kernel's iteration space after `make_plan` has merged its
    dimensions, before it chooses loops for the CPU: what a GPU kernel is
    generated from."""

    var sizes: List[Int]
    """The size of each dimension; at least one dimension, `[1]` for a
    single element."""
    var reduced: List[Bool]
    """Whether each dimension is reduced."""
    var out_strides: List[Int]
    """Output elements per step of each dimension (0 if reduced)."""
    var offsets: List[Int]
    """The buffer element each load reads at index zero."""
    var strides: List[List[Int]]
    """Per load, elements per step of each dimension."""
    var masks: List[List[Int]]
    """Per load, `(lo, hi)` for each dimension: outside, it reads as
    zero."""
    var zero: List[Bool]
    """Per load, whether nothing is inside its mask."""

    def __init__(out self):
        """Initializes a space without dimensions or loads."""
        self.sizes = List[Int]()
        self.reduced = List[Bool]()
        self.out_strides = List[Int]()
        self.offsets = List[Int]()
        self.strides = List[List[Int]]()
        self.masks = List[List[Int]]()
        self.zero = List[Bool]()


struct Plan(Movable):
    """A kernel lowered to loops over blocks."""

    var sizes: List[Int]
    """Loop dimension sizes; the last is the vector dimension."""
    var out_strides: List[Int]
    """Output elements per step of each loop dimension (0 if reduced)."""
    var vec_reduced: Bool
    """Whether the vector dimension is reduced: each run of blocks folds
    into one output element."""
    var group: Int
    """When trailing dimensions are flattened into the vector dimension
    and the innermost of them are reduced, the number of consecutive
    vector elements that fold into one output element; else 1."""
    var reduce_op: Int
    """As in `Kernel`."""
    var dtype: DT
    """As in `Kernel`: the type it computes in."""
    var stored: DT
    """As in `Kernel`."""
    var out_size: Int
    """The number of elements in the output."""
    var loads: List[PlanLoad]
    """The kernel's loads, in its order; empty if `gemm` is set."""
    var instrs: List[Instr]
    """The kernel's program. Its constants have the values of the kernel
    the plan was made from."""
    var slots: List[Int]
    """The block temporary each instruction writes."""
    var nslots: Int
    """The number of block temporaries."""
    var dims: Dims
    """The dimensions before loops were chosen, for the GPU."""
    var scatter_size: Int
    """As in `Kernel`."""
    var scatter_scale: Int
    """For a kernel that scatters, output elements per step of the
    index."""
    var scatter_row: Bool
    """For a kernel that scatters, whether the index is constant along
    the vector dimension, whose elements are then added to one row."""
    var copies: Bool
    """Whether the kernel only copies the first `out_size` elements of
    its one load, in order."""
    var gemm: Bool
    """Whether the kernel is a contraction `C[i,j] = sum_k A[i,k] B[k,j]`
    run by `minigrad.runtime.gemm` instead of the block loops; the
    fields below are then its operands and offset tables."""
    var gemm_a: Int
    """The load that is operand A."""
    var gemm_b: Int
    """The load that is operand B."""
    var gemm_adt: DT
    """How operand A is stored: the plan's type, or a narrower one if B is
    narrower too."""
    var gemm_bdt: DT
    """How operand B is stored: the plan's type, or a narrower one that
    gemm converts as it reads (bfloat16 weights, say)."""
    var ci: List[Int]
    """The offset of each row of C, in elements."""
    var cj: List[Int]
    """The offset of each column of C."""
    var ai: List[Int]
    """The offset of each row of A."""
    var ak: List[Int]
    """The offset of each term in A."""
    var bk: List[Int]
    """The offset of each term in B."""
    var bj: List[Int]
    """The offset of each column of B."""
    var cb: List[Int]
    """For a batch of contractions (dimensions shared by both operands
    and the output), the offset of each one in C; `[0]` for one."""
    var ab: List[Int]
    """The offset of each contraction of the batch in A."""
    var bb: List[Int]
    """The offset of each contraction of the batch in B."""

    def __init__(out self, dtype: DT, reduce_op: Int, out_size: Int):
        """Initializes a plan without loops, loads, or instructions, which
        `make_plan` adds.

        Args:
            dtype: The type it computes in and, until `stored` is set, that
                of the output.
            reduce_op: `REDUCE_SUM`, `REDUCE_MAX`, or -1 for no reduction.
            out_size: The number of elements in the output.
        """
        self.sizes = List[Int]()
        self.out_strides = List[Int]()
        self.vec_reduced = False
        self.group = 1
        self.reduce_op = reduce_op
        self.dtype = dtype
        self.stored = dtype
        self.out_size = out_size
        self.loads = List[PlanLoad]()
        self.instrs = List[Instr]()
        self.slots = List[Int]()
        self.nslots = 0
        self.dims = Dims()
        self.scatter_size = -1
        self.scatter_scale = 0
        self.scatter_row = False
        self.copies = False
        self.gemm = False
        self.gemm_a = 0
        self.gemm_b = 1
        self.gemm_adt = dtype
        self.gemm_bdt = dtype
        self.ci = List[Int]()
        self.cj = List[Int]()
        self.ai = List[Int]()
        self.ak = List[Int]()
        self.bk = List[Int]()
        self.bj = List[Int]()
        self.cb = List[Int]()
        self.ab = List[Int]()
        self.bb = List[Int]()


def _offsets(
    groups: List[Int], gsize: List[Int], strides: List[Int], base: Int
) -> List[Int]:
    """`base + sum(index[g] * strides[g])` for every index over the
    dimensions `groups`, in row-major order."""
    var out = List[Int]()
    out.append(base)
    for g in groups:
        var n = len(out)
        var next = List[Int](capacity=n * gsize[g])
        for i in range(n):
            for j in range(gsize[g]):
                next.append(out[i] + j * strides[g])
        out = next^
    return out^


def _multiplies_loads(k: Kernel) -> Bool:
    """Whether `k` is a sum of the products of two loads, each perhaps
    stored narrower (as `float16`, `bfloat16`, or `int8`, in a `float32`
    kernel), that gemm can run."""
    if k.reduce_op != REDUCE_SUM or len(k.loads) != 2:
        return False
    if k.dtype != DT.float32 and k.dtype != DT.float64:
        return False
    if k.loads[0].view.has_mask() or k.loads[1].view.has_mask():
        return False
    var n = len(k.instrs)
    ref mul = k.instrs[n - 1]
    if mul.op != OP_MUL:
        return False
    var converted = 0
    var seen = 0
    for operand in [mul.a, mul.b]:
        ref ins = k.instrs[operand]
        if ins.op == K_LOAD:
            if k.loads[ins.a].dtype != k.dtype:
                return False
            seen |= 1 << ins.a
        elif ins.op == OP_CAST and k.instrs[ins.a].op == K_LOAD:
            var load = k.instrs[ins.a].a
            if k.dtype != DT.float32 or (
                not k.loads[load].dtype.is_product_operand()
            ):
                return False
            converted += 1
            seen |= 1 << load
        else:
            return False
    # Both loads, and nothing but the loads, the casts, and the product.
    return seen == 3 and n == 3 + converted


def _index_varies(
    k: Kernel,
    gsize: List[Int],
    lstride: List[List[Int]],
    lmask: List[List[Int]],
) -> List[List[Bool]]:
    """For each load that a `K_GATHER` reads, and each merged dimension,
    whether the index changes along it. Empty for the other loads. One
    more entry at the end is for a `K_SCATTER`."""
    var out = List[List[Bool]]()
    for _ in range(len(k.loads) + 1):
        out.append(List[Bool]())
    var ng = len(gsize)
    # Per instruction, the dimensions its value changes along.
    var varies = List[List[Bool]]()
    for ins in k.instrs:
        var v = List[Bool](length=ng, fill=False)
        for j in range(3):
            var o = ins.operand(j)
            if o >= 0:
                for g in range(ng):
                    v[g] = v[g] or varies[o][g]
        if ins.op == K_GATHER:
            out[ins.b] = v.copy()
        elif ins.op == K_SCATTER:
            out[len(k.loads)] = varies[ins.b].copy()
        if ins.op == K_LOAD or ins.op == K_GATHER:
            var l = ins.a if ins.op == K_LOAD else ins.b
            for g in range(ng):
                if (
                    lstride[l][g] != 0
                    or lmask[l][2 * g] != 0
                    or lmask[l][2 * g + 1] != gsize[g]
                ):
                    v[g] = True
        varies.append(v^)
    return out^


def make_plan(k: Kernel) -> Plan:
    """Lowers a kernel to loops.

    Args:
        k: The kernel.

    Returns:
        Its execution plan.
    """
    var n = len(k.shape)
    var nl = len(k.loads)
    var plan = Plan(k.dtype, k.reduce_op, k.out_size())
    plan.stored = k.stored
    plan.copies = (
        k.reduce_op < 0
        and nl == 1
        and len(k.instrs) == 1
        and k.instrs[0].op == K_LOAD
        and k.loads[0].view == View.identity(k.shape)
    )
    var reduced = List[Bool](length=n, fill=False)
    for a in k.reduce_axes:
        reduced[a] = True
    var ostride = List[Int](length=n, fill=0)
    var acc = 1
    for i in range(n):
        var d = n - 1 - i
        if not reduced[d]:
            ostride[d] = acc
            acc *= k.shape[d]
        elif k.scatter_size >= 0:
            plan.scatter_size = k.scatter_size
            plan.scatter_scale = acc
            acc *= k.scatter_size

    # Groups of merged dimensions, in order. Per group: size, whether
    # reduced, output stride; per (load, group): stride and mask.
    var gsize = List[Int]()
    var gred = List[Bool]()
    var gostride = List[Int]()
    var lstride = List[List[Int]]()
    var lmask = List[List[Int]]()
    for _ in range(nl):
        lstride.append(List[Int]())
        lmask.append(List[Int]())
    for d in range(n):
        var size = k.shape[d]
        if size == 1:
            continue
        var ng = len(gsize)
        var merge = ng > 0 and gred[ng - 1] == reduced[d]
        # Dimensions around the one a scatter's index is for are apart in
        # the output, though not here if there is one index.
        if merge and not reduced[d] and gostride[ng - 1] != ostride[d] * size:
            merge = False
        if merge:
            for l in range(nl):
                ref v = k.loads[l].view
                if lstride[l][ng - 1] != v.strides[d] * size:
                    merge = False
                if lmask[l][2 * (ng - 1)] != 0 or (
                    lmask[l][2 * (ng - 1) + 1] != gsize[ng - 1]
                ):
                    merge = False
                if v.has_mask() and (
                    v.mask[2 * d] != 0 or v.mask[2 * d + 1] != size
                ):
                    merge = False
        if merge:
            gsize[ng - 1] *= size
            gostride[ng - 1] = ostride[d]
            for l in range(nl):
                lstride[l][ng - 1] = k.loads[l].view.strides[d]
                lmask[l][2 * (ng - 1) + 1] = gsize[ng - 1]
        else:
            gsize.append(size)
            gred.append(reduced[d])
            gostride.append(ostride[d])
            for l in range(nl):
                ref v = k.loads[l].view
                lstride[l].append(v.strides[d])
                lmask[l].append(v.mask[2 * d] if v.has_mask() else 0)
                lmask[l].append(v.mask[2 * d + 1] if v.has_mask() else size)
    if len(gsize) == 0:
        # A single element: one loop of length 1.
        gsize.append(1)
        gred.append(False)
        gostride.append(1)
        for l in range(nl):
            lstride[l].append(0)
            lmask[l].append(0)
            lmask[l].append(1)
    var ng = len(gsize)
    plan.dims.sizes = gsize.copy()
    plan.dims.reduced = gred.copy()
    plan.dims.out_strides = gostride.copy()
    plan.dims.strides = lstride.copy()
    plan.dims.masks = lmask.copy()
    for l in k.loads:
        plan.dims.offsets.append(l.view.offset)
        var empty = False
        if l.view.has_mask():
            for d in range(n):
                if l.view.mask[2 * d] >= l.view.mask[2 * d + 1]:
                    empty = True
        plan.dims.zero.append(empty)
    for ins in k.instrs:
        plan.instrs.append(ins.copy())

    # A sum of products of two loads, where each output dimension
    # belongs to one operand only, is a contraction: hand it to gemm.
    if _multiplies_loads(k):
        var gi = List[Int]()
        var gj = List[Int]()
        var gk = List[Int]()
        var gb = List[Int]()
        for g in range(ng):
            if gred[g]:
                gk.append(g)
            elif lstride[1][g] == 0:
                gi.append(g)
            elif lstride[0][g] == 0:
                gj.append(g)
            else:
                gb.append(g)  # shared by both operands and C: a batch
        if len(gk) > 0 and (len(gi) > 0 or len(gj) > 0):
            var a = 0
            var b = 1
            var ni = 1
            var nj = 1
            for g in gi:
                ni *= gsize[g]
            for g in gj:
                nj *= gsize[g]
            # gemm converts operand B as it reads it, so if one is stored
            # narrower, that is B. Otherwise it vectorizes along j, so make
            # that the longer side.
            var narrow_a = k.loads[0].dtype != k.dtype
            var narrow_b = k.loads[1].dtype != k.dtype
            if narrow_a if narrow_a != narrow_b else ni > nj:
                a = 1
                b = 0
                var t = gi^
                gi = gj^
                gj = t^
            plan.gemm = True
            plan.gemm_a = a
            plan.gemm_b = b
            plan.gemm_adt = k.loads[a].dtype
            plan.gemm_bdt = k.loads[b].dtype
            plan.ci = _offsets(gi, gsize, gostride, 0)
            plan.cj = _offsets(gj, gsize, gostride, 0)
            plan.ai = _offsets(gi, gsize, lstride[a], k.loads[a].view.offset)
            plan.ak = _offsets(gk, gsize, lstride[a], 0)
            plan.bk = _offsets(gk, gsize, lstride[b], k.loads[b].view.offset)
            plan.bj = _offsets(gj, gsize, lstride[b], 0)
            plan.cb = _offsets(gb, gsize, gostride, 0)
            plan.ab = _offsets(gb, gsize, lstride[a], 0)
            plan.bb = _offsets(gb, gsize, lstride[b], 0)
            return plan^

    # What to vectorize over. Either one dimension (a reduced one, or
    # the innermost output one), or the trailing dimensions flattened
    # into one: output dimensions, then reduced ones, so that runs of the
    # flat index fold into consecutive output elements. Costs are rough
    # nanoseconds: a fixed price per run of the vector loop, and a price
    # per element that grows with loads that are not contiguous.
    var varies = _index_varies(k, gsize, lstride, lmask)
    var scattering = plan.scatter_size >= 0
    var computed = scattering
    for l in range(nl):
        computed = computed or len(varies[l]) > 0
    var total = 1
    for g in range(ng):
        total *= gsize[g]
    var ni_ = len(k.instrs)
    var per_run = 30 + 6 * ni_
    var best = -1
    var best_cost = -1
    for g in range(ng):
        if not gred[g] and gostride[g] != 1 and not scattering:
            continue
        var gathers = 0
        if scattering and (gostride[g] != 1 or varies[nl][g]):
            gathers += 1
        for l in range(nl):
            if (
                (lstride[l][g] != 0 and lstride[l][g] != 1)
                or (lmask[l][2 * g] != 0 or lmask[l][2 * g + 1] != gsize[g])
                or (len(varies[l]) > 0 and varies[l][g])
            ):
                gathers += 1
        var cost = (total // gsize[g]) * per_run + total * (
            15 * ni_ + 100 * gathers
        ) // 100
        if best < 0 or cost <= best_cost:
            best = g
            best_cost = cost
    var first = ng
    var flat_size = 1
    var seen_output = False
    while first > 0 and flat_size < BLOCK:
        var g = first - 1
        if gred[g] and seen_output:
            break
        if flat_size * gsize[g] > 65536:
            break
        if not gred[g]:
            seen_output = True
        first = g
        flat_size *= gsize[g]
    var flat = False
    var group = 1
    # Per load, its offset table over the flattened dimensions.
    var tables = List[List[Int]]()
    # An offset table holds no computed positions, so a kernel that
    # gathers or scatters is not flattened.
    if ng - first >= 2 and not computed:
        for g in range(first, ng):
            if gred[g]:
                group *= gsize[g]
        var ntable = 0
        var index = List[Int](length=ng, fill=0)
        for l in range(nl):
            var table = List[Int](capacity=flat_size)
            for g in range(first, ng):
                index[g] = 0
            var identity = True
            var constant = True
            for j in range(flat_size):
                var off = 0
                var ok = True
                for g in range(first, ng):
                    off += index[g] * lstride[l][g]
                    if index[g] < lmask[l][2 * g] or (
                        index[g] >= lmask[l][2 * g + 1]
                    ):
                        ok = False
                if not ok:
                    off = MASKED
                if off != j:
                    identity = False
                if off != 0:
                    constant = False
                table.append(off)
                var g = ng - 1
                while g >= first:
                    index[g] += 1
                    if index[g] < gsize[g]:
                        break
                    index[g] = 0
                    g -= 1
            if identity or constant:
                table.clear()
                table.append(1 if identity else 0)
            else:
                ntable += 1
            tables.append(table^)
        var cost = (total // flat_size) * per_run + total * (
            15 * ni_ + 120 * ntable + (50 if group > 1 else 0)
        ) // 100
        flat = cost < best_cost

    if flat:
        for g in range(first):
            plan.sizes.append(gsize[g])
            plan.out_strides.append(gostride[g])
        plan.sizes.append(flat_size)
        plan.out_strides.append(1)
        plan.group = group
        for l in range(nl):
            ref v = k.loads[l].view
            var pl = PlanLoad(k.loads[l])
            if v.has_mask():
                for d in range(n):
                    if v.mask[2 * d] >= v.mask[2 * d + 1]:
                        pl.zero = True
            var masked = False
            for g in range(first):
                if lmask[l][2 * g] != 0 or lmask[l][2 * g + 1] != gsize[g]:
                    masked = True
            for g in range(first):
                pl.strides.append(lstride[l][g])
                if masked:
                    pl.mask.append(lmask[l][2 * g])
                    pl.mask.append(lmask[l][2 * g + 1])
            if masked:
                pl.mask.append(0)
                pl.mask.append(flat_size)
            if len(tables[l]) == 1 and flat_size != 1:
                # Contiguous (stride 1) or constant (stride 0) along the
                # flattened dimensions: no table needed.
                pl.strides.append(tables[l][0])
                pl.persistent = tables[l][0] == 0
            else:
                pl.strides.append(0)
                pl.table = tables[l].copy()
            plan.loads.append(pl^)
    else:
        for g in range(ng):
            if g != best:
                plan.sizes.append(gsize[g])
                plan.out_strides.append(gostride[g])
        plan.sizes.append(gsize[best])
        plan.out_strides.append(gostride[best])
        plan.vec_reduced = gred[best]
        plan.scatter_row = scattering and not varies[nl][best]

        for l in range(nl):
            ref v = k.loads[l].view
            var pl = PlanLoad(k.loads[l])
            var masked = False
            for g in range(ng):
                if lmask[l][2 * g] != 0 or lmask[l][2 * g + 1] != gsize[g]:
                    masked = True
            if v.has_mask():
                for d in range(n):
                    if v.mask[2 * d] >= v.mask[2 * d + 1]:
                        pl.zero = True
            for g in range(ng):
                if g != best:
                    pl.strides.append(lstride[l][g])
                    if masked:
                        pl.mask.append(lmask[l][2 * g])
                        pl.mask.append(lmask[l][2 * g + 1])
            pl.strides.append(lstride[l][best])
            if masked:
                pl.mask.append(lmask[l][2 * best])
                pl.mask.append(lmask[l][2 * best + 1])
            pl.persistent = lstride[l][best] == 0 and (
                not masked
                or (
                    lmask[l][2 * best] == 0
                    and lmask[l][2 * best + 1] == gsize[best]
                )
            )
            if len(varies[l]) > 0:
                # The index is not known when persistent loads are read.
                pl.persistent = False
                pl.row = not varies[l][best]
            plan.loads.append(pl^)

    if plan.reduce_op >= 0:
        _reduced_outer_last(plan)

    # Block temporaries: constants and persistent loads keep theirs for
    # the whole run; the others are reused once their value is dead.
    var ni = len(k.instrs)
    var last_use = List[Int](length=ni, fill=-1)
    for i in range(ni):
        for j in range(3):
            var o = k.instrs[i].operand(j)
            if o >= 0:
                last_use[o] = i
    last_use[ni - 1] = ni
    var free = List[Int]()
    var nslots = 0
    for i in range(ni):
        ref ins = k.instrs[i]
        var pinned = ins.op == K_CONST or (
            ins.op == K_LOAD and plan.loads[ins.a].persistent
        )
        if pinned or len(free) == 0:
            plan.slots.append(nslots)
            nslots += 1
        else:
            plan.slots.append(free.pop())
        for j in range(3):
            var o = ins.operand(j)
            if o < 0 or last_use[o] != i:
                continue
            ref oi = k.instrs[o]
            var opinned = oi.op == K_CONST or (
                oi.op == K_LOAD and plan.loads[oi.a].persistent
            )
            if not opinned:
                last_use[o] = -2  # released once
                free.append(plan.slots[o])
    plan.nslots = nslots
    return plan^


def _reduced_outer_last(mut plan: Plan):
    """Reorders a reduction's outer dimensions so that those it keeps
    come before those it reduces (a batch normalization's statistics,
    `(N, C, H, W)` summed over N, H, W, loop over C first). The kept
    ones can then be split over threads, each output's sum staying on
    one thread. Each output reads its terms in the same order as before,
    so the sums are unchanged to the last bit."""
    var nouter = len(plan.sizes) - 1
    var order = List[Int]()
    for d in range(nouter):
        if plan.out_strides[d] != 0:
            order.append(d)
    var kept = len(order)
    if kept == 0 or kept == nouter:
        return
    var sorted = True
    for i in range(kept):
        if order[i] != i:
            sorted = False
    if sorted:
        return
    for d in range(nouter):
        if plan.out_strides[d] == 0:
            order.append(d)
    order.append(nouter)  # the vector dimension stays last
    var sizes = List[Int]()
    var out_strides = List[Int]()
    for d in order:
        sizes.append(plan.sizes[d])
        out_strides.append(plan.out_strides[d])
    plan.sizes = sizes^
    plan.out_strides = out_strides^
    for l in range(len(plan.loads)):
        ref pl = plan.loads[l]
        var strides = List[Int]()
        var mask = List[Int]()
        for d in order:
            strides.append(pl.strides[d])
            if len(pl.mask) > 0:
                mask.append(pl.mask[2 * d])
                mask.append(pl.mask[2 * d + 1])
        pl.strides = strides^
        pl.mask = mask^


def _kept_positions(plan: Plan) -> Int:
    """How many outer positions the leading outer dimensions that a
    reduction does not reduce span: chunks of these write disjoint
    outputs. All of them for a kernel that is not a reduction."""
    var nouter = len(plan.sizes) - 1
    var n = 1
    for d in range(nouter):
        if plan.reduce_op >= 0 and plan.out_strides[d] == 0:
            if plan.sizes[d] > 1:
                break
        n *= plan.sizes[d]
    return n


struct CachedKernel(Copyable):
    """A kernel of a cached schedule, by position in the schedule's
    topological order rather than by node."""

    var plan: Int
    """The plan, or -1 for a kernel with no elements."""
    var root: Int
    """The position of the node the kernel realizes."""
    var inputs: List[Int]
    """The position of the node each load reads, or `-1 - b` for buffer
    `b`, which holds a padded constant."""
    var nbytes: Int
    """The size of the output."""
    var instrs: List[Instr]
    """The kernel's program (it supplies constants' values)."""
    var label: String
    """A description, for `MINIGRAD_DEBUG`."""
    var again: Bool
    """Whether the kernel ran before in this schedule and its output was
    dropped since."""
    var drops: List[Int]
    """The positions of the nodes whose buffers to drop after this kernel:
    each is computed again later."""
    var unpins: List[Int]
    """The positions of the nodes that only the schedule may have kept
    alive, for kernels that run again, and that it needs no longer after
    this kernel."""

    def __init__(
        out self,
        plan: Int,
        root: Int,
        var inputs: List[Int],
        nbytes: Int,
        var instrs: List[Instr],
        var label: String,
        again: Bool,
    ):
        """Initializes a kernel after which nothing is dropped.

        Args:
            plan: The plan, or -1 for a kernel with no elements.
            root: The position of the node it realizes.
            inputs: The position of the node each load reads, or `-1 - b`
                for buffer `b`.
            nbytes: The size of the output.
            instrs: The kernel's program.
            label: A description, for `MINIGRAD_DEBUG`.
            again: Whether the kernel ran before in this schedule.
        """
        self.plan = plan
        self.root = root
        self.inputs = inputs^
        self.nbytes = nbytes
        self.instrs = instrs^
        self.label = label^
        self.again = again
        self.drops = List[Int]()
        self.unpins = List[Int]()


comptime STEP_KERNEL = 0
"""A `JitStep` that runs a kernel."""
comptime STEP_COPY = 1
"""A `JitStep` that copies a range in place: `run_copy`."""
comptime STEP_SCATTER = 2
"""A `JitStep` that copies rows in place: `run_scatter`."""


struct JitStep(Copyable):
    """One thing a `MiniJit` capture does, by buffer id: run a kernel,
    copy a range in place (`write_`), or scatter rows in place
    (`put_rows_`)."""

    var kind: Int
    """`STEP_KERNEL`, `STEP_COPY`, or `STEP_SCATTER`."""
    var plan: Int
    """`STEP_KERNEL`: the plan, or -1 for a kernel with no elements."""
    var instrs: List[Instr]
    """`STEP_KERNEL`: the program, for the values of its constants."""
    var ins: List[Int]
    """Buffers read: a kernel's loads; `[source, start]` for a copy;
    `[source, index]` for a scatter."""
    var out: Int
    """The buffer written."""
    var index_dt: DT
    """The type of the start (copy) or index (scatter) buffer."""
    var n: Int
    """Indices copied, or rows scattered."""
    var row: Int
    """Bytes per index of the copied dimension (copy), or per row
    (scatter)."""
    var limit: Int
    """The size of the copied dimension (copy), or the rows of the
    target (scatter)."""
    var outer: Int
    """For a copy, the product of the dimensions before it."""

    def __init__(
        out self,
        kind: Int,
        plan: Int,
        var instrs: List[Instr],
        var ins: List[Int],
        dst: Int,
    ):
        """Initializes a step; a copy or a scatter then sets the fields from
        `index_dt` on.

        Args:
            kind: `STEP_KERNEL`, `STEP_COPY`, or `STEP_SCATTER`.
            plan: The plan of a kernel, else -1.
            instrs: The program of a kernel, else empty.
            ins: The buffers read.
            dst: The buffer written.
        """
        self.kind = kind
        self.plan = plan
        self.instrs = instrs^
        self.ins = ins^
        self.out = dst
        self.index_dt = DT.int32
        self.n = 0
        self.row = 0
        self.limit = 0
        self.outer = 0


def read_index(p: BytePtr, dt: DT, i: Int) raises TensorError -> Int:
    """Element `i` of an integer index buffer.

    Args:
        p: The buffer.
        dt: The type of its elements.
        i: Which element.

    Returns:
        The index there.

    Raises:
        TensorError: If `dt` is not `int32` or `int64`.
    """
    # SAFETY: the callers' buffers hold more than `i` elements of `dt`, which
    # they were allocated for.
    if dt == DT.int32:
        return Int(p.unsafe_bitcast[Int32]().unsafe_offset(i)[])
    if dt == DT.int64:
        return Int(p.unsafe_bitcast[Int64]().unsafe_offset(i)[])
    raise TensorError(.dtype, t"index of type {dt}: use int32 or int64")


def run_copy(
    src: BytePtr, start: BytePtr, dst: BytePtr, s: JitStep
) raises TensorError:
    """Writes `src` over indices `[start, start + n)` of the copied
    dimension of `dst`.

    Args:
        src: The elements to write.
        start: A buffer with the first index to write, of type
            `s.index_dt`.
        dst: The memory to change.
        s: The sizes, of kind `STEP_COPY`.

    Raises:
        TensorError: If the range is not inside the dimension, or the index is
            not an `int32` or `int64`.
    """
    var at = read_index(start, s.index_dt, 0)
    if at < 0 or at + s.n > s.limit:
        raise TensorError(
            .index,
            t"write_() of {s.n} indices at {at} into a dimension of {s.limit}",
        )
    if Int(src) == Int(dst):
        return  # a tensor written over all of itself
    # SAFETY: `src` has `outer * n` times `row` bytes and `dst` `outer *
    # limit` times as many, and `at` to `at + n` was checked above. They are
    # buffers of their own, so they do not overlap.
    for o in range(s.outer):
        unsafe_memcpy(
            dest=dst.unsafe_offset((o * s.limit + at) * s.row),
            src=src.unsafe_offset(o * s.n * s.row),
            count=s.n * s.row,
        )


def run_scatter(
    src: BytePtr, index: BytePtr, dst: BytePtr, s: JitStep
) raises TensorError:
    """Copies row `i` of `src` to row `index[i]` of `dst`, for each of
    the `n` indices.

    Args:
        src: The rows to write, `s.n` of them.
        index: A buffer with their places, of type `s.index_dt`.
        dst: The memory to change.
        s: The sizes, of kind `STEP_SCATTER`.

    Raises:
        TensorError: If an index is out of range, when the rows before it have
            been written, or the indices are not `int32` or `int64`.
    """
    for i in range(s.n):
        var r = read_index(index, s.index_dt, i)
        if r < 0 or r >= s.limit:
            raise TensorError(
                .index,
                t"put_rows_(): index {r} out of range for {s.limit} rows",
            )
        # SAFETY: `src` has `n` rows and `dst` `limit`, of `row` bytes each,
        # and `r` was checked above. They do not overlap: `put_rows_` copies
        # what is in the memory it writes to.
        unsafe_memcpy(
            dest=dst.unsafe_offset(r * s.row),
            src=src.unsafe_offset(i * s.row),
            count=s.row,
        )


comptime SCHEDULE_CACHE_LIMIT = 1024
"""Schedules kept before the cache is emptied and starts over."""


comptime RECOMPUTE_ABOVE_BYTES = 1 << 26
"""The default of `Runtime.recompute_above`."""


struct Runtime(Movable):
    """The plan cache, schedule cache, and scratch memory of the CPU
    executor."""

    var plans: List[Plan]
    """Every plan made so far, never removed."""
    var index: Dict[NodeKey, Int]
    """The place in `plans` of the plan for each `Kernel.key()`."""
    var schedules: List[List[CachedKernel]]
    """Schedules by the structure of the graph they were made for; see
    `minigrad.schedule`."""
    var schedule_index: Dict[NodeKey, Int]
    """The place in `schedules` of the schedule for each structure."""
    var schedule_constants: List[Int]
    """The buffers of padded constants that `schedules` read, each held."""
    var cache_schedules: Bool
    """False when the environment variable `MINIGRAD_SCHEDULE_CACHE` is
    0, to compare against scheduling every time."""
    var recompute_above: Int
    """The bytes a schedule's buffers must need together before it drops
    values and computes them again: see `_Scheduler.plan_recomputation`."""
    var tile_all_products: Bool
    """Whether the GPU computes even small `float32` products in tiles:
    for tests of that kernel."""
    var product_precision: Int
    """What the GPU may round the operands of `float32` products to: 0 for
    nothing, 1 for TF32, 2 for `bfloat16`. See
    `set_float32_matmul_precision`."""
    var recording: Bool
    """Whether a `MiniJit` is capturing: kernels and eager operations
    are appended to `tape`, and their buffers held."""
    var captures: Int
    """How many captures were begun: the current one's number, while
    `recording`."""
    var tape: List[JitStep]
    """What the capture has recorded so far, in order."""
    var scratch: BytePtr
    """Block temporaries: `scratch_slots` of `SLOT_BYTES` each."""
    var scratch_slots: Int
    """The block temporaries there is room for."""
    var zeros: BytePtr
    """One block of zero bytes."""
    var threads: Int
    """The most threads a kernel may use."""
    var kernels_split: Int
    """Block kernels run as chunks on several threads."""
    var debug: Int
    """The value of the environment variable `MINIGRAD_DEBUG`: at 2 and
    above, every kernel run is printed with its time."""

    def __init__(out self):
        """Initializes empty caches, with settings from the environment.

        Aborts if `MINIGRAD_MATMUL_PRECISION` is set to something that
        `set_precision` rejects.
        """
        self.plans = List[Plan]()
        self.index = Dict[NodeKey, Int]()
        self.schedules = List[List[CachedKernel]]()
        self.schedule_index = Dict[NodeKey, Int]()
        self.schedule_constants = List[Int]()
        self.cache_schedules = getenv("MINIGRAD_SCHEDULE_CACHE") != "0"
        self.recompute_above = RECOMPUTE_ABOVE_BYTES
        self.tile_all_products = False
        self.product_precision = 0
        self.recording = False
        self.captures = 0
        self.tape = List[JitStep]()
        self.scratch_slots = 32
        # SAFETY: neither size is 0. `zeros` is filled here, and kernels write
        # to a block temporary before they read it. Both are kept as long as
        # the runtime, except that `reserve` replaces `scratch`.
        self.scratch = unsafe_alloc[Byte](
            self.scratch_slots * SLOT_BYTES, alignment=64
        )
        self.zeros = unsafe_alloc[Byte](SLOT_BYTES, alignment=64)
        unsafe_memset_zero(self.zeros, SLOT_BYTES)
        self.threads = gemm_threads()
        self.kernels_split = 0
        self.debug = 0
        try:
            self.set_precision(getenv("MINIGRAD_MATMUL_PRECISION", "highest"))
        except e:
            abort(String(t"MINIGRAD_MATMUL_PRECISION: {e}"))
        var s = getenv("MINIGRAD_DEBUG")
        if s:
            try:
                self.debug = atol(s)
            except:
                pass

    def set_precision(mut self, precision: String) raises TensorError:
        """Sets `product_precision` by its name in PyTorch.

        Args:
            precision: "highest", "high", or "medium".

        Raises:
            TensorError: If it is none of these.
        """
        if precision == "highest":
            self.product_precision = 0
        elif precision == "high":
            self.product_precision = 1
        elif precision == "medium":
            self.product_precision = 2
        else:
            raise TensorError(
                .value,
                (
                    t"unknown precision '{precision}': use \"highest\","
                    t" \"high\", or \"medium\""
                ),
            )

    def reserve(mut self, nslots: Int):
        """Makes room for `nslots` block temporaries.

        What they held is lost if there was too little room. Must not be
        called while a kernel runs.

        Args:
            nslots: The number of temporaries that all threads need
                together.
        """
        if nslots <= self.scratch_slots:
            return
        # SAFETY: `scratch` is from `unsafe_alloc`, and no kernel is using it:
        # `_run_plan` calls this before it starts one, and one runs at a time.
        # The new size is more than 0.
        self.scratch.unsafe_free()
        self.scratch_slots = nslots * 2
        self.scratch = unsafe_alloc[Byte](
            self.scratch_slots * SLOT_BYTES, alignment=64
        )


def _init_runtime() -> Runtime:
    return Runtime()


comptime _RUNTIME = _Global["minigrad_runtime", _init_runtime]


@inline(.always)
def runtime() -> Pointer[Runtime, MutUnsafeUntrackedOrigin]:
    """The process-wide CPU runtime.

    Returns:
        A pointer that stays valid until the process ends. References to its
        `plans` do not outlive the addition of a plan.
    """
    try:
        return _RUNTIME.get_or_create_ptr()
    except:
        abort("minigrad: cannot create the runtime")


comptime GEMM_SPLIT_WORK = 4_000_000
"""Multiply-adds of one product below which a batch of products is
spread over threads by product rather than within each."""


@fieldwise_init
struct _Batch(Copyable):
    """What a task of a batch of contractions needs: addresses of the
    plan and the buffers."""

    var plan: Int
    var c: Int
    var a: Int
    var b: Int
    var threads: Int


def _batch_task(ctx: Int, i: Int):
    """Contraction `i` of a batch, on one thread."""
    # SAFETY: `ctx` is the address of a `_Batch` that is kept until every task
    # is done.
    var job = Pointer[_Batch, MutUnsafeUntrackedOrigin](unsafe_from_address=ctx)
    _contract(job[].plan, job[].c, job[].a, job[].b, i, job[].threads)


def _contract(plan_addr: Int, c0: Int, a0: Int, b0: Int, i: Int, threads: Int):
    """Contraction `i` of the plan at `plan_addr`, on buffers at `c0`,
    `a0`, `b0`, using up to `threads` threads."""
    # SAFETY: the plan and the buffers are arguments of `_run_plan`, which
    # waits for this, and `i` is less than the length of `cb`, `ab`, and `bb`.
    # Not shown: that `a` and `b` are inside the buffers before `gemm` adds
    # the offsets of rows and terms. They are not if an operand is flipped
    # along a dimension of the batch.
    var plan = Pointer[Plan, MutUnsafeUntrackedOrigin](
        unsafe_from_address=plan_addr
    )
    var isz = plan[].dtype.itemsize()
    var c = BytePtr(unsafe_from_address=c0 + plan[].cb[i] * isz)
    var a = BytePtr(unsafe_from_address=a0 + plan[].ab[i] * isz)
    var bsz = plan[].gemm_bdt.itemsize()
    var b = BytePtr(unsafe_from_address=b0 + plan[].bb[i] * bsz)
    if plan[].dtype == DT.float64:
        _gemm[.float64, .float64](c, a, b, plan, threads)
    elif plan[].gemm_bdt == DT.float16:
        _gemm[.float32, .float16](c, a, b, plan, threads)
    elif plan[].gemm_bdt == DT.bfloat16:
        _gemm[.float32, .bfloat16](c, a, b, plan, threads)
    elif plan[].gemm_bdt == DT.int8:
        _gemm[.float32, .int8](c, a, b, plan, threads)
    else:
        _gemm[.float32, .float32](c, a, b, plan, threads)


@inline(.always)
def _gemm[
    dt: DType, bdt: DType
](
    c: BytePtr,
    a: BytePtr,
    b: BytePtr,
    plan: Pointer[Plan, MutUnsafeUntrackedOrigin],
    threads: Int,
):
    gemm[dt, bdt](
        c,
        plan[].ci,
        plan[].cj,
        a,
        plan[].ai,
        plan[].ak,
        b,
        plan[].bk,
        plan[].bj,
        threads,
    )


comptime _CONVERT = 1 << 15
"""The elements a task converts."""


@fieldwise_init
struct _Conversion(Copyable):
    """Elements to convert from one type to another, by address."""

    var src: Int
    var src_type: DT
    var dst: Int
    var dst_type: DT
    var count: Int


def _convert_task(ctx: Int, i: Int):
    """Converts part `i` of a `_Conversion`."""
    # SAFETY: `ctx` is the address of a `_Conversion` that is kept until every
    # task is done. Part `i` starts before `count`, the length of both arrays,
    # which do not overlap. `whole` elements are whole vectors, so nothing
    # beyond them is touched, and the rest, less than a block, fits in each
    # half of `blocks`, which is kept to the end.
    ref job = Pointer[_Conversion, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    )[]
    var isz = job.src_type.itemsize()
    var osz = job.dst_type.itemsize()
    var a = BytePtr(unsafe_from_address=job.src + i * _CONVERT * isz)
    var o = BytePtr(unsafe_from_address=job.dst + i * _CONVERT * osz)
    var n = min(_CONVERT, job.count - i * _CONVERT)
    var whole = n // BLOCK * BLOCK
    cast_block(job.src_type, job.dst_type, a, o, whole)
    if whole == n:
        return
    # `cast_block` works on whole vectors: the rest goes through blocks of
    # its own, so that nothing beyond the ends is touched.
    var blocks = List[UInt8](length=2 * SLOT_BYTES, fill=0)
    var from_ = BytePtr(unsafe_from_address=Int(blocks.unsafe_ptr()))
    var to = from_.unsafe_offset(SLOT_BYTES)
    unsafe_memcpy(
        dest=from_, src=a.unsafe_offset(whole * isz), count=(n - whole) * isz
    )
    cast_block(job.src_type, job.dst_type, from_, to, n - whole)
    unsafe_memcpy(
        dest=o.unsafe_offset(whole * osz), src=to, count=(n - whole) * osz
    )
    _ = blocks^


def _convert(var job: _Conversion):
    """Converts elements, on several threads if there are many."""
    var jobs: List[_Conversion] = [job^]
    var tasks = (jobs[0].count + _CONVERT - 1) // _CONVERT
    # SAFETY: `jobs` is kept until every task is done.
    run_parallel[_convert_task](Int(jobs.unsafe_ptr()), tasks)
    _ = jobs^  # reached only through its address


def _greatest(offsets: List[Int]) -> Int:
    var out = offsets[0]
    for x in offsets:
        out = max(out, x)
    return out


def run_plan(
    plan: Plan, out_ptr: BytePtr, ins: List[BytePtr], instrs: List[Instr]
) raises TensorError:
    """Executes a plan.

    Args:
        plan: The plan.
        out_ptr: The output buffer, of `plan.out_size` elements.
        ins: The buffer each of the plan's loads reads.
        instrs: The instructions of the kernel being run, which supply
            the values of its constants (the plan may have been built
            from a kernel with other values).

    Raises:
        TensorError: If the kernel gathers or scatters by an index that is out
            of range. What it reads there is zero, and what it adds there is
            dropped.
    """
    # `gemm` and the block loops store what they compute in, and `gemm`
    # reads its operand A in that type. The GPU converts as it goes.
    var narrow_a = plan.gemm and plan.gemm_adt != plan.dtype
    if plan.stored == plan.dtype and not narrow_a:
        _run_plan(plan, out_ptr, ins, instrs)
        return
    var size = plan.dtype.itemsize()
    var count = plan.out_size
    var out_bytes = count * size if plan.stored != plan.dtype else 0
    var a_count = 0
    if narrow_a:
        a_count = 1 + (
            _greatest(plan.ab) + _greatest(plan.ai) + _greatest(plan.ak)
        )
    # SAFETY: the size is at least 64. The output is at the start, and operand
    # A after it, at the next multiple of 64, which the 64 bytes more make
    # room for. Each is written before it is read, and the memory is freed
    # once, when nothing reads it any more.
    var wide = unsafe_alloc[Byte](out_bytes + 64 + a_count * size, alignment=64)
    try:
        var wide_ins = ins.copy()
        if narrow_a:
            var a = wide.unsafe_offset((out_bytes + 63) // 64 * 64)
            _convert(
                _Conversion(
                    Int(ins[plan.gemm_a]),
                    plan.gemm_adt,
                    Int(a),
                    plan.dtype,
                    a_count,
                )
            )
            wide_ins[plan.gemm_a] = a
        if plan.stored == plan.dtype:
            _run_plan(plan, out_ptr, wide_ins, instrs)
        else:
            _run_plan(plan, wide, wide_ins, instrs)
            _convert(
                _Conversion(
                    Int(wide), plan.dtype, Int(out_ptr), plan.stored, count
                )
            )
    finally:
        wide.unsafe_free()


def _run_plan(
    plan: Plan, out_ptr: BytePtr, ins: List[BytePtr], instrs: List[Instr]
) raises TensorError:
    """Executes a plan, whose output, and operand A if it is a product, are
    in the plan's type."""
    var rt = runtime()
    if plan.gemm:
        var p = Int(Pointer(to=plan))
        var c = Int(out_ptr)
        var a = Int(ins[plan.gemm_a])
        var b = Int(ins[plan.gemm_b])
        var nb = len(plan.cb)
        var work = len(plan.ci) * len(plan.cj) * len(plan.ak)
        if nb > 1 and work < GEMM_SPLIT_WORK:
            # Many small products: one per task, each on one thread. The
            # tasks read the arguments through an address, so they live
            # in a list kept alive past the call (a struct on the stack
            # reached that way was seen with stale fields).
            # SAFETY: `batch` is kept until every task is done, and `plan`
            # and the buffers are arguments.
            var batch = List[_Batch]()
            batch.append(_Batch(p, c, a, b, 1))
            run_parallel[_batch_task](Int(batch.unsafe_ptr()), nb)
            _ = batch^
        else:
            for i in range(nb):
                _contract(p, c, a, b, i, rt[].threads)
        return
    var nd = len(plan.sizes)
    var length = plan.sizes[nd - 1]
    var positions = 1
    for d in range(nd - 1):
        positions *= plan.sizes[d]
    var rop = plan.reduce_op
    if rop >= 0:
        fill_identity(plan.dtype, rop, out_ptr, plan.out_size)
    # Chunks that write disjoint outputs: of outer positions when no
    # outer dimension is reduced, or of the vector dimension (whole
    # blocks and groups) when it is not reduced.
    # A reduction over outer dimensions splits by the outer dimensions
    # before them (`_reduced_outer_last` puts the kept ones first):
    # chunks of `kept` positions, each `inner` outer positions long.
    var kept = _kept_positions(plan)
    var inner = positions // kept
    var vec_ok = rop < 0 or not plan.vec_reduced
    var group = plan.group
    var unit = BLOCK // group * group if group <= BLOCK else group
    var units = (length + unit - 1) // unit
    var threads = rt[].threads
    var chunks = 1
    var by_outer = True
    if threads > 1 and positions * length >= BLOCK_PARALLEL_WORK:
        var most = CHUNKS_PER_THREAD * threads
        if kept >= most:
            chunks = most
        elif vec_ok and units >= 2:
            by_outer = False
            chunks = min(most, units)
        elif kept >= 2:
            chunks = kept
    if chunks > 1:
        rt[].kernels_split += 1
    rt[].reserve(chunks * plan.nslots)
    var carries = List[UInt8]()
    if (
        rop == REDUCE_SUM
        and plan.dtype.is_float()
        and plan.scatter_size < 0
        and positions * length > COMPENSATED_TERMS * plan.out_size
    ):
        carries.resize(plan.out_size * plan.dtype.itemsize(), 0)
    # SAFETY: for all that follows, `carries`, `bad`, and `blocks` are kept
    # until every task is done, and do not change size. The others are
    # arguments, or the runtime's memory, which `reserve` replaced before its
    # address was taken.
    var carry = Int(carries.unsafe_ptr()) if len(carries) > 0 else 0
    # Tasks cannot raise: each notes the first bad index it meets.
    var bad = List[_BadIndex](length=chunks, fill=_BadIndex(0, -1))
    if chunks == 1:
        _run_blocks(
            Pointer[Plan, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(Pointer(to=plan))
            ),
            out_ptr,
            Pointer[BytePtr, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(ins.unsafe_ptr())
            ),
            Pointer[Instr, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(instrs.unsafe_ptr())
            ),
            rt[].scratch,
            rt[].zeros,
            carry,
            0,
            positions,
            0,
            length,
            Pointer[_BadIndex, MutUnsafeUntrackedOrigin](
                unsafe_from_address=Int(bad.unsafe_ptr())
            ),
        )
        _ = carries^
        _check_indices(bad)
        return
    var blocks = List[_Blocks]()
    blocks.append(
        _Blocks(
            Int(Pointer(to=plan)),
            Int(out_ptr),
            Int(ins.unsafe_ptr()),
            Int(instrs.unsafe_ptr()),
            Int(rt[].scratch),
            Int(rt[].zeros),
            carry,
            by_outer,
            chunks,
            kept,
            inner,
            unit,
            Int(bad.unsafe_ptr()),
        )
    )
    run_parallel[_blocks_task](Int(blocks.unsafe_ptr()), chunks)
    # The tasks read `blocks` and `carries` through addresses: keep them
    # alive.
    _ = blocks^
    _ = carries^
    _check_indices(bad)


@fieldwise_init
struct _BadIndex(ImplicitlyCopyable):
    """An index out of range that a chunk of a kernel met."""

    var index: Int
    var limit: Int
    """The number of indices there were, or -1 for no bad index."""


def _check_indices(bad: List[_BadIndex]) raises TensorError:
    """Raises an error for the first bad index, if there is one."""
    for b in bad:
        if b.limit >= 0:
            raise TensorError(
                .index,
                (
                    t"index {b.index} out of range for a dimension of size"
                    t" {b.limit}"
                ),
            )


comptime BLOCK_PARALLEL_WORK = 1 << 15
"""Loop elements (outer positions times the vector length) from which a
kernel's blocks are split over threads."""

comptime COMPENSATED_TERMS = 256
"""Terms per output above which a sum of floats is compensated. Terms that
are equal, such as the background of an image, round the same way every
time, and the error grows with their number: to 3% for 2.6 million."""

comptime CHUNKS_PER_THREAD = 4
"""Chunks of a kernel per thread, claimed as threads come free, so a
thread the system preempts holds up only a small share."""


@fieldwise_init
struct _Blocks(Copyable):
    """What a chunk of a block kernel needs: addresses of the plan, the
    buffers, and the scratch memory, and how the kernel is split."""

    var plan: Int
    var out_ptr: Int
    var ins: Int
    var instrs: Int
    var scratch: Int
    var zeros: Int
    var carry: Int
    """What rounding added to each output (see `add_compensated_block`),
    or 0 if the kernel is not a long sum."""
    var by_outer: Bool
    """Chunks of outer positions, or else of the vector dimension."""
    var chunks: Int
    var kept: Int
    """Outer positions that chunks split: all of them, or for a
    reduction over outer dimensions, those of the leading dimensions it
    keeps."""
    var inner: Int
    """Outer positions per kept position."""
    var unit: Int
    """Elements of the vector dimension a chunk boundary is a multiple
    of: whole blocks, and whole groups of a segmented reduction."""
    var bad: Int
    """A `_BadIndex` for each chunk."""


def _blocks_task(ctx: Int, i: Int):
    """Chunk `i` of a block kernel, with its own block temporaries."""
    # SAFETY: `ctx` is the address of a `_Blocks` that is kept, with all it
    # points to, until every task is done. There are `chunks * nslots` block
    # temporaries and `chunks` entries at `bad`, and `i < chunks`.
    var job = Pointer[_Blocks, MutUnsafeUntrackedOrigin](
        unsafe_from_address=ctx
    )
    var plan = Pointer[Plan, MutUnsafeUntrackedOrigin](
        unsafe_from_address=job[].plan
    )
    var n = job[].chunks
    var length = plan[].sizes[len(plan[].sizes) - 1]
    var p_lo = 0
    var p_hi = job[].kept * job[].inner
    var j_lo = 0
    var j_hi = length
    if job[].by_outer:
        p_lo = job[].kept * i // n * job[].inner
        p_hi = job[].kept * (i + 1) // n * job[].inner
    else:
        var units = (length + job[].unit - 1) // job[].unit
        j_lo = units * i // n * job[].unit
        j_hi = min(length, units * (i + 1) // n * job[].unit)
    _run_blocks(
        plan,
        BytePtr(unsafe_from_address=job[].out_ptr),
        Pointer[BytePtr, MutUnsafeUntrackedOrigin](
            unsafe_from_address=job[].ins
        ),
        Pointer[Instr, MutUnsafeUntrackedOrigin](
            unsafe_from_address=job[].instrs
        ),
        BytePtr(
            unsafe_from_address=job[].scratch + i * plan[].nslots * SLOT_BYTES
        ),
        BytePtr(unsafe_from_address=job[].zeros),
        job[].carry,
        p_lo,
        p_hi,
        j_lo,
        j_hi,
        Pointer[_BadIndex, MutUnsafeUntrackedOrigin](
            unsafe_from_address=job[].bad
        ).unsafe_offset(i),
    )


def _run_blocks(
    pp: Pointer[Plan, MutUnsafeUntrackedOrigin],
    out_ptr: BytePtr,
    ins: Pointer[BytePtr, MutUnsafeUntrackedOrigin],
    instrs: Pointer[Instr, MutUnsafeUntrackedOrigin],
    scratch: BytePtr,
    zeros: BytePtr,
    carry: Int,
    p_lo: Int,
    p_hi: Int,
    j_lo: Int,
    j_hi: Int,
    bad: Pointer[_BadIndex, MutUnsafeUntrackedOrigin],
):
    """Runs outer positions `p_lo .. p_hi` (in odometer order) of a
    block plan, over elements `j_lo .. j_hi` of the vector dimension.
    `carry` is as in `_Blocks`. Sets `bad` if an index is out of range."""
    if p_lo >= p_hi or j_lo >= j_hi:
        return
    # SAFETY: for all that follows, unless a comment says otherwise.
    # - `ins` has a buffer for each load and `instrs` as many instructions as
    #   the plan. `cur`, `idx`, and `out_off` follow the odometer, so with the
    #   offsets added to them they lead to elements of the buffers. Masked
    #   elements are not read: the bounds `lo` and `hi` leave them out before
    #   a pointer is made.
    # - `scratch` has `nslots` temporaries of `SLOT_BYTES`, enough for a block
    #   and a vector more, and so has `zeros`. No instruction writes to the
    #   temporary of a value that is still needed. Buffers have `PAD_BYTES`
    #   after their last element, for loads that are read in place.
    # - The output and `carry` have `out_size` elements. No other chunk
    #   writes to those of this one, and no load reads the output's buffer.
    # - `runs` has an element of 8 bytes for each of a block, and is kept to
    #   the end.
    ref plan = pp[]
    var nd = len(plan.sizes)
    var nouter = nd - 1
    var length = plan.sizes[nd - 1]
    var nl = len(plan.loads)
    var ni = len(plan.instrs)
    var osz = plan.dtype.itemsize()
    var rop = plan.reduce_op
    var group = plan.group

    # The odometer at position `p_lo`.
    var idx = List[Int](length=nouter, fill=0)
    var rem = p_lo
    for d in range(nouter - 1, -1, -1):
        idx[d] = rem % plan.sizes[d]
        rem //= plan.sizes[d]
    var cur = List[Int](length=nl, fill=0)
    var valid = List[Bool](length=nl, fill=True)
    for l in range(nl):
        cur[l] = plan.loads[l].offset
        for d in range(nouter):
            cur[l] += idx[d] * plan.loads[l].strides[d]
    var out_off = 0
    for d in range(nouter):
        out_off += idx[d] * plan.out_strides[d]
    var regs = List[BytePtr](length=ni, fill=zeros)
    # The sums of the runs within a block, before a compensated addition.
    var runs = List[UInt64](length=BLOCK if carry != 0 else 0, fill=0)
    var runs_ptr = BytePtr(unsafe_from_address=Int(runs.unsafe_ptr()))

    # Constants fill their block once.
    for i in range(ni):
        ref ins_i = plan.instrs[i]
        if ins_i.op == K_CONST:
            var p = scratch.unsafe_offset(plan.slots[i] * SLOT_BYTES)
            fill_block(
                ins_i.dtype, p, instrs.unsafe_offset(i)[].a, min(length, BLOCK)
            )
            regs[i] = p

    var left = p_hi - p_lo
    while True:
        # Per outer position: which loads are inside their masks, and
        # the blocks of loads that are constant along the vector.
        for l in range(nl):
            ref ld = plan.loads[l]
            var ok = not ld.zero
            if ok and len(ld.mask) > 0:
                for d in range(nouter):
                    if idx[d] < ld.mask[2 * d] or idx[d] >= ld.mask[2 * d + 1]:
                        ok = False
            valid[l] = ok
        for i in range(ni):
            ref ins_i = plan.instrs[i]
            if ins_i.op == K_LOAD and plan.loads[ins_i.a].persistent:
                var l = ins_i.a
                if valid[l]:
                    var p = scratch.unsafe_offset(plan.slots[i] * SLOT_BYTES)
                    splat_block(
                        ins_i.dtype,
                        ins.unsafe_offset(l)[].unsafe_offset(
                            cur[l] * ins_i.dtype.itemsize()
                        ),
                        p,
                        min(length, BLOCK),
                    )
                    regs[i] = p
                else:
                    regs[i] = zeros

        var j0 = j_lo
        while j0 < j_hi:
            var n = min(BLOCK, j_hi - j0)
            if group > 1:
                # Whole groups per block, or a block inside one group.
                if group <= BLOCK:
                    n = min(BLOCK // group * group, j_hi - j0)
                else:
                    n = min(BLOCK, group - j0 % group, j_hi - j0)
            for i in range(ni):
                ref ins_i = plan.instrs[i]
                var op = ins_i.op
                if op == K_CONST:
                    continue
                var dst = scratch.unsafe_offset(plan.slots[i] * SLOT_BYTES)
                if op == K_LOAD or op == K_GATHER:
                    var l = ins_i.a if op == K_LOAD else ins_i.b
                    ref ld = plan.loads[l]
                    if ld.persistent:
                        continue
                    if not valid[l]:
                        regs[i] = zeros
                        continue
                    var isz = ins_i.dtype.itemsize()
                    if len(ld.table) > 0:
                        # SAFETY: the table has `length` offsets, more than
                        # `j0`, and is not changed.
                        # Not shown: that the element for offset 0, at
                        # `cur[l]`, is inside the buffer. If a mask hides it,
                        # it can be before the start; it is not read then.
                        gather_table_block(
                            ins_i.dtype,
                            ins.unsafe_offset(l)[].unsafe_offset(cur[l] * isz),
                            Pointer[Int, MutUnsafeUntrackedOrigin](
                                unsafe_from_address=Int(ld.table.unsafe_ptr())
                                + 8 * j0
                            ),
                            dst,
                            n,
                        )
                        regs[i] = dst
                        continue
                    var vs = ld.strides[nouter]
                    var base = cur[l] + j0 * vs
                    var lo = 0
                    var hi = n
                    if len(ld.mask) > 0:
                        lo = min(max(ld.mask[2 * nouter] - j0, 0), n)
                        hi = min(max(ld.mask[2 * nouter + 1] - j0, 0), n)
                    if op == K_GATHER and lo < hi:
                        # What a mask hides is zero whatever its index is.
                        var index = regs[ins_i.a]
                        var index_dt = ins_i.src_dtype
                        var wrong = -1
                        if ld.row:
                            var at = index_element(index_dt, index, lo)
                            if at >= 0 and at < ld.limit:
                                base += at * ld.scale
                            else:
                                wrong = lo
                                hi = lo  # reads nothing: zeros
                        else:
                            if lo > 0 or hi < n:
                                unsafe_memset_zero(dst, n * isz)
                            wrong = gather_indexed_block(
                                ins_i.dtype,
                                index_dt,
                                ins.unsafe_offset(l)[].unsafe_offset(
                                    (base + lo * vs) * isz
                                ),
                                vs,
                                index.unsafe_offset(lo * index_dt.itemsize()),
                                ld.scale,
                                ld.limit,
                                dst.unsafe_offset(lo * isz),
                                hi - lo,
                            )
                            if wrong >= 0:
                                wrong += lo
                        if wrong >= 0 and bad[].limit < 0:
                            bad[] = _BadIndex(
                                index_element(index_dt, index, wrong),
                                ld.limit,
                            )
                        if not ld.row:
                            regs[i] = dst
                            continue
                    if lo == 0 and hi == n:
                        if vs == 1:
                            regs[i] = ins.unsafe_offset(l)[].unsafe_offset(
                                base * isz
                            )
                        else:
                            gather_block(
                                ins_i.dtype,
                                ins.unsafe_offset(l)[].unsafe_offset(
                                    base * isz
                                ),
                                vs,
                                dst,
                                n,
                            )
                            regs[i] = dst
                    else:
                        unsafe_memset_zero(dst, n * isz)
                        if hi > lo:
                            gather_block(
                                ins_i.dtype,
                                ins.unsafe_offset(l)[].unsafe_offset(
                                    (base + lo * vs) * isz
                                ),
                                vs,
                                dst.unsafe_offset(lo * isz),
                                hi - lo,
                            )
                        regs[i] = dst
                    continue
                if op == K_SCATTER:
                    var value = regs[ins_i.a]
                    var index = regs[ins_i.b]
                    var index_dt = ins_i.src_dtype
                    var stride = plan.out_strides[nouter]
                    var o = out_off + j0 * stride
                    var wrong = -1
                    if plan.scatter_row and stride == 1:
                        var at = index_element(index_dt, index, 0)
                        if at >= 0 and at < plan.scatter_size:
                            o += at * plan.scatter_scale
                            accumulate_block(
                                plan.dtype,
                                rop,
                                value,
                                out_ptr.unsafe_offset(o * osz),
                                n,
                            )
                        else:
                            wrong = 0
                    else:
                        wrong = scatter_block(
                            plan.dtype,
                            index_dt,
                            value,
                            index,
                            plan.scatter_scale,
                            plan.scatter_size,
                            out_ptr.unsafe_offset(o * osz),
                            stride,
                            n,
                        )
                    if wrong >= 0 and bad[].limit < 0:
                        bad[] = _BadIndex(
                            index_element(index_dt, index, wrong),
                            plan.scatter_size,
                        )
                    continue
                # The last instruction of an unreduced kernel writes the
                # output directly when whole vectors fit exactly.
                if i == ni - 1 and rop < 0 and (n & 63) == 0:
                    dst = out_ptr.unsafe_offset((out_off + j0) * osz)
                if op == OP_CAST:
                    cast_block(
                        ins_i.src_dtype, ins_i.dtype, regs[ins_i.a], dst, n
                    )
                elif op == OP_WHERE:
                    where_block(
                        ins_i.dtype,
                        regs[ins_i.a],
                        regs[ins_i.b],
                        regs[ins_i.c],
                        dst,
                        n,
                    )
                elif op == OP_CMPLT or op == OP_CMPNE or op == OP_CMPEQ:
                    compare_block(
                        ins_i.src_dtype,
                        op,
                        regs[ins_i.a],
                        regs[ins_i.b],
                        dst,
                        n,
                    )
                elif is_binary(op):
                    binary_block(
                        ins_i.dtype, op, regs[ins_i.a], regs[ins_i.b], dst, n
                    )
                else:
                    unary_block(ins_i.dtype, op, regs[ins_i.a], dst, n)
                regs[i] = dst

            var result = regs[ni - 1]
            if plan.scatter_size >= 0:
                pass  # the last instruction has written the output
            elif rop < 0:
                var o = out_ptr.unsafe_offset((out_off + j0) * osz)
                if result != o:
                    copy_block(plan.dtype, result, o, n)
            elif carry != 0:
                var o = out_off + j0
                var terms = result
                var count = n
                if group > 1 or plan.vec_reduced:
                    var run = min(group, n) if group > 1 else n
                    o = out_off + (j0 // group if group > 1 else 0)
                    count = n // run
                    fill_identity(plan.dtype, rop, runs_ptr, count)
                    if count > 1:
                        segment_reduce_block(
                            plan.dtype, rop, result, run, runs_ptr, count
                        )
                    else:
                        reduce_into_block(plan.dtype, rop, result, runs_ptr, n)
                    terms = runs_ptr
                add_compensated_block(
                    plan.dtype,
                    terms,
                    out_ptr.unsafe_offset(o * osz),
                    BytePtr(unsafe_from_address=carry + o * osz),
                    count,
                )
            elif group > 1:
                var o = out_ptr.unsafe_offset((out_off + j0 // group) * osz)
                if group <= BLOCK:
                    segment_reduce_block(
                        plan.dtype, rop, result, group, o, n // group
                    )
                else:
                    reduce_into_block(plan.dtype, rop, result, o, n)
            elif plan.vec_reduced:
                reduce_into_block(
                    plan.dtype,
                    rop,
                    result,
                    out_ptr.unsafe_offset(out_off * osz),
                    n,
                )
            else:
                accumulate_block(
                    plan.dtype,
                    rop,
                    result,
                    out_ptr.unsafe_offset((out_off + j0) * osz),
                    n,
                )
            j0 += n

        # Advance the odometer over the outer dimensions.
        left -= 1
        if left == 0:
            break
        var d = nouter - 1
        while d >= 0:
            idx[d] += 1
            if idx[d] < plan.sizes[d]:
                for l in range(nl):
                    cur[l] += plan.loads[l].strides[d]
                out_off += plan.out_strides[d]
                break
            idx[d] = 0
            var back = plan.sizes[d] - 1
            for l in range(nl):
                cur[l] -= back * plan.loads[l].strides[d]
            out_off -= back * plan.out_strides[d]
            d -= 1
        if d < 0:
            break
    # Read through an address: keep it alive.
    _ = runs^
