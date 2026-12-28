"""Running plans on the GPU (`minigrad.runtime.gpu`).

A plan's kernel is generated (`minigrad.runtime.ptx`) and compiled the
first time it runs on the GPU, and kept with the plan's index from then
on. Launching does not wait: kernels run in the order they were started,
and reading a tensor waits for them.
"""

from std.ffi import _Global
from std.math import ceildiv
from std.os import abort

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import BytePtr, graph
from minigrad.runtime.contraction import (
    Rounding,
    choose_tiles,
    contraction_ptx,
)
from minigrad.runtime.cuda import cuda
from minigrad.runtime.dense import (
    DENSE_THREADS,
    DenseProduct,
    SIDE,
    dense_product,
    dense_ptx,
)
from minigrad.runtime.kernel import (
    Instr,
    K_CONST,
    Plan,
    runtime,
)
from minigrad.runtime.ptx import (
    THREADS,
    Tiling,
    choose_tiling,
    computes_indices,
    constant_argument,
    render,
)


comptime TILES_FROM = 1 << 23
"""The multiply-adds from which a contraction is worth computing in tiles.
Smaller ones take about 10 us either way."""


@fieldwise_init
struct _Contraction(Copyable):
    """A compiled contraction, ready to launch."""

    var functions: List[UInt64]
    """`contract` and, if the terms are divided, `add_parts`."""
    var a: Int
    """The load that is the operand whose rows are the rows of C."""
    var b: Int
    var starts: List[Int]
    """The bytes to add to the addresses of the output, A, and B."""
    var args: List[UInt64]
    """What `contract` takes after those."""
    var blocks: Int
    var threads: Int
    var part_elements: Int
    """The partial sums; 0 if the terms are not divided."""
    var outputs: Int
    var add_args: List[UInt64]
    """What `add_parts` takes after the partial sums and the output."""


struct _GpuKernel(Copyable):
    """A compiled kernel."""

    var tiling: Tiling
    var kernel: UInt64
    var combine: UInt64
    var indexed: Bool
    """Whether the kernel takes an address to note a bad index at."""
    var clears: Int
    """The bytes of the output to fill with zeros first."""

    def __init__(
        out self,
        var tiling: Tiling,
        kernel: UInt64,
        combine: UInt64,
        indexed: Bool,
        clears: Int,
    ):
        self.tiling = tiling^
        self.kernel = kernel
        self.combine = combine
        self.indexed = indexed
        self.clears = clears


struct _Compiled(Movable):
    """What has been compiled."""

    var kernels: Dict[Int, _GpuKernel]
    """By the index of the plan."""
    var contractions: Dict[Int, _Contraction]
    """By the index of the plan."""
    var programs: Dict[String, List[UInt64]]
    """The entry points for contractions by the shape of their tiles and
    their types: many plans share them."""

    def __init__(out self):
        self.kernels = Dict[Int, _GpuKernel]()
        self.contractions = Dict[Int, _Contraction]()
        self.programs = Dict[String, List[UInt64]]()


def _init_compiled() -> _Compiled:
    return _Compiled()


comptime _COMPILED = _Global["minigrad_gpu_kernels", _init_compiled]


def _compiled() -> Pointer[_Compiled, MutUnsafeUntrackedOrigin]:
    """What this process has compiled for the GPU."""
    try:
        return _COMPILED.get_or_create_ptr()
    except:
        abort("minigrad: cannot create the table of GPU kernels")


def _entry[
    K: KeyElement, V: Copyable, //
](ref d: Dict[K, V], key: K) -> ref[
    origin_of(d)._get_owned_interior["value"]
] V:
    """The value of a key that is known to be there."""
    try:
        return d[key]
    except:
        abort("minigrad: a compiled kernel is missing")


def can_run(plan_id: Int) -> Bool:
    """Whether the GPU can run a plan: its indices fit the 32 bits its GPU
    kernel would compute them in, and it does not scatter integers narrower
    than that, which threads cannot add to memory they share.

    Args:
        plan_id: The plan, an index into `runtime().plans`.

    Returns:
        Whether `run_on_gpu` can start its kernel.
    """
    ref plan = runtime()[].plans[plan_id]
    var scatters = plan.scatter_size >= 0
    if scatters and plan.dtype.itemsize() < 4:
        return False
    ref dims = plan.dims
    comptime MOST = (1 << 31) - 1
    var elements = 1
    for s in dims.sizes:
        elements *= s
    # A scatter counts all its elements in one index, others their outputs
    # in one and the terms of each in another.
    var outputs = 1 if scatters else max(plan.out_size, 1)
    if plan.out_size > MOST or elements // outputs > MOST:
        return False
    for l in range(len(dims.offsets)):
        var reach = abs(dims.offsets[l])
        for g in range(len(dims.sizes)):
            reach += abs(dims.strides[l][g]) * dims.sizes[g]
        # A product, which has no computed indices, has no `loads`.
        if len(plan.loads) > 0:
            ref load = plan.loads[l]
            reach += max(1, abs(load.scale)) * load.limit
        if reach > MOST:
            return False
    return True


def _in_tiles(plan: Plan) -> Bool:
    """Whether to run a plan as a contraction in tiles. The others are
    reductions like any other, which take some 40 instructions for each
    multiply-add, but start sooner: that is faster if C is narrow, when
    little of what is read for one output serves another, or the sums are
    short.

    On an RTX 3050 Laptop, reductions did 80 billion multiply-adds a second
    in every convolution of 16 channels, and tiles 800 in those of 32."""
    if not plan.gemm or plan.dtype != DT.float32:
        return False
    if runtime()[].tile_all_products:
        return True
    var m = max(len(plan.ci), len(plan.cj))
    var n = min(len(plan.ci), len(plan.cj))
    var k = len(plan.ak)
    if len(plan.cb) * m * n * k < TILES_FROM:
        return False
    return n >= 32 or (n >= 16 and k >= 64)


def _upload_tables(tables: List[List[Int]]) raises TensorError -> List[UInt64]:
    """Copies tables of offsets to the GPU as `int32`, all in one allocation,
    which is kept, as the plan is. Returns the address of each."""
    var gpu = cuda()
    # SAFETY: `entries` has the `bytes` that are copied before `upload`
    # returns, and is kept until then.
    var entries = List[Int32]()
    var starts = List[Int]()
    for i in range(len(tables)):
        starts.append(4 * len(entries))
        for x in tables[i]:
            entries.append(Int32(x))
    var bytes = 4 * len(entries)
    var address = gpu[].alloc(bytes)
    gpu[].upload(
        address,
        BytePtr(unsafe_from_address=Int(entries.unsafe_ptr())),
        bytes,
    )
    _ = entries^  # reached only through its address
    return [address + UInt64(s) for s in starts]


def _program(
    key: String, ptx: String, divided: Bool
) raises TensorError -> List[UInt64]:
    """The entry points of a contraction's program, which is compiled unless
    there is one with this key."""
    var compiled = _compiled()
    if key not in compiled[].programs:
        var names: List[String] = ["contract"]
        if divided:
            names.append("add_parts")
        compiled[].programs[key] = cuda()[].compile(ptx, names)
    return _entry(compiled[].programs, key).copy()


def _prepare_contraction(
    plan: Plan, rounding: Rounding
) raises TensorError -> _Contraction:
    """Compiles a contraction, unless one like it was, and copies the
    plan's offset tables to the GPU."""
    # The kernel wants the longer side of C as its rows.
    var swap = len(plan.cj) > len(plan.ci)
    var m = max(len(plan.ci), len(plan.cj))
    var n = min(len(plan.ci), len(plan.cj))
    var k = len(plan.ak)
    var tiles = choose_tiles(
        m, n, k, len(plan.cb), cuda()[].processors, rounding
    )
    var a_type = plan.gemm_bdt if swap else plan.gemm_adt
    var b_type = plan.gemm_adt if swap else plan.gemm_bdt
    var divided = tiles.blocks_k > 1
    var functions = _program(
        String(
            t"{tiles.tr} {tiles.tc} {divided} {a_type} {b_type} {plan.stored}"
            t" {tiles.rounding}"
        ),
        contraction_ptx(tiles, a_type, b_type, plan.stored),
        divided,
    )
    # In the order `contract` takes them.
    var args = _upload_tables(
        [
            (plan.cj if swap else plan.ci).copy(),
            (plan.ci if swap else plan.cj).copy(),
            (plan.bj if swap else plan.ai).copy(),
            (plan.bk if swap else plan.ak).copy(),
            (plan.ak if swap else plan.bk).copy(),
            (plan.ai if swap else plan.bj).copy(),
            plan.cb.copy(),
            (plan.bb if swap else plan.ab).copy(),
            (plan.ab if swap else plan.bb).copy(),
        ]
    )
    var add_args: List[UInt64] = [args[0], args[1], args[6]]
    for v in [m, n, tiles.rows(), tiles.columns(), tiles.blocks_k, tiles.batch]:
        add_args.append(UInt64(v))
    for v in [
        m,
        n,
        k,
        tiles.chunk,
        tiles.blocks_m,
        tiles.blocks_n,
        tiles.blocks_k,
    ]:
        args.append(UInt64(v))
    return _Contraction(
        functions=functions^,
        a=plan.gemm_b if swap else plan.gemm_a,
        b=plan.gemm_a if swap else plan.gemm_b,
        starts=[0, 0, 0],
        args=args^,
        blocks=tiles.blocks(),
        threads=tiles.threads(),
        part_elements=tiles.part_elements(),
        outputs=m * n * tiles.batch,
        add_args=add_args^,
    )


def find_dense(plan: Plan, processors: Int) -> Optional[DenseProduct]:
    """The dense matrices a contraction multiplies, if the kernel for those
    can run it: it takes `bfloat16`, and one product at a time.

    Args:
        plan: A contraction.
        processors: The processors of the GPU.

    Returns:
        The product, or `None`.
    """
    if (
        plan.gemm_adt != DT.bfloat16
        or plan.gemm_bdt != DT.bfloat16
        or (plan.stored != DT.bfloat16 and plan.stored != DT.float32)
        or len(plan.cb) != 1
    ):
        return None
    return dense_product(
        plan.ci,
        plan.cj,
        plan.ai,
        plan.ak,
        plan.bk,
        plan.bj,
        [plan.cb[0], plan.ab[0], plan.bb[0]],
        processors,
    )


def _prepare_dense(
    plan: Plan, p: DenseProduct
) raises TensorError -> _Contraction:
    """Compiles a product of dense matrices, unless one like it was."""
    var divided = p.blocks_k > 1
    var functions = _program(
        String(t"dense {p.a.by_term} {p.b.by_term} {divided} {plan.stored}"),
        dense_ptx(p.a.by_term, p.b.by_term, divided, plan.stored),
        divided,
    )
    var c_size = plan.stored.itemsize()
    var args = List[UInt64]()
    for v in [
        p.m,
        p.n,
        p.k,
        p.chunk,
        p.blocks_m,
        p.blocks_n,
        2 * p.a.stride,
        2 * p.b.stride,
        c_size * p.c_stride,
    ]:
        args.append(UInt64(v))
    var add_args = List[UInt64]()
    if divided:
        add_args = _upload_tables(
            [
                (plan.cj if p.swapped else plan.ci).copy(),
                (plan.ci if p.swapped else plan.cj).copy(),
                plan.cb.copy(),
            ]
        )
        for v in [
            p.m,
            p.n,
            p.blocks_m * SIDE,
            p.blocks_n * SIDE,
            p.blocks_k,
            1,
        ]:
            add_args.append(UInt64(v))
    return _Contraction(
        functions=functions^,
        a=plan.gemm_b if p.swapped else plan.gemm_a,
        b=plan.gemm_a if p.swapped else plan.gemm_b,
        starts=[
            # `add_parts` finds the first element by its tables.
            0 if divided else c_size * p.c_offset,
            2 * p.a.offset,
            2 * p.b.offset,
        ],
        args=args^,
        blocks=p.blocks(),
        threads=DENSE_THREADS,
        part_elements=p.part_elements(),
        outputs=p.m * p.n,
        add_args=add_args^,
    )


def _run_contraction(
    plan_id: Int, out_buf: Int, in_bufs: List[Int]
) raises TensorError:
    var g = graph()
    var gpu = cuda()
    var compiled = _compiled()
    # The GPU's instructions for it came with Ampere (`sm_80`).
    var rounding = Rounding.NONE
    if gpu[].architecture >= 80:
        ref plan = runtime()[].plans[plan_id]
        # Operands that fit in the bits tensor cores read lose nothing there.
        var exact = min(
            Rounding.exact_for(plan.gemm_adt).code,
            Rounding.exact_for(plan.gemm_bdt).code,
        )
        rounding = Rounding(max(runtime()[].product_precision, exact))
    # A plan has a contraction for each precision it was run in.
    var id = 3 * plan_id + rounding.code
    if id not in compiled[].contractions:
        ref plan = runtime()[].plans[plan_id]
        var dense: Optional[DenseProduct] = None
        if rounding != Rounding.NONE:
            dense = find_dense(plan, gpu[].processors)
        if case .some(p) = dense:
            compiled[].contractions[id] = _prepare_dense(plan, p)
        else:
            compiled[].contractions[id] = _prepare_contraction(plan, rounding)
    ref c = _entry(compiled[].contractions, id)
    var out = UInt64(Int(g[].buffers[out_buf].ptr))
    var args: List[UInt64] = [
        out + UInt64(c.starts[0]),
        UInt64(Int(g[].buffers[in_bufs[c.a]].ptr) + c.starts[1]),
        UInt64(Int(g[].buffers[in_bufs[c.b]].ptr) + c.starts[2]),
    ]
    args += c.args.copy()
    if c.part_elements == 0:
        gpu[].launch(c.functions[0], c.blocks, c.threads, args)
        return
    # Released at once, as in `run_on_gpu`.
    var parts = g[].alloc_buffer(4 * c.part_elements, Device.CUDA)
    g[].buffers[parts].rc = 1
    try:
        args[0] = UInt64(Int(g[].buffers[parts].ptr))
        var add_args: List[UInt64] = [args[0], out]
        add_args += c.add_args.copy()
        gpu[].launch(c.functions[0], c.blocks, c.threads, args)
        gpu[].launch(
            c.functions[1],
            ceildiv(c.outputs, THREADS),
            THREADS,
            add_args,
        )
    finally:
        g[].release_buffer(parts)


def run_on_gpu(
    plan_id: Int, out_buf: Int, in_bufs: List[Int], instrs: List[Instr]
) raises TensorError:
    """Starts a plan's kernel. All its buffers must be on the GPU.

    Args:
        plan_id: The plan, an index into `runtime().plans`.
        out_buf: The buffer to fill.
        in_bufs: The buffer each of the plan's loads reads.
        instrs: The kernel's program, for the values of its constants.

    Raises:
        TensorError: If there is no GPU, there is not enough memory for the
            kernel's tables or partial results, or the driver refuses. An index
            out of range is raised by the next `Cuda.download`.
    """
    var g = graph()
    var gpu = cuda()
    if _in_tiles(runtime()[].plans[plan_id]):
        _run_contraction(plan_id, out_buf, in_bufs)
        return
    var compiled = _compiled()
    if plan_id not in compiled[].kernels:
        ref plan = runtime()[].plans[plan_id]
        var tiling = choose_tiling(plan)
        var names: List[String] = ["kernel"]
        if tiling.parts > 1:
            names.append("combine")
        var functions = gpu[].compile(render(plan, tiling), names)
        compiled[].kernels[plan_id] = _GpuKernel(
            tiling^,
            functions[0],
            functions[1] if len(functions) > 1 else 0,
            computes_indices(plan),
            plan.out_size * plan.dtype.itemsize() if plan.scatter_size
            >= 0 else 0,
        )
    ref kernel = _entry(compiled[].kernels, plan_id)
    ref tiling = kernel.tiling
    var args = List[UInt64](capacity=1 + len(in_bufs) + len(instrs))
    args.append(UInt64(Int(g[].buffers[out_buf].ptr)))
    for b in in_bufs:
        args.append(UInt64(Int(g[].buffers[b].ptr)))
    for i in range(len(instrs)):
        if instrs[i].op == K_CONST:
            args.append(constant_argument(instrs[i].dtype, instrs[i].a))
    if kernel.indexed:
        args.append(gpu[].index_note())
    gpu[].clear(args[0], kernel.clears)
    if tiling.parts == 1:
        gpu[].launch(kernel.kernel, tiling.blocks(), THREADS, args)
        return
    # Partial results, of up to 8 bytes each. Released at once: whatever
    # reuses the memory is started later, and so runs later.
    var parts = g[].alloc_buffer(8 * tiling.partial_results(), Device.CUDA)
    g[].buffers[parts].rc = 1
    try:
        var address = UInt64(Int(g[].buffers[parts].ptr))
        var combine_args: List[UInt64] = [args[0], address]
        args[0] = address
        gpu[].launch(kernel.kernel, tiling.blocks(), THREADS, args)
        gpu[].launch(
            kernel.combine,
            ceildiv(tiling.outputs, THREADS),
            THREADS,
            combine_args,
        )
    finally:
        g[].release_buffer(parts)
