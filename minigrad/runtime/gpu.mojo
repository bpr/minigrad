"""Running plans on the GPU (`minigrad.runtime.gpu`).

A plan's kernel is generated (`minigrad.runtime.ptx`) and compiled the
first time it runs on the GPU, and kept with the plan's index from then
on. Launching does not wait: kernels run in the order they were started,
and reading a tensor waits for them.
"""

from std.ffi import _Global

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.graph import BytePtr, graph
from minigrad.runtime.contraction import (
    Rounding,
    Tiles,
    choose_tiles,
    contraction_ptx,
)
from minigrad.runtime.cuda import cuda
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


struct _Contraction(Copyable):
    """A compiled contraction, with the offset tables of its plan."""

    var tiles: Tiles
    var contract: UInt64
    var add_parts: UInt64
    var a: Int
    """The load that is the operand whose rows are the rows of C."""
    var b: Int
    var tables: List[UInt64]
    """The addresses of the tables, in the order `contract` takes them."""
    var sizes: List[UInt64]
    """m, n, and k."""

    def __init__(
        out self,
        var tiles: Tiles,
        functions: List[UInt64],
        a: Int,
        b: Int,
        var tables: List[UInt64],
        var sizes: List[UInt64],
    ):
        self.tiles = tiles^
        self.contract = functions[0]
        self.add_parts = functions[1] if len(functions) > 1 else 0
        self.a = a
        self.b = b
        self.tables = tables^
        self.sizes = sizes^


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


def can_run(plan_id: Int) -> Bool:
    """Whether the GPU can run a plan: its indices fit the 32 bits its GPU
    kernel would compute them in, and it does not scatter integers narrower
    than that, which threads cannot add to memory they share."""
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


def _prepare_contraction(plan: Plan, rounding: Rounding) raises -> _Contraction:
    """Compiles a contraction, unless one like it was, and copies the
    plan's offset tables to the GPU."""
    var gpu = cuda()
    # The kernel wants the longer side of C as its rows.
    var swap = len(plan.cj) > len(plan.ci)
    var m = max(len(plan.ci), len(plan.cj))
    var n = min(len(plan.ci), len(plan.cj))
    var k = len(plan.ak)
    var tiles = choose_tiles(m, n, k, len(plan.cb), gpu[].processors, rounding)
    var a = plan.gemm_b if swap else plan.gemm_a
    var b = plan.gemm_a if swap else plan.gemm_b
    var a_type = plan.gemm_bdt if swap else plan.gemm_adt
    var b_type = plan.gemm_adt if swap else plan.gemm_bdt
    var divided = tiles.blocks_k > 1
    var key = String(
        t"{tiles.tr} {tiles.tc} {divided} {a_type} {b_type} {plan.stored}"
        t" {tiles.rounding}"
    )
    var compiled = _COMPILED.get_or_create_ptr()
    if key not in compiled[].programs:
        var names: List[String] = ["contract"]
        if divided:
            names.append("add_parts")
        compiled[].programs[key] = gpu[].compile(
            contraction_ptx(tiles, a_type, b_type, plan.stored), names
        )

    # All tables in one allocation, as int32. It is kept, as the plan is.
    var entries = List[Int32]()
    var starts = List[Int]()

    def add(table: List[Int]) {mut entries, mut starts}:
        starts.append(4 * len(entries))
        for x in table:
            entries.append(Int32(x))

    add(plan.cj if swap else plan.ci)
    add(plan.ci if swap else plan.cj)
    add(plan.bj if swap else plan.ai)
    add(plan.bk if swap else plan.ak)
    add(plan.ak if swap else plan.bk)
    add(plan.ai if swap else plan.bj)
    add(plan.cb)
    add(plan.bb if swap else plan.ab)
    add(plan.ab if swap else plan.bb)
    var bytes = 4 * len(entries)
    var address = gpu[].alloc(bytes)
    gpu[].upload(
        address,
        BytePtr(unsafe_from_address=Int(entries.unsafe_ptr())),
        bytes,
    )
    _ = entries^  # reached only through its address
    var tables = List[UInt64]()
    for s in starts:
        tables.append(address + UInt64(s))
    return _Contraction(
        tiles^,
        compiled[].programs[key],
        a,
        b,
        tables^,
        [UInt64(m), UInt64(n), UInt64(k)],
    )


def _run_contraction(plan_id: Int, out_buf: Int, in_bufs: List[Int]) raises:
    var g = graph()
    var gpu = cuda()
    var compiled = _COMPILED.get_or_create_ptr()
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
        compiled[].contractions[id] = _prepare_contraction(
            runtime()[].plans[plan_id], rounding
        )
    ref c = compiled[].contractions[id]
    ref tiles = c.tiles
    var out = UInt64(Int(g[].buffers[out_buf].ptr))
    var args: List[UInt64] = [
        out,
        UInt64(Int(g[].buffers[in_bufs[c.a]].ptr)),
        UInt64(Int(g[].buffers[in_bufs[c.b]].ptr)),
    ]
    args += c.tables.copy()
    args += c.sizes.copy()
    for v in [tiles.chunk, tiles.blocks_m, tiles.blocks_n, tiles.blocks_k]:
        args.append(UInt64(v))
    if tiles.blocks_k == 1:
        gpu[].launch(c.contract, tiles.blocks(), tiles.threads(), args)
        return
    # Released at once, as in `run_on_gpu`.
    var parts = g[].alloc_buffer(4 * tiles.part_elements(), Device.CUDA)
    g[].buffers[parts].rc = 1
    try:
        args[0] = UInt64(Int(g[].buffers[parts].ptr))
        var add_args: List[UInt64] = [
            args[0],
            out,
            c.tables[0],
            c.tables[1],
            c.tables[6],
            c.sizes[0],
            c.sizes[1],
        ]
        for v in [tiles.rows(), tiles.columns(), tiles.blocks_k, tiles.batch]:
            add_args.append(UInt64(v))
        gpu[].launch(c.contract, tiles.blocks(), tiles.threads(), args)
        var outputs = Int(c.sizes[0] * c.sizes[1]) * tiles.batch
        gpu[].launch(
            c.add_parts, (outputs + THREADS - 1) // THREADS, THREADS, add_args
        )
    finally:
        g[].release_buffer(parts)


def run_on_gpu(
    plan_id: Int, out_buf: Int, in_bufs: List[Int], instrs: List[Instr]
) raises:
    """Starts a plan's kernel. All its buffers must be on the GPU.

    Args:
        plan_id: The plan, an index into `runtime().plans`.
        out_buf: The buffer to fill.
        in_bufs: The buffer each of the plan's loads reads.
        instrs: The kernel's program, for the values of its constants.
    """
    var g = graph()
    var gpu = cuda()
    if _in_tiles(runtime()[].plans[plan_id]):
        _run_contraction(plan_id, out_buf, in_bufs)
        return
    var compiled = _COMPILED.get_or_create_ptr()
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
    ref kernel = compiled[].kernels[plan_id]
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
    var parts = g[].alloc_buffer(8 * tiling.blocks(), Device.CUDA)
    g[].buffers[parts].rc = 1
    try:
        var address = UInt64(Int(g[].buffers[parts].ptr))
        var combine_args: List[UInt64] = [args[0], address]
        args[0] = address
        gpu[].launch(kernel.kernel, tiling.blocks(), THREADS, args)
        gpu[].launch(
            kernel.combine,
            (tiling.outputs + THREADS - 1) // THREADS,
            THREADS,
            combine_args,
        )
    finally:
        g[].release_buffer(parts)
