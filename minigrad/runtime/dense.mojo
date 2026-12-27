"""PTX for products of dense `bfloat16` matrices (`minigrad.runtime.dense`):
the contractions of `minigrad.runtime.contraction` that need no tables.

    C[m, n] = sum over k of A[m, k] * B[n, k]

If each step along the lines of an operand (m or n) and along its terms (k)
is always as long, and either its lines or its terms are adjacent, then a
thread can load 8 elements with one instruction, and shared memory keeps them
as they are stored. The kernel for all contractions loads each by itself, with
an offset from a table, converts it to `float32`, and rounds it again; tensor
cores then wait for memory most of the time.

A block of 128 threads computes a tile of 128 x 128 elements of C, and each of
its four warps a quarter of it. Slices of 32 terms go through shared memory, one
on its way there while another is multiplied. `ldmatrix` hands the threads of
a warp the parts of 8 x 8 pieces that `mma` wants from each, and transposes
the pieces of an operand whose lines are adjacent.
"""

from std.math import align_up, ceildiv

from minigrad.dtype import DT
from minigrad.runtime.contraction import (
    PART_BYTES,
    START_TERMS,
    add_parts_ptx,
)

comptime SIDE = 128
"""The rows and the columns of a tile."""
comptime DENSE_THREADS = 128
"""The threads of a block."""
comptime TERMS = 32
"""The terms in a slice."""
comptime VECTOR = 8
"""The elements a thread loads at once."""


@fieldwise_init
struct DenseOperand(Copyable):
    """How a dense matrix is stored."""

    var offset: Int
    """The element of the buffer that is its first."""
    var stride: Int
    """The elements from a line to the next, or from a term to the next if
    the elements of a line are not adjacent."""
    var by_term: Bool
    """Whether the terms of a line are adjacent. If not, the lines are."""


struct DenseProduct(Copyable):
    """A contraction as a product of dense matrices, and its division into
    tiles."""

    var swapped: Bool
    """Whether A here is the contraction's B."""
    var a: DenseOperand
    """The operand whose lines are the rows of C."""
    var b: DenseOperand
    """The operand whose lines are the columns of C."""
    var c_offset: Int
    """The element of the output's buffer that is C's first."""
    var c_stride: Int
    """The elements from a row of C to the next."""
    var m: Int
    """The rows of C."""
    var n: Int
    """The columns of C."""
    var k: Int
    """The terms of each sum."""
    var blocks_m: Int
    """The number of tiles down C."""
    var blocks_n: Int
    """The number of tiles across C."""
    var blocks_k: Int
    """The number of parts the terms are divided into."""
    var chunk: Int
    """The terms in each part, a multiple of `TERMS`."""

    def __init__(
        out self,
        swapped: Bool,
        var a: DenseOperand,
        var b: DenseOperand,
        c_offset: Int,
        c_stride: Int,
        sizes: List[Int],
        processors: Int,
    ):
        """Divides a product into tiles, and its terms into the number of
        parts that takes the least time by a simple model.

        Args:
            swapped: Whether A here is the contraction's B.
            a: The operand whose lines are the rows of C.
            b: The operand whose lines are the columns of C.
            c_offset: The element of the output's buffer that is C's first.
            c_stride: The elements from a row of C to the next.
            sizes: The rows of C, its columns, and the terms of each sum.
            processors: The processors of the GPU.
        """
        self.swapped = swapped
        self.a = a^
        self.b = b^
        self.c_offset = c_offset
        self.c_stride = c_stride
        self.m = sizes[0]
        self.n = sizes[1]
        self.k = sizes[2]
        self.blocks_m = ceildiv(self.m, SIDE)
        self.blocks_n = ceildiv(self.n, SIDE)
        self.blocks_k = 1
        self.chunk = align_up(self.k, TERMS)
        # The number of parts that takes the least time, if a processor works
        # on two blocks at once (`choose_tiles`).
        var tiles = self.blocks_m * self.blocks_n
        var least = 0
        for parts in range(1, max(1, self.k // 256) + 1):
            if parts > 1 and 4 * parts * tiles * SIDE * SIDE > PART_BYTES:
                break
            var chunk = align_up(ceildiv(self.k, parts), TERMS)
            var blocks = tiles * ceildiv(self.k, chunk)
            var cost = ceildiv(blocks, 2 * processors) * (chunk + START_TERMS)
            if parts > 1:
                cost += START_TERMS  # for adding the parts
            if least == 0 or cost < least:
                least = cost
                self.chunk = chunk
                self.blocks_k = ceildiv(self.k, chunk)

    def blocks(self) -> Int:
        """The blocks of threads to launch.

        Returns:
            One for each tile and part of the terms.
        """
        return self.blocks_m * self.blocks_n * self.blocks_k

    def part_elements(self) -> Int:
        """The partial sums to add up; 0 if the terms are not divided.

        Returns:
            The number of `float32` elements that the parts take: whole
            tiles, also at the edges of C.
        """
        return 0 if self.blocks_k == 1 else self.blocks() * SIDE * SIDE


def _step(table: List[Int]) -> Int:
    """The distance between neighbors in a table of offsets, or 0 if it is
    not always the same, or not positive."""
    if len(table) < 2:
        return 0
    var step = table[1] - table[0]
    for i in range(2, len(table)):
        if table[i] - table[i - 1] != step:
            return 0
    return max(step, 0)


def _dense_operand(
    lines: List[Int], terms: List[Int], start: Int
) -> Optional[DenseOperand]:
    """An operand, if its vectors are whole and aligned."""
    var line = _step(lines)
    var term = _step(terms)
    var offset = lines[0] + terms[0] + start
    if line == 0 or term == 0 or offset % VECTOR != 0:
        return None
    if term == 1 and line % VECTOR == 0 and len(terms) % VECTOR == 0:
        return DenseOperand(offset, line, True)
    if line == 1 and term % VECTOR == 0 and len(lines) % VECTOR == 0:
        return DenseOperand(offset, term, False)
    return None


def dense_product(
    ci: List[Int],
    cj: List[Int],
    ai: List[Int],
    ak: List[Int],
    bk: List[Int],
    bj: List[Int],
    starts: List[Int],
    processors: Int,
) -> Optional[DenseProduct]:
    """Finds the dense matrices in a contraction of `bfloat16` operands.

    Args:
        ci: The offsets of C's rows (`Plan.ci`), and so on.
        cj: Those of its columns.
        ai: Those of the rows of A.
        ak: Those of its terms.
        bk: Those of the terms of B.
        bj: Those of its columns.
        starts: What to add to every offset in C, A, and B.
        processors: The processors of the GPU.

    Returns:
        The product, or `None` if the matrices are not dense, or are too
        narrow for tiles of this size.
    """
    if min(len(ci), len(cj)) < SIDE // 2:
        return None
    var row = _step(ci)
    var column = _step(cj)
    # Neighbors in a row of C are written together.
    var swapped = column != 1
    if swapped:
        swap(row, column)
    var columns = len(ci) if swapped else len(cj)
    var c_offset = ci[0] + cj[0] + starts[0]
    if column != 1 or row == 0 or (row | columns | c_offset) % 2 != 0:
        return None
    guard case .some(a) = _dense_operand(ai, ak, starts[1]) else:
        return None
    guard case .some(b) = _dense_operand(bj, bk, starts[2]) else:
        return None
    return DenseProduct(
        swapped,
        b.copy() if swapped else a.copy(),
        a.copy() if swapped else b.copy(),
        c_offset,
        row,
        [len(cj) if swapped else len(ci), columns, len(ak)],
        processors,
    )


def dense_ptx(
    a_by_term: Bool, b_by_term: Bool, split: Bool, c_type: DT
) -> String:
    """The kernel `contract` for operands stored this way and an output in
    `c_type`, `float32` or `bfloat16`, and `add_parts` if the terms are
    divided.

    `contract` takes the addresses of the first elements of C (or of the
    parts), A, and B; m, n, k, the terms in a part, and the blocks along m and
    n; and the bytes of the strides of A, B, and C.

    Args:
        a_by_term: Whether the terms of a line of A are adjacent, as in
            `DenseOperand.by_term`.
        b_by_term: The same for B.
        split: Whether the terms are divided into parts.
        c_type: The type to write C in.

    Returns:
        A PTX module for `sm_80` and later.
    """
    var s = String(".version 7.0\n.target sm_80\n.address_size 64\n")
    s += ".visible .entry contract("
    for i in range(12):
        s += String(t"{', ' if i > 0 else ''}.param .u64 p{i}")
    # Two slices of each operand: one is read while the next is written.
    comptime SLICE = 2 * SIDE * TERMS
    s += String(
        t") {{\n.shared .align 16 .b8 sa[{2 * SLICE}];\n"
        t".shared .align 16 .b8 sb[{2 * SLICE}];\n"
    )
    s += ".reg .f32 %c<128>; .reg .b32 %v<32>, %e<32>;\n"
    s += ".reg .u32 %r<64>; .reg .pred %p<32>; .reg .u64 %d<32>;\n"
    for i in range(3):
        s += String(t"ld.param.u64 %d{i}, [p{i}];\n")
    # r3 to r8: m, n, k, chunk, and the blocks along m and n.
    for i in range(3, 9):
        s += String(t"ld.param.u32 %r{i}, [p{i}];\n")
    for i in range(9, 12):
        s += String(t"ld.param.u64 %d{i}, [p{i}];\n")
    # r10, r11: the tile's first row and column. r12, r13: its terms.
    s += "mov.u32 %r0, %tid.x; mov.u32 %r1, %ctaid.x;\n"
    s += "rem.u32 %r11, %r1, %r8; div.u32 %r1, %r1, %r8;\n"
    s += "rem.u32 %r10, %r1, %r7; div.u32 %r2, %r1, %r7;\n"
    s += String(t"mul.lo.u32 %r10, %r10, {SIDE};")
    s += String(t" mul.lo.u32 %r11, %r11, {SIDE};\n")
    s += "mul.lo.u32 %r12, %r2, %r6; add.u32 %r13, %r12, %r6;\n"
    s += "min.u32 %r13, %r13, %r5;\n"
    # r14, r15: the thread in its warp, and the warp.
    s += "and.b32 %r14, %r0, 31; shr.u32 %r15, %r0, 5;\n"
    s += "mov.u64 %d3, sa; mov.u64 %d4, sb;\n"
    s += _start_ptx(a_by_term, "%d1", "%d9", "%r10", "%r3", "%d3", "%d5", 1)
    s += _start_ptx(b_by_term, "%d2", "%d10", "%r11", "%r4", "%d4", "%d6", 6)
    # d7, d8: where a thread reads the rows of its pieces of A and B. Of the
    # 32 rows of four pieces, 16 lines have the first 8 terms, and the same
    # lines the next 8.
    s += String(
        t"shr.u32 %r20, %r14, 4; mul.lo.u32 %r20, %r20, {SIDE};"
        t" and.b32 %r21, %r14, 15; add.u32 %r20, %r20, %r21;\n"
    )
    s += "shr.u32 %r21, %r15, 1; mad.lo.u32 %r21, %r21, 64, %r20;"
    s += " mul.wide.u32 %d7, %r21, 16; add.u64 %d7, %d7, %d3;\n"
    s += "and.b32 %r21, %r15, 1; mad.lo.u32 %r21, %r21, 64, %r20;"
    s += " mul.wide.u32 %d8, %r21, 16; add.u64 %d8, %d8, %d4;\n"
    # d12 takes the addresses to write to, and back, to the other half, and
    # those to read from the other way.
    s += String(t"mov.u64 %d12, {SLICE};\n")
    s += "add.u64 %d7, %d7, %d12; add.u64 %d8, %d8, %d12;\n"
    for i in range(128):
        s += String(t"mov.f32 %c{i}, 0f00000000;\n")

    # r12 is the first term of the slice to load.
    var fetch = _fetch_ptx(a_by_term, 0, "%d1", "%d9", 1) + _fetch_ptx(
        b_by_term, 16, "%d2", "%d10", 6
    )
    s += fetch + "loop:\n"
    s += _keep_ptx(a_by_term, 0, "%d5") + _keep_ptx(b_by_term, 16, "%d6")
    s += "add.u64 %d5, %d5, %d12; add.u64 %d6, %d6, %d12;\n"
    s += "sub.u64 %d7, %d7, %d12; sub.u64 %d8, %d8, %d12;\n"
    s += "neg.s64 %d12, %d12;\n"
    s += String(t"add.u32 %r12, %r12, {TERMS};\n")
    s += "setp.ge.u32 %p0, %r12, %r13;\n@%p0 bra fetched;\n"
    s += fetch + "fetched:\nbar.sync 0;\n"
    var a_piece = "{%e0, %e1, %e2, %e3}"
    var a_order = "" if a_by_term else ".trans"
    var b_order = "" if b_by_term else ".trans"
    for terms in range(2):
        for j in range(4):
            var e = 4 + 4 * j
            s += String(
                t"ldmatrix.sync.aligned.m8n8.x4{b_order}.shared.b16 {{%e{e},"
                t" %e{e + 1}, %e{e + 2}, %e{e + 3}}},"
                t" [%d8+{terms * 32 * SIDE + 256 * j}];\n"
            )
        for i in range(4):
            s += String(
                t"ldmatrix.sync.aligned.m8n8.x4{a_order}.shared.b16"
                t" {a_piece}, [%d7+{terms * 32 * SIDE + 256 * i}];\n"
            )
            for j in range(8):
                var c = 4 * (8 * i + j)
                var b = 4 + 4 * (j // 2) + j % 2
                var sums = String(t"{{%c{c}, %c{c + 1}, %c{c + 2}, %c{c + 3}}}")
                s += String(
                    t"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32"
                    t" {sums}, {a_piece}, {{%e{b}, %e{b + 2}}},"
                    t" {sums};\n"
                )
    s += "@!%p0 bra loop;\n"

    # r22, r23: the first row and column a thread holds, in its tile. It holds
    # rows r22 + 8 i and columns r23 + 8 j, and the ones after those.
    s += "shr.u32 %r20, %r14, 2; shr.u32 %r21, %r15, 1;"
    s += " mad.lo.u32 %r22, %r21, 64, %r20;\n"
    s += "and.b32 %r20, %r14, 3; mul.lo.u32 %r20, %r20, 2;"
    s += " and.b32 %r21, %r15, 1; mad.lo.u32 %r23, %r21, 64, %r20;\n"
    s += "add.u32 %r22, %r22, %r10; add.u32 %r23, %r23, %r11;\n"
    if split:
        # The parts are whole tiles, so nothing is beyond their edges.
        s += String(
            t"mul.lo.u32 %r24, %r7, {SIDE}; mul.lo.u32 %r25, %r8, {SIDE};\n"
            t"mad.lo.u32 %r26, %r2, %r24, %r22; mad.lo.u32 %r26, %r26, %r25,"
            t" %r23;\nmul.wide.u32 %d13, %r26, 4; add.u64 %d13, %d13, %d0;\n"
            t"mul.wide.u32 %d14, %r25, 32;\n"
        )
    else:
        s += String(
            t"mul.wide.u32 %d13, %r23, {c_type.itemsize()}; add.u64 %d13,"
            t" %d13, %d0;\ncvt.u64.u32 %d15, %r22; mul.lo.u64 %d15, %d15,"
            t" %d11; add.u64 %d13, %d13, %d15;\nmul.lo.u64 %d14, %d11, 8;\n"
        )
        for j in range(8):
            s += String(
                t"add.u32 %r20, %r23, {8 * j}; setp.lt.u32 %p{16 + j}, %r20,"
                t" %r4;\n"
            )
    for i in range(8):
        if not split:
            s += String(
                t"add.u32 %r20, %r22, {8 * i}; setp.ge.u32 %p1, %r20, %r3;\n"
                t"@%p1 bra done;\n"
            )
        for j in range(8):
            var c = 4 * (8 * (i // 2) + j) + 2 * (i % 2)
            var on = String("") if split else String(t"@%p{16 + j} ")
            if split or c_type == DT.float32:
                s += String(
                    t"{on}st.global.v2.f32 [%d13+{32 * j}], {{%c{c},"
                    t" %c{c + 1}}};\n"
                )
            else:
                s += String(
                    t"cvt.rn.bf16x2.f32 %e0, %c{c + 1}, %c{c};\n"
                    t"{on}st.global.b32 [%d13+{16 * j}], %e0;\n"
                )
        s += "add.u64 %d13, %d13, %d14;\n"
    s += "done: ret;\n}\n"
    if split:
        s += add_parts_ptx(c_type)
    return s^


def _start_ptx(
    by_term: Bool,
    data: String,
    stride: String,
    first: String,
    lines: String,
    shared: String,
    to: String,
    predicates: Int,
) -> String:
    """Code before the first slice of an operand: it takes the address `data`
    to the first vector a thread loads, sets `to` to where that goes in shared
    memory, and sets predicates that tell which vectors are inside the matrix.

    A slice in shared memory is, for each 8 terms, 8 vectors for each 8
    lines: the terms of a line, or the lines of a term."""
    if by_term:
        # A thread has one line, and four vectors along it.
        return String(
            t"add.u32 %r20, {first}, %r0; setp.lt.u32 %p{predicates}, %r20,"
            t" {lines};\ncvt.u64.u32 %d20, %r20; mul.lo.u64 %d20, %d20,"
            t" {stride}; add.u64 {data}, {data}, %d20;\n"
            t"mul.wide.u32 %d20, %r12, 2; add.u64 {data}, {data}, %d20;\n"
            t"mul.wide.u32 %d20, %r0, 16; add.u64 {to}, {shared}, %d20;\n"
        )
    # A thread has one term, and every fourth vector along its lines.
    var s = String(
        t"mad.lo.u32 %r20, %r15, 8, {first}; mul.wide.u32 %d20, %r20, 2;"
        t" add.u64 {data}, {data}, %d20;\n"
        t"add.u32 %r21, %r12, %r14; cvt.u64.u32 %d20, %r21; mul.lo.u64 %d20,"
        t" %d20, {stride}; add.u64 {data}, {data}, %d20;\n"
        t"shr.u32 %r21, %r14, 3; mul.lo.u32 %r21, %r21, {SIDE};"
        t" mad.lo.u32 %r21, %r15, 8, %r21; and.b32 %r24, %r14, 7;"
        t" add.u32 %r21, %r21, %r24;\n"
        t"mul.wide.u32 %d20, %r21, 16; add.u64 {to}, {shared}, %d20;\n"
    )
    for i in range(4):
        s += String(
            t"add.u32 %r21, %r20, {32 * i}; setp.lt.u32 %p{predicates + i},"
            t" %r21, {lines};\n"
        )
    return s^


def _fetch_ptx(
    by_term: Bool, to: Int, data: String, stride: String, predicates: Int
) -> String:
    """Code that starts loading a thread's four vectors of a slice into the
    registers `%v` from `to` on, zeros for those outside of the matrix, and
    goes on to the next slice."""
    var s = String()
    if not by_term:
        s += "add.u32 %r20, %r12, %r14;\n"
    for i in range(4):
        var v = to + 4 * i
        var inside = predicates
        if by_term:
            s += String(t"add.u32 %r20, %r12, {VECTOR * i};\n")
        else:
            inside += i
        for q in range(4):
            s += String(t"mov.b32 %v{v + q}, 0;")
        s += String(
            t"\nsetp.lt.and.u32 %p5, %r20, %r13, %p{inside};\n@%p5"
            t" ld.global.v4.b32 {{%v{v}, %v{v + 1}, %v{v + 2}, %v{v + 3}}},"
            t" [{data}+{(16 if by_term else 64) * i}];\n"
        )
    if by_term:
        s += String(t"add.u64 {data}, {data}, {2 * TERMS};\n")
    else:
        s += String(
            t"mul.lo.u64 %d20, {stride}, {TERMS}; add.u64 {data}, {data},"
            t" %d20;\n"
        )
    return s^


def _keep_ptx(by_term: Bool, source: Int, to: String) -> String:
    """Code that stores those vectors in shared memory."""
    var s = String()
    for i in range(4):
        var v = source + 4 * i
        s += String(
            t"st.shared.v4.b32 [{to}+{(16 * SIDE if by_term else 512) * i}],"
            t" {{%v{v}, %v{v + 1}, %v{v + 2}, %v{v + 3}}};\n"
        )
    return s^
