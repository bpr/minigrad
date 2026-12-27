"""PTX for contractions (`minigrad.runtime.contraction`): on the GPU, the
work of `minigrad.runtime.gemm`.

    C[ci[m] + cj[n]] = sum over k of A[ai[m] + ak[k]] * B[bk[k] + bj[n]]

A convolution and both of its gradients are contractions, with offset
tables that step through windows of the image, so one kernel serves them
all, and nothing is copied into a dense matrix first.

A block of threads computes a tile of C. For a slice of 16 terms at a
time, it copies its rows of A and columns of B into shared memory; then
each thread adds the slice to the 16 x 8 part of the tile it holds in
registers. That is 128 multiply-adds for 24 values read from shared memory,
which its bandwidth can just keep up with. While a slice is computed, the
next one is on its way from global memory. Each value of A serves only as
many products as the tile has columns, so a thread of a narrow tile copies
more of them, and the slices are shorter: 16 terms would need more registers
than a thread can have.

When C is small and K large (the gradient of the weights), the terms are
divided among blocks too, and a second kernel adds their partial sums.

A batch of contractions is one launch, with more blocks. Operands stored as
`float16`, `bfloat16`, or `int8` are converted as they are read, and sums are
rounded as they are written if the output is a 16-bit float.

**Tensor cores.** If the operands may be rounded to TF32 or `bfloat16`, or are
stored in no more bits than that (`Rounding`), 32 threads together (a warp)
add the product of a 16 x 8 or 16 x 16 piece of A and a piece of B of 8
columns to a 16 x 8 piece of C, in one instruction, `mma`. The sums stay in
`float32`. Tiles and slices are divided as before, but which elements a
thread holds is up to the instruction: of a piece of C, rows g and g + 8 and
columns 2 t and 2 t + 1, where g is the thread's number in its warp divided
by 4, and t the rest. Shared memory holds the pieces of A and B in the order
in which the threads of a warp need them, 16 bytes for each, so one load per
thread gets a piece of A or two of B.
"""

from std.math import align_up, ceildiv

from minigrad.dtype import DT

comptime RM = 16
"""The rows of C a thread holds."""
comptime RN = 8
"""The columns of C a thread holds."""
comptime KS = 16
"""The most terms in a slice."""
comptime SHARED_BYTES = 48 << 10
"""The most shared memory a block may ask for."""
comptime START_TERMS = 64
"""The time to start and finish a block, in terms of the sum."""
comptime PART_BYTES = 64 << 20
"""The most memory for partial sums."""


@fieldwise_init
struct Rounding(Equatable, ImplicitlyCopyable, Writable):
    """What a contraction may round its operands to."""

    var code: Int
    """0, 1, or 2, greater for fewer bits: see the `comptime` members."""

    comptime NONE = Rounding(0)
    """Not at all: products are computed in `float32`."""
    comptime TF32 = Rounding(1)
    """`float32` with 10 bits after the point instead of 23."""
    comptime BFLOAT16 = Rounding(2)
    """7 bits after the point."""

    @staticmethod
    def exact_for(dt: DT) -> Rounding:
        """The most rounding that changes no `dt`.

        Args:
            dt: The type an operand is stored in.

        Returns:
            `BFLOAT16` for `bfloat16` and `int8`, `TF32` for `float16`, and
            `NONE` for the others.
        """
        if dt == DT.bfloat16 or dt == DT.int8:
            return Rounding.BFLOAT16
        return Rounding.TF32 if dt == DT.float16 else Rounding.NONE

    def per_word(self) -> Int:
        """The operands' elements in 32 bits of shared memory.

        Returns:
            2 for `BFLOAT16`, else 1.
        """
        return 2 if self == Rounding.BFLOAT16 else 1


@fieldwise_init
struct Tiles(Copyable):
    """How contractions of `m` x `n` x `k` are divided."""

    var tr: Int
    """Threads down a tile: it has `16 tr` rows."""
    var tc: Int
    """Threads across: it has `8 tc` columns."""
    var blocks_m: Int
    """The number of tiles down C."""
    var blocks_n: Int
    """The number of tiles across C."""
    var blocks_k: Int
    """The number of parts the terms are divided into."""
    var chunk: Int
    """The terms in each part, a multiple of `KS`."""
    var batch: Int
    """The number of contractions."""
    var rounding: Rounding
    """What the operands are rounded to. If anything, tensor cores do the
    work."""

    def slice(self) -> Int:
        """The size of a slice.

        Returns:
            The number of terms: `KS`, or fewer in tiles of fewer than 32
            columns.
        """
        return _slice(self.tc)

    def warps_across(self) -> Int:
        """How many warps divide the columns of a tile; the others divide
        its rows.

        Returns:
            The number of warps, at least 1.
        """
        return max(1, self.tc // 8)

    def threads(self) -> Int:
        """The threads in a block.

        Returns:
            One for each `RM` x `RN` elements of a tile.
        """
        return self.tr * self.tc

    def blocks(self) -> Int:
        """The blocks to launch.

        Returns:
            One for each tile, part of the terms, and contraction.
        """
        return self.batch * self.blocks_m * self.blocks_n * self.blocks_k

    def rows(self) -> Int:
        """The rows of C in all tiles, beyond its edge included.

        Returns:
            A multiple of a tile's rows, at least `m`.
        """
        return self.blocks_m * RM * self.tr

    def columns(self) -> Int:
        """The columns of C in all tiles, beyond its edge included.

        Returns:
            A multiple of a tile's columns, at least `n`.
        """
        return self.blocks_n * RN * self.tc

    def part_elements(self) -> Int:
        """The partial sums to add up; 0 if the terms are not divided.

        Returns:
            The number of `float32` elements that the parts take, those
            beyond the edges of C included.
        """
        if self.blocks_k == 1:
            return 0
        return self.batch * self.blocks_k * self.rows() * self.columns()


def choose_tiles(
    m: Int,
    n: Int,
    k: Int,
    batch: Int,
    processors: Int,
    rounding: Rounding = Rounding.NONE,
) -> Tiles:
    """Chooses tiles, and the number of parts, for the least time by a
    simple model. Expects `m >= n`.

    A processor has registers for two blocks of 128 threads, and one then
    computes while the other waits for memory. Blocks run in rounds of
    `2 * processors`, and a last round with few of them takes as long as a full
    one.

    `rounding` is what the operands may be rounded to. Tiles of fewer than 32
    columns do not round, as they are too narrow for tensor cores.

    Args:
        m: The rows of C.
        n: The columns of C.
        k: The terms of each sum.
        batch: The number of contractions.
        processors: The processors of the GPU.
        rounding: What the operands may be rounded to (defaults to
            `Rounding.NONE`).

    Returns:
        The tiles, and in `Tiles.rounding` what the operands are rounded to.
    """
    var tc = 1
    while tc < 16 and RN * tc < n:
        tc *= 2
    var bn = ceildiv(n, RN * tc)
    var use = rounding if tc >= 4 else Rounding.NONE
    var bytes_per = 4 // use.per_word()
    var best = Tiles(8, tc, ceildiv(m, RM * 8), bn, 1, k, batch, use)
    var least = 0
    for tr in [32, 16, 8]:
        var shared = 2 * bytes_per * _slice(tc) * (RM * tr + RN * tc)
        if tr * tc > 128 or shared > SHARED_BYTES:
            continue
        var bm = ceildiv(m, RM * tr)
        for bk in range(1, max(1, k // 128) + 1):
            var bytes = 4 * batch * bm * RM * tr * bn * RN * tc * bk
            if bk > 1 and (bk > 1024 or bytes > PART_BYTES):
                break
            var chunk = align_up(ceildiv(k, bk), KS)
            var blocks = batch * bm * bn * ceildiv(k, chunk)
            # A block's start and end cost it as much as some more terms.
            # Smaller blocks share a processor with more of them, but it
            # runs 32 threads at a time, of one block.
            var slots = 2 * processors * (128 // max(tr * tc, 32))
            var cost = ceildiv(blocks, slots) * (chunk + START_TERMS)
            if bk > 1:
                cost += START_TERMS  # for adding the parts
            if least == 0 or cost < least:
                least = cost
                best = Tiles(
                    tr, tc, bm, bn, ceildiv(k, chunk), chunk, batch, use
                )
    return best^


def _slice(tc: Int) -> Int:
    """The terms in a slice of a tile of `8 tc` columns."""
    return min(KS, 4 * tc)


def _read(dt: DT, to: String, address: String, scratch: String) -> String:
    """Code that reads a `dt` as a `float32`."""
    if dt == DT.float32:
        return String(t"ld.global.f32 {to}, [{address}];")
    if dt == DT.float16:
        return String(t"ld.global.b16 %h, [{address}]; cvt.f32.f16 {to}, %h;")
    if dt == DT.bfloat16:
        return String(
            t"ld.global.u16 {scratch}, [{address}]; shl.b32 {scratch},"
            t" {scratch}, 16; mov.b32 {to}, {scratch};"
        )
    return String(
        t"ld.global.s8 {scratch}, [{address}]; cvt.rn.f32.s32 {to}, {scratch};"
    )


def _write(dt: DT, address: String, sum: String, on: String = "") -> String:
    """Code that writes a `float32` as a `dt`, if the predicate `on` holds."""
    if dt == DT.float16:
        return String(
            t"cvt.rn.f16.f32 %h, {sum}; {on} st.global.b16 [{address}], %h;\n"
        )
    if dt == DT.bfloat16:
        # To nearest, ties to even; a carry must not make a NaN a number.
        # (There is an instruction for it, but only from `sm_80` on.)
        return String(
            t"mov.b32 %w11, {sum}; shr.u32 %w12, %w11, 16; and.b32 %w12, %w12,"
            t" 1;\nadd.u32 %w11, %w11, %w12; add.u32 %w11, %w11, 32767;"
            t" shr.u32 %w11, %w11, 16;\nsetp.nan.f32 %p3, {sum}, {sum};"
            t" selp.b32 %w11, 32704, %w11, %p3;\n{on} st.global.u16"
            t" [{address}], %w11;\n"
        )
    return String(t"{on} st.global.f32 [{address}], {sum};\n")


def contraction_ptx(t: Tiles, a_type: DT, b_type: DT, c_type: DT) -> String:
    """The kernel `contract` for tiles of this shape, operands stored in
    these types, and an output in `c_type`, and `add_parts` if the terms are
    divided.

    `contract` takes the addresses of the output (or of the parts), A, B,
    and the tables ci, cj, ai, ak, bk, bj, and those of each contraction's
    offsets in C, A, and B; then m, n, k, the terms in a part, and the
    blocks along m, n, and k.

    Args:
        t: The tiles, from `choose_tiles`.
        a_type: The type A is stored in: `float32`, `float16`, `bfloat16`, or
            `int8`.
        b_type: The type B is stored in, one of the same.
        c_type: The type to write C in: `float32`, `float16`, or `bfloat16`.

    Returns:
        A PTX module, for `sm_80` and later if tensor cores do the work, else
        for `sm_60` and later.
    """
    var tm = RM * t.tr
    var tn = RN * t.tc
    var threads = t.threads()
    var rows = tm // threads  # of A, that each thread copies
    var step = threads // tn  # each thread copies every step-th term of B
    var split = t.blocks_k > 1
    var terms = t.slice()
    var cores = t.rounding != Rounding.NONE
    var per = t.rounding.per_word()
    # The bytes of a slice of A and of B, in shared memory.
    var size_a = 4 * tm * terms // per
    var size_b = 4 * tn * terms // per
    # For tensor cores: the pieces of A and B whose products a warp adds.
    var pieces_a = tm * t.warps_across() // (RM * threads // 32)
    var pieces_b = tn // (RN * t.warps_across())
    # The rows and columns of C a thread holds, beyond its first.
    var held_rows = List[Int]()
    var held_columns = List[Int]()
    if cores:
        for i in range(2 * pieces_a):
            held_rows.append(8 * i)
        for i in range(2 * pieces_b):
            held_columns.append(8 * (i // 2) + i % 2)
    else:
        held_rows = [i for i in range(RM)]
        held_columns = [i for i in range(RN)]
    var s = String(
        t".version 7.0\n.target {'sm_80' if cores else 'sm_60'}\n"
        t".address_size 64\n.visible .entry contract("
    )
    var names: List[String] = [
        "c",
        "a",
        "b",
        "ci",
        "cj",
        "ai",
        "ak",
        "bk",
        "bj",
        "cb",
        "ab",
        "bb",
        "m",
        "n",
        "k",
        "chunk",
        "bm",
        "bn",
        "parts",
    ]
    for i in range(len(names)):
        s += String(t"{', ' if i > 0 else ''}.param .u64 p_{names[i]}")
    s += ") {\n"
    s += String(t".shared .align 16 .b8 sa[{2 * size_a}];\n")
    s += String(t".shared .align 16 .b8 sb[{2 * size_b}];\n")
    s += ".reg .f32 %c<128>, %va<256>, %vb<64>, %x<16>, %y<8>, %zero;\n"
    s += ".reg .u32 %r<64>, %ra<16>, %w<64>; .reg .pred %p<64>, %q<16>;\n"
    s += ".reg .u64 %d<64>; .reg .b16 %h; .reg .b32 %e<128>;\n"
    s += "mov.f32 %zero, 0f00000000;\n"
    for i in range(9):
        s += String(t"ld.param.u64 %d{i}, [p_{names[i]}];\n")
    for i in range(12, 18):
        s += String(t"ld.param.u32 %r{i - 3}, [p_{names[i]}];\n")
    s += "ld.param.u32 %r32, [p_parts];\n"
    # r0: thread; r1, r2: its place across and down; r3, r4, r5: the block's
    # place among columns, rows, and parts of the terms.
    s += "mov.u32 %r0, %tid.x; mov.u32 %r6, %ctaid.x;\n"
    s += String(t"rem.u32 %r1, %r0, {t.tc}; div.u32 %r2, %r0, {t.tc};\n")
    s += "rem.u32 %r3, %r6, %r14; div.u32 %r7, %r6, %r14;\n"
    s += "rem.u32 %r4, %r7, %r13; div.u32 %r8, %r7, %r13;\n"
    s += "rem.u32 %r5, %r8, %r32; div.u32 %r33, %r8, %r32;\n"
    # Take the addresses to this contraction of the batch, r33.
    s += "mul.wide.u32 %d40, %r33, 4;\n"
    for i in range(3):
        if i == 0 and split:
            continue
        var size = [c_type, a_type, b_type][i].itemsize()
        s += String(
            t"ld.param.u64 %d41, [p_{names[9 + i]}]; add.u64 %d41, %d41, %d40;"
            t" ld.global.u32 %r34, [%d41];\nmul.wide.s32 %d42, %r34, {size};"
            t" add.u64 %d{i}, %d{i}, %d42;\n"
        )
    # r15, r16: the tile's first row and column. r17, r18: its terms.
    s += String(t"mul.lo.u32 %r15, %r4, {tm}; mul.lo.u32 %r16, %r3, {tn};\n")
    s += "mul.lo.u32 %r17, %r5, %r12; add.u32 %r18, %r17, %r12;\n"
    s += "min.u32 %r18, %r18, %r11;\n"
    s += "sub.u32 %r19, %r9, 1; sub.u32 %r20, %r10, 1; sub.u32 %r21, %r11, 1;\n"
    # Offsets of the rows and the column this thread copies. Those beyond
    # the edge repeat the last one, and their results are not stored.
    for i in range(rows):
        s += String(
            t"add.u32 %r22, %r15, %r0; add.u32 %r22, %r22, {i * threads};\n"
            t"min.u32 %r22, %r22, %r19; mul.wide.u32 %d20, %r22, 4; add.u64"
            t" %d20, %d20, %d5; ld.global.u32 %ra{i}, [%d20];\n"
        )
    # The column of B, and the first term, or word of terms, of its share.
    s += String(
        t"rem.u32 %r23, %r0, {tn}; div.u32 %r24, %r0, {tn};\n"
        t"add.u32 %r22, %r16, %r23; min.u32 %r22, %r22, %r20; mul.wide.u32"
        t" %d20, %r22, 4; add.u64 %d20, %d20, %d8; ld.global.u32 %r25,"
        t" [%d20];\n"
    )
    # Shared memory holds two slices: one is read while the next is
    # written. Addresses: d10, d11 to write to, d12, d13 to read from; d16,
    # d17 take the reading ones to the other half.
    s += "mov.u64 %d14, sa; mov.u64 %d15, sb;\n"
    if cores:
        # r35: the thread in its warp. r36, r37: the warp's place across and
        # down.
        s += String(
            t"and.b32 %r35, %r0, 31; shr.u32 %w0, %r0, 5;\n"
            t"rem.u32 %r36, %w0, {t.warps_across()};"
            t" div.u32 %r37, %w0, {t.warps_across()};\n"
        )
        s += _place_ptx("%d10", "%d14", "%r0", 4)
        s += _place_ptx("%d11", "%d15", "%r23", 8)
        s += "mul.wide.u32 %d18, %r24, 16; add.u64 %d11, %d11, %d18;\n"
        s += String(
            t"mul.wide.u32 %d18, %r35, 16;\n"
            t"mul.wide.u32 %d12, %r37, {512 * pieces_a};"
            t" add.u64 %d12, %d12, %d14; add.u64 %d12, %d12, %d18;\n"
            t"mul.wide.u32 %d13, %r36, {256 * pieces_b};"
            t" add.u64 %d13, %d13, %d15; add.u64 %d13, %d13, %d18;\n"
        )
    else:
        s += "mul.wide.u32 %d10, %r0, 4; add.u64 %d11, %d10, %d15;\n"
        s += "add.u64 %d10, %d10, %d14;\n"
        s += String(
            t"mul.wide.u32 %d12, %r2, {4 * RM}; add.u64 %d12, %d12, %d14;\n"
            t"mul.wide.u32 %d13, %r1, {4 * RN}; add.u64 %d13, %d13, %d15;\n"
        )
    for i in range(RM * RN):
        s += String(t"mov.f32 %c{i}, %zero;\n")

    def fetch() {imm} -> String:
        """Starts reading the slice at r26 into registers."""
        var f = String()
        for i in range(terms):
            f += String(
                t"add.u32 %w0, %r26, {i}; setp.lt.u32 %p1, %w0, %r18; min.u32"
                t" %w0, %w0, %r21; mul.wide.u32 %d21, %w0, 4; add.u64 %d22,"
                t" %d21, %d6; ld.global.u32 %w1, [%d22];\n"
            )
            for r in range(rows):
                var va = String(t"%va{i * rows + r}")
                f += String(
                    t"add.u32 %w2, %w1, %ra{r}; mul.wide.s32 %d23, %w2,"
                    t" {a_type.itemsize()}; add.u64 %d23, %d23, %d1;"
                    t" {_read(a_type, va, '%d23', '%w3')} selp.f32"
                    t" %va{i * rows + r}, %va{i * rows + r}, %zero, %p1;\n"
                )
        for i in range(terms // step):
            var vb = String(t"%vb{i}")
            # Term `i` of the thread's share: words of `per` terms, every
            # `step`-th of them.
            var skip = i // per * per * step + i % per
            f += String(
                t"mad.lo.u32 %w0, %r24, {per}, %r26; add.u32 %w0, %w0, {skip};"
                t" setp.lt.u32 %p1, %w0, %r18; min.u32 %w0, %w0, %r21;"
                t" mul.wide.u32 %d21, %w0, 4; add.u64 %d22, %d21, %d7;"
                t" ld.global.u32 %w1, [%d22]; add.u32 %w2, %w1, %r25;"
                t" mul.wide.s32 %d23, %w2, {b_type.itemsize()}; add.u64 %d23,"
                t" %d23, %d2; {_read(b_type, vb, '%d23', '%w3')} selp.f32"
                t" %vb{i}, %vb{i}, %zero, %p1;\n"
            )
        return f^

    def store() {imm} -> String:
        """Writes the slice in registers to shared memory, starts reading
        the one after it if there is one, and exchanges the halves."""
        var f = String()
        if cores:
            for w in range(terms // per):
                for r in range(rows):
                    var at = (
                        w // 8 * 32 * tm
                        + 32 * r * threads
                        + 16 * (w % 4)
                        + 8 * (w % 8 // 4)
                    )
                    f += _round_ptx(
                        t.rounding,
                        String(t"%va{w * per * rows + r}"),
                        String(t"%va{(w * per + per - 1) * rows + r}"),
                    )
                    f += String(t" st.shared.b32 [%d10+{at}], %e127;\n")
            for i in range(terms // step // per):
                var w = i * step
                var at = w // 8 * 32 * tn + 16 * (w % 4) + 4 * (w % 8 // 4)
                f += _round_ptx(
                    t.rounding,
                    String(t"%vb{i * per}"),
                    String(t"%vb{i * per + per - 1}"),
                )
                f += String(t" st.shared.b32 [%d11+{at}], %e127;\n")
        else:
            for i in range(terms):
                for r in range(rows):
                    f += String(
                        t"st.shared.f32 [%d10+{4 * (i * tm + r * threads)}],"
                        t" %va{i * rows + r};\n"
                    )
            for i in range(terms // step):
                f += String(
                    t"st.shared.f32 [%d11+{4 * i * threads}], %vb{i};\n"
                )
        f += "add.u64 %d10, %d10, %d16; add.u64 %d11, %d11, %d17;\n"
        f += "sub.u64 %d12, %d12, %d16; sub.u64 %d13, %d13, %d17;\n"
        f += "neg.s64 %d16, %d16; neg.s64 %d17, %d17;\n"
        f += String(t"add.u32 %r26, %r26, {terms};\n")
        return f^

    s += String(
        t"mov.u64 %d16, {size_a}; mov.u64 %d17, {size_b};\n"
        t"add.u64 %d12, %d12, %d16; add.u64 %d13, %d13, %d17;\n"
    )
    s += "mov.u32 %r26, %r17;\n" + fetch() + "loop:\n" + store()
    # r26: the slice after the one just stored.
    s += "setp.ge.u32 %p0, %r26, %r18;\n@%p0 bra fetched;\n"
    s += fetch() + "fetched:\nbar.sync 0;\n"
    if cores:
        s += _multiply_ptx(t, pieces_a, pieces_b)
    else:
        for i in range(terms):
            for q in range(0, RM, 4):
                s += String(
                    t"ld.shared.v4.f32 {{%x{q}, %x{q + 1}, %x{q + 2},"
                    t" %x{q + 3}}}, [%d12+{4 * (i * tm + q)}];\n"
                )
            for q in range(0, RN, 4):
                s += String(
                    t"ld.shared.v4.f32 {{%y{q}, %y{q + 1}, %y{q + 2},"
                    t" %y{q + 3}}}, [%d13+{4 * (i * tn + q)}];\n"
                )
            for r in range(RM):
                for c in range(RN):
                    var at = r * RN + c
                    s += String(t"fma.rn.f32 %c{at}, %x{r}, %y{c}, %c{at};\n")
    s += "@!%p0 bra loop;\n"

    # r27, r28: the thread's first row and column of C.
    if cores:
        s += String(
            t"shr.u32 %w0, %r35, 2; and.b32 %w1, %r35, 3;\n"
            t"mad.lo.u32 %r27, %r37, {RM * pieces_a}, %w0;"
            t" mul.lo.u32 %w1, %w1, 2;\n"
            t"mad.lo.u32 %r28, %r36, {RN * pieces_b}, %w1;\n"
        )
    else:
        s += String(
            t"mul.lo.u32 %r27, %r2, {RM}; mul.lo.u32 %r28, %r1, {RN};\n"
        )
    s += "add.u32 %r27, %r27, %r15; add.u32 %r28, %r28, %r16;\n"
    var nr = len(held_rows)
    var nc = len(held_columns)

    def sum(r: Int, c: Int) {imm} -> Int:
        """The register `%c` that holds a sum, by its place in the lists of
        rows and columns."""
        if not cores:
            return r * nc + c
        return 4 * (r // 2 * pieces_b + c // 2) + 2 * (r % 2) + c % 2

    if split:
        s += String(
            t"mul.lo.u32 %r29, %r13, {tm}; mul.lo.u32 %r30, %r14, {tn};\n"
            t"mad.lo.u32 %r31, %r8, %r29, %r27; mad.lo.u32 %r31, %r31, %r30,"
            t" %r28;\nmul.wide.u32 %d30, %r31, 4; add.u64 %d30, %d30, %d0;\n"
            t"mul.wide.u32 %d31, %r30, {4 * (held_rows[1] - held_rows[0])};\n"
        )
        for r in range(nr):
            for c in range(nc):
                s += String(
                    t"st.global.f32 [%d30+{4 * held_columns[c]}],"
                    t" %c{sum(r, c)};\n"
                )
            s += "add.u64 %d30, %d30, %d31;\n"
    else:
        for c in range(nc):
            s += String(
                t"add.u32 %w8, %r28, {held_columns[c]}; setp.lt.u32 %q{c},"
                t" %w8, %r10; min.u32 %w8, %w8, %r20; mul.wide.u32 %d30, %w8,"
                t" 4; add.u64 %d30, %d30, %d4; ld.global.u32 %w{16 + c},"
                t" [%d30];\n"
            )
        for r in range(nr):
            s += String(
                t"add.u32 %w8, %r27, {held_rows[r]}; setp.ge.u32 %p2, %w8,"
                t" %r9;\n@%p2 bra done;\nmul.wide.u32 %d30, %w8, 4; add.u64"
                t" %d30, %d30, %d3; ld.global.u32 %w9, [%d30];\n"
            )
            for c in range(nc):
                s += String(
                    t"add.u32 %w10, %w9, %w{16 + c}; mul.wide.s32 %d31,"
                    t" %w10, {c_type.itemsize()}; add.u64 %d31, %d31, %d0;\n"
                )
                s += _write(
                    c_type,
                    "%d31",
                    String(t"%c{sum(r, c)}"),
                    String(t"@%q{c}"),
                )
    s += "done: ret;\n}\n"
    if split:
        s += add_parts_ptx(c_type)
    return s^


def _place_ptx(to: String, base: String, line: String, half: Int) -> String:
    """Code for the address in shared memory of the first word of a row of A
    or a column of B, for tensor cores.

    Sixteen lines take 512 bytes for each 8 words of terms: 16 for each
    thread of a warp, in order. Thread `4 g + t` reads words t and t + 4 of
    lines g and g + 8, as two groups of 8 bytes.

    Args:
        to: The register for the address.
        base: The register with the address of the slice.
        line: The register with the row or column in the tile.
        half: The bytes from a word of line g to the same one of g + 8: 4 in
            A, 8 in B. Those to word t + 4 are the other of the two.
    """
    return String(
        t"shr.u32 %w0, {line}, 4; mul.lo.u32 %w0, %w0, 512;"
        t" and.b32 %w1, {line}, 7; mad.lo.u32 %w0, %w1, 64, %w0;\n"
        t"shr.u32 %w1, {line}, 3; and.b32 %w1, %w1, 1;"
        t" mad.lo.u32 %w0, %w1, {half}, %w0;\n"
        t"mul.wide.u32 {to}, %w0, 1; add.u64 {to}, {to}, {base};\n"
    )


def _round_ptx(rounding: Rounding, low: String, high: String) -> String:
    """Code rounding a term, or two, into the word `%e127`."""
    if rounding == Rounding.BFLOAT16:
        return String(t"cvt.rn.bf16x2.f32 %e127, {high}, {low};")
    return String(t"cvt.rna.tf32.f32 %e127, {low};")


def _multiply_ptx(t: Tiles, pieces_a: Int, pieces_b: Int) -> String:
    """Code adding a slice's products to a warp's part of the tile, on
    tensor cores."""
    var s = String()
    var kind = String("m16n8k8.row.col.f32.tf32.tf32.f32")
    if t.rounding == Rounding.BFLOAT16:
        kind = "m16n8k16.row.col.f32.bf16.bf16.f32"
    for w in range(t.slice() // t.rounding.per_word() // 8):
        for i in range(pieces_a):
            var e = 4 * i
            s += String(
                t"ld.shared.v4.b32 {{%e{e}, %e{e + 1}, %e{e + 2}, %e{e + 3}}},"
                t" [%d12+{w * 32 * RM * t.tr + 512 * i}];\n"
            )
        for j in range(pieces_b // 2):
            var e = 64 + 4 * j
            s += String(
                t"ld.shared.v4.b32 {{%e{e}, %e{e + 1}, %e{e + 2}, %e{e + 3}}},"
                t" [%d13+{w * 32 * RN * t.tc + 512 * j}];\n"
            )
        for i in range(pieces_a):
            for j in range(pieces_b):
                var c = 4 * (i * pieces_b + j)
                var sums = String(t"{{%c{c}, %c{c + 1}, %c{c + 2}, %c{c + 3}}}")
                var a = 4 * i
                var b = 64 + 2 * j
                s += String(
                    t"mma.sync.aligned.{kind} {sums}, {{%e{a}, %e{a + 1},"
                    t" %e{a + 2}, %e{a + 3}}}, {{%e{b}, %e{b + 1}}}, {sums};\n"
                )
    return s^


def add_parts_ptx(c_type: DT) -> String:
    """`add_parts(parts, c, ci, cj, cb, m, n, rows, columns, count,
    batch)`: one thread per element of C, stored in `c_type`, adds its
    partial sums.

    Args:
        c_type: The type to write C in: `float32`, `float16`, or `bfloat16`.

    Returns:
        The entry point, to append to a module that has the header.
    """
    var s = String(".visible .entry add_parts(")
    for i in range(11):
        s += String(t"{', ' if i > 0 else ''}.param .u64 p{i}")
    s += ") {\n.reg .u64 %d<16>; .reg .u32 %r<32>; .reg .f32 %f<2>;"
    s += " .reg .pred %p<4>; .reg .u32 %w<16>; .reg .b16 %h;\n"
    for i in range(5):
        s += String(t"ld.param.u64 %d{i}, [p{i}];\n")
    for i in range(5, 11):
        s += String(t"ld.param.u32 %r{i}, [p{i}];\n")
    # r12: the element, r15 of the batch, at row r16 and column r17.
    s += "mov.u32 %r11, %ctaid.x; mov.u32 %r12, %ntid.x; mov.u32 %r13,"
    s += " %tid.x;\nmad.lo.u32 %r12, %r11, %r12, %r13;\n"
    s += "mul.lo.u32 %r14, %r5, %r6; mul.lo.u32 %r13, %r14, %r10;\n"
    s += "setp.ge.u32 %p0, %r12, %r13; @%p0 bra done;\n"
    s += "div.u32 %r15, %r12, %r14; rem.u32 %r12, %r12, %r14;\n"
    s += "div.u32 %r16, %r12, %r6; rem.u32 %r17, %r12, %r6;\n"
    # Its first part, and the distance between parts.
    s += "mul.lo.u32 %r18, %r7, %r8; mul.wide.u32 %d5, %r18, 4;\n"
    s += "mul.lo.u32 %r19, %r15, %r9; mul.lo.u32 %r19, %r19, %r18;\n"
    s += "mad.lo.u32 %r19, %r16, %r8, %r19; add.u32 %r19, %r19, %r17;\n"
    s += "mul.wide.u32 %d6, %r19, 4; add.u64 %d6, %d6, %d0;\n"
    s += "mov.f32 %f0, 0f00000000; mov.u32 %r20, 0;\nnext:\n"
    s += "ld.global.f32 %f1, [%d6]; add.f32 %f0, %f0, %f1;\n"
    s += "add.u64 %d6, %d6, %d5; add.u32 %r20, %r20, 1;\n"
    s += "setp.lt.u32 %p1, %r20, %r9; @%p1 bra next;\nmov.u32 %r21, 0;\n"
    for table, index in [(2, 16), (3, 17), (4, 15)]:
        s += String(
            t"mul.wide.u32 %d7, %r{index}, 4; add.u64 %d7, %d7, %d{table};"
            t" ld.global.u32 %r22, [%d7]; add.u32 %r21, %r21, %r22;\n"
        )
    return (
        s
        + String(
            t"mul.wide.s32 %d8, %r21, {c_type.itemsize()};"
            t" add.u64 %d8, %d8, %d1;\n"
        )
        + _write(c_type, "%d8", "%f0")
        + "done: ret;\n}\n"
    )
