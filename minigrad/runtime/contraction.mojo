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

A batch of contractions is one launch, with more blocks. An operand stored
as `float16`, `bfloat16`, or `int8` is converted as it is read.
"""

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
struct Tiles(Copyable):
    """How contractions of `m` x `n` x `k` are divided."""

    var tr: Int
    """Threads down a tile: it has `16 tr` rows."""
    var tc: Int
    """Threads across: it has `8 tc` columns."""
    var blocks_m: Int
    var blocks_n: Int
    var blocks_k: Int
    """The number of parts the terms are divided into."""
    var chunk: Int
    """The terms in each part, a multiple of `KS`."""
    var batch: Int
    """The number of contractions."""

    def slice(self) -> Int:
        """The size of a slice.

        Returns:
            The number of terms: `KS`, or fewer in tiles of fewer than 32
            columns.
        """
        return _slice(self.tc)

    def threads(self) -> Int:
        return self.tr * self.tc

    def blocks(self) -> Int:
        return self.batch * self.blocks_m * self.blocks_n * self.blocks_k

    def rows(self) -> Int:
        """The rows of C in all tiles, beyond its edge included."""
        return self.blocks_m * RM * self.tr

    def columns(self) -> Int:
        """The columns of C in all tiles, beyond its edge included."""
        return self.blocks_n * RN * self.tc

    def part_elements(self) -> Int:
        """The partial sums to add up; 0 if the terms are not divided."""
        if self.blocks_k == 1:
            return 0
        return self.batch * self.blocks_k * self.rows() * self.columns()


def choose_tiles(m: Int, n: Int, k: Int, batch: Int, processors: Int) -> Tiles:
    """Chooses tiles, and the number of parts, for the least time by a
    simple model. Expects `m >= n`.

    A processor has registers for two blocks of 128 threads, and one then
    computes while the other waits for memory. Blocks run in rounds of
    `2 * processors`, and a last round with few of them takes as long as a full
    one.
    """
    var tc = 1
    while tc < 16 and RN * tc < n:
        tc *= 2
    var bn = _ceildiv(n, RN * tc)
    var best = Tiles(8, tc, _ceildiv(m, RM * 8), bn, 1, k, batch)
    var least = 0
    for tr in [32, 16, 8]:
        if tr * tc > 128 or 8 * _slice(tc) * (RM * tr + RN * tc) > SHARED_BYTES:
            continue
        var bm = _ceildiv(m, RM * tr)
        for bk in range(1, max(1, k // 128) + 1):
            var bytes = 4 * batch * bm * RM * tr * bn * RN * tc * bk
            if bk > 1 and (bk > 1024 or bytes > PART_BYTES):
                break
            var chunk = _ceildiv(_ceildiv(k, bk), KS) * KS
            var blocks = batch * bm * bn * _ceildiv(k, chunk)
            # A block's start and end cost it as much as some more terms.
            # Smaller blocks share a processor with more of them, but it
            # runs 32 threads at a time, of one block.
            var slots = 2 * processors * (128 // max(tr * tc, 32))
            var cost = _ceildiv(blocks, slots) * (chunk + START_TERMS)
            if bk > 1:
                cost += START_TERMS  # for adding the parts
            if least == 0 or cost < least:
                least = cost
                best = Tiles(tr, tc, bm, bn, _ceildiv(k, chunk), chunk, batch)
    return best^


def _slice(tc: Int) -> Int:
    """The terms in a slice of a tile of `8 tc` columns."""
    return min(KS, 4 * tc)


def _ceildiv(a: Int, b: Int) -> Int:
    return (a + b - 1) // b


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


def contraction_ptx(t: Tiles, a_type: DT, b_type: DT) -> String:
    """The kernel `contract` for tiles of this shape and operands stored in
    these types, and `add_parts` if the terms are divided.

    `contract` takes the addresses of the output (or of the parts), A, B,
    and the tables ci, cj, ai, ak, bk, bj, and those of each contraction's
    offsets in C, A, and B; then m, n, k, the terms in a part, and the
    blocks along m, n, and k."""
    var tm = RM * t.tr
    var tn = RN * t.tc
    var threads = t.threads()
    var rows = tm // threads  # of A, that each thread copies
    var step = threads // tn  # each thread copies every step-th term of B
    var split = t.blocks_k > 1
    var terms = t.slice()
    var s = String(
        ".version 7.0\n.target sm_60\n.address_size 64\n.visible .entry"
        " contract("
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
    s += String(t".shared .align 16 .b8 sa[{8 * tm * terms}];\n")
    s += String(t".shared .align 16 .b8 sb[{8 * tn * terms}];\n")
    s += ".reg .f32 %c<128>, %va<256>, %vb<64>, %x<16>, %y<8>, %zero;\n"
    s += ".reg .u32 %r<64>, %ra<16>, %w<64>; .reg .pred %p<64>, %q<8>;\n"
    s += ".reg .u64 %d<64>; .reg .b16 %h;\nmov.f32 %zero, 0f00000000;\n"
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
        var size = 4 if i == 0 else (a_type if i == 1 else b_type).itemsize()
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
            f += String(
                t"add.u32 %w0, %r26, %r24; add.u32 %w0, %w0, {i * step};"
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
        for i in range(terms):
            for r in range(rows):
                f += String(
                    t"st.shared.f32 [%d10+{4 * (i * tm + r * threads)}],"
                    t" %va{i * rows + r};\n"
                )
        for i in range(terms // step):
            f += String(t"st.shared.f32 [%d11+{4 * i * threads}], %vb{i};\n")
        f += "add.u64 %d10, %d10, %d16; add.u64 %d11, %d11, %d17;\n"
        f += "sub.u64 %d12, %d12, %d16; sub.u64 %d13, %d13, %d17;\n"
        f += "neg.s64 %d16, %d16; neg.s64 %d17, %d17;\n"
        f += String(t"add.u32 %r26, %r26, {terms};\n")
        return f^

    s += String(
        t"mov.u64 %d16, {4 * tm * terms}; mov.u64 %d17, {4 * tn * terms};\n"
        t"add.u64 %d12, %d12, %d16; add.u64 %d13, %d13, %d17;\n"
    )
    s += "mov.u32 %r26, %r17;\n" + fetch() + "loop:\n" + store()
    # r26: the slice after the one just stored.
    s += "setp.ge.u32 %p0, %r26, %r18;\n@%p0 bra fetched;\n"
    s += fetch() + "fetched:\nbar.sync 0;\n"
    for i in range(terms):
        for q in range(0, RM, 4):
            s += String(
                t"ld.shared.v4.f32 {{%x{q}, %x{q + 1}, %x{q + 2}, %x{q + 3}}},"
                t" [%d12+{4 * (i * tm + q)}];\n"
            )
        for q in range(0, RN, 4):
            s += String(
                t"ld.shared.v4.f32 {{%y{q}, %y{q + 1}, %y{q + 2}, %y{q + 3}}},"
                t" [%d13+{4 * (i * tn + q)}];\n"
            )
        for r in range(RM):
            for c in range(RN):
                var at = r * RN + c
                s += String(t"fma.rn.f32 %c{at}, %x{r}, %y{c}, %c{at};\n")
    s += "@!%p0 bra loop;\n"

    # r27, r28: the thread's first row and column of C.
    s += String(
        t"mul.lo.u32 %r27, %r2, {RM}; add.u32 %r27, %r27, %r15;\n"
        t"mul.lo.u32 %r28, %r1, {RN}; add.u32 %r28, %r28, %r16;\n"
    )
    if split:
        s += String(
            t"mul.lo.u32 %r29, %r13, {tm}; mul.lo.u32 %r30, %r14, {tn};\n"
            t"mad.lo.u32 %r31, %r8, %r29, %r27; mad.lo.u32 %r31, %r31, %r30,"
            t" %r28;\nmul.wide.u32 %d30, %r31, 4; add.u64 %d30, %d30, %d0;\n"
            t"mul.wide.u32 %d31, %r30, 4;\n"
        )
        for r in range(RM):
            for c in range(RN):
                s += String(t"st.global.f32 [%d30+{4 * c}], %c{r * RN + c};\n")
            s += "add.u64 %d30, %d30, %d31;\n"
    else:
        for c in range(RN):
            s += String(
                t"add.u32 %w8, %r28, {c}; setp.lt.u32 %q{c}, %w8, %r10;"
                t" min.u32 %w8, %w8, %r20; mul.wide.u32 %d30, %w8, 4; add.u64"
                t" %d30, %d30, %d4; ld.global.u32 %w{16 + c}, [%d30];\n"
            )
        for r in range(RM):
            s += String(
                t"add.u32 %w8, %r27, {r}; setp.ge.u32 %p2, %w8, %r9;\n@%p2"
                t" bra done;\nmul.wide.u32 %d30, %w8, 4; add.u64 %d30, %d30,"
                t" %d3; ld.global.u32 %w9, [%d30];\n"
            )
            for c in range(RN):
                s += String(
                    t"add.u32 %w10, %w9, %w{16 + c}; mul.wide.s32 %d31,"
                    t" %w10, 4; add.u64 %d31, %d31, %d0;\n@%q{c}"
                    t" st.global.f32 [%d31], %c{r * RN + c};\n"
                )
    s += "done: ret;\n}\n"
    if split:
        s += _add_parts_ptx()
    return s^


def _add_parts_ptx() -> String:
    """`add_parts(parts, c, ci, cj, cb, m, n, rows, columns, count,
    batch)`: one thread per element of C adds its partial sums."""
    var s = String(".visible .entry add_parts(")
    for i in range(11):
        s += String(t"{', ' if i > 0 else ''}.param .u64 p{i}")
    s += ") {\n.reg .u64 %d<16>; .reg .u32 %r<32>; .reg .f32 %f<2>;"
    s += " .reg .pred %p<2>;\n"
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
        + "mul.wide.s32 %d8, %r21, 4; add.u64 %d8, %d8, %d1;"
        " st.global.f32 [%d8], %f0;\ndone: ret;\n}\n"
    )
