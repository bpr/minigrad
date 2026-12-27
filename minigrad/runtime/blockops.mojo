"""Typed SIMD loops over one block of elements
(`minigrad.runtime.blockops`).

The CPU executor evaluates a kernel one block (at most `BLOCK` elements)
at a time: each instruction of the kernel is one call here that reads its
operand blocks and writes its result block. Blocks stay in the L1 cache
between instructions, so a fused expression never touches a full-size
temporary.

Functions here are generic over the element type and dispatched on the
runtime `DT` by the `*_block` entry points. Loops process whole SIMD
vectors and may read or write up to one vector past `n` elements: callers
give every block that much room (buffers are padded, temporaries are
`BLOCK` elements plus padding). The exceptions, which touch exactly `n`
elements, are the integer division loops and the `store_*`/`accumulate_*`
functions that write the kernel's output.
"""

from std.math import exp, log, sin, sqrt, trunc
from std.memory import bitcast, unsafe_memcpy
from std.sys import simd_width_of
from std.utils.numerics import min_finite

from minigrad.dtype import DT
from minigrad.graph import (
    BytePtr,
    OP_ADD,
    OP_AND,
    OP_CMPEQ,
    OP_CMPLT,
    OP_CMPNE,
    OP_DIV,
    OP_EXP,
    OP_LOG,
    OP_MAX,
    OP_MOD,
    OP_MUL,
    OP_NEG,
    OP_OR,
    OP_POW,
    OP_RECIP,
    OP_SIN,
    OP_SQRT,
    OP_SUB,
    OP_TRUNC,
    OP_XOR,
    REDUCE_MAX,
    REDUCE_SUM,
)

comptime BLOCK = 256
"""Elements per block. A multiple of every SIMD width."""

comptime MASKED = -(1 << 62)
"""The entry of an offset table for an element that reads as zero.
Offsets themselves can be negative (a flipped view walks backward), so
the marker is a value no offset takes."""

comptime PAD_BYTES = 64
"""Bytes readable and writable past the end of every block and buffer:
one SIMD vector of any element type."""


def mojo_dtype(code: Int) -> DType:
    """The Mojo `DType` that stores elements of the `DT` with this code.
    `bool` is stored as `uint8` holding 0 or 1.

    Args:
        code: `DT.code`, from 0 to `DT.COUNT - 1`.

    Returns:
        The type of one element in memory.
    """
    match code:
        case 0 | 2:
            return .uint8
        case 1:
            return .int8
        case 3:
            return .int16
        case 4:
            return .uint16
        case 5:
            return .int32
        case 6:
            return .uint32
        case 7:
            return .int64
        case 8:
            return .uint64
        case 9:
            return .float16
        case 10:
            return .bfloat16
        case 11:
            return .float32
        case _:
            return .float64


# ---- unary


def _unary[dt: DType](op: Int, a: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: the caller gives blocks of `n` elements, and each has room for
    # one more vector (`PAD_BYTES`), so whole vectors stay inside them.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var i = 0
    if op == OP_NEG:
        while i < n:
            po.unsafe_store(i, -pa.unsafe_load[width=W, alignment=1](i))
            i += W
        return
    comptime if dt.is_floating_point():
        match op:
            case == OP_EXP:
                while i < n:
                    po.unsafe_store(
                        i, exp(pa.unsafe_load[width=W, alignment=1](i))
                    )
                    i += W
            case == OP_LOG:
                while i < n:
                    po.unsafe_store(
                        i, log(pa.unsafe_load[width=W, alignment=1](i))
                    )
                    i += W
            case == OP_SIN:
                while i < n:
                    po.unsafe_store(
                        i, sin(pa.unsafe_load[width=W, alignment=1](i))
                    )
                    i += W
            case == OP_SQRT:
                while i < n:
                    po.unsafe_store(
                        i, sqrt(pa.unsafe_load[width=W, alignment=1](i))
                    )
                    i += W
            case == OP_RECIP:
                var one = SIMD[dt, W](1)
                while i < n:
                    po.unsafe_store(
                        i, one / pa.unsafe_load[width=W, alignment=1](i)
                    )
                    i += W
            case == OP_TRUNC:
                while i < n:
                    po.unsafe_store(
                        i, trunc(pa.unsafe_load[width=W, alignment=1](i))
                    )
                    i += W
            case _:
                pass


def unary_block(dt: DT, op: Int, a: BytePtr, o: BytePtr, n: Int):
    """Writes `op(a[i])` to `o[i]` for a block of `n` elements of `dt`.

    Args:
        dt: The element type, not `bool`.
        op: The operation, such as `OP_NEG`. Those other than `OP_NEG` write
            nothing for integers.
        a: The operand.
        o: The result.
        n: The number of elements. Up to one vector more is read and
            written.
    """
    comptime for c in range(1, DT.COUNT):
        if dt.code == c:
            _unary[mojo_dtype(c)](op, a, o, n)
            return


# ---- binary


def _binary[dt: DType](op: Int, a: BytePtr, b: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: the caller gives blocks of `n` elements, and each has room for
    # one more vector (`PAD_BYTES`), so whole vectors stay inside them. The
    # scalar loops, for integer division, touch only the `n`.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var pb = b.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var i = 0
    match op:
        case == OP_ADD:
            while i < n:
                po.unsafe_store(
                    i,
                    pa.unsafe_load[width=W, alignment=1](i)
                    + pb.unsafe_load[width=W, alignment=1](i),
                )
                i += W
        case == OP_SUB:
            while i < n:
                po.unsafe_store(
                    i,
                    pa.unsafe_load[width=W, alignment=1](i)
                    - pb.unsafe_load[width=W, alignment=1](i),
                )
                i += W
        case == OP_MUL:
            while i < n:
                po.unsafe_store(
                    i,
                    pa.unsafe_load[width=W, alignment=1](i)
                    * pb.unsafe_load[width=W, alignment=1](i),
                )
                i += W
        case == OP_MAX:
            while i < n:
                po.unsafe_store(
                    i,
                    max(
                        pa.unsafe_load[width=W, alignment=1](i),
                        pb.unsafe_load[width=W, alignment=1](i),
                    ),
                )
                i += W
        case == OP_DIV:
            comptime if dt.is_floating_point():
                while i < n:
                    po.unsafe_store(
                        i,
                        pa.unsafe_load[width=W, alignment=1](i)
                        / pb.unsafe_load[width=W, alignment=1](i),
                    )
                    i += W
            else:
                # Truncating division, as in C; x / 0 is 0. Exactly n
                # elements: a stray lane must not divide by zero.
                while i < n:
                    var d = pb.unsafe_offset(i)[]
                    var x = pa.unsafe_offset(i)[]
                    if d == 0:
                        po.unsafe_offset(i)[] = 0
                    else:
                        var q = x // d
                        if (x % d != 0) and ((x < 0) != (d < 0)):
                            q += 1
                        po.unsafe_offset(i)[] = q
                    i += 1
        case == OP_MOD:
            comptime if dt.is_floating_point():
                while i < n:
                    var x = pa.unsafe_load[width=W, alignment=1](i)
                    var d = pb.unsafe_load[width=W, alignment=1](i)
                    po.unsafe_store(i, x - trunc(x / d) * d)
                    i += W
            else:
                # The remainder of truncating division, as in C; x % 0 is 0.
                while i < n:
                    var d = pb.unsafe_offset(i)[]
                    var x = pa.unsafe_offset(i)[]
                    if d == 0:
                        po.unsafe_offset(i)[] = 0
                    else:
                        var q = x // d
                        if (x % d != 0) and ((x < 0) != (d < 0)):
                            q += 1
                        po.unsafe_offset(i)[] = x - q * d
                    i += 1
        case == OP_POW:
            comptime if dt.is_floating_point():
                while i < n:
                    po.unsafe_store(
                        i,
                        pa.unsafe_load[width=W, alignment=1](i)
                        ** pb.unsafe_load[width=W, alignment=1](i),
                    )
                    i += W
        case _:
            comptime if dt.is_integral():
                match op:
                    case == OP_AND:
                        while i < n:
                            po.unsafe_store(
                                i,
                                pa.unsafe_load[width=W, alignment=1](i)
                                & pb.unsafe_load[width=W, alignment=1](i),
                            )
                            i += W
                    case == OP_OR:
                        while i < n:
                            po.unsafe_store(
                                i,
                                pa.unsafe_load[width=W, alignment=1](i)
                                | pb.unsafe_load[width=W, alignment=1](i),
                            )
                            i += W
                    case == OP_XOR:
                        while i < n:
                            po.unsafe_store(
                                i,
                                pa.unsafe_load[width=W, alignment=1](i)
                                ^ pb.unsafe_load[width=W, alignment=1](i),
                            )
                            i += W
                    case _:
                        pass


def binary_block(dt: DT, op: Int, a: BytePtr, b: BytePtr, o: BytePtr, n: Int):
    """Writes `op(a[i], b[i])` to `o[i]` for a block of `n` elements of
    `dt`. Comparisons are `compare_block`.

    Integer division truncates toward zero; dividing by zero gives 0, and so
    does the remainder.

    Args:
        dt: The element type.
        op: The operation, such as `OP_ADD`. `OP_POW` is for floats only,
            and `OP_AND`, `OP_OR`, and `OP_XOR` for integers only: they
            write nothing for other types.
        a: The first operand.
        b: The second operand.
        o: The result.
        n: The number of elements. Up to one vector more is read and
            written, except when dividing integers.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _binary[mojo_dtype(c)](op, a, b, o, n)
            return


def _compare[dt: DType](op: Int, a: BytePtr, b: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: the caller gives blocks of `n` elements, and each has room for
    # one more vector (`PAD_BYTES`), so whole vectors stay inside them.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var pb = b.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[UInt8]()
    var t = SIMD[.uint8, W](1)
    var f = SIMD[.uint8, W](0)
    var i = 0
    match op:
        case == OP_CMPLT:
            while i < n:
                var m = pa.unsafe_load[width=W, alignment=1](i).lt(
                    pb.unsafe_load[width=W, alignment=1](i)
                )
                po.unsafe_store(i, m.select(t, f))
                i += W
        case == OP_CMPNE:
            while i < n:
                var m = pa.unsafe_load[width=W, alignment=1](i).ne(
                    pb.unsafe_load[width=W, alignment=1](i)
                )
                po.unsafe_store(i, m.select(t, f))
                i += W
        case _:
            while i < n:
                var m = pa.unsafe_load[width=W, alignment=1](i).eq(
                    pb.unsafe_load[width=W, alignment=1](i)
                )
                po.unsafe_store(i, m.select(t, f))
                i += W


def compare_block(dt: DT, op: Int, a: BytePtr, b: BytePtr, o: BytePtr, n: Int):
    """Writes the boolean `op(a[i], b[i])` to the byte `o[i]`, where the
    operands are blocks of `n` elements of `dt`.

    Args:
        dt: The type of the operands.
        op: `OP_CMPLT`, `OP_CMPNE`, or `OP_CMPEQ`.
        a: The first operand.
        b: The second operand.
        o: The result, a byte of 0 or 1 per element.
        n: The number of elements. Up to one vector more is read and
            written.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _compare[mojo_dtype(c)](op, a, b, o, n)
            return


# ---- where and cast


def _where[dt: DType](c: BytePtr, a: BytePtr, b: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: the caller gives blocks of `n` elements, and each has room for
    # one more vector (`PAD_BYTES`), so whole vectors stay inside them.
    var pc = c.unsafe_bitcast[UInt8]()
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var pb = b.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var zero = SIMD[.uint8, W](0)
    var i = 0
    while i < n:
        var m = pc.unsafe_load[width=W, alignment=1](i).ne(zero)
        po.unsafe_store(
            i,
            m.select(
                pa.unsafe_load[width=W, alignment=1](i),
                pb.unsafe_load[width=W, alignment=1](i),
            ),
        )
        i += W


def where_block(dt: DT, c: BytePtr, a: BytePtr, b: BytePtr, o: BytePtr, n: Int):
    """Writes `a[i] if c[i] else b[i]` to `o[i]`; `c` is a block of
    bytes, the others blocks of `n` elements of `dt`.

    Args:
        dt: The type of `a`, `b`, and `o`.
        c: The condition: a byte per element, zero for false.
        a: The values where it holds.
        b: The values where it does not.
        o: The result.
        n: The number of elements. Up to one vector more is read and
            written.
    """
    comptime for k in range(DT.COUNT):
        if dt.code == k:
            _where[mojo_dtype(k)](c, a, b, o, n)
            return


def _cast[src: DType, dst: DType](a: BytePtr, o: BytePtr, n: Int):
    comptime W = min(simd_width_of[src](), simd_width_of[dst]())
    # SAFETY: the caller gives blocks of `n` elements, and each has room for
    # one more vector (`PAD_BYTES`), so whole vectors stay inside them.
    var pa = a.unsafe_bitcast[Scalar[src]]()
    var po = o.unsafe_bitcast[Scalar[dst]]()
    var i = 0
    while i < n:
        po.unsafe_store(i, pa.unsafe_load[width=W, alignment=1](i).cast[dst]())
        i += W


def _to_bool[src: DType](a: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[src]()
    # SAFETY: the caller gives blocks of `n` elements, and each has room for
    # one more vector (`PAD_BYTES`), so whole vectors stay inside them.
    var pa = a.unsafe_bitcast[Scalar[src]]()
    var po = o.unsafe_bitcast[UInt8]()
    var zero = SIMD[src, W](0)
    var t = SIMD[.uint8, W](1)
    var f = SIMD[.uint8, W](0)
    var i = 0
    while i < n:
        var m = pa.unsafe_load[width=W, alignment=1](i).ne(zero)
        po.unsafe_store(i, m.select(t, f))
        i += W


def _cast_from[src: DType](dst: DT, a: BytePtr, o: BytePtr, n: Int):
    if dst.code == 0:
        _to_bool[src](a, o, n)
        return
    comptime for c in range(1, DT.COUNT):
        if dst.code == c:
            _cast[src, mojo_dtype(c)](a, o, n)
            return


def cast_block(src: DT, dst: DT, a: BytePtr, o: BytePtr, n: Int):
    """Converts a block of `n` elements of `src` at `a` to `dst` at `o`.
    Float to integer truncates; anything to `bool` tests for nonzero.

    Args:
        src: The type to convert from.
        dst: The type to convert to.
        a: The elements to convert.
        o: The result.
        n: The number of elements. Up to one vector more is read and
            written.
    """
    comptime for c in range(DT.COUNT):
        if src.code == c:
            _cast_from[mojo_dtype(c)](dst, a, o, n)
            return


# ---- loads


def _fill[dt: DType](o: BytePtr, bits: Int, is_float: Bool, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: the caller gives a block of `n` elements with room for one more
    # vector (`PAD_BYTES`), so whole vectors stay inside it.
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var v: Scalar[dt]
    comptime if dt.is_floating_point():
        v = Scalar[dt](_bits_to_f64(bits))
    else:
        v = Scalar[dt](bits)
    var vec = SIMD[dt, W](v)
    var i = 0
    while i < n:
        po.unsafe_store(i, vec)
        i += W


def _bits_to_f64(bits: Int) -> Float64:
    return bitcast[.float64](Int64(bits))


def fill_block(dt: DT, o: BytePtr, bits: Int, n: Int):
    """Fills a block of `n` elements of `dt` with a constant given as a
    `CONST` node argument (float bits, or an integer value).

    Args:
        dt: The element type.
        o: The block to fill.
        bits: The constant: the bits of a `float64` if `dt` is a float, else
            the value.
        n: The number of elements. Up to one vector more is written.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _fill[mojo_dtype(c)](o, bits, dt.is_float(), n)
            return


def _splat[dt: DType](a: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: there is an element at `a`, and the caller gives a block of `n`
    # elements at `o` with room for one more vector (`PAD_BYTES`).
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var vec = SIMD[dt, W](a.unsafe_bitcast[Scalar[dt]]()[])
    var i = 0
    while i < n:
        po.unsafe_store(i, vec)
        i += W


def splat_block(dt: DT, a: BytePtr, o: BytePtr, n: Int):
    """Fills a block of `n` elements of `dt` with the element at `a`.

    Args:
        dt: The element type.
        a: The one element to read.
        o: The block to fill.
        n: The number of elements. Up to one vector more is written.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _splat[mojo_dtype(c)](a, o, n)
            return


def _gather[dt: DType](a: BytePtr, stride: Int, o: BytePtr, n: Int):
    # SAFETY: the caller gives a block of `n` elements at `o`, and the `n`
    # elements read are inside the buffer that `a` points into.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    for i in range(n):
        po.unsafe_offset(i)[] = pa.unsafe_offset(i * stride)[]


def gather_block(dt: DT, a: BytePtr, stride: Int, o: BytePtr, n: Int):
    """Copies `n` elements of `dt`, `stride` elements apart starting at
    `a`, to the block `o`. Touches exactly `n` elements.

    Args:
        dt: The element type.
        a: The first element to read.
        stride: The elements from one that is read to the next; it may be
            negative.
        o: The block to fill.
        n: The number of elements.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _gather[mojo_dtype(c)](a, stride, o, n)
            return


def _gather_table[
    dt: DType
](
    a: BytePtr,
    table: Pointer[Int, MutUnsafeUntrackedOrigin],
    o: BytePtr,
    n: Int,
):
    # SAFETY: `table` has `n` offsets, those that are not `MASKED` lead to
    # elements of the buffer that `a` belongs to, and `o` has `n` elements.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    for i in range(n):
        var t = table.unsafe_offset(i)[]
        if t != MASKED:
            po.unsafe_offset(i)[] = pa.unsafe_offset(t)[]
        else:
            po.unsafe_offset(i)[] = 0


def gather_table_block(
    dt: DT,
    a: BytePtr,
    table: Pointer[Int, MutUnsafeUntrackedOrigin],
    o: BytePtr,
    n: Int,
):
    """Copies the elements of `dt` at offsets `table[0..n]` from `a` to
    the block `o`; an offset of `MASKED` reads as zero. Touches exactly
    `n` elements.

    Args:
        dt: The element type.
        a: The element that offset 0 reads.
        table: The `n` offsets, in elements.
        o: The block to fill.
        n: The number of elements.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _gather_table[mojo_dtype(c)](a, table, o, n)
            return


def index_element(dt: DT, p: BytePtr, i: Int) -> Int:
    """Reads one of a block of indices.

    Args:
        dt: The type of the indices: `int32` or `int64`.
        p: The block.
        i: The position in the block.

    Returns:
        The index there.
    """
    # SAFETY: the caller gives a block of `dt` with an element at `i`.
    if dt == DT.int32:
        return Int(p.unsafe_bitcast[Int32]().unsafe_offset(i)[])
    return Int(p.unsafe_bitcast[Int64]().unsafe_offset(i)[])


def _gather_indexed[
    dt: DType, index_dt: DType
](
    a: BytePtr,
    stride: Int,
    index: BytePtr,
    scale: Int,
    limit: Int,
    o: BytePtr,
    n: Int,
) -> Int:
    # SAFETY: `index` and `o` have `n` elements, and every index that passes
    # the test leads to an element of the buffer that `a` belongs to.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var pi = index.unsafe_bitcast[Scalar[index_dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var bad = -1
    for i in range(n):
        var at = Int(pi.unsafe_offset(i)[])
        if at >= 0 and at < limit:
            po.unsafe_offset(i)[] = pa.unsafe_offset(i * stride + at * scale)[]
        else:
            po.unsafe_offset(i)[] = 0
            if bad < 0:
                bad = i
    return bad


def gather_indexed_block(
    dt: DT,
    index_dt: DT,
    a: BytePtr,
    stride: Int,
    index: BytePtr,
    scale: Int,
    limit: Int,
    o: BytePtr,
    n: Int,
) -> Int:
    """Copies elements at computed positions to a block:
    `o[i] = a[i * stride + index[i] * scale]`, and zero where `index[i]`
    is not in `[0, limit)`. Touches exactly `n` elements.

    Args:
        dt: The type of the elements.
        index_dt: The type of the indices: `int32` or `int64`.
        a: The element that position 0 with index 0 reads.
        stride: Elements per step of the position.
        index: The block of indices.
        scale: Elements per step of the index.
        limit: The number of indices there are.
        o: The block to fill.
        n: The number of elements.

    Returns:
        The first position whose index is out of range, or -1.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            if index_dt == DT.int32:
                return _gather_indexed[mojo_dtype(c), .int32](
                    a, stride, index, scale, limit, o, n
                )
            return _gather_indexed[mojo_dtype(c), .int64](
                a, stride, index, scale, limit, o, n
            )
    return -1


# ---- output


def _scatter[
    dt: DType, index_dt: DType
](
    a: BytePtr,
    index: BytePtr,
    scale: Int,
    limit: Int,
    o: BytePtr,
    stride: Int,
    n: Int,
) -> Int:
    # SAFETY: `a` and `index` have `n` elements, and every index that passes
    # the test leads to an element of the output that `o` belongs to.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var pi = index.unsafe_bitcast[Scalar[index_dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var bad = -1
    for i in range(n):
        var at = Int(pi.unsafe_offset(i)[])
        if at >= 0 and at < limit:
            po.unsafe_offset(i * stride + at * scale)[] += pa.unsafe_offset(i)[]
        elif bad < 0:
            bad = i
    return bad


def scatter_block(
    dt: DT,
    index_dt: DT,
    a: BytePtr,
    index: BytePtr,
    scale: Int,
    limit: Int,
    o: BytePtr,
    stride: Int,
    n: Int,
) -> Int:
    """Adds a block to the output at computed positions, in order:
    `o[i * stride + index[i] * scale] += a[i]`, skipping an `index[i]`
    that is not in `[0, limit)`.

    Args:
        dt: The type of the elements.
        index_dt: The type of the indices: `int32` or `int64`.
        a: The block to add.
        index: The block of indices.
        scale: Output elements per step of the index.
        limit: The number of indices there are.
        o: The output element for position 0 with index 0.
        stride: Output elements per step of the position.
        n: The number of elements.

    Returns:
        The first position whose index is out of range, or -1.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            if index_dt == DT.int32:
                return _scatter[mojo_dtype(c), .int32](
                    a, index, scale, limit, o, stride, n
                )
            return _scatter[mojo_dtype(c), .int64](
                a, index, scale, limit, o, stride, n
            )
    return -1


def _accumulate[dt: DType](rop: Int, a: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: `a` and `o` have `n` elements, and only whole vectors inside
    # them are used.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var i = 0
    if rop == REDUCE_SUM:
        while i + W <= n:
            po.unsafe_store(
                i,
                po.unsafe_load[width=W, alignment=1](i)
                + pa.unsafe_load[width=W, alignment=1](i),
            )
            i += W
        while i < n:
            po.unsafe_offset(i)[] += pa.unsafe_offset(i)[]
            i += 1
    else:
        while i + W <= n:
            po.unsafe_store(
                i,
                max(
                    po.unsafe_load[width=W, alignment=1](i),
                    pa.unsafe_load[width=W, alignment=1](i),
                ),
            )
            i += W
        while i < n:
            po.unsafe_offset(i)[] = max(
                po.unsafe_offset(i)[], pa.unsafe_offset(i)[]
            )
            i += 1


def accumulate_block(dt: DT, rop: Int, a: BytePtr, o: BytePtr, n: Int):
    """Combines a block into the output: `o[i] = rop(o[i], a[i])` for
    exactly `n` elements of `dt`.

    Args:
        dt: The element type.
        rop: `REDUCE_SUM` or `REDUCE_MAX`.
        a: The block.
        o: The results so far, which it updates.
        n: The number of elements.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _accumulate[mojo_dtype(c)](rop, a, o, n)
            return


def _add_compensated[dt: DType](a: BytePtr, o: BytePtr, carry: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: `a`, `o`, and `carry` have `n` elements, and only whole vectors
    # inside them are used.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var pc = carry.unsafe_bitcast[Scalar[dt]]()
    var i = 0
    while i + W <= n:
        var sum = po.unsafe_load[width=W, alignment=1](i)
        var term = pa.unsafe_load[width=W, alignment=1](i) - pc.unsafe_load[
            width=W, alignment=1
        ](i)
        var next = sum + term
        var lost = (next - sum) - term
        # It is NaN once the sum is infinite, which the sum should stay.
        pc.unsafe_store(i, lost.eq(lost).select(lost, SIMD[dt, W](0)))
        po.unsafe_store(i, next)
        i += W
    while i < n:
        var term = pa.unsafe_offset(i)[] - pc.unsafe_offset(i)[]
        var next = po.unsafe_offset(i)[] + term
        var lost = (next - po.unsafe_offset(i)[]) - term
        pc.unsafe_offset(i)[] = lost if lost == lost else Scalar[dt](0)
        po.unsafe_offset(i)[] = next
        i += 1


def add_compensated_block(
    dt: DT, a: BytePtr, o: BytePtr, carry: BytePtr, n: Int
):
    """Adds a block to the output, `o[i] += a[i]` for exactly `n` elements
    of the float type `dt`, by Kahan's method: `carry[i]`, at first 0,
    keeps what rounding added to `o[i]`, and the next term makes up for
    it.

    Args:
        dt: The element type, a float.
        a: The terms.
        o: The sums so far.
        carry: What rounding has added to each sum.
        n: The number of elements.
    """
    comptime for c in range(DT.COUNT):
        comptime if mojo_dtype(c).is_floating_point():
            if dt.code == c:
                _add_compensated[mojo_dtype(c)](a, o, carry, n)
                return


def _reduce_into[dt: DType](rop: Int, a: BytePtr, o: BytePtr, n: Int):
    comptime W = simd_width_of[dt]()
    # SAFETY: `a` has `n` elements, of which only whole vectors are used, and
    # `o` has one.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var i = 0
    var acc = po[]
    if rop == REDUCE_SUM:
        var vacc = SIMD[dt, W](0)
        while i + W <= n:
            vacc += pa.unsafe_load[width=W, alignment=1](i)
            i += W
        acc += vacc.reduce_add()
        while i < n:
            acc += pa.unsafe_offset(i)[]
            i += 1
    else:
        if n >= W:
            var vacc = pa.unsafe_load[width=W, alignment=1](0)
            i = W
            while i + W <= n:
                vacc = max(vacc, pa.unsafe_load[width=W, alignment=1](i))
                i += W
            acc = max(acc, vacc.reduce_max())
        while i < n:
            acc = max(acc, pa.unsafe_offset(i)[])
            i += 1
    po[] = acc


def reduce_into_block(dt: DT, rop: Int, a: BytePtr, o: BytePtr, n: Int):
    """Reduces a block into one output element:
    `o[0] = rop(o[0], a[0], ..., a[n-1])`, elements of `dt`.

    A sum adds the elements in the order of SIMD lanes, not one after the
    other. Touches exactly `n` elements of `a`.

    Args:
        dt: The element type.
        rop: `REDUCE_SUM` or `REDUCE_MAX`.
        a: The block.
        o: The result so far, which it updates.
        n: The number of elements in the block.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _reduce_into[mojo_dtype(c)](rop, a, o, n)
            return


def _segment_reduce[
    dt: DType
](rop: Int, a: BytePtr, group: Int, o: BytePtr, groups: Int):
    # SAFETY: `a` has `groups * group` elements, and `o` has `groups`.
    var pa = a.unsafe_bitcast[Scalar[dt]]()
    var po = o.unsafe_bitcast[Scalar[dt]]()
    if rop == REDUCE_SUM:
        for q in range(groups):
            var acc = po.unsafe_offset(q)[]
            var row = pa.unsafe_offset(q * group)
            for r in range(group):
                acc += row.unsafe_offset(r)[]
            po.unsafe_offset(q)[] = acc
    else:
        for q in range(groups):
            var acc = po.unsafe_offset(q)[]
            var row = pa.unsafe_offset(q * group)
            for r in range(group):
                acc = max(acc, row.unsafe_offset(r)[])
            po.unsafe_offset(q)[] = acc


def segment_reduce_block(
    dt: DT, rop: Int, a: BytePtr, group: Int, o: BytePtr, groups: Int
):
    """Reduces consecutive runs of a block into the output:
    `o[q] = rop(o[q], a[q * group], ..., a[q * group + group - 1])` for
    `groups` output elements of `dt`.

    Args:
        dt: The element type.
        rop: `REDUCE_SUM` or `REDUCE_MAX`.
        a: The block, of `groups * group` elements.
        group: The elements in each run.
        o: The results so far, which it updates.
        groups: The number of runs.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _segment_reduce[mojo_dtype(c)](rop, a, group, o, groups)
            return


def _fill_identity[dt: DType](rop: Int, o: BytePtr, n: Int):
    # SAFETY: the caller gives `n` elements at `o`.
    var po = o.unsafe_bitcast[Scalar[dt]]()
    var v = Scalar[dt](0)
    if rop == REDUCE_MAX:
        comptime if dt.is_floating_point():
            v = Scalar[dt](-1.0) / Scalar[dt](0.0)
        else:
            v = min_finite[dt]()
    for i in range(n):
        po.unsafe_offset(i)[] = v


def fill_identity(dt: DT, rop: Int, o: BytePtr, n: Int):
    """Sets `n` output elements of `dt` to the identity of `rop`: 0 for
    a sum, the least value for a max.

    Args:
        dt: The element type.
        rop: `REDUCE_SUM` or `REDUCE_MAX`.
        o: The first element to set.
        n: The number of elements, all that it touches.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            _fill_identity[mojo_dtype(c)](rop, o, n)
            return


def copy_block(dt: DT, a: BytePtr, o: BytePtr, n: Int):
    """Copies exactly `n` elements of `dt` from `a` to `o`.

    Args:
        dt: The element type.
        a: The elements to copy.
        o: Where to; it must not overlap `a`.
        n: The number of elements.
    """
    # SAFETY: the caller gives `n` elements at both addresses: a block or part
    # of an input, and a place in the output, which is a buffer of its own.
    unsafe_memcpy(dest=o, src=a, count=n * dt.itemsize())
