"""The kernels generated for the GPU, checked against the CPU's results
and, for `exp`, `log`, `sin`, and `pow`, against the C library's. Without
a GPU nothing runs."""

from std.ffi import external_call
from std.math import isnan, nan
from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import (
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
    OP_OR,
    OP_RECIP,
    OP_SIN,
    OP_SQRT,
    OP_SUB,
    OP_TRUNC,
    OP_XOR,
    graph,
)
from minigrad.jit import MiniJit
from minigrad.nn import Embedding, SGD
from minigrad.runtime.cuda import cuda
from minigrad.runtime.dense import DenseProduct, dense_product
from minigrad.runtime.gpu import _COMPILED
from minigrad.runtime.kernel import runtime
from minigrad.tensor import Tensor, set_float32_matmul_precision
from helpers import deep_step


def _has_gpu() -> Bool:
    try:
        _ = cuda()
        return True
    except e:
        print("skipped:", e)
        return False


def _epsilon(dt: DT) -> Float64:
    if dt == DT.float16:
        return 9.765625e-4
    if dt == DT.bfloat16:
        return 7.8125e-3
    return 1.1920928955078125e-07 if dt == DT.float32 else 2.220446049250313e-16


def _tiny(dt: DT) -> Float64:
    """The least normal number: below it, results may be flushed."""
    if dt == DT.float16:
        return 6.103515625e-05
    return 2.2250738585072014e-308 if dt == DT.float64 else 1.1754943508e-38


def _check(got: Tensor, want: Tensor, what: String, ulps: Float64 = 0) raises:
    """Checks that a GPU tensor equals a CPU one: to the bit for integers,
    within `ulps` for floats, where any NaN equals any other."""
    assert_equal(got.shape(), want.shape())
    assert_true(got.dtype() == want.dtype())
    var g = got.to("CPU").contiguous().realize()
    var w = want.contiguous().realize()
    var n = w.numel()
    var dt = w.dtype()
    if not dt.is_float():
        var pg = g.data_ptr()
        var pw = w.data_ptr()
        # SAFETY: each tensor is on the CPU in a buffer of `n` elements, and
        # is kept past the loop.
        for i in range(n * dt.itemsize()):
            if pg.unsafe_offset(i)[] != pw.unsafe_offset(i)[]:
                var at = i // dt.itemsize()
                raise Error(
                    t"{what} of {dt}, element {at}: GPU {g.tolist()[at]}, CPU"
                    t" {w.tolist()[at]}"
                )
        _ = g^
        _ = w^
        return
    var a = g.tolist()
    var b = w.tolist()
    for i in range(n):
        if a[i] == b[i] or (isnan(a[i]) and isnan(b[i])):
            continue
        var limit = ulps * _epsilon(dt) * abs(b[i])
        if ulps > 0:
            limit += _tiny(dt)
        if not abs(a[i] - b[i]) <= limit:
            raise Error(t"{what} of {dt}, element {i}: GPU {a[i]}, CPU {b[i]}")


def _staged() -> Int:
    return graph()[].stats.kernels_staged


def _values(dt: DT) raises -> Tensor:
    """Numbers of a type that are likely to go wrong."""
    if dt.is_float():
        var big = 6e4 if dt == DT.float16 else 1e30
        var x = Tensor.from_list(
            [
                0.0,
                -0.0,
                1.0,
                -1.0,
                0.5,
                -1.5,
                2.5,
                3.0,
                -7.25,
                0.001,
                100.0,
                -0.3,
                big,
                -big,
                FloatLiteral.infinity,
                FloatLiteral.negative_infinity,
                FloatLiteral.nan,
            ],
            [17],
            DT.float64,
        )
        return x.cast(dt).realize()
    # Integers wrap to the narrower types. The least of each signed type
    # is left out: dividing it by -1 is an error on some processors.
    var d: List[Float64] = [
        0.0,
        1.0,
        2.0,
        3.0,
        7.0,
        100.0,
        127.0,
        200.0,
        -1.0,
        -2.0,
        -3.0,
        -7.0,
        -127.0,
        32767.0,
        40000.0,
        -32767.0,
        2147483647.0,
        -2147483647.0,
        4294967290.0,
        1099511627777.0,
        -1099511627783.0,
        4611686018427387904.0,
    ]
    return Tensor.from_list(d, [len(d)], DT.int64).cast(dt).realize()


def _binary(op: Int, a: Tensor, b: Tensor) raises -> Tensor:
    return Tensor(a.uop().alu2(op, b.uop()))


def test_binary() raises:
    if not _has_gpu():
        return
    var staged = _staged()
    for c in range(DT.COUNT):
        var dt = DT(c)
        var v = _values(dt)
        var n = v.numel()
        var a = v.reshape(n, 1).expand([n, n]).contiguous().realize()
        var b = v.reshape(1, n).expand([n, n]).contiguous().realize()
        var x = a.to("CUDA").realize()
        var y = b.to("CUDA").realize()
        var ops: List[Int] = [OP_CMPLT, OP_CMPNE, OP_CMPEQ, OP_MAX]
        if not dt.is_bool():
            ops += [OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_MOD]
        if not dt.is_float():
            ops += [OP_AND, OP_OR, OP_XOR]
        for op in ops:
            if op == OP_MOD and dt.is_float():
                # x - trunc(x / d) d is meaningless once the quotient has
                # more digits than the type: keep to small numbers. Its
                # error is relative to x.
                var s = a.abs().lt(200.0).logical_and(b.abs().lt(200.0))
                var p = s.where(a, 1.0).realize()
                var q = s.logical_and(b.abs().gt(0.1)).where(b, 1.0).realize()
                var got = _binary(op, p.to("CUDA"), q.to("CUDA")).to("CPU")
                # The CPU rounds a 16-bit quotient before truncating it.
                var wide = DT.float32 if dt.is_half() else dt
                var want = _binary(op, p.cast(wide), q.cast(wide)).cast(dt)
                var error = (got - want).abs().max().item()
                assert_true(error <= 200 * _epsilon(dt), String(t"mod of {dt}"))
                continue
            _check(_binary(op, x, y), _binary(op, a, b), String(t"op {op}"))
        var pick = a.ne(b)
        _check(pick.to("CUDA").realize().where(x, y), pick.where(a, b), "where")
    assert_equal(_staged(), staged)


def test_unary() raises:
    if not _has_gpu():
        return
    var staged = _staged()
    for c in range(1, DT.COUNT):
        var dt = DT(c)
        var a = _values(dt)
        var x = a.to("CUDA").realize()
        _check(x.neg(), a.neg(), "neg")
        if dt.is_float():
            for op in [OP_SQRT, OP_RECIP, OP_TRUNC]:
                _check(
                    Tensor(x.uop().alu1(op)),
                    Tensor(a.uop().alu1(op)),
                    String(t"op {op}"),
                )
    assert_equal(_staged(), staged)


def test_casts() raises:
    if not _has_gpu():
        return
    var staged = _staged()
    for s in range(DT.COUNT):
        var src = DT(s)
        for d in range(DT.COUNT):
            var dst = DT(d)
            var a = _values(src)
            if src.is_float() and dst.is_int():
                # Out of range, the result is whatever the CPU makes of it.
                var least = 0.0 if dst.is_unsigned() else -101.0
                a = a.gt(least).logical_and(a.lt(101.0)).where(a, 0.0)
                a = a.realize()
            var x = a.to("CUDA").realize()
            _check(x.cast(dst), a.cast(dst), String(t"cast from {src}"))
    assert_equal(_staged(), staged)


def test_half_rounding() raises:
    """Every tie and its neighbors, from `float32` and `float64`."""
    if not _has_gpu():
        return
    for src in [DT.float32, DT.float64]:
        for dst in [DT.float16, DT.bfloat16]:
            var d = List[Float64]()
            var unit = _epsilon(dst) / 2
            for i in range(64):
                for nudge in [-1.0, 0.0, 1.0]:
                    var v = 1.0 + unit * (Float64(i) + nudge * 0.001)
                    d.append(v)
                    d.append(-v * 0.0001220703125)
            var a = Tensor.from_list(d, [len(d)], src).realize()
            _check(
                a.to("CUDA").cast(dst), a.cast(dst), String(t"rounding {src}")
            )


# ---- functions


def _c(name: Int, x: Float64) -> Float64:
    if name == OP_EXP:
        return external_call["exp", Float64](x)
    if name == OP_LOG:
        return external_call["log", Float64](x)
    return external_call["sin", Float64](x)


def _worst(
    got: List[Float64], want: List[Float64], xs: List[Float64], dt: DT
) raises -> Float64:
    """The largest error in units in the last place."""
    var worst = 0.0
    for i in range(len(got)):
        var w = want[i]
        if dt == DT.float32:
            w = Float64(Float32(w))
        if got[i] == w or (isnan(got[i]) and isnan(w)):
            continue
        var e = abs(got[i] - w) / max(_epsilon(dt) * abs(w), _tiny(dt) * 1e-3)
        if not e < 1e6:
            raise Error(t"at {xs[i]}: got {got[i]}, expected {w}")
        worst = max(worst, e)
    return worst


def test_functions() raises:
    """`exp`, `log`, and `sin` over their whole ranges."""
    if not _has_gpu():
        return
    var staged = _staged()
    for dt in [DT.float32, DT.float64]:
        var double = dt == DT.float64
        for op in [OP_EXP, OP_LOG, OP_SIN]:
            var d: List[Float64] = [
                0.0,
                -0.0,
                1.0,
                -1.0,
                FloatLiteral.infinity,
                FloatLiteral.negative_infinity,
                FloatLiteral.nan,
                1e30,
                -1e30,
            ]
            if op == OP_SIN:
                d = [0.0, 1.0, -1.0, FloatLiteral.infinity, FloatLiteral.nan]
            for i in range(20000):
                var t = Float64(i) / 20000
                if op == OP_EXP:
                    var least = -750.0 if double else -106.0
                    d.append(least + t * (-least + (715.0 if double else 90.0)))
                    d.append((t - 0.5) * 2)
                elif op == OP_LOG:
                    var span = 1400.0 if double else 170.0
                    d.append(_c(OP_EXP, (t - 0.5) * span))
                    d.append(0.5 + t * 1.5)
                else:
                    d.append((t - 0.5) * 20)
                    d.append((t - 0.5) * 2e5)
            if op == OP_LOG:
                d.append(1e-310 if double else 1e-42)  # below the normals
            var x = Tensor.from_list(d, [len(d)], dt).realize()
            var xs = x.tolist()
            var want = List[Float64]()
            for v in xs:
                want.append(_c(op, v))
            var got = Tensor(x.to("CUDA").uop().alu1(op)).tolist()
            var e = _worst(got, want, xs, dt)
            print(t"op {op} {dt} worst error {e} ulp")
            assert_true(e < 3)
    assert_equal(_staged(), staged)


def test_pow() raises:
    if not _has_gpu():
        return
    for dt in [DT.float32, DT.float64]:
        var bases = List[Float64]()
        var powers = List[Float64]()
        var want = List[Float64]()
        for a in [
            0.0,
            1.0,
            -1.0,
            0.5,
            -0.5,
            2.0,
            -2.0,
            3.7,
            -3.0,
            10.0,
            0.013,
            1e10,
            FloatLiteral.infinity,
            FloatLiteral.nan,
        ]:
            for b in [
                0.0,
                1.0,
                -1.0,
                2.0,
                3.0,
                -3.0,
                0.5,
                -0.5,
                2.7,
                10.0,
                -7.0,
                100.0,
                FloatLiteral.nan,
            ]:
                bases.append(Float64(Float32(a)))
                powers.append(Float64(Float32(b)))
                want.append(
                    external_call["pow", Float64](
                        Float64(Float32(a)), Float64(Float32(b))
                    )
                )
        var n = len(bases)
        var x = Tensor.from_list(bases, [n], dt).to("CUDA").realize()
        var y = Tensor.from_list(powers, [n], dt).to("CUDA").realize()
        var e = _worst(x.pow(y).tolist(), want, bases, dt)
        print(t"pow {dt} worst error {e} ulp")
        assert_true(e < (2.0 if dt == DT.float32 else 1000.0))


# ---- views and reductions


struct _Random:
    var state: UInt64

    def __init__(out self, seed: Int):
        self.state = UInt64(seed)

    def below(mut self, n: Int) -> Int:
        self.state = self.state * 6364136223846793005 + 1442695040888963407
        return Int((self.state >> 33) % UInt64(n))


def _counting(shape: List[Int], dt: DT) raises -> Tensor:
    """Small whole numbers of both signs, whose sums are exact."""
    var n = 1
    for s in shape:
        n *= s
    var x = Tensor.arange(n) % 10007 * 7919 % 251 - 125
    return x.reshape(shape).cast(dt).contiguous().realize()


def _shuffle(mut r: _Random, x: Tensor, steps: List[Int]) raises -> Tensor:
    """Applies the movement operations that `steps` encodes."""
    var t = x
    for s in steps:
        var n = t.ndim()
        var d = (s // 8) % n
        var size = t.shape()[d]
        var amount = 1 + (s // 64) % 3
        var pairs = List[Int](length=2 * n, fill=0)
        if s % 8 < 2:
            pairs[2 * d] = amount
            pairs[2 * d + 1] = (s // 256) % 3
            t = t.pad(pairs)
        elif s % 8 == 2:
            for i in range(n):
                pairs[2 * i + 1] = t.shape()[i]
            if size > amount + 1:
                pairs[2 * d] = amount
            t = t.shrink(pairs)
        elif s % 8 == 3:
            t = t.flip(d)
        elif s % 8 == 4:
            t = t.transpose(d, (d + 1) % n)
        elif s % 8 == 5 and n < 5:
            var shape = t.shape()
            shape.insert(d, amount + 1)
            t = t.unsqueeze(d).expand(shape)
        elif s % 8 == 6 and n > 2:
            t = t.flatten(0, 1)
        elif s % 8 == 7:
            t = t + 1
    return t


def test_views_and_reductions() raises:
    """Random movement operations, then an expression of two such views
    or a reduction of it."""
    if not _has_gpu():
        return
    var staged = _staged()
    var r = _Random(11)
    var types: List[DT] = [
        DT.float32,
        DT.int32,
        DT.uint8,
        DT.float64,
        DT.int64,
        DT.bfloat16,
    ]
    for trial in range(150):
        var dt = types[trial % len(types)]
        var a = _counting([6, 5, 4], dt)
        var x = a.to("CUDA").realize()
        var steps = List[Int]()
        for _ in range(1 + r.below(6)):
            steps.append(r.below(1 << 12))
        var u = _shuffle(r, a, steps)
        var v = _shuffle(r, x, steps)
        var what = String(t"trial {trial}, steps {steps}")
        _check(v * 3, u * 3, what)
        _check(v + v.flip(0), u + u.flip(0), what)
        var axes = List[Int]()
        for d in range(u.ndim()):
            if r.below(2) == 1:
                axes.append(d)
        if len(axes) == 0:
            axes.append(0)
        _check(v.sum(axes), u.sum(axes), what + " sum")
        _check(v.max(axes), u.max(axes), what + " max")
        _check((v - v.flip(0)).max(axes), (u - u.flip(0)).max(axes), what)
    assert_equal(_staged(), staged)


def test_large_reductions() raises:
    """Sizes that take each way of dividing a reduction, and its edges."""
    if not _has_gpu():
        return
    var staged = _staged()
    var shapes: List[List[Int]] = [
        [1, 255],
        [1, 256],
        [1, 257],
        [3, 1023],
        [300, 1000],
        [2, 2049],
        [3, 100001],
        [1, 3000003],
        [70000, 300],
        [257, 5],
        # Sums of columns, by threads that each have a part of one.
        [256, 64],
        [8704, 384],
        [1021, 1531],
        [260, 33000],
    ]
    for shape in shapes:
        for dt in [DT.float32, DT.int32]:
            var a = _counting(shape, dt)
            var x = a.to("CUDA").realize()
            var what = String(t"{shape}")
            for axis in [0, 1]:
                _check(x.sum(axis), a.sum(axis), what + " sum")
                _check(x.max(axis), a.max(axis), what + " max")
                _check((x - 200).max(axis), (a - 200).max(axis), what)
            _check((x * 2 + 1).sum(), (a * 2 + 1).sum(), what + " full")
            _check(
                (x * x[0]).sum(0).cast(DT.bfloat16),
                (a * a[0]).sum(0).cast(DT.bfloat16),
                what + " sum of products",
            )
    for c in range(DT.COUNT):
        # Through parts, and by a thread for each output.
        var a = _counting([2, 20000], DT.int32)
        a = (a.gt(0.0) if c == 0 else a.cast(DT(c))).realize()
        var x = a.to("CUDA").realize()
        for axis in [0, 1]:
            _check(x.sum(axis), a.sum(axis), "sum")
            _check(x.max(axis), a.max(axis), "max")
        a = a.reshape(400, 100)
        x = x.reshape(400, 100)
        _check(x.sum(0), a.sum(0), "sum of columns")
        _check(x.max(0), a.max(0), "max of columns")
    assert_equal(_staged(), staged)


def test_reductions_at_the_edges() raises:
    if not _has_gpu():
        return
    var a = _counting([4, 3000], DT.float32)
    var x = a.to("CUDA").realize()
    # Of a value that does not depend on the term, and of a
    # masked view.
    var pairs: List[Int] = [1, 2, 700, 3]
    _check(x.pad(pairs).sum(1), a.pad(pairs).sum(1), "padded")
    _check((x - 300).pad(pairs).max(1), (a - 300).pad(pairs).max(1), "padded")
    _check((x - 300).max(), (a - 300).max(), "negative")
    var one = x.shrink([0, 4, 0, 1])
    var uno = a.shrink([0, 4, 0, 1])
    _check(
        (one.expand([4, 3000]) + x).sum(1),
        (uno.expand([4, 3000]) + a).sum(1),
        "broadcast",
    )
    # Not a number: neither maximum keeps it, wherever it is.
    var nan = a.eq(5.0).where(FloatLiteral.nan, a).realize()
    _check(nan.to("CUDA").max(1), nan.max(1), "NaN")


def _fractions(shape: List[Int], dt: DT, seed: Int) raises -> Tensor:
    """Whole numbers from -4 to 4, whose products' sums are exact."""
    var n = 1
    for s in shape:
        n *= s
    var x = (Tensor.arange(n) + seed) % 10007 * 7919 % 9 - 4
    return x.reshape(shape).cast(dt).contiguous().realize()


def _in_each_kernel(products: Some[def() raises]) raises:
    """Runs products as reductions, in tiles, and on tensor cores."""
    var rt = runtime()
    var precision = rt[].product_precision
    try:
        for way in range(4):
            rt[].tile_all_products = way > 0
            rt[].product_precision = max(0, way - 1)
            products()
    finally:
        rt[].tile_all_products = False
        rt[].product_precision = precision


def test_products() raises:
    _in_each_kernel(_products)


def _products() raises:
    """Shapes that take each tile, with edges inside and at its bounds,
    divided terms, and both orders of the operands."""
    if not _has_gpu():
        return
    var staged = _staged()
    var shapes: List[List[Int]] = [
        [1, 1, 5],
        [1, 9, 40],
        [40, 1, 9],
        [2, 2, 1],
        [16, 8, 16],
        [17, 9, 17],
        [100, 3, 33],
        [3, 100, 33],
        [129, 127, 31],
        [128, 128, 256],
        [600, 600, 40],
        [1000, 20, 7],
        [20, 1000, 300],
        [64, 64, 20000],
        [5, 3, 100000],
        [300, 129, 1500],
        # Narrow ones, in shorter slices.
        [4000, 16, 150],
        [13, 5000, 131],
        [700, 8, 90],
        [18, 16, 40000],
    ]
    for s in shapes:
        var a = _fractions([s[0], s[2]], DT.float32, 1)
        var b = _fractions([s[2], s[1]], DT.float32, 5)
        var x = a.to("CUDA").realize()
        var y = b.to("CUDA").realize()
        _check(x.dot(y), a.dot(b), String(t"product {s}"))
        # Transposed operands, one of them read backwards.
        _check(
            y.transpose().flip(1).dot(x.transpose()),
            b.transpose().flip(1).dot(a.transpose()),
            String(t"transposed {s}"),
        )
    assert_equal(_staged(), staged)


def test_batched_and_converted_products() raises:
    _in_each_kernel(_batched_and_converted_products)


def _batched_and_converted_products() raises:
    if not _has_gpu():
        return
    var staged = _staged()
    for s in [
        [7, 20, 30, 40],
        [3, 130, 140, 64],
        [300, 2, 5, 3],
        [2, 40, 40, 9000],
    ]:
        var a = _fractions([s[0], s[1], s[3]], DT.float32, 1)
        var b = _fractions([s[0], s[3], s[2]], DT.float32, 5)
        var x = a.to("CUDA").realize()
        var y = b.to("CUDA").realize()
        _check(x.matmul(y), a.matmul(b), "batch")
        _check(x.flip(0).matmul(y), a.flip(0).matmul(b), "batch, backwards")
    for dt in [DT.float16, DT.bfloat16, DT.int8, DT.float64]:
        for s in [[50, 60, 70], [60, 50, 70], [300, 20, 5000]]:
            var wide = DT.float64 if dt == DT.float64 else DT.float32
            var a = _fractions([s[0], s[2]], wide, 1)
            var b = _fractions([s[2], s[1]], dt, 5)
            var x = a.to("CUDA").realize()
            var y = b.to("CUDA").realize()
            _check(x.dot(y.cast(wide)), a.dot(b.cast(wide)), String(dt))
            _check(
                y.transpose().cast(wide).dot(x.transpose()),
                b.transpose().cast(wide).dot(a.transpose()),
                String(dt),
            )
    assert_equal(_staged(), staged)


def test_products_in_16_bits() raises:
    _in_each_kernel(_products_in_16_bits)


def _products_in_16_bits() raises:
    """Both operands narrow, and the output a 16-bit float."""
    if not _has_gpu():
        return
    var staged = _staged()
    for s in [
        [17, 9, 17],
        [40, 1, 9],
        [129, 127, 31],
        [600, 300, 40],
        [64, 64, 20000],
        [4000, 16, 150],
    ]:
        for types in [
            [DT.bfloat16, DT.bfloat16],
            [DT.float16, DT.float16],
            [DT.bfloat16, DT.float16],
            [DT.int8, DT.bfloat16],
        ]:
            var a = _fractions([s[0], s[2]], types[0], 1)
            var b = _fractions([s[2], s[1]], types[1], 5)
            if types[0] == DT.bfloat16:
                # Not a number, in every sum of a row.
                a = (
                    (Tensor.arange(s[0]).reshape(s[0], 1).eq(Tensor(3.0)))
                    .where(Tensor(nan[.float64]()).cast(types[0]), a)
                    .realize()
                )
            var x = a.to("CUDA").realize()
            var y = b.to("CUDA").realize()
            var results = List[Tensor]()
            for on in [[a, b], [x, y]]:
                var p = on[0].cast(DT.float32).dot(on[1].cast(DT.float32))
                results.append(p.cast(DT.bfloat16))
                results.append(p.cast(DT.float16))
                if types[0] != DT.int8:
                    results.append(on[0].dot(on[1]))
            var n = len(results) // 2
            for i in range(n):
                # Each alone, so that a kernel ends in the conversion.
                _check(
                    results[n + i],
                    results[i],
                    String(t"product {s} of {types[0]} and {types[1]}, {i}"),
                )
    assert_equal(_staged(), staged)


def test_dense_products() raises:
    """Products of `bfloat16` matrices in the kernel for those, with either
    side of each operand adjacent, and with edges inside its tiles."""
    if not _has_gpu():
        return
    var staged = _staged()
    var rt = runtime()
    rt[].tile_all_products = True
    try:
        for s in [
            [64, 64, 8],
            [128, 128, 32],
            [136, 72, 40],
            [72, 264, 264],
            [600, 304, 48],
            [64, 136, 9000],
            [256, 128, 4096],
        ]:
            var m = s[0]
            var n = s[1]
            var k = s[2]
            for way in range(4):
                # Row-major operands, and transposed ones.
                var a_shape: List[Int] = [m, k] if way % 2 == 0 else [k, m]
                var b_shape: List[Int] = [k, n] if way // 2 == 0 else [n, k]
                var a = _fractions(a_shape, DT.bfloat16, 1)
                var b = _fractions(b_shape, DT.bfloat16, 5)
                var results = List[Tensor]()
                for device in ["CPU", "CUDA"]:
                    var x = a.to(String(device)).realize()
                    var y = b.to(String(device)).realize()
                    if way % 2 == 1:
                        x = x.transpose()
                    if way // 2 == 1:
                        y = y.transpose()
                    var p = x.float().dot(y.float())
                    # First, so that a kernel ends in the conversion.
                    results.append(p.cast(DT.bfloat16))
                    results.append(p)
                    results.append(
                        y.transpose().float().dot(x.transpose().float())
                    )
                    # From the middle of the operands.
                    var part = x.slice(0, 8, m)
                    results.append(part.float().dot(y.float()))
                for i in range(4):
                    _check(
                        results[4 + i],
                        results[i],
                        String(t"dense product {s}, {way}, {i}"),
                    )
    finally:
        rt[].tile_all_products = False
    assert_equal(_staged(), staged)
    if cuda()[].architecture < 80:
        return
    # Every kind of kernel was used: four ways to store the operands, with
    # the terms divided or not, for each type of output.
    var kinds = 0
    for key in _COMPILED.get_or_create_ptr()[].programs:
        kinds += Int(key.startswith("dense"))
    assert_equal(kinds, 16)


def test_dense_forms() raises:
    """Which contractions are products of dense matrices."""

    def steps(count: Int, step: Int) -> List[Int]:
        return [i * step for i in range(count)]

    def find(
        ci: List[Int], cj: List[Int], ai: List[Int], ak: List[Int], start: Int
    ) {imm} -> Optional[DenseProduct]:
        """With a B of rows that are adjacent."""
        return dense_product(
            ci, cj, ai, ak, steps(64, 96), steps(96, 1), [0, start, 0], 72
        )

    var rows = steps(128, 96)
    var columns = steps(96, 1)
    guard case .some(plain) = find(
        rows, columns, steps(128, 64), steps(64, 1), 0
    ) else:
        raise Error("not dense: A's terms adjacent")
    assert_true(plain.a.by_term)
    assert_true(not plain.b.by_term and not plain.swapped)
    guard case .some(turned) = find(
        rows, columns, steps(128, 1), steps(64, 128), 0
    ) else:
        raise Error("not dense: A's rows adjacent")
    assert_true(not turned.a.by_term)
    # The output's columns are not adjacent, but its rows are.
    guard case .some(swapped) = find(
        steps(128, 1), steps(96, 128), steps(128, 64), steps(64, 1), 0
    ) else:
        raise Error("not dense: the output's rows adjacent")
    assert_true(swapped.swapped)
    assert_equal(swapped.m, 96)
    # Vectors that are not aligned; neither side adjacent; uneven steps; and
    # one row for all.
    assert_true(not find(rows, columns, steps(128, 64), steps(64, 1), 4))
    assert_true(not find(rows, columns, steps(128, 65), steps(64, 1), 0))
    assert_true(not find(rows, columns, steps(128, 128), steps(64, 2), 0))
    var uneven = steps(128, 64)
    uneven[127] += 64
    assert_true(not find(rows, columns, uneven, steps(64, 1), 0))
    assert_true(not find(rows, columns, steps(128, 0), steps(64, 1), 0))


def test_convolutions() raises:
    _in_each_kernel(_convolutions)


def _convolutions() raises:
    """Convolutions and both of their gradients."""
    if not _has_gpu():
        return
    var staged = _staged()
    # Batch, channels in and out, side, kernel, stride, padding, groups.
    for c in [
        [4, 3, 8, 16, 3, 1, 1, 1],
        [8, 16, 32, 17, 3, 2, 1, 1],
        [8, 32, 64, 9, 1, 2, 0, 1],
        [2, 8, 8, 12, 5, 1, 2, 4],
        [4, 16, 16, 10, 3, 1, 1, 16],
        [64, 64, 64, 18, 3, 1, 1, 1],
        [40, 16, 16, 21, 3, 1, 1, 1],
    ]:
        for dt in [DT.float32, DT.bfloat16]:
            var image = _fractions([c[0], c[1], c[3], c[3]], dt, 1)
            var filter = _fractions([c[2], c[1] // c[7], c[4], c[4]], dt, 5)
            var results = List[Tensor]()
            for device in ["CPU", "CUDA"]:
                var x = image.to(String(device)).realize().requires_grad_()
                var w = filter.to(String(device)).realize().requires_grad_()
                var y = x.conv2d(w, stride=c[5], padding=c[6], groups=c[7])
                var up = _fractions(y.shape(), dt, 3).to(String(device))
                (y * up).float().sum().backward()
                results += [y, x.grad(), w.grad()]
            for i in range(3):
                assert_true(results[i].dtype() == dt)
                _check(
                    results[3 + i],
                    results[i],
                    String(t"{dt} convolution {c}, {i}"),
                )
    assert_equal(_staged(), staged)


def test_precision() raises:
    """Products round their operands to the type that was asked for, and
    nothing else."""
    if not _has_gpu() or cuda()[].architecture < 80:
        return
    var a = Tensor.randn(200, 300).realize()
    var b = Tensor.randn(300, 90).realize()
    var x = a.to("CUDA").realize()
    var y = b.to("CUDA").realize()
    var rt = runtime()
    var precision = rt[].product_precision
    rt[].tile_all_products = True
    try:
        for name in ["highest", "high", "medium"]:
            set_float32_matmul_precision(String(name))
            var got = x.dot(y).to("CPU").realize()
            for other in ["highest", "high", "medium"]:
                var want = _rounded(a, String(other)).dot(
                    _rounded(b, String(other))
                )
                var error = (got - want).abs().max().item()
                # TF32 rounds one number in 8,192, a tie, away from zero.
                var limit = 5e-3 if String(name) == "high" else 2e-4
                if String(name) == String(other):
                    assert_true(error < limit, String(t"{name}: {error}"))
                else:
                    assert_true(error > 1e-2, String(t"{name}, not {other}"))
        with assert_raises(check=lambda (e: TensorError): e.kind == .value):
            set_float32_matmul_precision("low")
    finally:
        rt[].tile_all_products = False
        rt[].product_precision = precision


def _rounded(x: Tensor, precision: String) raises -> Tensor:
    """What a product at a precision makes of an operand."""
    if precision == "highest":
        return x
    if precision == "medium":
        return x.cast(DT.bfloat16).cast(DT.float32).realize()
    # Adding and subtracting a multiple rounds to 10 bits after the point.
    var multiple = (x * 8193.0).realize()
    return (multiple - (multiple - x).realize()).realize()


def test_overlapping_max_pool() raises:
    """The maximum over overlapping windows, and its gradient, with ties."""
    if not _has_gpu():
        return
    var staged = _staged()
    for c in [[2, 3, 9, 2, 1], [4, 8, 33, 3, 2], [1, 2, 20, 5, 2]]:
        var shape: List[Int] = [c[0], c[1], c[2], c[2]]
        for ties in [False, True]:
            var image = _fractions(shape, DT.float32, 1)
            if ties:
                image = (image * 4.0).trunc().realize()
            var results = List[Tensor]()
            for device in ["CPU", "CUDA"]:
                var x = image.to(String(device)).realize().requires_grad_()
                var y = x.max_pool2d(c[3], c[4])
                var up = _fractions(y.shape(), DT.float32, 3).to(String(device))
                (y * up).sum().backward()
                results += [y, x.grad()]
            for i in range(2):
                _check(
                    results[2 + i],
                    results[i],
                    String(t"max pool {c}, ties {ties}, {i}"),
                    8,
                )
    assert_equal(_staged(), staged)


def test_values_dropped_and_computed_again() raises:
    """Dropping values to save GPU memory changes no bit of the results."""
    if not _has_gpu():
        return
    var rt = runtime()
    var g = graph()
    var above = rt[].recompute_above
    var staged = _staged()
    var x = _fractions([2, 4, 40, 40], DT.float32, 1).to("CUDA").realize()
    var w = List[Tensor]()
    for i in range(12):
        w.append(_fractions([4, 4, 3, 3], DT.float32, i).to("CUDA").realize())
        _ = w[i].requires_grad_()
    var results = List[List[Float64]]()
    var peaks = List[Int]()
    try:
        for limit in [above, 1 << 16]:
            rt[].recompute_above = limit
            rt[].schedules.clear()
            rt[].schedule_index.clear()
            var start = g[].live_bytes
            g[].stats.bytes_peak = start
            var values = List[Float64]()
            for t in deep_step(x, w):
                values.extend(t.tolist())
            results.append(values^)
            peaks.append(g[].stats.bytes_peak - start)
    finally:
        rt[].recompute_above = above
        rt[].schedules.clear()
        rt[].schedule_index.clear()
    assert_equal(results[1], results[0])
    assert_true(peaks[1] * 10 < peaks[0] * 9, String(t"{peaks}"))
    assert_equal(_staged(), staged)


def _some_indices(
    mut r: _Random, shape: List[Int], limit: Int, dt: DT
) raises -> Tensor:
    """Indices in `[0, limit)`, on the CPU."""
    var n = 1
    for s in shape:
        n *= s
    var d = List[Float64]()
    for _ in range(n):
        d.append(Float64(r.below(limit)))
    return Tensor.from_list(d, shape, dt).realize()


def _gather_types() -> List[DT]:
    return [
        DT.float32,
        DT.int32,
        DT.uint8,
        DT.float64,
        DT.int64,
        DT.bfloat16,
        DT.bool,
    ]


def test_gathers() raises:
    """Lookups in random views, by element and by row, seen through random
    views, and reductions of them."""
    if not _has_gpu():
        return
    var staged = _staged()
    var r = _Random(5)
    var types = _gather_types()
    for trial in range(120):
        var dt = types[trial % len(types)]
        var a = _counting([6, 5, 4], DT.int32)
        a = (a.gt(0.0) if dt.is_bool() else a.cast(dt)).realize()
        var x = a.to("CUDA").realize()
        # `_shuffle` adds 1 in places, which a bool cannot take.
        var below = List[Int]()
        var above = List[Int]()
        if not dt.is_bool():
            for _ in range(r.below(4)):
                below.append(r.below(1 << 12))
            for _ in range(r.below(4)):
                above.append(r.below(1 << 12))
        var u = _shuffle(r, a, below)
        var v = _shuffle(r, x, below)
        var d = r.below(u.ndim())
        var shape = u.shape()
        var limit = shape[d]
        shape[d] = 1 + r.below(9)
        var stored = shape.copy()
        if trial % 3 == 0:  # one index for every row
            for i in range(len(shape)):
                if i != d:
                    stored[i] = 1
        var index_type = DT.int64 if trial % 2 == 0 else DT.int32
        var i = _some_indices(r, stored, limit, index_type)
        var j = i.to("CUDA").realize()
        # An index the kernel computes, counted from the other end.
        var p = _shuffle(r, u.gather(d, (limit - 1 - i).expand(shape)), above)
        var q = _shuffle(r, v.gather(d, (limit - 1 - j).expand(shape)), above)
        var what = String(t"trial {trial}, {below}, {d}, {shape}, {above}")
        _check(q, p, what)
        if dt.is_bool():
            continue
        for axis in range(p.ndim()):
            _check(q.sum(axis), p.sum(axis), what + " sum")
        _check((q - 200).max(), (p - 200).max(), what + " max")
    # A reduction divided among blocks, whose terms are looked up.
    var table = _counting([1000, 3], DT.float32)
    var rows = _some_indices(r, [200000, 1], 1000, DT.int32)
    var p = table.gather(0, rows.expand([200000, 3]))
    var q = table.to("CUDA").gather(0, rows.to("CUDA").expand([200000, 3]))
    _check(q.sum(0), p.sum(0), "many rows")
    _check(q.sum(), p.sum(), "all of many rows")
    # An index looked up itself.
    var short = _some_indices(r, [50], 1000, DT.int64)
    var t = table.shrink([0, 1000, 0, 1]).reshape(1000)
    var here = rows.reshape(200000).gather(0, short)
    var there = rows.to("CUDA").reshape(200000).gather(0, short.to("CUDA"))
    _check(t.to("CUDA").gather(0, there), t.gather(0, here), "twice")
    assert_equal(_staged(), staged)


def _scatter_add(
    src: Tensor, dim: Int, index: Tensor, size: Int
) raises -> Tensor:
    return Tensor(src.uop().scatter_add(dim, index.uop(), size))


def test_scatters() raises:
    """Sums at computed indices that repeat, into every dimension, in every
    type. The sums are of whole numbers, so their order does not matter."""
    if not _has_gpu():
        return
    var staged = _staged()
    var r = _Random(9)
    var types: List[DT] = [
        DT.float32,
        DT.int32,
        DT.uint32,
        DT.float64,
        DT.int64,
        DT.uint64,
        DT.float16,
        DT.bfloat16,
    ]
    for trial in range(120):
        var dt = types[trial % len(types)]
        var a = _counting([6, 5, 4], dt)
        var x = a.to("CUDA").realize()
        var steps = List[Int]()
        for _ in range(r.below(4)):
            steps.append(r.below(1 << 12))
        var u = _shuffle(r, a, steps)
        var v = _shuffle(r, x, steps)
        var d = r.below(u.ndim())
        var stored = u.shape()
        if trial % 3 == 0:
            for i in range(len(stored)):
                if i != d:
                    stored[i] = 1
        var size = 1 + r.below(9)
        var index_type = DT.int64 if trial % 2 == 0 else DT.int32
        var i = _some_indices(r, stored, size, index_type)
        var j = i.to("CUDA").realize()
        var what = String(t"trial {trial}, {steps}, {d}, {size}")
        _check(
            _scatter_add(v * 2, d, (size - 1 - j).expand(v.shape()), size),
            _scatter_add(u * 2, d, (size - 1 - i).expand(u.shape()), size),
            what,
        )
    # Many threads adding to few places, and to many.
    for size in [1, 7, 70000]:
        var a = _counting([100000, 3], DT.float32)
        var i = _some_indices(r, [100000, 1], size, DT.int32)
        _check(
            _scatter_add(
                a.to("CUDA"), 0, i.to("CUDA").expand([100000, 3]), size
            ),
            _scatter_add(a, 0, i.expand([100000, 3]), size),
            String(t"into {size}"),
        )
    assert_equal(_staged(), staged)
    # Threads cannot add to 8 bits of memory: these run on the CPU.
    for dt in [DT.int8, DT.uint8]:
        var a = _counting([40], dt)
        var i = _some_indices(r, [40], 5, DT.int32)
        var got = _scatter_add(a.to("CUDA"), 0, i.to("CUDA"), 5).realize()
        staged += 1
        assert_equal(_staged(), staged)
        _check(got, _scatter_add(a, 0, i, 5), "narrow integers")


def _message(x: Tensor) -> String:
    """What reading `x` raises, or nothing."""
    try:
        _ = x.tolist()
    except e:
        return String(e)
    return String("")


def test_indices_out_of_range() raises:
    """A bad index raises when a result is next read, once, and leaves the
    GPU usable."""
    if not _has_gpu():
        return
    var x = _counting([3, 2], DT.float32).to("CUDA").realize()
    var bad: List[Float64] = [3, -1, 1 << 40]
    for v in bad:
        var dt = DT.int32 if v < 100 else DT.int64
        var i = Tensor.from_list([0, v], [2, 1], dt).to("CUDA").realize()
        var text = String(t"index {Int(v)} out of range for a dimension of")
        # The sum first: once a lookup has a result, a sum of it is not one.
        var results: List[Tensor] = [
            x.gather(0, i).sum(),
            x.gather(0, i),
            x.gather(0, i.expand([2, 2])),
            _scatter_add(x.shrink([0, 2, 0, 2]), 0, i.expand([2, 2]), 3),
        ]
        for t in results:
            var message = _message(t.realize())
            assert_true(text + " size 3" in message, message)
            assert_equal(_message(x), "")
    # What a pad hides is not looked up.
    var far = Tensor.from_list([0, 9], [2, 1], DT.int32).to("CUDA").realize()
    var hidden = x.gather(0, far.expand([2, 2])).shrink([0, 1, 0, 2])
    assert_equal(_message(hidden.pad([0, 3, 1, 0])), "")
    # The first of several, whichever kernel is read.
    var later = Tensor.from_list([8], [1, 1], DT.int32).to("CUDA").realize()
    var one = x.gather(0, far).realize()
    var two = x.gather(0, later).realize()
    var message = _message(two)
    assert_true("index 9 out of range" in message, message)
    assert_equal(_message(one), "")


def test_embedding() raises:
    """An embedding trains on the GPU as on the CPU, through a `MiniJit`
    too."""
    if not _has_gpu():
        return
    var staged = _staged()
    var start = _counting([40, 8], DT.float32) * 0.01
    var results = List[List[Float64]]()
    for way in range(3):
        var device = String("CPU") if way == 0 else String("CUDA")
        var emb = Embedding(40, 8)
        emb.weight = start.to(device).contiguous().realize().requires_grad_()
        var opt = SGD([emb.weight], lr=0.5)

        def step(xs: List[Tensor]) raises {imm emb, mut opt} -> List[Tensor]:
            opt.zero_grad()
            var loss = (emb(xs[0]) - 1.0).square().sum()
            loss.backward()
            opt.step([loss])
            return [loss]

        var jit = MiniJit()
        var out = List[Float64]()
        for t in range(8):
            var ids: List[Int] = [t, 3, 3, (5 * t + 1) % 40]
            var xs: List[Tensor] = [Tensor(ids).to(device).realize()]
            var loss = jit(step, xs)[0] if way == 2 else step(xs)[0]
            out.append(loss.item())
        out.extend(emb.weight.tolist())
        results.append(out^)
    for way in range(1, 3):
        assert_equal(len(results[way]), len(results[0]))
        for k in range(len(results[0])):
            var off = abs(results[way][k] - results[0][k])
            assert_true(off <= 1e-5 * (1 + abs(results[0][k])), String(t"{k}"))
    assert_equal(_staged(), staged)


def test_fallback() raises:
    """A kernel whose indices need more than 32 bits runs on the CPU."""
    if not _has_gpu():
        return
    var a = _counting([50000, 1], DT.int32)
    var x = a.to("CUDA").realize()
    var staged = _staged()
    var got = x.expand([50000, 50000]).sum().realize()
    assert_equal(_staged(), staged + 1)
    _check(got, a.expand([50000, 50000]).sum(), "2.5e9 terms")


def test_constants() raises:
    """One compiled kernel serves every value of its constants."""
    if not _has_gpu():
        return
    for c in range(1, DT.COUNT):
        var dt = DT(c)
        var a = _counting([50], dt)
        var x = a.to("CUDA").realize()
        for k in [3, 100, 5]:
            _check(x * k + (k + 1), a * k + (k + 1), "constants")


def test_order_of_integers() raises:
    """`min` and `softmax` of integers, whose negatives may not exist."""
    if not _has_gpu():
        return
    for c in range(DT.COUNT):
        var dt = DT(c)
        if dt.is_float():
            continue
        var a = _values(dt).slice(0, 0, 20).reshape(4, 5).contiguous().realize()
        var x = a.to("CUDA").realize()
        _check(x.min(1), a.min(1), "min")
        _check(x.argmin(0), a.argmin(0), "argmin")
        _check(x.minimum(x.flip(0)), a.minimum(a.flip(0)), "minimum")
        _check(x.log_softmax(), a.log_softmax(), "log_softmax", 8)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
