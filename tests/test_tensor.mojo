"""Tensor operations against hand-computed values."""

from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)

from minigrad import TensorError
from minigrad.dtype import DT
from minigrad.tensor import Tensor
from helpers import assert_close, assert_shape


def _m23() raises -> Tensor:
    """[[0, 1, 2], [3, 4, 5]]"""
    var data: List[Float64] = [0, 1, 2, 3, 4, 5]
    return Tensor.from_list(data, [2, 3])


def test_creation() raises:
    assert_close(Tensor.zeros(2, 2), [0, 0, 0, 0])
    assert_close(Tensor.ones(3), [1, 1, 1])
    assert_close(Tensor.full([2], 2.5), [2.5, 2.5])
    assert_close(Tensor.arange(5), [0, 1, 2, 3, 4])
    assert_close(Tensor.arange(2, 8, 3), [2, 5])
    assert_close(Tensor.eye(2), [1, 0, 0, 1])
    assert_equal(Tensor.arange(3).dtype(), DT.int32)
    var rows: List[List[Float64]] = [[1, 2], [3, 4]]
    assert_shape(Tensor(rows), [2, 2])
    assert_close(Tensor(3.5), [3.5])


def test_arithmetic() raises:
    var x = _m23()
    assert_close(x + x, [0, 2, 4, 6, 8, 10])
    assert_close(x - 1.0, [-1, 0, 1, 2, 3, 4])
    assert_close(2.0 * x, [0, 2, 4, 6, 8, 10])
    assert_close(x / 2, [0, 0.5, 1, 1.5, 2, 2.5])
    assert_close(1.0 - x, [1, 0, -1, -2, -3, -4])
    assert_close(-x, [0, -1, -2, -3, -4, -5])
    assert_close(x**2, [0, 1, 4, 9, 16, 25])
    assert_close(
        (x + 1.0) ** 0.5, [1, 1.41421356, 1.7320508, 2, 2.236068, 2.4494897]
    )
    assert_close(
        (x + 1.0) ** 1.5, [1, 2.828427, 5.196152, 8, 11.18034, 14.696938], 1e-4
    )


def test_broadcast() raises:
    var x = _m23()
    var row: List[Float64] = [10, 20, 30]
    var col: List[Float64] = [100, 200]
    assert_close(x + Tensor(row), [10, 21, 32, 13, 24, 35])
    assert_close(x + Tensor(col).reshape(2, 1), [100, 101, 102, 203, 204, 205])
    assert_shape(Tensor(col).reshape(2, 1) + Tensor(row), [2, 3])


def test_int_and_promotion() raises:
    var a = Tensor.arange(4)
    assert_equal((a + 1).dtype(), DT.int32)
    assert_equal((a + 1.5).dtype(), DT.float32)
    assert_equal((a / 2).dtype(), DT.float32)
    assert_close(a / 2, [0, 0.5, 1, 1.5])
    assert_close(a // 2, [0, 0, 1, 1])
    assert_close(a % 3, [0, 1, 2, 0])
    assert_equal((a.float() * a).dtype(), DT.float32)
    assert_close(a.cast(DT.float64) * 0.5, [0, 0.5, 1, 1.5])


def test_math() raises:
    var data: List[Float64] = [0.5, 1.0, 2.0]
    var x = Tensor(data)
    assert_close(x.exp(), [1.6487213, 2.7182818, 7.389056])
    assert_close(x.log(), [-0.6931472, 0, 0.6931472])
    assert_close(x.sqrt(), [0.70710678, 1, 1.41421356])
    assert_close(x.reciprocal(), [2, 1, 0.5])
    assert_close(x.sin(), [0.47942554, 0.84147098, 0.90929743])
    assert_close(x.cos(), [0.87758256, 0.54030231, -0.41614684])
    assert_close(x.sigmoid(), [0.62245933, 0.73105858, 0.88079708])
    assert_close(x.tanh(), [0.46211716, 0.76159416, 0.96402758])
    var y: List[Float64] = [-1.5, -0.2, 0.0, 0.7, 2.5]
    var t = Tensor(y)
    assert_close(t.relu(), [0, 0, 0, 0.7, 2.5])
    assert_close(t.abs(), [1.5, 0.2, 0, 0.7, 2.5])
    assert_close(t.sign(), [-1, -1, 0, 1, 1])
    assert_close(t.trunc(), [-1, 0, 0, 0, 2])
    assert_close(t.floor(), [-2, -1, 0, 0, 2])
    assert_close(t.ceil(), [-1, 0, 0, 1, 3])
    assert_close(t.clip(-1.0, 1.0), [-1, -0.2, 0, 0.7, 1])
    assert_close(t.leaky_relu(0.1), [-0.15, -0.02, 0, 0.7, 2.5])
    assert_close(t.maximum(Tensor(0.5)), [0.5, 0.5, 0.5, 0.7, 2.5])
    assert_close(t.minimum(Tensor(0.5)), [-1.5, -0.2, 0, 0.5, 0.5])


def test_compare_where() raises:
    var x = _m23()
    assert_equal(x.lt(2.0).dtype(), DT.bool)
    assert_close(x.lt(2.0), [1, 1, 0, 0, 0, 0])
    assert_close(x.ge(2.0), [0, 0, 1, 1, 1, 1])
    assert_close(x.eq(3.0), [0, 0, 0, 1, 0, 0])
    assert_close(x.ne(3.0), [1, 1, 1, 0, 1, 1])
    assert_close(x.gt(2.0).where(x, -1.0), [-1, -1, -1, 3, 4, 5])
    assert_close(x.gt(2.0).where(1.0, 0.0), [0, 0, 0, 1, 1, 1])
    assert_close(x.lt(2.0).logical_not(), [0, 0, 1, 1, 1, 1])


def test_reduce() raises:
    var x = _m23()
    assert_close(x.sum(), [15])
    assert_shape(x.sum(), List[Int]())
    assert_close(x.sum(0), [3, 5, 7])
    assert_close(x.sum(1), [3, 12])
    assert_shape(x.sum(1, keepdim=True), [2, 1])
    assert_close(x.sum(-1), [3, 12])
    assert_close(x.max(), [5])
    assert_close(x.max(0), [3, 4, 5])
    assert_close(x.min(1), [0, 3])
    assert_close(x.mean(), [2.5])
    assert_close(x.mean(0), [1.5, 2.5, 3.5])
    assert_close(x.`var`(1), [1, 1])
    assert_close(x.std(), [1.8708287])
    assert_close(x.argmax(1), [2, 2])
    assert_close(x.argmax(0), [1, 1, 1])
    assert_close((-x).argmax(1), [0, 0])
    assert_equal(x.lt(3.0).sum().dtype(), DT.int32)
    assert_close(x.lt(3.0).sum(), [3])


def test_movement() raises:
    var x = _m23()
    assert_close(x.T(), [0, 3, 1, 4, 2, 5])
    assert_close(x.reshape(3, 2), [0, 1, 2, 3, 4, 5])
    assert_shape(x.reshape(-1, 2), [3, 2])
    assert_close(x.T().reshape(6), [0, 3, 1, 4, 2, 5])
    assert_close(x.flip(1), [2, 1, 0, 5, 4, 3])
    assert_close(x.flip(0, 1), [5, 4, 3, 2, 1, 0])
    assert_close(x.pad([1, 0, 0, 1]), [0, 0, 0, 0, 0, 1, 2, 0, 3, 4, 5, 0])
    assert_close(x.shrink([0, 2, 1, 3]), [1, 2, 4, 5])
    assert_close(x.slice(1, 1, 3), [1, 2, 4, 5])
    assert_close(x.slice(1, -1, 3), [2, 5])
    assert_close(x[1], [3, 4, 5])
    assert_close(x[1, 2], [5])
    assert_shape(x.unsqueeze(0), [1, 2, 3])
    assert_shape(x.unsqueeze(-1), [2, 3, 1])
    assert_shape(x.unsqueeze(1).squeeze(1), [2, 3])
    assert_shape(x.flatten(), [6])
    assert_close(x.expand(2, 2, 3), [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5])
    assert_close(x.repeat([1, 2]), [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5])
    assert_close(
        Tensor.cat([x, x + 10.0], 0), [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]
    )
    assert_close(
        Tensor.cat([x, x + 10.0], 1), [0, 1, 2, 10, 11, 12, 3, 4, 5, 13, 14, 15]
    )
    assert_shape(Tensor.stack([x, x], 0), [2, 2, 3])


def test_matmul() raises:
    var x = _m23()
    assert_close(x @ x.T(), [5, 14, 14, 50])
    assert_close(x.T() @ x, [9, 12, 15, 12, 17, 22, 15, 22, 29])
    var v: List[Float64] = [1, 2, 3]
    assert_close(x @ Tensor(v), [8, 26])
    assert_close(Tensor(v) @ Tensor(v), [14])
    var b = Tensor.stack([x, x * 2.0], 0)  # (2, 2, 3)
    assert_shape(b @ x.T(), [2, 2, 2])
    assert_close(b @ x.T(), [5, 14, 14, 50, 10, 28, 28, 100])


def test_softmax() raises:
    var x = _m23()
    var s = x.softmax()
    assert_close(
        s,
        [
            0.09003057,
            0.24472847,
            0.66524096,
            0.09003057,
            0.24472847,
            0.66524096,
        ],
    )
    assert_close(s.sum(1), [1, 1])
    assert_close(
        x.log_softmax(),
        [
            -2.4076059,
            -1.4076059,
            -0.4076059,
            -2.4076059,
            -1.4076059,
            -0.4076059,
        ],
    )
    assert_close(x.logsumexp(1), [2.4076059, 5.4076059])


def test_lazy_and_realize() raises:
    var x = _m23()
    var y = x * 2.0 + 1.0
    assert_false(y.uop().is_realized())
    _ = y.realize()
    assert_true(y.uop().is_realized())
    assert_close(y, [1, 3, 5, 7, 9, 11])
    # A copy of a tensor is the same tensor.
    var z = y
    _ = z.assign(y * 0.0)
    assert_close(y, [0, 0, 0, 0, 0, 0])


def test_assign() raises:
    var w = Tensor.ones(4).contiguous().realize()
    var alias = w
    _ = w.assign(w * 3.0)
    _ = w.assign(w + 1.0)
    assert_close(alias, [4, 4, 4, 4])
    var data: List[Float64] = [1, 2, 3, 4]
    var v = Tensor(data)
    _ = v.assign(v.flip(0))
    assert_close(v, [4, 3, 2, 1])


def test_assign_does_not_alias() raises:
    """Tensors that merely have equal values are separate tensors."""
    var a = Tensor.zeros(3).contiguous().realize()
    var b = Tensor.zeros(3).contiguous().realize()
    var doubled = a * 2.0 + 1.0
    _ = a.assign(a + 5.0)
    assert_close(a, [5, 5, 5])
    assert_close(b, [0, 0, 0])
    # Computed from the old value of `a`, even though realized later.
    assert_close(doubled, [1, 1, 1])


def test_item_and_string() raises:
    var x = _m23()
    assert_equal(x.sum().item(), 15.0)
    assert_equal(Tensor.arange(3).to_string(), "[0, 1, 2]")
    assert_equal(x.to_string(), "[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]")


def test_half_storage() raises:
    var d: List[Float64] = [1.0, -2.5, 0.1, 65504.0, 3.0e38]
    var x = Tensor(d)
    # float16 keeps 11 significant bits and overflows past 65504;
    # bfloat16 keeps 8 bits and float32's range.
    var h = x.half()
    assert_equal(h.dtype(), DT.float16)
    assert_close(h.slice(0, 0, 4), [1.0, -2.5, 0.0999755859375, 65504.0])
    var b = x.cast(DT.bfloat16)
    assert_close(b.slice(0, 0, 4), [1.0, -2.5, 0.10009765625, 65536.0])
    assert_true(abs(b.tolist()[4] / 3.0e38 - 1.0) < 1.0 / 256.0)
    assert_equal((h + h).dtype(), DT.float16)
    assert_equal((h + b).dtype(), DT.float32)
    var s = Tensor.ones(3000).half().sum()
    assert_equal(s.dtype(), DT.float16)
    assert_close(s, [3000.0])  # accumulated in float32: exact


def test_round() raises:
    var d: List[Float64] = [-2.5, -1.5, -0.5, 0.4, 0.5, 1.5, 2.5, 2.6, -2.6]
    assert_close(Tensor(d).round(), [-2, -2, 0, 0, 0, 2, 2, 3, -3])


def _floats(d: List[Float64]) -> Tensor:
    return Tensor(d)


def _ints(d: List[Int]) -> Tensor:
    return Tensor(d)


def _integers() -> List[DT]:
    return [
        DT.int8,
        DT.uint8,
        DT.int16,
        DT.uint16,
        DT.int32,
        DT.uint32,
        DT.int64,
        DT.uint64,
    ]


def test_minimum_of_integers() raises:
    """0 of an unsigned type and the least value of a signed one, neither of
    which has a negative, are the smallest all the same."""
    for dt in _integers():
        var least = 0.0 if dt.is_unsigned() else -(
            2.0 ** Float64(8 * dt.itemsize() - 1)
        )
        var x = Tensor.from_list([3, least, 7, 5, 2, 9], [2, 3], dt)
        assert_equal(x.min().dtype(), dt)
        assert_close(x.min(), [least])
        assert_close(x.min(1), [least, 2])
        assert_close(x.min(0, keepdim=True), [3, least, 7])
        assert_close(x.argmin(1), [1, 1])
        assert_close(x.argmin(0), [0, 0, 0])
        var y = Tensor.from_list([4, 4, 4], [3], dt)
        assert_close(x.minimum(y), [3, least, 4, 4, 2, 4])
        assert_close(y.minimum(x), [3, least, 4, 4, 2, 4])
        # Of constants, which are folded.
        var c = Tensor.full([2], least, dt).minimum(Tensor.full([2], 5, dt))
        assert_close(c, [least, least])
        assert_close(Tensor.full([4], least, dt).min(), [least])
    # Types that are promoted, `bool`, and floats.
    var small = Tensor.from_list([0, 200], [2], DT.uint8)
    var signed = Tensor.from_list([-1, 100], [2], DT.int8)
    assert_equal(small.minimum(signed).dtype(), DT.int16)
    assert_close(small.minimum(signed), [-1, 100])
    var flags = Tensor.from_list([1, 0, 1, 1], [2, 2], DT.bool)
    assert_close(flags.min(1), [0, 1])
    assert_close(flags.minimum(Tensor.from_list([5, -5], [2])), [1, -5, 1, -5])
    assert_close(flags.argmin(1), [1, 0])
    assert_close(_floats([2.0, -3.0, 1.0]).min(), [-3])


def test_softmax_of_integers() raises:
    """Differences from the maximum do not overflow the elements' type."""
    var expect = _floats([0.0, 1.0, 3.0, 2.0])
    var soft = expect.softmax().tolist()
    var logs = expect.log_softmax().tolist()
    for dt in _integers():
        var x = Tensor.from_list([0, 1, 3, 2], [4], dt)
        assert_equal(x.softmax().dtype(), DT.float32)
        assert_close(x.softmax(), soft)
        assert_close(x.log_softmax(), logs)
        assert_close(x.logsumexp(), expect.logsumexp().tolist())
    # The whole range of a signed type is more than its largest value.
    var wide = Tensor.from_list([-128, 127], [2], DT.int8)
    assert_close(wide.softmax(), [0, 1])
    assert_close(wide.log_softmax(), [-255, 0])
    # Large integers next to each other, which `float32` cannot tell apart.
    var big = 2.0**31 - 1.0
    var near = Tensor.from_list([big - 1.0, big], [2], DT.int32)
    assert_close(near.softmax(), _floats([0.0, 1.0]).softmax().tolist())
    var flags = Tensor.from_list([1, 0], [2], DT.bool)
    assert_close(flags.softmax(), _floats([1.0, 0.0]).softmax().tolist())


def test_sigmoid_of_integers() raises:
    var expect = _floats([0.0, 1.0, 2.0])
    for dt in _integers():
        var x = Tensor.from_list([0, 1, 2], [3], dt)
        assert_close(x.sigmoid(), expect.sigmoid().tolist())
        assert_close(x.silu(), expect.silu().tolist())
    var flags = Tensor.from_list([1, 0], [2], DT.bool)
    assert_close(flags.sigmoid(), _floats([1.0, 0.0]).sigmoid().tolist())


def test_integer_constants_are_exact() raises:
    """Folded as integers: past 2**53 a `Float64` skips some."""
    var big = Tensor.full([2], 2.0**53, DT.int64)
    var one = Tensor.full([2], 1, DT.int64)
    var next = big + one
    assert_close(next.eq(big), [0, 0])
    assert_close(big.lt(next), [1, 1])
    assert_close((next - big).float(), [1, 1])
    assert_close((next * one).reshape(1, 2).sum() - big.sum(), [2])
    assert_close((-next + big).float(), [-1, -1])
    # They wrap around as computed ones do.
    for dt in _integers():
        var bits = 8 * dt.itemsize()
        var most = 2.0 ** Float64(bits if dt.is_unsigned() else bits - 1)
        # A power of 2 that a `Float64` holds, doubled until it is gone.
        var half = Tensor.full([2], most / 2.0, dt)
        var stored = Tensor.from_list([most / 2.0, most / 2.0], [2], dt)
        assert_close(half + half, (stored + stored).tolist())
        assert_close((half + half).eq(stored + stored), [1, 1])
        var minus = Tensor.full([2], -1, dt)
        var largest = 1.0 if dt.is_unsigned() else 0.0
        assert_close(minus.maximum(half).eq(minus), [largest, largest])
    assert_close(Tensor.full([1], 300, DT.uint8), [44])
    assert_close(Tensor.full([1], 300, DT.uint8).float(), [44])
    assert_close(Tensor.full([1], 200, DT.int8).cast(DT.int32), [-56])
    assert_close(Tensor.full([1], 2.0**63, DT.uint64).float(), [2.0**63])


def test_constants_convert_as_elements() raises:
    var half = Tensor.full([2], 0.5)
    assert_close(half.bool(), [1, 1])
    assert_close(half.cast(DT.int32), [0, 0])
    assert_close(Tensor.full([1], -0.5).bool(), [1])
    assert_close(Tensor.zeros(1).bool(), [0])
    assert_close(half.logical_and(half), [1, 1])
    for dt in [DT.float16, DT.bfloat16]:
        var stored = Tensor.from_list([0.1], [1], dt)
        assert_close(Tensor.full([1], 0.1, dt).float(), stored.tolist(), 1e-9)


def test_logical_broadcast() raises:
    var x = Tensor.from_list([0, 1, 2, 0, 0, 3], [2, 3])
    var row = Tensor.from_list([1, 0, 1], [3], DT.int32)
    assert_close(x.logical_and(row), [0, 0, 1, 0, 0, 1])
    assert_close(row.logical_and(x), [0, 0, 1, 0, 0, 1])
    assert_close(x.logical_or(row), [1, 1, 1, 1, 0, 1])
    assert_equal(x.logical_or(row).dtype(), DT.bool)


def test_sign() raises:
    var flags = Tensor.from_list([1, 0], [2], DT.bool)
    assert_equal(flags.sign().dtype(), DT.bool)
    assert_close(flags.sign(), [1, 0])
    assert_close(_floats([-2.5, 0.0, 3.0]).sign(), [-1, 0, 1])
    assert_close(Tensor.from_list([0, 200], [2], DT.uint8).sign(), [0, 1])


def test_cat_checks_shapes() raises:
    var x = _m23()
    assert_close(
        Tensor.cat([x, Tensor.ones(1, 3)]), [0, 1, 2, 3, 4, 5, 1, 1, 1]
    )
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Tensor.cat([x, Tensor.ones(1, 1)])
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Tensor.cat([x, Tensor.ones(3)])
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Tensor.stack([x, Tensor.ones(2, 1)])


def test_dropout() raises:
    var x = _m23().requires_grad_()
    Tensor.train()
    try:
        var y = x.dropout(1.0)
        y.sum().backward()
        assert_close(x.grad(), [0, 0, 0, 0, 0, 0])
        assert_close(y, [0, 0, 0, 0, 0, 0])
        for p in [-0.1, 1.5]:
            with assert_raises(check=lambda (e: TensorError): e.kind == .value):
                _ = x.dropout(p)
        for v in Tensor.ones(100).dropout(0.75).tolist():
            assert_true(v == 0.0 or v == 4.0)
    finally:
        Tensor.train(False)
    assert_close(x.dropout(1.0), [0, 1, 2, 3, 4, 5])


def test_from_list_checks_the_number() raises:
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Tensor.from_list([1, 2, 3], [2, 2])
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Tensor.from_list([1, 2, 3], [2])
    with assert_raises(check=lambda (e: TensorError): e.kind == .shape):
        _ = Tensor.from_list([1, 2], [-1, -2])
    assert_shape(Tensor.from_list(List[Float64](), [0, 3]), [0, 3])


def test_put_rows_of_itself() raises:
    """Rows are read before any of them is overwritten."""
    var t = _m23()
    t.put_rows_(_ints([1, 0]), t)
    assert_close(t, [3, 4, 5, 0, 1, 2])
    # The indices are the tensor too.
    var order = _ints([2, 0, 1])
    order.put_rows_(order, _ints([5, 6, 7]))
    assert_close(order, [6, 7, 5])
    order = _ints([1, 2, 0])
    order.put_rows_(order, order)
    assert_close(order, [0, 1, 2])
    t.write_(0, 0, t)
    assert_close(t, [3, 4, 5, 0, 1, 2])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
