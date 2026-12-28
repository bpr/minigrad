"""Sliding windows, convolution, and pooling against direct loops."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import TensorError
from minigrad.dtype import DT
from minigrad.graph import graph
from minigrad.nn import BatchNorm, Conv2d
from minigrad.tensor import Tensor
from helpers import assert_close, assert_shape


def _seq(shape: List[Int], dtype: DT = DT.float32) raises -> Tensor:
    """Distinct, non-monotone values."""
    var n = 1
    for s in shape:
        n *= s
    var d = List[Float64]()
    for i in range(n):
        d.append(Float64((i * 37) % 23) * 0.25 - 2.0 + 0.01 * Float64(i))
    return Tensor.from_list(d, shape, dtype)


def conv_reference(
    x: List[Float64],
    xs: List[Int],
    w: List[Float64],
    ws: List[Int],
    groups: Int,
    stride: Int,
    dilation: Int,
    padding: Int,
) -> List[Float64]:
    """A 2-d convolution by its definition."""
    var bs = xs[0]
    var h = xs[2]
    var wd = xs[3]
    var cout = ws[0]
    var cin = ws[1]
    var kh = ws[2]
    var kw = ws[3]
    var oh = (h + 2 * padding - dilation * (kh - 1) - 1) // stride + 1
    var ow = (wd + 2 * padding - dilation * (kw - 1) - 1) // stride + 1
    var rcout = cout // groups
    var out = List[Float64]()
    for b in range(bs):
        for co in range(cout):
            var grp = co // rcout
            for oy in range(oh):
                for ox in range(ow):
                    var s = 0.0
                    for ci in range(cin):
                        for ky in range(kh):
                            for kx in range(kw):
                                var iy = oy * stride + ky * dilation - padding
                                var ix = ox * stride + kx * dilation - padding
                                if iy < 0 or iy >= h or ix < 0 or ix >= wd:
                                    continue
                                var c = grp * cin + ci
                                s += x[((b * xs[1] + c) * h + iy) * wd + ix] * (
                                    w[((co * cin + ci) * kh + ky) * kw + kx]
                                )
                    out.append(s)
    return out^


def check_conv(
    xs: List[Int],
    ws: List[Int],
    groups: Int,
    stride: Int,
    dilation: Int,
    padding: Int,
) raises:
    var x = _seq(xs)
    var w = _seq(ws)
    var got = x.conv2d(w, None, groups, stride, dilation, padding)
    var expect = conv_reference(
        x.tolist(), xs, w.tolist(), ws, groups, stride, dilation, padding
    )
    assert_close(got, expect, 1e-3)


def test_conv_basic() raises:
    check_conv([2, 3, 6, 5], [4, 3, 3, 3], 1, 1, 1, 0)


def test_conv_padding() raises:
    check_conv([2, 3, 6, 5], [4, 3, 3, 3], 1, 1, 1, 1)
    check_conv([1, 2, 5, 5], [3, 2, 5, 5], 1, 1, 1, 2)


def test_conv_stride() raises:
    check_conv([2, 3, 7, 8], [4, 3, 3, 3], 1, 2, 1, 0)
    check_conv([2, 3, 7, 8], [4, 3, 3, 3], 1, 2, 1, 1)
    check_conv([1, 1, 9, 9], [2, 1, 2, 2], 1, 3, 1, 0)


def test_conv_dilation() raises:
    check_conv([1, 2, 9, 8], [3, 2, 3, 3], 1, 1, 2, 0)
    check_conv([1, 2, 9, 8], [3, 2, 3, 3], 1, 2, 2, 2)


def test_conv_groups() raises:
    check_conv([2, 4, 5, 5], [6, 2, 3, 3], 2, 1, 1, 1)
    check_conv([1, 3, 5, 5], [3, 1, 3, 3], 3, 1, 1, 0)


def test_conv_1x1() raises:
    check_conv([2, 3, 4, 4], [5, 3, 1, 1], 1, 1, 1, 0)


def test_conv_bias_and_layer() raises:
    var x = _seq([1, 1, 3, 3])
    var w = Tensor.ones(2, 1, 2, 2)
    var b: List[Float64] = [10, 20]
    var y = x.conv2d(w, Tensor(b))
    assert_shape(y, [1, 2, 2, 2])
    var nob = x.conv2d(w).tolist()
    assert_close(
        y,
        [
            nob[0] + 10,
            nob[1] + 10,
            nob[2] + 10,
            nob[3] + 10,
            nob[4] + 20,
            nob[5] + 20,
            nob[6] + 20,
            nob[7] + 20,
        ],
    )
    var layer = Conv2d(3, 8, 3, padding=1)
    assert_shape(layer(Tensor.rand(2, 3, 6, 6)), [2, 8, 6, 6])
    assert_equal(len(layer.parameters()), 2)


def test_conv_uses_gemm() raises:
    """The convolution kernel is recognized as a contraction."""
    var x = _seq([2, 3, 6, 5])
    var w = _seq([4, 3, 3, 3])
    var before = graph()[].stats.gemm_kernels
    _ = x.conv2d(w).realize()
    assert_equal(graph()[].stats.gemm_kernels, before + 1)


def test_pool() raises:
    var d: List[Float64] = [
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
    ]
    var x = Tensor.from_list(d, [1, 1, 4, 4])
    assert_close(x.max_pool2d(), [6, 8, 14, 16])
    assert_close(x.avg_pool2d(), [3.5, 5.5, 11.5, 13.5])
    assert_close(x.max_pool2d(2, 1), [6, 7, 8, 10, 11, 12, 14, 15, 16])
    assert_close(x.max_pool2d(3, 1), [11, 12, 15, 16])
    assert_close(x.avg_pool2d(3, 1), [6, 7, 10, 11])
    # A 5x5 input pooled by 2 drops the last row and column.
    assert_shape(_seq([1, 1, 5, 5]).max_pool2d(), [1, 1, 2, 2])
    assert_shape(_seq([2, 3, 7, 6]).max_pool2d(3, 2), [2, 3, 3, 2])


def check_grad[
    F: def(Tensor) raises -> Tensor
](f: F, shape: List[Int], tol: Float64 = 1e-6) raises:
    var x0 = _seq(shape, DT.float64)
    var data = x0.tolist()
    var x = Tensor.from_list(data, shape, DT.float64).requires_grad_()
    f(x).backward()
    var got = x.grad().tolist()
    var eps = 1e-6
    for i in range(len(data)):
        var hi = data.copy()
        var lo = data.copy()
        hi[i] += eps
        lo[i] -= eps
        var num = (
            f(Tensor.from_list(hi, shape, DT.float64)).item()
            - f(Tensor.from_list(lo, shape, DT.float64)).item()
        ) / (2 * eps)
        var d = got[i] - num
        if d < 0:
            d = -d
        var scale = num if num > 0 else -num
        if not (d <= tol * (1.0 + scale)):
            raise Error(
                t"d/dx[{i}]: backward gave {got[i]}, finite differences {num}"
            )


def f_conv_x(x: Tensor) raises -> Tensor:
    var w = _seq([3, 2, 3, 3], DT.float64)
    return (
        x.conv2d(w, None, 1, 1, 1, 1) * _seq([1, 3, 5, 4], DT.float64)
    ).sum()


def f_conv_w(w: Tensor) raises -> Tensor:
    var x = _seq([2, 2, 5, 4], DT.float64)
    return (
        x.conv2d(w, None, 1, 1, 1, 0) * _seq([2, 3, 3, 2], DT.float64)
    ).sum()


def f_conv_strided_x(x: Tensor) raises -> Tensor:
    var w = _seq([2, 2, 3, 3], DT.float64)
    return (
        x.conv2d(w, None, 1, 2, 1, 1) * _seq([1, 2, 3, 3], DT.float64)
    ).sum()


def f_conv_dilated_groups_x(x: Tensor) raises -> Tensor:
    var w = _seq([4, 1, 2, 2], DT.float64)
    return (
        x.conv2d(w, None, 2, 1, 2, 0) * _seq([1, 4, 4, 3], DT.float64)
    ).sum()


def f_maxpool(x: Tensor) raises -> Tensor:
    return (x.max_pool2d() * _seq([1, 2, 2, 2], DT.float64)).sum()


def f_maxpool_overlap(x: Tensor) raises -> Tensor:
    return (x.max_pool2d(3, 2) * _seq([1, 2, 2, 2], DT.float64)).sum()


def f_avgpool(x: Tensor) raises -> Tensor:
    return (x.avg_pool2d(2, 1) * _seq([1, 2, 3, 4], DT.float64)).sum()


def test_grad_conv_input() raises:
    check_grad(f_conv_x, [1, 2, 5, 4])


def test_grad_conv_weight() raises:
    check_grad(f_conv_w, [3, 2, 3, 3])


def test_grad_conv_strided() raises:
    check_grad(f_conv_strided_x, [1, 2, 6, 5])


def test_grad_conv_dilated_groups() raises:
    check_grad(f_conv_dilated_groups_x, [1, 2, 6, 5])


def test_grad_pool() raises:
    check_grad(f_maxpool, [1, 2, 4, 5])
    check_grad(f_maxpool_overlap, [1, 2, 5, 6])
    check_grad(f_avgpool, [1, 2, 4, 5])


def test_batchnorm() raises:
    var bn = BatchNorm(3)
    var x = _seq([4, 3, 2, 2])
    assert_equal(len(bn.parameters()), 4)
    Tensor.train(True)
    var y = bn(x)
    # Per channel: zero mean and unit variance over batch and space.
    assert_close(y.mean(0, 2, 3), [0, 0, 0], 1e-4)
    assert_close((y * y).mean(0, 2, 3), [1, 1, 1], 1e-3)
    var rm = bn.running_mean.tolist()
    var xm = x.mean(0, 2, 3).tolist()
    assert_close(bn.running_mean, [0.1 * xm[0], 0.1 * xm[1], 0.1 * xm[2]], 1e-5)
    Tensor.train(False)
    # In eval mode the running estimates are used, so a constant input
    # is not normalized to zero.
    var z = bn(Tensor.ones(1, 3, 1, 1))
    assert_close(
        z,
        [
            (1.0 - rm[0]) / bn.running_var.tolist()[0] ** 0.5,
            (1.0 - rm[1]) / bn.running_var.tolist()[1] ** 0.5,
            (1.0 - rm[2]) / bn.running_var.tolist()[2] ** 0.5,
        ],
        1e-3,
    )


def f_batchnorm_layer(x: Tensor) raises -> Tensor:
    """Through the layer in training mode: the batch statistics depend
    on the input, and the gradient must flow through them."""
    Tensor.train(True)
    var bn = BatchNorm(2)
    bn.weight = _seq([2], DT.float64)
    bn.bias = _seq([2], DT.float64) * 0.5
    bn.running_mean = bn.running_mean.cast(DT.float64)
    bn.running_var = bn.running_var.cast(DT.float64)
    var out = (bn(x) * _seq([3, 2, 2, 2], DT.float64)).sum()
    Tensor.train(False)
    return out


def test_grad_batchnorm_layer() raises:
    check_grad(f_batchnorm_layer, [3, 2, 2, 2], 1e-5)


def test_batchnorm_of_many() raises:
    """A batch repeated 1024 times has the same statistics, so the same
    outputs, and the same gradient for each element. It is large enough
    that its kernels compute the centered input again
    (`RECOMPUTE_ELEMENTS`); the original is not."""
    comptime TIMES = 1024
    Tensor.train(True)
    var x = _seq([3, 2, 2, 2], DT.float64).realize()
    var many = Tensor.cat(List[Tensor](length=TIMES, fill=x), 0).realize()
    var goal = _seq([3, 2, 2, 2], DT.float64).realize()
    var goals = Tensor.cat(List[Tensor](length=TIMES, fill=goal), 0).realize()

    def run(x: Tensor, goal: Tensor) raises -> List[Tensor]:
        var bn = BatchNorm(2)
        bn.weight = _seq([2], DT.float64).realize()
        bn.bias = (_seq([2], DT.float64) * 0.5).realize()
        bn.running_mean = bn.running_mean.cast(DT.float64)
        bn.running_var = bn.running_var.cast(DT.float64)
        var y = bn(x)
        var out = (y.relu() * goal).sum().gradient([x, bn.weight, bn.bias])
        out.append(y)
        out.append(bn.running_mean)
        Tensor.realize_all(out)
        return out^

    var one = run(x, goal)
    var all = run(many, goals)
    Tensor.train(False)
    for i in [0, 3]:
        assert_close(all[i].slice(0, 0, 3), one[i].tolist(), 1e-9)
        assert_close(
            all[i].slice(0, 3 * (TIMES - 1), 3 * TIMES), one[i].tolist(), 1e-9
        )
    assert_close(all[1] / Float64(TIMES), one[1].tolist(), 1e-9)
    assert_close(all[2] / Float64(TIMES), one[2].tolist(), 1e-9)
    assert_close(all[4], one[4].tolist(), 1e-9)


def test_memory_of_a_training_step() raises:
    """Each layer keeps the output of its convolution and the (padded)
    input for its backward pass, and neither the centered nor the
    normalized values, nor a gradient after its last use."""
    comptime LAYERS = 8
    var each = 4 * 16 * 32 * 32 * 4  # the bytes of one layer's values
    Tensor.train(True)
    var convs = List[Conv2d]()
    var norms = List[BatchNorm]()
    var weights = List[Tensor]()
    for _ in range(LAYERS):
        convs.append(Conv2d(16, 16, 3, padding=1, bias=False))
        norms.append(BatchNorm(16))
        weights.append(convs[len(convs) - 1].weight)
        weights.append(norms[len(norms) - 1].weight)
        weights.append(norms[len(norms) - 1].bias)
    Tensor.realize_all(weights)
    var x = Tensor.randn(4, 16, 32, 32).realize()
    for _ in range(2):  # the second time from the schedule cache
        graph()[].stats.bytes_peak = 0
        var h = x
        for i in range(LAYERS):
            h = norms[i](convs[i](h)).relu()
        var out = h.square().sum().gradient(weights)
        for norm in norms:
            out.append(norm.running_mean)
            out.append(norm.running_var)
        _ = h^
        Tensor.realize_all(out)
        var layers = Float64(graph()[].stats.bytes_peak) / Float64(each)
        # Two for each layer, the padding, and the few being computed.
        assert_true(layers < 2.2 * LAYERS + 5, String(layers))
    Tensor.train(False)


def test_gradient_of_a_realized_neighbor() raises:
    """Realizing what depends on a convolution leaves its history to
    whoever still has the convolution itself."""
    var x = Tensor.randn(2, 3, 8, 8).realize()
    var w = Tensor.randn(4, 3, 3, 3).realize()
    var want = x.conv2d(w).sum().gradient([w])[0].tolist()
    var y = x.conv2d(w)
    _ = y.square().sum().realize()
    assert_close(y.sum().gradient([w])[0], want, 1e-4)
    # And of gelu, whose input is not a buffer.
    var z = (x * 2.0).gelu()
    _ = z.square().sum().realize()
    var grad = z.sum().gradient([x])[0].tolist()
    assert_close((x * 2.0).gelu().sum().gradient([x])[0], grad, 1e-6)


def test_max_pool_gradient_with_ties() raises:
    """The gradient of overlapping windows is that of the operations that
    compute them: shared among ties, and zero for input that no window
    reaches."""
    var sizes: List[Tuple[Int, Int]] = [(2, 1), (3, 1), (3, 2), (5, 2), (4, 3)]
    for size in sizes:
        var kernel = size[0]
        var stride = size[1]
        var d = List[Float64]()
        for i in range(2 * 3 * 9 * 8):
            d.append(Float64((i * 37) % 11 % 4))  # many ties, many zeros
        var x = Tensor.from_list(d, [2, 3, 9, 8], DT.float64)
        var windows = x._pool([kernel, kernel], [stride, stride], [1, 1])
        var expected = windows.max(5).max(4)
        var got = x.max_pool2d(kernel, stride)
        var weights = _seq(got.shape(), DT.float64)
        var grad = (got * weights).sum().gradient([x])[0]
        assert_close(got, expected.tolist())
        # `max` over two dimensions at once shares among all the ties, as
        # `max_pool2d` does; one after the other would not.
        var ties = windows.eq(
            got.unsqueeze(-1).unsqueeze(-1).expand(windows.shape())
        ).cast(DT.float64)
        var share = ties / ties.sum(5).sum(4).unsqueeze(-1).unsqueeze(-1)
        var each = share * weights.unsqueeze(-1).unsqueeze(-1)
        var sums = List[Float64](length=len(d), fill=0.0)
        var e = each.detach().tolist()
        var rows = got.shape()[2]
        var cols = got.shape()[3]
        for i in range(len(e)):
            var kx = i % kernel
            var ky = i // kernel % kernel
            var w = i // (kernel * kernel)
            var col = w % cols
            var row = w // cols % rows
            var plane = w // (cols * rows)
            sums[(plane * 9 + row * stride + ky) * 8 + col * stride + kx] += e[
                i
            ]
        assert_close(grad, sums, 1e-9)


def test_gradient_after_an_error() raises:
    """A step that an index out of range stopped has no gradient, or a
    right one, but does not crash."""
    var x = Tensor.randn(1, 1, 4, 4).realize()
    var w = Tensor.randn(1, 1, 3, 3).realize()
    var index = Tensor.from_list([99], [1, 1], DT.int32)
    var loss = x.conv2d(w).reshape(1, 4).gather(1, index).sum()
    with assert_raises(check=lambda (e: TensorError): e.kind == .index):
        _ = loss.item()
    with assert_raises(check=lambda (e: TensorError): e.kind == .state):
        _ = loss.gradient([w])[0].tolist()


def test_avg_pool_of_narrow_types() raises:
    """The sum of a window may be more than the type holds."""
    for dt in [DT.uint8, DT.int8, DT.bool]:
        var v = 1.0 if dt.is_bool() else 100.0
        var x = Tensor.full([1, 1, 4, 4], v, dt).contiguous().realize()
        var y = x.avg_pool2d(4)
        assert_equal(y.dtype(), DT.float32)
        assert_close(y, [v])
    var big = Tensor.full([1, 1, 2, 2], 60000, DT.float16).contiguous()
    assert_equal(big.avg_pool2d(2).dtype(), DT.float16)
    assert_close(big.realize().avg_pool2d(2), [60000])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
