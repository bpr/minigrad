"""Shared test helpers."""

from std.testing import assert_equal, assert_true

from minigrad.tensor import Tensor


def assert_close(t: Tensor, expect: List[Float64], atol: Float64 = 1e-5) raises:
    """Checks a tensor's elements, in row-major order, against `expect`."""
    var got = t.tolist()
    assert_equal(len(got), len(expect))
    for i in range(len(got)):
        var d = got[i] - expect[i]
        if d < 0:
            d = -d
        if not (
            d <= atol + 1e-5 * (expect[i] if expect[i] > 0 else -expect[i])
        ):
            raise Error(
                t"element {i}: got {got[i]}, expected {expect[i]} (all: {got})"
            )


def assert_shape(t: Tensor, expect: List[Int]) raises:
    """Checks a tensor's shape."""
    assert_equal(t.shape(), expect)


def deep_step(x: Tensor, w: List[Tensor]) raises -> List[Tensor]:
    """The loss and gradients of layers of a kind that keep, for the
    backward pass, what follows cheaply from other values kept."""
    var h = x
    for i in range(len(w)):
        h = h.conv2d(w[i], None, 1, 1, 1, 1)
        var mean = h.mean([0, 2, 3], keepdim=True)
        h = ((h - mean) * 0.5 + 0.1).relu() + h * 0.25
    var loss = h.square().mean()
    var out = loss.gradient(w)
    out.append(loss)
    Tensor.realize_all(out)
    return out^
