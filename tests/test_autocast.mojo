"""Mixed precision: which operations compute in which type, and training
with it. On the CPU, and on the GPU if there is one."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad import DT, Tensor, autocast
from minigrad import TensorError
from minigrad.device import Device
from minigrad.graph import graph
from minigrad.nn import BatchNorm, Conv2d, LayerNorm, Linear, SGD
from minigrad.runtime.cuda import cuda
from helpers import assert_close

comptime HALF = DT.bfloat16
comptime FULL = DT.float32


def _devices() -> List[Device]:
    try:
        _ = cuda()
        return [Device.CPU, Device.CUDA]
    except:
        return [Device.CPU]


def _type(x: Tensor, want: DT, what: String) raises:
    assert_true(x.dtype() == want, String(t"{what} is {x.dtype()}"))


def test_types() raises:
    """PyTorch's lists: products in 16 bits, functions that need precision
    in 32, and the rest in the type of the operands."""
    var x = Tensor.randn(4, 6).realize()
    var h = x.cast(HALF).realize()
    var w = Tensor.randn(6, 3)
    var image = Tensor.randn(2, 3, 8, 8)
    var filter = Tensor.randn(5, 3, 3, 3)
    with autocast():
        _type(x @ w, HALF, "matmul")
        _type(x.linear(w, Tensor.ones(3)), HALF, "linear")
        _type(image.conv2d(filter, Tensor.ones(5)), HALF, "conv2d")
        _type(x.cast(DT.float64) @ w, DT.float64, "a float64 product")
        _type(
            x.unsqueeze(0).scaled_dot_product_attention(
                x.unsqueeze(0), x.unsqueeze(0)
            ),
            HALF,
            "attention",
        )
        for y in [
            h.exp(),
            h.log(),
            h.pow(2.0),
            h.pow(1.7),
            h.square(),
            h.reciprocal(),
            1.0 / h,
            h.rsqrt(),
            h.softplus(),
            h.softmax(),
            h.log_softmax(),
            h.logsumexp(),
            h.sum(),
            h.layernorm(),
        ]:
            _type(y, FULL, "a function that needs precision")
        for y in [
            h.relu(),
            h + h,
            h * 2.0,
            h.mean(),
            h.std(),
            h.sigmoid(),
            h.tanh(),
            h.gelu(),
            h.silu(),
            h.max(),
        ]:
            _type(y, HALF, "what follows its operands")
        _type(h + x, FULL, "a sum of both types")
        _type(x.relu(), FULL, "relu of float32")
        _type(BatchNorm(6)(h), HALF, "BatchNorm")
        _type(LayerNorm(6)(h), FULL, "LayerNorm")
    _type(x @ w, FULL, "matmul outside")
    _type(h.exp(), HALF, "exp outside")


def test_values() raises:
    """Functions that keep 16 bits round once, at the end."""
    var x = (Tensor.randn(500) * 3.0).cast(HALF).realize()
    var wide = x.float().contiguous().realize()
    with autocast():
        assert_close(x.sigmoid(), wide.sigmoid().cast(HALF).tolist(), 0.0)
        assert_close(x.tanh(), wide.tanh().cast(HALF).tolist(), 0.0)
        assert_close(x.gelu(), wide.gelu().cast(HALF).tolist(), 0.0)
        assert_close(x.silu(), wide.silu().cast(HALF).tolist(), 0.0)
        assert_close(x.std(), wide.std().cast(HALF).tolist(), 0.0)
        assert_close(x.mean(), wide.mean().cast(HALF).tolist(), 0.0)
        assert_close(x.softmax(), wide.softmax().tolist(), 0.0)


def test_nesting() raises:
    var x = Tensor.randn(3, 3)
    with autocast(DT.float16):
        _type(x @ x, DT.float16, "outer")
        with autocast(enabled=False):
            _type(x @ x, FULL, "turned off")
            with autocast():
                _type(x @ x, HALF, "inner")
        _type(x @ x, DT.float16, "outer again")
        try:
            with autocast():
                raise Error("left by an error")
        except:
            pass
        _type(x @ x, DT.float16, "after an error")
    _type(x @ x, FULL, "after")
    with assert_raises(check=lambda (e: TensorError): e.kind == .dtype):
        with autocast(DT.float32):
            pass


struct _Net(Movable):
    """What an image model is made of."""

    var convs: List[Conv2d]
    var norms: List[BatchNorm]
    var head: Linear

    def __init__(out self, depth: Int, width: Int) raises:
        self.convs = [Conv2d(3, width, 3, padding=1, bias=False)]
        self.norms = [BatchNorm(width)]
        for _ in range(depth - 1):
            self.convs.append(Conv2d(width, width, 3, padding=1, bias=False))
            self.norms.append(BatchNorm(width))
        self.head = Linear(width, 10)

    def __call__(self, x: Tensor) raises -> Tensor:
        var h = x
        for i in range(len(self.convs)):
            h = self.norms[i](self.convs[i](h)).relu()
        return self.head(h.mean(2, 3))

    def parameters(self) -> List[Tensor]:
        var out = self.head.parameters()
        for c in self.convs:
            out.extend(c.parameters())
        for n in self.norms:
            out.extend(n.parameters())
        return out^


def test_gradients() raises:
    """Those of parameters are `float32`, near those computed in it, and
    the same whether `backward` is called in the context or after it."""
    for device in _devices():
        Tensor.manual_seed(3)
        var net = _Net(3, 16)
        for p in net.parameters():
            _ = p.to_(device)
        var x = Tensor.randn(8, 3, 12, 12).to(device).realize()
        var y = Tensor.randint([8], 0, 10).to(device).realize()
        var weights = List[Tensor]()
        for c in net.convs:
            weights.append(c.weight)
        weights.append(net.head.weight)
        weights.append(net.norms[1].weight)
        for w in weights:
            _ = w.requires_grad_()
        Tensor.train(True)
        var all = List[List[Tensor]]()
        for way in range(3):
            var grads: List[Tensor]
            var context = autocast(enabled=way > 0)
            with context:
                var loss = net(x).sparse_categorical_crossentropy(y)
                _type(loss, FULL, "the loss")
                if way == 2:
                    grads = loss.gradient(weights)
                else:
                    with autocast(enabled=False):
                        grads = loss.gradient(weights)
            Tensor.realize_all(grads)
            all.append(grads^)
        Tensor.train(False)
        for i in range(len(weights)):
            ref full = all[0][i]
            ref mixed = all[1][i]
            _type(mixed, FULL, "a gradient")
            var error = (full - mixed).square().sum().sqrt().item()
            var size = full.square().sum().sqrt().item()
            assert_true(error > 0.0, "nothing was rounded")
            # PyTorch's own differ by 6 to 14% in such a network: the
            # gradients are small sums of large terms.
            assert_true(error < 0.2 * size, String(t"{i}: {error} of {size}"))
            assert_equal(all[2][i].tolist(), mixed.tolist())


def test_attention_of_similar_keys() raises:
    """Keys that differ by little next to their size: with scores rounded to
    16 bits, the gradients would be off by 30 to 50%."""
    for device in _devices():
        Tensor.manual_seed(7)
        var shared = Tensor.randn(1, 1, 32) * 8.0
        var q = (Tensor.randn(4, 9, 32) + shared).to(device).realize()
        var k = (Tensor.randn(4, 9, 32) * 0.3 + shared).to(device).realize()
        var v = Tensor.randn(4, 9, 32).to(device).realize()
        var c = Tensor.randn(4, 9, 32).to(device).realize()
        # Rounded beforehand, so that only what attention rounds differs.
        q = q.cast(HALF).float().realize()
        k = k.cast(HALF).float().realize()
        v = v.cast(HALF).float().realize()
        var inputs: List[Tensor] = [q, k, v]
        for x in inputs:
            _ = x.requires_grad_()
        var all = List[List[Tensor]]()
        for enabled in [False, True]:
            var y: Tensor
            with autocast(enabled=enabled):
                y = q.scaled_dot_product_attention(k, v)
            var out = (y.float() * c).sum().gradient(inputs)
            out.append(y.float())
            Tensor.realize_all(out)
            all.append(out^)
        for i in range(4):
            var error = (all[0][i] - all[1][i]).square().sum().sqrt().item()
            var size = all[0][i].square().sum().sqrt().item()
            assert_true(error < 0.08 * size, String(t"{i}: {error} of {size}"))


def test_attention_of_halves() raises:
    """Outside `autocast` too, only the result is rounded."""
    var q = Tensor.randn(2, 5, 8).cast(HALF).realize()
    var k = Tensor.randn(2, 6, 8).cast(HALF).realize()
    var y = q.scaled_dot_product_attention(k, k)
    _type(y, HALF, "attention of bfloat16")
    var full = q.float().scaled_dot_product_attention(k.float(), k.float())
    assert_close(y, full.tolist(), 0.02)


def test_training() raises:
    """A model learns, without the graph growing, and its activations take
    half the memory."""
    var g = graph()
    for device in _devices():
        var peaks = List[Int]()
        var last = List[Float64]()
        for enabled in [False, True]:
            Tensor.manual_seed(5)
            var net = _Net(6, 16)
            for p in net.parameters():
                _ = p.to_(device)
            var x = Tensor.randn(16, 3, 16, 16).to(device).realize()
            var y = Tensor.randint([16], 0, 10).to(device).realize()
            var opt = SGD(net.parameters(), lr=0.1)
            Tensor.train(True)
            var losses = List[Float64]()
            var nodes = 0
            for step in range(8):
                var start = g[].live_bytes
                g[].stats.bytes_peak = start
                opt.zero_grad()
                var loss: Tensor
                with autocast(enabled=enabled):
                    loss = net(x).sparse_categorical_crossentropy(y)
                loss.backward()
                opt.step([loss])
                losses.append(loss.item())
                if step == 3:
                    nodes = g[].live_nodes()
                elif step > 3:
                    assert_equal(g[].live_nodes(), nodes)
                if step == 7:
                    peaks.append(g[].stats.bytes_peak - start)
            Tensor.train(False)
            assert_true(losses[7] < losses[0] - 0.15, String(t"{losses}"))
            last.append(losses[7])
        assert_true(abs(last[1] - last[0]) < 0.02, String(t"{last}"))
        assert_true(
            peaks[1] * 100 < peaks[0] * 65, String(t"{device}: {peaks}")
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
