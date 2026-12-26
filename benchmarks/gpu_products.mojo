"""Times large products and 3 x 3 convolutions with their gradients on the
GPU, at each precision of `set_float32_matmul_precision`: the best of several
runs, in ms, and in trillions of multiplications and additions a second.

Run: `mojo run -I . benchmarks/gpu_products.mojo`. Takes about 2 GB.
"""

from std.time import perf_counter_ns

from minigrad import Tensor, set_float32_matmul_precision
from minigrad.runtime.cuda import cuda


def _best(f: Some[def() raises -> Tensor]) raises -> Float64:
    """The least time of a run, in milliseconds."""
    var best = 1e30
    for i in range(12):
        cuda()[].wait()
        var t = perf_counter_ns()
        var y = f().realize()
        cuda()[].wait()
        if i > 0:
            best = min(best, Float64(perf_counter_ns() - t) / 1e6)
        _ = y^
    return best


def _report(name: String, operations: Int, times: List[Float64]):
    var line = name
    for t in times:
        line += String(
            t" | {round(t, 3)} ms, {round(2e-9 * Float64(operations) / t, 1)}"
        )
    print(line)


def main() raises:
    var names: List[String] = ["highest", "high", "medium"]
    print("shape | highest | high | medium")
    for n in [1024, 4096]:
        var a = Tensor.randn(n, n).to("CUDA").realize()
        var b = Tensor.randn(n, n).to("CUDA").realize()

        def product() raises {imm} -> Tensor:
            return a.dot(b)

        var times = List[Float64]()
        for name in names:
            set_float32_matmul_precision(name)
            times.append(_best(product))
        _report(String(t"product {n}"), n * n * n, times)
    # Channels and side, in a ResNet-18 for small images, batch 256.
    for c in [[64, 32], [128, 16], [256, 8], [512, 4]]:
        var ch = c[0]
        var side = c[1]
        var x = Tensor.randn(256, ch, side, side).to("CUDA").realize()
        var w = Tensor.randn(ch, ch, 3, 3).to("CUDA").realize()
        _ = x.requires_grad_()
        _ = w.requires_grad_()
        var up = Tensor.randn(256, ch, side, side).to("CUDA").realize()

        def forward() raises {imm} -> Tensor:
            return x.conv2d(w, padding=1)

        def to_image() raises {imm} -> Tensor:
            _ = x.zero_grad()
            (x.conv2d(w, padding=1) * up).sum().backward()
            return x.grad()

        def to_filter() raises {imm} -> Tensor:
            _ = w.zero_grad()
            (x.conv2d(w, padding=1) * up).sum().backward()
            return w.grad()

        var operations = 256 * side * side * 9 * ch * ch
        for k in range(3):
            var times = List[Float64]()
            for name in names:
                set_float32_matmul_precision(name)
                times.append(
                    _best(forward) if k
                    == 0 else (_best(to_image) if k == 1 else _best(to_filter))
                )
            var what = ["forward", "to the image", "to the filter"][k]
            _report(String(t"{ch} x {side} x {side} {what}"), operations, times)
