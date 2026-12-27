"""Times elementwise kernels, reductions, convolutions, and lookups on the
CPU and the GPU.

Each time is the best of several runs after the first, which compiles. The
activations are larger than the GPU's cache, as in training.

Run: `mojo run -I . benchmarks/gpu_kernels.mojo`. Takes about 1 GB on
each.
"""

from std.time import perf_counter_ns

from minigrad.device import Device
from minigrad.runtime.cuda import cuda
from minigrad.tensor import Tensor


def _best(f: Some[def() raises -> Tensor]) raises -> Float64:
    """The least time of a run, in milliseconds."""
    var best = 1e30
    for i in range(8):
        cuda()[].wait()
        var t = perf_counter_ns()
        var y = f().realize()
        cuda()[].wait()
        if i > 0:
            best = min(best, Float64(perf_counter_ns() - t) / 1e6)
        _ = y^
    return best


def main() raises:
    var a = Tensor.randn(256, 64, 32, 32).realize()
    var b = Tensor.randn(256, 64, 32, 32).realize()
    var small = Tensor.randn(256, 512).realize()
    var image = Tensor.randn(32, 64, 32, 32).realize()
    var weight = Tensor.randn(64, 64, 3, 3).realize()
    var wide = Tensor.randn(256, 16, 32, 32).realize()
    var few = Tensor.randn(16, 16, 3, 3).realize()
    # GPT-2's embedding, and a batch of 64 texts of 1,024 tokens.
    var table = Tensor.randn(50257, 768).realize()
    var tokens = List[Int]()
    for i in range(1 << 16):
        tokens.append(i * 7919 % 50257)
    var ids = Tensor(tokens).realize()
    var found = Tensor.randn(1 << 16, 768).realize()
    print("milliseconds (CPU, GPU, ratio); activations 256 x 64 x 32 x 32")
    for k in range(11):
        var name = String()
        var times = List[Float64]()
        for device in [Device.CPU, Device.CUDA]:
            var x = a.to(device).realize()
            var y = b.to(device).realize()
            var s = small.to(device).realize()
            var im = image.to(device).realize()
            var w = weight.to(device).realize()
            var im16 = wide.to(device).realize()
            var w16 = few.to(device).realize()
            var rows = ids.to(device).reshape(1 << 16, 1).expand(1 << 16, 768)
            var e = table.to(device).realize()
            var f = found.to(device).realize()

            def run() raises {ref name, imm} -> Tensor:
                match k:
                    case 0:
                        name = "relu"
                        return x.relu()
                    case 1:
                        name = "momentum update"
                        return x * 0.9 + y * 0.1
                    case 2:
                        name = "exp, log, sin"
                        return x.exp() + (x * x + 1.0).log() + x.sin()
                    case 3:
                        name = "sum of all"
                        return (x * y).sum()
                    case 4:
                        name = "mean per channel"
                        return x.mean(0, 2, 3)
                    case 5:
                        name = "sum over the batch"
                        return x.sum(0)
                    case 6:
                        name = "softmax 256 x 512"
                        return s.softmax()
                    case 7:
                        name = "conv 3 x 3, batch 32"
                        return im.conv2d(w, padding=1)
                    case 9:
                        name = "embedding, 65,536 tokens of width 768"
                        return e.gather(0, rows)
                    case 10:
                        name = "gradient of that embedding"
                        var g = f.uop().scatter_add(0, rows.uop(), 50257)
                        return Tensor(g)
                    case _:
                        name = "conv 3 x 3, 16 channels, batch 256"
                        return im16.conv2d(w16, padding=1)

            times.append(_best(run))
        print(t"{name} {times[0]} {times[1]} {times[0] / times[1]}")
