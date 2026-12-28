"""Tensors on the GPU: copies there and back, which operands may meet,
gradients and training across devices, and the memory they take. Without a
GPU only the first test runs."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import graph
from minigrad.jit import MiniJit
from minigrad.nn import Adam, BatchNorm, Conv2d, Linear, SGD, collect
from minigrad.runtime.cuda import MIB, cuda
from minigrad.tensor import Tensor
from helpers import assert_close


def _has_gpu() -> Bool:
    try:
        _ = cuda()
        return True
    except e:
        print("skipped:", e)
        return False


def _seq(shape: List[Int], dtype: DT = DT.float32) raises -> Tensor:
    var n = 1
    for s in shape:
        n *= s
    var d = List[Float64]()
    for i in range(n):
        d.append(Float64((i * 37) % 23))
    return Tensor.from_list(d, shape, dtype)


def _raises_about(text: String, f: Some[def() raises -> None]) raises:
    """Checks that `f` raises an error that mentions `text`."""
    var message = String("nothing raised")
    try:
        f()
    except e:
        message = String(e)
    assert_true(text in message, message)


def _assert_near(
    got: List[Float64], want: List[Float64], tolerance: Float64
) raises:
    """Checks that numbers agree, to a tolerance relative to 1 or to their
    size if that is more."""
    assert_equal(len(got), len(want))
    for i in range(len(got)):
        var limit = tolerance * max(1.0, abs(want[i]))
        if not abs(got[i] - want[i]) <= limit:
            raise Error(t"element {i}: got {got[i]}, expected {want[i]}")


def test_names() raises:
    assert_true(Device.named("cpu") == Device.CPU)
    assert_true(Device.named("CUDA") == Device.CUDA)
    with assert_raises(check=lambda (e: TensorError): e.kind == .device):
        _ = Device.named("TPU")
    var x = _seq([3])
    assert_true(x.device() == Device.CPU)
    assert_true(x.to("CPU").uop() == x.uop())
    assert_true(Tensor.ones(2).device() == Device.CPU)


def test_round_trip() raises:
    if not _has_gpu():
        return
    for c in range(DT.COUNT):
        var x = _seq([5, 7], DT(c))
        var y = x.to("CUDA").realize()
        assert_true(y.device() == Device.CUDA)
        assert_true(x.device() == Device.CPU)
        assert_true(y.dtype() == DT(c))
        var staged = graph()[].stats.kernels_staged
        assert_equal(y.tolist(), x.tolist())
        assert_equal(y.to("CPU").tolist(), x.tolist())
        assert_equal(graph()[].stats.kernels_staged, staged)
    # A scalar, no elements, a constant, and a constant under a pad.
    assert_equal(Tensor(2.5).to("CUDA").item(), 2.5)
    assert_equal(len(Tensor.empty([0, 3]).to("CUDA").tolist()), 0)
    assert_close(Tensor.full([3], 4.0).to("CUDA"), [4.0, 4.0, 4.0])
    assert_close(Tensor.ones(1).pad([1, 1]).to("CUDA"), [0.0, 1.0, 0.0])


def test_views() raises:
    if not _has_gpu():
        return
    var x = _seq([4, 6])
    var y = x.to("CUDA")
    # A view of a tensor on either side, copied across.
    assert_equal(
        x.transpose(0, 1).to("CUDA").tolist(), x.transpose(0, 1).tolist()
    )
    assert_equal(y.transpose(0, 1).tolist(), x.transpose(0, 1).tolist())
    assert_equal(y.slice(0, 1, 3).tolist(), x.slice(0, 1, 3).tolist())
    # Copying a view leaves it a view: it still sees in-place writes.
    var base = Tensor.empty([4]).realize()
    base.write_(0, 0, Tensor.from_list([1.0, 2.0, 3.0, 4.0], [4]))
    var view = base.slice(0, 1, 3)
    var there = view.to("CUDA").realize()
    base.write_(0, 1, Tensor.from_list([9.0], [1]))
    assert_close(view, [9.0, 3.0])
    assert_close(there, [2.0, 3.0])


def test_operands() raises:
    if not _has_gpu():
        return
    var x = _seq([3, 4])
    var y = x.to("CUDA")

    def mix() raises {imm}:
        _ = x + y

    _raises_about("different devices", mix)

    def select() raises {imm}:
        _ = x.ge(3.0).where(y, 0.0)

    _raises_about("different devices", select)

    def product() raises {imm}:
        _ = x.dot(y.transpose(0, 1))

    _raises_about("different devices", product)

    def give() raises {imm}:
        _ = y.contiguous().assign(x)

    _raises_about("assign from CPU", give)
    # Constants go with either, computed with or not, realized or not.
    var z = (y * 2.0 + Tensor.ones(3, 4)).sum(1)
    assert_true(z.device() == Device.CUDA)
    assert_equal(z.tolist(), (x * 2.0 + 1.0).sum(1).tolist())
    var padded = Tensor.ones(1, 4).pad([1, 1, 0, 0])
    var total = padded.sum()
    assert_equal((y * padded + total).tolist(), (x * padded + total).tolist())
    assert_true(y.zeros_like().contiguous().device() == Device.CUDA)
    assert_true((y.zeros_like() + 1.0).contiguous().device() == Device.CUDA)


def test_same_structure() raises:
    """The schedule cache keeps the devices of equal graphs apart."""
    if not _has_gpu():
        return
    var x = _seq([8])
    var y = x.to("CUDA").realize()
    for _ in range(2):
        var a = (x * 3.0 + 1.0).realize()
        var b = (y * 3.0 + 1.0).realize()
        assert_true(a.device() == Device.CPU)
        assert_true(b.device() == Device.CUDA)
        assert_equal(a.tolist(), b.tolist())


def test_host_only() raises:
    if not _has_gpu():
        return
    var y = _seq([3, 4]).to("CUDA").contiguous().realize()
    var row = Tensor.from_list([1.0], [1], DT.int32)

    def pointer() raises {imm}:
        _ = y.data_ptr()

    _raises_about("data_ptr() works on the CPU only", pointer)

    def write() raises {imm}:
        y.write_(0, row, Tensor.ones(1, 4))

    _raises_about("write_() works on the CPU only", write)

    def put() raises {imm}:
        y.put_rows_(row, Tensor.ones(1, 4))

    _raises_about("put_rows_() works on the CPU only", put)


def test_lookups() raises:
    """Lookups and their gradients run where the tensor is."""
    if not _has_gpu():
        return
    var staged = graph()[].stats.kernels_staged
    var x = _seq([4, 3]).contiguous().realize().requires_grad_()
    var y = _seq([4, 3]).to("CUDA").contiguous().realize().requires_grad_()
    var rows: List[Int] = [2, 0, 2]
    var a = x.take_rows(rows) * 2.0
    var b = y.take_rows(rows) * 2.0
    a.square().sum().backward()
    b.square().sum().backward()
    assert_true(b.device() == Device.CUDA)
    assert_true(y.grad().device() == Device.CUDA)
    assert_equal(y.grad().tolist(), x.grad().tolist())
    assert_equal(b.tolist(), a.tolist())
    assert_equal(graph()[].stats.kernels_staged, staged)
    # The indices have to be there too.
    var there = Tensor(rows)

    def mix() raises {imm}:
        _ = y.take_rows(there)

    _raises_about("different devices", mix)


def test_helpers_follow() raises:
    """Operations that make tensors of their own make them beside their
    input."""
    if not _has_gpu():
        return
    var x = _seq([5, 5])
    var y = x.to("CUDA")
    assert_equal(y.argmax(1).tolist(), x.argmax(1).tolist())
    assert_equal(y.tril().tolist(), x.tril().tolist())
    assert_equal(y.triu(1).tolist(), x.triu(1).tolist())
    var q = x.reshape(1, 5, 5) * 0.1
    var p = y.reshape(1, 5, 5) * 0.1
    _assert_near(
        p.scaled_dot_product_attention(p, p, is_causal=True).tolist(),
        q.scaled_dot_product_attention(q, q, is_causal=True).tolist(),
        1e-6,
    )
    Tensor.train()
    Tensor.manual_seed(5)
    var a = x.dropout(0.5).tolist()
    Tensor.manual_seed(5)
    var b = y.dropout(0.5).tolist()
    Tensor.train(False)
    assert_equal(a, b)


def test_gradient() raises:
    if not _has_gpu():
        return
    var x = _seq([3, 4]).requires_grad_()
    var w = _seq([4, 2]).to("CUDA").realize().requires_grad_()
    x.to("CUDA").dot(w).sum().backward()
    assert_true(x.grad().device() == Device.CPU)
    assert_true(w.grad().device() == Device.CUDA)
    var u = _seq([3, 4]).requires_grad_()
    var v = _seq([4, 2]).requires_grad_()
    u.dot(v).sum().backward()
    assert_equal(x.grad().tolist(), u.grad().tolist())
    assert_equal(w.grad().tolist(), v.grad().tolist())


def test_move_in_place() raises:
    if not _has_gpu():
        return
    var x = _seq([3]).requires_grad_()
    var same = x
    (x * x).sum().backward()
    _ = x.to_("CUDA")
    assert_true(same.device() == Device.CUDA)
    assert_true(x.grad().device() == Device.CUDA)
    # Gradients go on accumulating.
    (x * x).sum().backward()
    assert_equal(x.grad().tolist(), (x * 4.0).tolist())
    _ = x.to_("CPU")
    assert_true(x.device() == Device.CPU)
    assert_equal(x.tolist(), _seq([3]).tolist())


def _train(gpu: Bool, use_jit: Bool, adam: Bool) raises -> List[Float64]:
    """Six steps of a small convolutional model; returns the losses, the
    weights, and the batch normalization's statistics."""
    Tensor.manual_seed(3)
    Tensor.train()
    # No bias: the normalization cancels it, so its gradient is rounding
    # error, which Adam would scale up to steps of full size.
    var conv = Conv2d(2, 4, 3, padding=1, bias=False)
    var norm = BatchNorm(4)
    var last = Linear(4 * 4 * 4, 3)
    var params = collect(conv, norm, last)
    var device = Device.CUDA if gpu else Device.CPU
    for p in params:
        _ = p.to_(device)
    var sgd = SGD(params, lr=0.05, momentum=0.9)
    var adm = Adam(params, lr=0.01)
    var jit = MiniJit()
    var out = List[Float64]()

    def step(
        xs: List[Tensor],
    ) raises {ref conv, ref norm, ref last, mut sgd, mut adm, var adam} -> List[
        Tensor
    ]:
        sgd.zero_grad()
        var h = norm(conv(xs[0])).relu().reshape(8, 4 * 4 * 4)
        var loss = last(h).sparse_categorical_crossentropy(xs[1])
        loss.backward()
        if adam:
            adm.step([loss])
        else:
            sgd.step([loss])
        return [loss]

    for i in range(6):
        var x = (Tensor.randn(8, 2, 4, 4) + Float64(i)).to(device)
        var y = Tensor.randint([8], 0, 3).to(device)
        var loss = jit(step, [x, y])[0] if use_jit else step([x, y])[0]
        assert_true(loss.device() == device)
        out.append(loss.item())
    for p in params:
        assert_true(p.device() == device)
        for v in p.tolist():
            out.append(v)
    Tensor.train(False)
    return out^


def test_training() raises:
    """Training gives the same weights on both devices, up to rounding,
    and runs nothing on the CPU."""
    if not _has_gpu():
        return
    for adam in [False, True]:
        for use_jit in [False, True]:
            var cpu = _train(False, use_jit, adam)
            var staged = graph()[].stats.kernels_staged
            var gpu = _train(True, use_jit, adam)
            assert_equal(graph()[].stats.kernels_staged, staged)
            assert_true(len(cpu) > 200)
            _assert_near(gpu, cpu, 1e-4)


def _double(xs: List[Tensor]) raises -> List[Tensor]:
    return [xs[0] * 2.0]


def test_jit_device_change() raises:
    if not _has_gpu():
        return
    var jit = MiniJit()
    var x = _seq([4])
    var y = x.to("CUDA").realize()
    for _ in range(3):
        assert_equal(jit(_double, [y])[0].tolist(), (x * 2.0).tolist())
    with assert_raises(check=lambda (e: TensorError): e.kind == .device):
        _ = jit(_double, [x])


def test_memory_is_returned() raises:
    if not _has_gpu():
        return
    var gpu = cuda()
    gpu[].empty_pool()
    var before = gpu[].allocated
    var live = graph()[].live_buffers()
    var peak = 0
    for i in range(20):
        var x = Tensor.full([MIB], Float64(i)).to("CUDA").realize()
        assert_equal(x.sum().item(), Float64(i * MIB))
        peak = max(peak, gpu[].allocated)
    # One tensor at a time, in the same memory: not twenty.
    assert_true(peak - before < 12 * MIB, String(peak - before))
    assert_equal(graph()[].live_buffers(), live)
    gpu[].empty_pool()
    assert_equal(gpu[].allocated, before)


def test_memory_limit() raises:
    """A program may not hold all that is free, whether or not
    `MINIGRAD_CUDA_MEMORY` is set."""
    if not _has_gpu():
        return
    var gpu = cuda()
    assert_true(gpu[].limit > 0)
    assert_true(gpu[].limit <= gpu[].allocated + gpu[].free_memory())
    var x = Tensor.full([MIB], 1.0).to("CUDA").realize()
    assert_equal(x.sum().item(), Float64(MIB))
    assert_true(gpu[].allocated_peak >= gpu[].allocated)
    assert_true(gpu[].allocated_peak >= 4 * MIB)


def test_pages_move() raises:
    """Memory that is free in pieces serves an allocation larger than any
    of them, and what is in use keeps its values."""
    if not _has_gpu() or cuda()[].base == 0:
        return
    var gpu = cuda()
    gpu[].empty_pool()
    var limit = gpu[].limit
    gpu[].limit = gpu[].allocated + 66 * MIB
    var moved = gpu[].pages_moved
    var tensors = List[Tensor]()
    for i in range(8):  # 8 MiB each
        tensors.append(Tensor.full([2 * MIB], Float64(i)).to("CUDA").realize())
    assert_equal(gpu[].pages_moved, moved)
    for i in range(6, -1, -2):
        _ = tensors.pop(i)
    # Half of what is free, which is in pieces of 8 MiB.
    var large = Tensor.arange(4 * MIB).to("CUDA").realize()
    assert_true(gpu[].pages_moved > moved, "nothing was moved")
    assert_true(gpu[].allocated <= gpu[].limit)
    for i in range(4):
        var x = tensors[i]
        assert_equal(x.min().item(), Float64(2 * i + 1))
        assert_equal(x.max().item(), Float64(2 * i + 1))
    assert_equal(
        (large - Tensor.arange(4 * MIB).to("CUDA")).abs().max().item(), 0
    )
    gpu[].limit = limit


def test_pages_move_often() raises:
    """Tensors of many sizes, made by kernels, come and go in little more
    memory than they need."""
    if not _has_gpu() or cuda()[].base == 0:
        return
    var gpu = cuda()
    gpu[].empty_pool()
    var limit = gpu[].limit
    gpu[].limit = gpu[].allocated + 80 * MIB
    var moved = gpu[].pages_moved
    var tensors = List[Tensor]()
    var values = List[Int]()
    var elements = 0
    var state = 1
    for i in range(120):
        state = state * 1103515245 % 2147483647
        var size = 1000 + state % (2 * MIB)
        while elements + size > 16 * MIB:  # 64 of the 80 MiB
            var k = state % len(tensors)
            elements -= tensors[k].numel()
            _ = tensors.pop(k)
            _ = values.pop(k)
        var ones = Tensor.full([1], 1.0).to("CUDA").realize()
        tensors.append((ones.expand([size]) * Float64(i)).realize())
        values.append(i)
        elements += size
        if i % 40 == 39:
            for k in range(len(tensors)):
                var x = tensors[k]
                assert_equal(x.min().item(), Float64(values[k]))
                assert_equal(x.max().item(), Float64(values[k]))
    assert_true(gpu[].pages_moved > moved, "nothing was moved")
    gpu[].limit = limit


def test_out_of_memory() raises:
    if not _has_gpu():
        return
    var gpu = cuda()
    gpu[].empty_pool()
    var limit = gpu[].limit
    gpu[].limit = gpu[].allocated + 10 * MIB
    var kept = Tensor.full([MIB], 1.0).to("CUDA").realize()  # 4 MiB

    def too_much() raises {imm}:
        _ = Tensor.full([2 * MIB], 1.0).to("CUDA").realize()  # 8 MiB

    _raises_about("out of GPU memory", too_much)
    var live = graph()[].live_buffers()
    _raises_about("out of GPU memory", too_much)
    assert_equal(graph()[].live_buffers(), live)
    # What is freed can become part of something larger.
    _ = kept^
    var x = Tensor.full([2 * MIB], 1.0).to("CUDA").realize()
    assert_equal(x.sum().item(), Float64(2 * MIB))
    gpu[].limit = limit


def test_kernel() raises:
    """A kernel compiled from PTX, on memory from tensors."""
    if not _has_gpu():
        return
    var gpu = cuda()
    var ptx = String(
        ".version 8.0\n.target sm_60\n.address_size 64\n"
        ".visible .entry add_index(.param .u64 p) {\n"
        ".reg .u64 %d<4>; .reg .u32 %r<4>; .reg .f32 %f<4>;\n"
        "ld.param.u64 %d0, [p];\n"
        "mov.u32 %r0, %ctaid.x; mov.u32 %r1, %ntid.x; mov.u32 %r2, %tid.x;\n"
        "mad.lo.u32 %r3, %r0, %r1, %r2; cvt.rn.f32.u32 %f0, %r3;\n"
        "mul.wide.u32 %d1, %r3, 4; add.u64 %d2, %d0, %d1;\n"
        "ld.global.f32 %f1, [%d2]; add.f32 %f2, %f1, %f0;\n"
        "st.global.f32 [%d2], %f2; ret;\n}\n"
    )
    var kernel = gpu[].compile(ptx^, ["add_index"])[0]
    var x = Tensor.full([256], 0.5).to("CUDA").contiguous().realize()
    var buffer = graph()[].nodes[x.uop().id].arg[0]
    var args: List[UInt64] = [UInt64(Int(graph()[].buffers[buffer].ptr))]
    gpu[].launch(kernel, 4, 64, args)
    gpu[].wait()
    var got = x.tolist()
    for i in range(256):
        assert_equal(got[i], Float64(i) + 0.5)
    with assert_raises(check=lambda (e: TensorError): e.kind == .driver):
        _ = gpu[].compile("not PTX", ["f"])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
