"""`gather` and `scatter_reduce`: reading a tensor at computed indices,
and adding at them. Expected values come from plain loops over `tolist()`
data, on sizes that cross the executor's blocks of 256 and its threads.
Gradients are in `test_gradient.mojo` too."""

from std.testing import TestSuite, assert_equal, assert_true

from minigrad.dtype import DT
from minigrad.graph import graph
from minigrad.jit import MiniJit
from minigrad.nn import SGD, Embedding, Linear, collect
from minigrad.runtime.kernel import runtime
from minigrad.tensor import Tensor
from minigrad.view import prod, strides_for_shape
from helpers import assert_close, assert_shape


struct Rng:
    """A small generator, so that a failure can be repeated."""

    var state: UInt64

    def __init__(out self, seed: Int):
        self.state = UInt64(seed) * 2862933555777941757 + 3037000493

    def next(mut self, n: Int) -> Int:
        """A value in `[0, n)`."""
        self.state = self.state * 6364136223846793005 + 1442695040888963407
        return Int((self.state >> 33) % UInt64(n))


def _seq(shape: List[Int], dtype: DT = DT.float32) raises -> Tensor:
    """Small integers with no simple pattern, exact in every type."""
    var d = List[Float64]()
    for i in range(prod(shape)):
        d.append(Float64((i * 37 + i // 11) % 101))
    return Tensor.from_list(d, shape, dtype)


def _indices(
    mut rng: Rng, shape: List[Int], limit: Int, dtype: DT = DT.int32
) raises -> Tensor:
    var d = List[Float64]()
    for _ in range(prod(shape)):
        d.append(Float64(rng.next(limit)))
    return Tensor.from_list(d, shape, dtype)


def _reference(x: Tensor, dim: Int, index: Tensor) raises -> List[Float64]:
    """What `x.gather(dim, index)` should be. Realizes both."""
    var data = x.tolist()
    var at = index.tolist()
    var shape = index.shape()
    var strides = strides_for_shape(x.shape())
    var out = List[Float64]()
    var pos = List[Int](length=len(shape), fill=0)
    for i in range(len(at)):
        var f = i
        for r in range(len(shape)):
            var d = len(shape) - 1 - r
            pos[d] = f % shape[d]
            f //= shape[d]
        pos[dim] = Int(at[i])
        var o = 0
        for d in range(len(shape)):
            o += pos[d] * strides[d]
        out.append(data[o])
    return out^


def _table(kind: Int, shape: List[Int]) raises -> Tensor:
    """A tensor of `shape`, not realized: a buffer, or a view of one."""
    var n = len(shape)
    if kind == 1:  # transposed
        var axes = List[Int]()
        var stored = List[Int]()
        for d in range(n):
            axes.append(n - 1 - d)
            stored.append(shape[n - 1 - d])
        return _seq(stored).permute(axes)
    if kind == 2:  # reversed
        var t = _seq(shape)
        for d in range(n):
            t = t.flip(d)
        return t
    if kind == 3:  # the middle of a larger one
        var stored = List[Int]()
        for s in shape:
            stored.append(s + 3)
        var t = _seq(stored)
        for d in range(n):
            t = t.slice(d, 1, 1 + shape[d])
        return t
    if kind == 4:  # with zeros around it
        var stored = List[Int]()
        var pad = List[Int]()
        for s in shape:
            stored.append(max(s - 2, 1))
            pad.append(1 if s > 2 else 0)
            pad.append(s - max(s - 2, 1) - pad[len(pad) - 1])
        return _seq(stored).pad(pad)
    if kind == 5:  # computed
        return _seq(shape) * 2.0 + 1.0
    if kind == 6:  # every row the same
        var stored = shape.copy()
        stored[0] = 1
        return _seq(stored).expand(shape)
    return _seq(shape)


def _raises_about(text: String, x: Tensor) raises:
    """Checks that realizing `x` raises an error that contains `text`."""
    var message = String("")
    try:
        _ = x.tolist()
    except e:
        message = String(e)
    assert_true(text in message, String(t"wanted '{text}', got '{message}'"))


def test_example() raises:
    """The example in PyTorch's and tinygrad's documentation."""
    var t = Tensor.from_list([1, 2, 3, 4], [2, 2])
    var index = Tensor.from_list([0, 0, 1, 0], [2, 2], DT.int32)
    assert_close(t.gather(1, index), [1, 1, 4, 3])
    assert_close(t.gather(-1, index), [1, 1, 4, 3])


def test_random() raises:
    """Random shapes and dimensions, from tables that are views."""
    var rng = Rng(1)
    for trial in range(350):
        var n = 1 + rng.next(4)
        var shape = List[Int]()
        for _ in range(n):
            shape.append(1 + rng.next(6))
        var dim = rng.next(n)
        var index_shape = shape.copy()
        for d in range(n):
            # Smaller than the table in some of the other dimensions.
            if rng.next(3) == 0:
                index_shape[d] = 1 + rng.next(shape[d])
        index_shape[dim] = 1 + rng.next(9)
        var dtype = DT.int64 if trial % 2 == 0 else DT.int32
        var index = _indices(rng, index_shape, shape[dim], dtype)
        var kind = trial % 7
        var got = _table(kind, shape).gather(dim, index)
        assert_shape(got, index_shape)
        assert_close(got, _reference(_table(kind, shape), dim, index))


def _large(k: Int, scale: Float64) raises -> Tensor:
    """Gathers past the size where kernels are split over threads, times
    `scale` (which gives graphs that are not already realized)."""
    var rng = Rng(k)
    if k == 0:  # rows: the index is constant along them
        var rows = _indices(rng, [211, 1], 50).expand([211, 300])
        return _seq([50, 300]).gather(0, rows) * scale
    if k == 1:  # one dimension
        return _seq([1000]).gather(0, _indices(rng, [33001], 1000)) * scale
    if k == 2:  # along the last dimension
        return _seq([70, 90]).gather(1, _indices(rng, [70, 513], 90)) * scale
    if k == 3:  # a different index for each column
        return _seq([90, 777]).gather(0, _indices(rng, [60, 777], 90)) * scale
    if k == 4:  # one row, split along it
        var row = _indices(rng, [1, 1], 3).expand([1, 40000])
        return _seq([3, 40000]).gather(0, row) * scale
    # Narrow rows.
    var narrow = _indices(rng, [9000, 1], 64).expand([9000, 4])
    return _seq([64, 4]).gather(0, narrow) * scale


def test_blocks_and_threads() raises:
    """Sizes past a block, and the same bits on one thread as on many."""
    var rng = Rng(7)
    for n in [1, 255, 256, 257, 511, 513]:
        var one = _indices(rng, [n], 77)
        assert_close(_seq([77]).gather(0, one), _reference(_seq([77]), 0, one))
        var rows = _indices(rng, [5, 1], 9).expand([5, n])
        assert_close(
            _seq([9, n]).gather(0, rows), _reference(_seq([9, n]), 0, rows)
        )
    var rt = runtime()
    var threads = rt[].threads
    for k in range(6):
        rt[].threads = 1
        var one = _large(k, 2.0).tolist()
        rt[].threads = max(threads, 4)
        var split = rt[].kernels_split
        var many = _large(k, 4.0).tolist()
        rt[].threads = threads
        assert_true(rt[].kernels_split > split, String(t"case {k} not split"))
        assert_equal(len(one), len(many))
        var same = True
        for i in range(len(one)):
            same = same and one[i] * 2.0 == many[i]
        assert_true(same, String(t"case {k} depends on the threads"))
    var rng1 = Rng(1)
    var index = _indices(rng1, [33001], 1000)
    assert_close(_large(1, 1.0), _reference(_seq([1000]), 0, index))
    var rng0 = Rng(0)
    var rows = _indices(rng0, [211, 1], 50).expand([211, 300])
    assert_close(_large(0, 1.0), _reference(_seq([50, 300]), 0, rows))


def test_views_of_a_gather() raises:
    """Movements above a gather, against the same ones on its values."""
    var rng = Rng(3)
    for by_row in [True, False]:
        for n in [3, 300]:
            var index = _indices(rng, [6, 1 if by_row else n], 8)
            if by_row:
                index = index.expand([6, n])
            var plain = Tensor.from_list(
                _reference(_seq([8, n]), 0, index), [6, n]
            )
            var g = _seq([8, n]).gather(0, index)
            assert_close(g.permute([1, 0]), plain.permute([1, 0]).tolist())
            assert_close(g.flip(0, 1), plain.flip(0, 1).tolist())
            assert_close(g.slice(1, 1, 3), plain.slice(1, 1, 3).tolist())
            var split: List[Int] = [2, 3, n]
            assert_close(g.reshape(split), plain.tolist())
            assert_close(
                g.reshape(split).sum(1), plain.reshape(split).sum(1).tolist()
            )
            assert_close(g.pad([1, 2, 3, 4]), plain.pad([1, 2, 3, 4]).tolist())
            assert_close(g.pad([0, 0, 2, 0]), plain.pad([0, 0, 2, 0]).tolist())
            assert_close(g.sum(0), plain.sum(0).tolist())
            assert_close(g.sum(1), plain.sum(1).tolist(), 1e-2)
            assert_close(g.max(0), plain.max(0).tolist())


def test_pad_hides_the_index() raises:
    """Under a pad the index is computed from zeros, and means nothing: it
    must not count as out of range."""
    for by_row in [True, False]:
        var index = Tensor.from_list([1, 3, 2], [3, 1], DT.int32)
        var plain: List[Float64] = [0, 0, 2, 2, 1, 1]
        if by_row:
            index = index.expand([3, 2])
        else:
            index = Tensor.from_list([1, 1, 3, 3, 2, 2], [3, 2], DT.int32)
        var t = Tensor.from_list([0, 0, 1, 1, 2, 2], [3, 2])
        var got = t.gather(0, index - 1).pad([1, 1, 1, 0])
        assert_close(
            got,
            Tensor.from_list(plain, [3, 2]).pad([1, 1, 1, 0]).tolist(),
        )


def test_fuses() raises:
    """A gather is part of the kernel around it, index and all."""
    var rng = Rng(5)
    var a = _seq([10, 40]).realize()
    var b = _seq([7, 40]).realize()
    var i = _indices(rng, [12, 1], 10).realize()
    var j = _indices(rng, [12, 1], 7).realize()
    var before = graph()[].stats.kernels_run
    # Counting from the end, as an index expression.
    var back = i - 10
    var wrapped = back.lt(0).where(back + 10, back)
    var got = (
        a.gather(0, wrapped.expand([12, 40])) * 2.0
        + b.gather(0, j.expand([12, 40]))
    ).realize()
    assert_equal(graph()[].stats.kernels_run, before + 1)
    var want = List[Float64]()
    var x = _reference(a, 0, i.expand([12, 40]))
    var y = _reference(b, 0, j.expand([12, 40]))
    for k in range(len(x)):
        want.append(x[k] * 2.0 + y[k])
    assert_close(got, want)


def test_reads_before_casting() raises:
    """A cast table is not converted whole, under movements either."""
    for dtype in [DT.int8, DT.bfloat16, DT.float16]:
        var t = _seq([50, 8], dtype).realize()
        var index = Tensor.from_list([4, 0, 49], [3, 1], DT.int32).expand(
            [3, 5]
        )
        var before = graph()[].stats.kernels_run
        var got = t.float().gather(0, index).realize()
        assert_equal(graph()[].stats.kernels_run, before + 1)
        assert_close(got, _reference(t.float(), 0, index))


def test_contraction_operand() raises:
    """A gathered matrix times a matrix still runs on the matrix-multiply
    kernel."""
    var rng = Rng(9)
    var rows = _indices(rng, [20, 1], 6).expand([20, 30])
    var w = _seq([30, 25]).realize()
    var before = graph()[].stats.gemm_kernels
    var got = _seq([6, 30]).gather(0, rows).dot(w).realize()
    assert_equal(graph()[].stats.gemm_kernels, before + 1)
    var plain = Tensor.from_list(_reference(_seq([6, 30]), 0, rows), [20, 30])
    assert_close(got, plain.dot(w).tolist(), 1e-1)


def test_types() raises:
    """Every element type, and every type of index."""
    var index = Tensor.from_list([2, 0, 1, 2], [4], DT.int32)
    for dtype in [
        DT.int8,
        DT.uint8,
        DT.int16,
        DT.uint16,
        DT.int32,
        DT.uint32,
        DT.int64,
        DT.uint64,
        DT.float16,
        DT.bfloat16,
        DT.float32,
        DT.float64,
    ]:
        var t = Tensor.from_list([5, 6, 7], [3], dtype)
        assert_true(t.gather(0, index).dtype() == dtype)
        assert_close(t.gather(0, index), [7, 5, 6, 7])
        if dtype.is_int():
            assert_close(t.gather(0, index.cast(dtype)), [7, 5, 6, 7])
    var flags = Tensor.from_list([1, 0, 1], [3], DT.bool)
    assert_close(flags.gather(0, index), [1, 1, 0, 1])


def test_gather_of_gather() raises:
    var rng = Rng(11)
    var t = _seq([9, 5]).realize()
    var i = _indices(rng, [7, 5], 9).realize()
    var j = _indices(rng, [4, 5], 7).realize()
    var inner = Tensor.from_list(_reference(t, 0, i), [7, 5])
    assert_close(t.gather(0, i).gather(0, j), _reference(inner, 0, j))
    # An index that is itself gathered.
    var k = Tensor.from_list(_reference(i, 0, j), [4, 5], DT.int32)
    assert_close(t.gather(0, i.gather(0, j)), _reference(t, 0, k))


def test_small_tables() raises:
    var index = Tensor.from_list([0, 0, 0], [3], DT.int32)
    assert_close(Tensor.from_list([4], [1]).gather(0, index), [4, 4, 4])
    # Constants have no buffer until something gathers from them.
    assert_close(Tensor.ones(5).gather(0, index), [1, 1, 1])
    assert_close(
        Tensor.ones(2, 2)
        .pad([1, 0, 0, 0])
        .gather(0, Tensor.from_list([0, 1], [2, 1], DT.int32)),
        [0, 1],
    )
    # A constant index.
    assert_close(
        _seq([6]).gather(0, Tensor.full([3], 2).cast(DT.int32)),
        _reference(_seq([6]), 0, Tensor.from_list([2, 2, 2], [3], DT.int32)),
    )
    assert_shape(
        _seq([4, 3]).gather(0, Tensor.zeros(0, 3).cast(DT.int32)), [0, 3]
    )


def test_out_of_range() raises:
    """An index out of range raises when the result is computed, by rows
    and by element, on one thread and on many."""
    var bad: List[Float64] = [3, -1, 1 << 40]
    for v in bad:
        var dtype = DT.int32 if v < 100 else DT.int64
        var one = Tensor.from_list([0, v], [2, 1], dtype)
        var t = Tensor.from_list([1, 2, 3, 4, 5, 6], [3, 2])
        var text = String(t"index {Int(v)} out of range for a dimension of")
        _raises_about(text, t.gather(0, one.expand([2, 2])))
        _raises_about(text, t.gather(0, one))
        _raises_about(text, t.gather(0, one).sum())
        # The first bad index is the one reported, on every run.
        var many = _indices_with([33001], 32900, v, dtype)
        _raises_about(text, _seq([3]).gather(0, many))
    # An empty table has no index in range.
    _raises_about(
        "index 0 out of range",
        Tensor.zeros(0).contiguous().gather(0, Tensor.zeros(1).cast(DT.int32)),
    )
    # A constant one is checked too.
    _raises_about(
        "index 9 out of range",
        Tensor.ones(5).gather(0, Tensor.from_list([9], [1], DT.int32)),
    )


def _indices_with(
    shape: List[Int], at: Int, value: Float64, dtype: DT
) raises -> Tensor:
    """Zeros but for `value` from flat position `at` on."""
    var d = List[Float64](length=prod(shape), fill=0)
    d[at] = value
    return Tensor.from_list(d, shape, dtype)


def test_failure_leaves_nothing() raises:
    """A gather that raised can be tried again, holds no memory for the
    result, and does not disturb what comes after."""
    var t = Tensor.from_list([1, 2, 3], [3]).realize()
    var index = Tensor.from_list([1, 7], [2], DT.int32).realize()
    var x = t.gather(0, index) + 1.0
    _raises_about("index 7", x)
    var free = len(graph()[].free_buffers)
    var total = len(graph()[].buffers)
    for _ in range(5):
        _raises_about("index 7", x)
        assert_equal(len(graph()[].free_buffers), free)
        assert_equal(len(graph()[].buffers), total)
    assert_close(t.gather(0, index.clip(0, 2).cast(DT.int32)), [2, 3])


def test_arguments() raises:
    var t = _seq([3, 4])
    var ok = Tensor.zeros(3, 4).cast(DT.int32)
    var bad = List[Tensor]()
    bad.append(Tensor.zeros(3, 4))  # not integers
    bad.append(Tensor.zeros(3).cast(DT.int32))  # too few dimensions
    bad.append(Tensor.zeros(3, 5).cast(DT.int32))  # wider than the table
    for index in bad:
        var raised = False
        try:
            _ = t.gather(0, index)
        except:
            raised = True
        assert_true(raised)
    var raised = False
    try:
        _ = t.gather(2, ok)
    except:
        raised = True
    assert_true(raised)


def _lookup(xs: List[Tensor]) raises -> List[Tensor]:
    var n = xs[1].shape()[0]
    return [xs[0].gather(0, xs[1].reshape([n, 1]).expand([n, 3])) * 2.0]


def test_jit() raises:
    """A replay gathers by the new indices, and checks them."""
    var t = _seq([5, 3]).realize()
    var jit = MiniJit()
    for step in range(5):
        var index = Tensor(List[Int]([step, (step * 2) % 5]))
        var want = List[Float64]()
        for v in _reference(t, 0, index.reshape([2, 1]).expand([2, 3])):
            want.append(v * 2.0)
        assert_close(jit(_lookup, [t, index])[0], want)
    var message = String("")
    try:
        _ = jit(_lookup, [t, Tensor(List[Int]([0, 5]))])
    except e:
        message = String(e)
    assert_true("index 5 out of range" in message, message)


def test_reuses_schedules() raises:
    """New indices need no new schedule, plan, or nodes."""
    var t = _seq([5, 3]).realize()
    var compiled = 0
    var hits = 0
    var nodes = 0
    for step in range(6):
        var index = Tensor(List[Int]([step % 5, 1]))
        var got = _lookup([t, index])[0].realize()
        if step == 1:
            compiled = graph()[].stats.kernels_compiled
            hits = graph()[].stats.schedule_hits
            nodes = len(graph()[].nodes)
        _ = got
    assert_equal(graph()[].stats.kernels_compiled, compiled)
    assert_equal(graph()[].stats.schedule_hits, hits + 4)
    assert_equal(len(graph()[].nodes), nodes)


def _scatter_reference(
    src: List[Float64], index: Tensor, dim: Int, size: Int
) raises -> List[Float64]:
    """The sums `scatter_add` should give for the elements `src`, which
    are of the shape of `index`."""
    var at = index.tolist()
    var shape = index.shape()
    var out_shape = shape.copy()
    out_shape[dim] = size
    var strides = strides_for_shape(out_shape)
    var out = List[Float64](length=prod(out_shape), fill=0)
    var pos = List[Int](length=len(shape), fill=0)
    for i in range(len(at)):
        var f = i
        for r in range(len(shape)):
            var d = len(shape) - 1 - r
            pos[d] = f % shape[d]
            f //= shape[d]
        pos[dim] = Int(at[i])
        var o = 0
        for d in range(len(shape)):
            o += pos[d] * strides[d]
        out[o] += src[i]
    return out^


def _scatter_add(
    src: Tensor, dim: Int, index: Tensor, size: Int
) raises -> Tensor:
    return Tensor(src.uop().scatter_add(dim, index.uop(), size))


def test_scatter_example() raises:
    """The examples in tinygrad's documentation."""
    var src = Tensor.arange(1, 11).float().reshape(2, 5)
    var index = Tensor.zeros(2, 5).cast(DT.int32)
    var ones = Tensor.ones(1, 5)
    assert_close(ones.scatter_reduce(0, index, src, "sum"), [8, 10, 12, 14, 16])
    assert_close(
        ones.scatter_reduce(0, index, src, "sum", include_self=False),
        [7, 9, 11, 13, 15],
    )


def test_scatter_random() raises:
    """Random shapes and dimensions, of values that are views, with
    indices that repeat, and dimensions of size 1 on every side."""
    var rng = Rng(21)
    for trial in range(350):
        var n = 1 + rng.next(4)
        var shape = List[Int]()
        for _ in range(n):
            shape.append(1 + rng.next(6))
        var dim = rng.next(n)
        if rng.next(3) == 0:
            shape[dim] = 1
        var size = 1 + rng.next(7)
        var dtype = DT.int64 if trial % 2 == 0 else DT.int32
        var index = _indices(rng, shape, size, dtype)
        var kind = trial % 7
        var got = _scatter_add(_table(kind, shape), dim, index, size)
        var want_shape = shape.copy()
        want_shape[dim] = size
        assert_shape(got, want_shape)
        assert_close(
            got,
            _scatter_reference(_table(kind, shape).tolist(), index, dim, size),
        )


def test_scatter_reduce_into_larger() raises:
    """Indices that cover part of the target, and part of the source."""
    var index = Tensor.from_list([3, 0, 3, 1], [2, 2], DT.int32)
    var src = _seq([3, 4])
    var target = _seq([4, 3]) + 1.0
    var part = src.slice(0, 0, 2).slice(1, 0, 2).tolist()
    var sums = _scatter_reference(part, index, 0, 4)
    var base = target.tolist()
    var added = List[Float64]()
    var alone = List[Float64]()
    for i in range(12):
        var hit = i in [1, 4, 9]  # (0, 1), (1, 1), and (3, 0)
        var s = sums[i // 3 * 2 + i % 3] if i % 3 < 2 else 0.0
        added.append(base[i] + s)
        alone.append(s if hit else base[i])
    assert_close(target.scatter_reduce(0, index, src, "sum"), added)
    assert_close(target.scatter_reduce(-2, index, src, "sum"), added)
    assert_close(
        target.scatter_reduce(0, index, src, "sum", include_self=False), alone
    )


def _large_scatter(k: Int, scale: Float64) raises -> Tensor:
    """Scatters past the size where kernels are split over threads, of
    values whose sums depend on the order of their terms."""
    var rng = Rng(k)
    if k == 0:  # rows: split along them
        var rows = _indices(rng, [211, 1], 50).expand([211, 1000])
        return _scatter_add(_seq([211, 1000]) * (scale / 7), 0, rows, 50)
    if k == 1:  # dimensions before the scattered one
        var index = _indices(rng, [70, 513], 90)
        return _scatter_add(_seq([70, 513]) * (scale / 7), 1, index, 90)
    if k == 2:  # a different index for each column
        var index = _indices(rng, [60, 777], 90)
        return _scatter_add(_seq([60, 777]) * (scale / 7), 0, index, 90)
    if k == 3:  # one index for each of many rows
        var index = _indices(rng, [40000, 1], 5)
        return _scatter_add(_seq([40000, 1]) * (scale / 7), 1, index, 5)
    # One dimension: every element can go anywhere, so on one thread.
    var index = _indices(rng, [40000], 1000)
    return _scatter_add(_seq([40000]) * (scale / 7), 0, index, 1000)


def test_scatter_blocks_and_threads() raises:
    """Sizes past a block, and the same bits on one thread as on many."""
    var rng = Rng(17)
    for n in [1, 255, 256, 257, 511, 513]:
        var one = _indices(rng, [n], 77)
        assert_close(
            _scatter_add(_seq([n]), 0, one, 77),
            _scatter_reference(_seq([n]).tolist(), one, 0, 77),
        )
        var rows = _indices(rng, [5, 1], 3).expand([5, n])
        assert_close(
            _scatter_add(_seq([5, n]), 0, rows, 3),
            _scatter_reference(_seq([5, n]).tolist(), rows, 0, 3),
        )
    var rt = runtime()
    var threads = rt[].threads
    for k in range(5):
        rt[].threads = 1
        var one = _large_scatter(k, 2.0).tolist()
        rt[].threads = max(threads, 4)
        var split = rt[].kernels_split
        var many = _large_scatter(k, 4.0).tolist()
        rt[].threads = threads
        assert_equal(rt[].kernels_split > split, k != 4, String(t"case {k}"))
        assert_equal(len(one), len(many))
        var same = True
        for i in range(len(one)):
            same = same and one[i] * 2.0 == many[i]
        assert_true(same, String(t"case {k} depends on the threads"))
    var rng0 = Rng(0)
    var rows = _indices(rng0, [211, 1], 50).expand([211, 1000])
    assert_close(
        _large_scatter(0, 7.0),
        _scatter_reference(_seq([211, 1000]).tolist(), rows, 0, 50),
        1e-1,
    )


def test_scatter_fuses() raises:
    """What is added and where are both computed in the scatter's kernel."""
    var rng = Rng(23)
    var a = _seq([12, 40]).realize()
    var i = _indices(rng, [12, 1], 9).realize()
    var before = graph()[].stats.kernels_run
    var got = _scatter_add(
        a * 2.0 + 1.0, 0, (i + 1).expand([12, 40]), 10
    ).realize()
    assert_equal(graph()[].stats.kernels_run, before + 1)
    assert_close(
        got,
        _scatter_reference(
            (a * 2.0 + 1.0).tolist(), (i + 1).expand([12, 40]), 0, 10
        ),
    )
    # The values are the index itself.
    var j = _indices(rng, [30], 6)
    assert_close(
        _scatter_add(j, 0, j, 6), _scatter_reference(j.tolist(), j, 0, 6)
    )


def test_scatter_types() raises:
    var index = Tensor.from_list([2, 0, 2], [3], DT.int32)
    for dtype in [
        DT.int8,
        DT.uint8,
        DT.int32,
        DT.int64,
        DT.float16,
        DT.bfloat16,
        DT.float32,
        DT.float64,
    ]:
        var got = _scatter_add(
            Tensor.from_list([5, 6, 7], [3], dtype), 0, index, 4
        )
        assert_true(got.dtype() == dtype)
        assert_close(got, [6, 0, 12, 0])
    # A bfloat16 has 8 bits: adding ones in it would stop at 256.
    var many = _scatter_add(
        Tensor.ones(1000).cast(DT.bfloat16),
        0,
        Tensor.zeros(1000).cast(DT.int32).contiguous(),
        1,
    )
    assert_close(many, [1000])


def test_scatter_edges() raises:
    # Nothing to add.
    var none = Tensor.zeros(0, 3)
    assert_close(
        _scatter_add(none, 0, none.cast(DT.int32), 2), [0, 0, 0, 0, 0, 0]
    )
    var bad: List[Float64] = [3, -1]
    for v in bad:
        var index = Tensor.from_list([0, v], [2, 1], DT.int32)
        var text = String(t"index {Int(v)} out of range for a dimension of")
        _raises_about(text, _scatter_add(_seq([2, 1]), 0, index, 3))
        _raises_about(
            text, _scatter_add(_seq([2, 300]), 0, index.expand([2, 300]), 3)
        )
    var t = _seq([2, 2])
    var index = Tensor.zeros(2, 2).cast(DT.int32)
    var raised = 0
    try:
        _ = t.scatter_reduce(0, index, t, "prod")
    except:
        raised += 1
    try:
        _ = t.scatter_reduce(0, index, t.cast(DT.float64), "sum")
    except:
        raised += 1
    try:
        _ = t.scatter_reduce(0, index, _seq([1, 2]), "sum")
    except:
        raised += 1
    assert_equal(raised, 3)


def test_gradient_matches_one_hot() raises:
    """The gradient of a lookup table is what the product by one-hot rows
    gives, also for a table seen through views and one in half
    precision."""
    var rng = Rng(31)
    var ids = _indices(rng, [40], 12)
    var c = _seq([40, 300]) * 0.01
    var rows = ids.reshape([40, 1]).expand([40, 300])
    var w = _seq([12, 300]).realize().requires_grad_()
    (w.gather(0, rows) * c).sum().backward()
    var got = w.grad().tolist()
    var v = _seq([12, 300]).realize().requires_grad_()
    (ids.one_hot(12).float().dot(v) * c).sum().backward()
    assert_close(v.grad(), got, 1e-3)
    # Stored transposed and upside down.
    var u = _seq([12, 300]).flip(0).T().contiguous().realize()
    u = u.requires_grad_()
    (u.T().flip(0).gather(0, rows) * c).sum().backward()
    assert_close(u.grad().T().flip(0), got, 1e-3)
    var h = _seq([12, 300], DT.bfloat16).realize().requires_grad_()
    (h.gather(0, rows).float() * c).sum().backward()
    assert_true(h.grad().dtype() == DT.bfloat16)
    assert_close(
        h.grad().float(), Tensor(got).cast(DT.bfloat16).float().tolist(), 1e-1
    )


def test_training_reuses_everything() raises:
    """Training a table grows neither the graph nor the plans, and
    learns the rows that are looked up and no others."""
    var w = Tensor.zeros(6, 3).contiguous().realize().requires_grad_()
    var opt = SGD([w], lr=0.5)
    var compiled = 0
    var nodes = 0
    var buffers = 0
    for step in range(40):
        opt.zero_grad()
        # Rows 0 to 3; row 1 twice.
        var ids = Tensor(List[Int]([step % 4, 1]))
        var x = w.gather(0, ids.reshape([2, 1]).expand([2, 3]))
        var loss = (x - 2.0).square().sum() * 0.5
        loss.backward()
        opt.step([loss])
        if step == 10:
            compiled = graph()[].stats.kernels_compiled
            nodes = len(graph()[].nodes)
            buffers = len(graph()[].buffers)
    assert_equal(graph()[].stats.kernels_compiled, compiled)
    assert_equal(len(graph()[].nodes), nodes)
    assert_equal(len(graph()[].buffers), buffers)
    assert_close(w.slice(0, 0, 4), List[Float64](length=12, fill=2.0), 1e-2)
    assert_close(w.slice(0, 4, 6), List[Float64](length=6, fill=0.0))


def _rows(x: Tensor, rows: List[Int]) raises -> List[Float64]:
    """Rows of `x`, one after the other."""
    var data = x.tolist()
    var width = len(data) // x.shape()[0]
    var out = List[Float64]()
    for r in rows:
        for j in range(width):
            out.append(data[r * width + j])
    return out^


def test_take_rows() raises:
    """Indices of any shape and integer type, into tables of 1 to 3
    dimensions."""
    var ids: List[Int] = [3, 0, 3, 1, 2, 0]
    var shapes: List[List[Int]] = [[4], [4, 3], [4, 300], [4, 3, 5], [4, 1, 2]]
    for shape in shapes:
        var sh = shape.copy()
        var t = _seq(sh)
        var want = _rows(t, ids)
        for dtype in [DT.int32, DT.int64, DT.uint8, DT.uint64]:
            var index = Tensor(ids).cast(dtype)
            var got = t.take_rows(index)
            sh[0] = 6
            assert_shape(got, sh)
            assert_close(got, want)
            var grid = t.take_rows(index.reshape(2, 1, 3))
            assert_equal(grid.ndim(), 2 + len(sh))
            assert_equal(grid.shape()[2], 3)
            assert_close(grid, want)
        assert_close(t.take_rows(ids), want)
        assert_close(t[Tensor(ids)], want)
    # One index without dimensions takes one row; no indices, no rows.
    var t = _seq([4, 3])
    var one = Tensor(2.0).cast(DT.int32)
    assert_shape(t.take_rows(one), [3])
    assert_close(t.take_rows(one), _rows(t, [2]))
    assert_close(t[one], _rows(t, [2]))
    var none = Tensor.zeros(2, 0).cast(DT.int32)
    assert_shape(t.take_rows(none), [2, 0, 3])
    assert_equal(len(t.take_rows(none).tolist()), 0)


def test_take_rows_is_lazy() raises:
    """Nothing runs until the rows are read, and then what is done to
    them runs in the same kernel."""
    var t = _seq([9, 40]).realize()
    var u = _seq([9, 40]).flip(0).contiguous().realize()
    var ids: List[Int] = [8, 2, 2]
    var before = graph()[].stats.kernels_run
    var x = t.take_rows(ids) * 2.0 + u.take_rows(ids)
    assert_equal(graph()[].stats.kernels_run, before)
    _ = x.realize()
    assert_equal(graph()[].stats.kernels_run, before + 1)
    var a = _rows(t, ids)
    var b = _rows(u, ids)
    var want = List[Float64]()
    for i in range(len(a)):
        want.append(2.0 * a[i] + b[i])
    assert_close(x, want)


def test_index_from_the_end() raises:
    var t = _seq([5, 3])
    for dtype in [DT.int8, DT.int32, DT.int64]:
        var index = Tensor.from_list([-1, 0, -5, 4], [2, 2], dtype)
        assert_shape(t[index], [2, 2, 3])
        assert_close(t[index], _rows(t, [4, 0, 0, 4]))
    # Counting from the end is done in a type that holds the row numbers.
    var tall = _seq([300, 2])
    assert_close(
        tall[Tensor.from_list([-1, -128, 127], [3], DT.int8)],
        _rows(tall, [299, 172, 127]),
    )
    # An error names the index that was given.
    var bad: List[Float64] = [-6, 5, -7, -1000]
    for v in bad:
        _raises_about(
            String(t"index {Int(v)} out of range for a dimension of size 5"),
            t[Tensor.from_list([1, v], [2], DT.int32)],
        )
    # Large unsigned numbers are not negative ones.
    _raises_about(
        "index 4294967295 out of range",
        t[Tensor.from_list([4294967295], [1], DT.uint32)],
    )
    # Only `t[index]` counts from the end.
    _raises_about("index -1 out of range", t.take_rows([-1]))
    # Integers still drop dimensions.
    assert_close(t[1], _rows(t, [1]))
    assert_close(t[1, 2], [t.tolist()[5]])
    # The gradient goes where the rows came from.
    var w = Tensor.zeros(3, 2).contiguous().realize().requires_grad_()
    w[Tensor(List[Int]([-1, 2, 0]))].sum().backward()
    assert_close(w.grad(), [1, 1, 0, 0, 2, 2])


def test_take_rows_arguments() raises:
    var t = _seq([3, 4])
    var raised = 0
    for index in [Tensor.zeros(2), Tensor.zeros(2).cast(DT.bool)]:
        try:
            _ = t.take_rows(index)
        except:
            raised += 1
        try:
            _ = t[index]
        except:
            raised += 1
    try:
        _ = Tensor(1.0).take_rows([0])
    except:
        raised += 1
    try:
        _ = Tensor(1.0)[Tensor(List[Int]([0]))]
    except:
        raised += 1
    assert_equal(raised, 6)


def test_embedding_matches_one_hot() raises:
    """The values and the gradient of the product by one-hot rows, for a
    batch of sequences."""
    Tensor.manual_seed(3)
    var emb = Embedding(11, 6)
    assert_shape(emb.weight, [11, 6])
    assert_equal(len(emb.parameters()), 1)
    var w = emb.weight.contiguous().realize()
    # Uniform in +-sqrt(6 / (11 + 6)).
    var largest = w.abs().max().item()
    assert_true(largest < 0.5941 and largest > 0.4)
    var ids = Tensor(List[Int]([3, 0, 10, 3, 3, 7])).reshape(2, 3)
    var c = _seq([2, 3, 6]) * 0.1
    var p = Tensor.from_list(w.tolist(), [11, 6]).requires_grad_()
    var product = ids.one_hot(11).float().dot(p)
    (product * c).sum().backward()
    _ = emb.weight.requires_grad_()
    var got = emb(ids)
    assert_shape(got, [2, 3, 6])
    (got * c).sum().backward()
    assert_close(emb.weight.grad(), p.grad().tolist(), 1e-5)
    assert_close(got, product.tolist())
    _raises_about("index 11 out of range", emb(Tensor(List[Int]([11]))))
    _raises_about("index -1 out of range", emb(Tensor(List[Int]([-1]))))


def _next_token(use_jit: Bool) raises -> List[Float64]:
    """Trains an embedding and a layer to map each of 7 tokens to the
    next. Returns every loss, then how much the graph, the buffers, and
    the plans grew after step 10."""
    Tensor.manual_seed(5)
    var emb = Embedding(7, 8)
    var layer = Linear(8, 7)
    var opt = SGD(collect(emb, layer), lr=1.0)

    def step(
        xs: List[Tensor],
    ) raises {imm emb, imm layer, mut opt} -> List[Tensor]:
        opt.zero_grad()
        var loss = layer(emb(xs[0])).sparse_categorical_crossentropy(xs[1])
        loss.backward()
        opt.step([loss])
        return [loss]

    var jit = MiniJit()
    var out = List[Float64]()
    var sizes = List[Int]()
    for i in range(60):
        var x = List[Int]()
        var y = List[Int]()
        for j in range(5):
            x.append((3 * i + j * j) % 7)
            y.append((x[j] + 1) % 7)
        var xs: List[Tensor] = [Tensor(x), Tensor(y)]
        var loss = jit(step, xs)[0] if use_jit else step(xs)[0]
        out.append(loss.item())
        if i == 10 or i == 59:
            sizes.append(graph()[].live_nodes())
            sizes.append(graph()[].live_buffers())
            sizes.append(graph()[].stats.kernels_compiled)
    for k in range(3):
        out.append(Float64(sizes[k + 3] - sizes[k]))
    return out^


def test_embedding_trains() raises:
    """It learns, step for step the same through a `MiniJit`, and neither
    the graph nor the plans grow."""
    var plain = _next_token(False)
    assert_true(plain[0] > 1.5, String(plain[0]))
    assert_true(plain[59] < 0.1, String(plain[59]))
    for k in range(3):
        assert_equal(plain[60 + k], 0)
    assert_close(Tensor(_next_token(True)), plain, 1e-5)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
