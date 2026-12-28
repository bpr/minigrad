"""MiniJit: a replay computes what running the function would, for
pure functions, training steps (state through `assign`), and eager
operations indexed by tensors."""

from std.testing import TestSuite, assert_equal, assert_raises, assert_true

from minigrad.errors import TensorError
from minigrad.graph import graph
from minigrad.jit import MiniJit
from minigrad.nn import Adam, Linear, SGD, collect
from minigrad.tensor import Tensor
from helpers import assert_close


def _data(n: Int, seed: Int) -> List[Float64]:
    var d = List[Float64]()
    for i in range(n):
        d.append(Float64((i * 37 + seed * 11) % 23) * 0.25 - 2.0)
    return d^


def f_pure(xs: List[Tensor]) raises -> List[Tensor]:
    var h = (xs[0] @ xs[1]).relu()
    return [h.sum(1), (h * 2.0).max()]


def test_pure_function() raises:
    var jit = MiniJit()
    for call in range(5):
        var a = Tensor.from_list(_data(12, call), [3, 4]).contiguous().realize()
        var b = (
            Tensor.from_list(_data(20, call + 7), [4, 5]).contiguous().realize()
        )
        var before = graph()[].stats.schedules
        var got = jit(f_pure, [a, b])
        if call >= 2:
            # A replay runs no scheduler at all.
            assert_equal(graph()[].stats.schedules, before)
        var want = f_pure([a, b])
        assert_close(got[0], want[0].tolist())
        assert_close(got[1], want[1].tolist())


def f_view_out(xs: List[Tensor]) raises -> List[Tensor]:
    return [(xs[0] * 2.0).contiguous().reshape(4, 3).T()]


def test_views_as_inputs_and_outputs() raises:
    # Inputs that are views (copied into buffers of their own) and an
    # output that is one: a replay reads the new inputs, and the copies
    # stay alive.
    var jit = MiniJit()
    for call in range(5):
        var a = Tensor.from_list(_data(12, call), [12]).reshape(3, 4)
        var got = jit(f_view_out, [a])
        var want = f_view_out([Tensor.from_list(_data(12, call), [3, 4])])
        assert_close(got[0], want[0].tolist())


def test_shape_change_raises() raises:
    var jit = MiniJit()
    var a = Tensor.ones(3, 4)
    var b = Tensor.ones(4, 5)
    _ = jit(f_pure, [a, b])
    _ = jit(f_pure, [a, b])
    var raised = False
    try:
        _ = jit(f_pure, [Tensor.ones(2, 4), b])
    except:
        raised = True
    assert_true(raised)


def _train(use_jit: Bool, adam: Bool) raises -> List[Float64]:
    """Ten steps of a small model; returns the losses and the weights."""
    Tensor.manual_seed(3)
    var l1 = Linear(6, 8)
    var l2 = Linear(8, 3)
    var params = collect(l1, l2)
    var sgd = SGD(params, lr=0.05, momentum=0.9)
    var adm = Adam(params, lr=0.01)
    var jit = MiniJit()
    var out = List[Float64]()

    def step(
        xs: List[Tensor],
    ) raises {ref l1, ref l2, mut sgd, mut adm, var adam} -> List[Tensor]:
        sgd.zero_grad()
        var loss = l2(l1(xs[0]).relu()).sparse_categorical_crossentropy(xs[1])
        loss.backward()
        if adam:
            adm.step([loss])
        else:
            sgd.step([loss])
        return [loss]

    for i in range(10):
        var x = Tensor.from_list(_data(24, i), [4, 6])
        var y = Tensor(List[Int]([i % 3, (i + 1) % 3, 0, 2]))
        var loss = jit(step, [x, y])[0] if use_jit else step([x, y])[0]
        out.append(loss.item())
    for p in params:
        for v in p.tolist():
            out.append(v)
    return out^


def test_training_sgd() raises:
    var plain = _train(False, False)
    var jitted = _train(True, False)
    assert_close(Tensor(jitted), plain, 1e-6)


def test_training_adam() raises:
    var plain = _train(False, True)
    var jitted = _train(True, True)
    assert_close(Tensor(jitted), plain, 1e-6)


def f_cache(xs: List[Tensor]) raises -> List[Tensor]:
    # xs: table (5, 3), rows to gather, a cache, and where to write.
    var rows = xs[0].take_rows(xs[1])
    xs[2].write_(0, xs[3], rows * 10.0)
    return [xs[2].sum(1)]


def test_eager_ops_replay() raises:
    var table = Tensor.arange(15).reshape(5, 3).float().contiguous().realize()
    var cache = Tensor.zeros(6, 3).contiguous().realize()
    var jit = MiniJit()
    for pos in range(6):
        var idx = Tensor(List[Int]([(pos * 2) % 5]))
        var at = Tensor(List[Int]([pos]))
        var sums = jit(f_cache, [table, idx, cache, at])[0].tolist()
        var r = (pos * 2) % 5
        assert_close(
            Tensor(sums).slice(0, pos, pos + 1), [Float64(10 * (9 * r + 3))]
        )
    # Every row was written, by the run, the capture, and four replays.
    var want = List[Float64]()
    for pos in range(6):
        want.append(Float64(10 * (9 * ((pos * 2) % 5) + 3)))
    assert_close(cache.sum(1), want)


def f_host_index(xs: List[Tensor]) raises -> List[Tensor]:
    return [xs[0].take_rows([1, 0])]


def test_host_indices_refused() raises:
    var jit = MiniJit()
    var t = Tensor.ones(3, 2)
    _ = jit(f_host_index, [t])
    var raised = False
    try:
        _ = jit(f_host_index, [t])
    except:
        raised = True
    assert_true(raised)


def _new(v: List[Float64]) raises -> Tensor:
    return Tensor.from_list(v, [len(v)]).contiguous().realize()


def _updates(kind: Int, use_jit: Bool) raises -> List[Float64]:
    """Five calls of a step that updates state in the way `kind` says;
    returns every output, and the state and the input after every call."""
    var s = _new([1.0, 2.0])
    var t = _new([10.0, 20.0])
    var log = List[Float64]()

    def step(xs: List[Tensor]) raises {mut s, mut t, var kind} -> List[Tensor]:
        match kind:
            case 0:  # in place
                s += xs[0]
                t -= xs[0]
                t *= 0.5
            case 1:  # sums the step makes itself are not state
                var total = xs[0] * 2.0
                total += s
                total *= 3.0
                return [total]
            case 2:  # the input itself, and the old value as an output
                var old = s.detach()
                _ = s.assign(xs[0])
                return [old]
            case 3:  # one takes the old value of the other, updated first
                var old = s.detach()
                _ = s.assign(xs[0] * 1.5)
                _ = t.assign(old)
            case 4:  # a view
                _ = s.assign((xs[0] * 2.0).flip(0))
            case 5:  # an input, which the caller sees change
                var x = xs[0]
                x += 1.0
                return [x * 2.0]
            case 6:  # an input as an output
                return [xs[0]]
            case _:  # both the state and the output
                s += xs[0]
                return [s]
        return [s + t]

    var jit = MiniJit()
    for i in range(5):
        var x = _new([Float64(i), Float64(i * i)])
        var out = jit(step, [x]) if use_jit else step([x])
        for v in [out[0], s, t, x]:
            log.extend(v.tolist())
    return log^


def test_updates_replay() raises:
    for kind in range(8):
        assert_equal(
            _updates(kind, True), _updates(kind, False), String(t"kind {kind}")
        )


def test_failed_capture() raises:
    # A call that raises keeps no memory, and the next one captures.
    var s = _new([0.0])
    var fail = False

    def step(xs: List[Tensor]) raises {mut s, mut fail} -> List[Tensor]:
        var y = (xs[0] * 3.0).contiguous().realize()
        if fail:
            raise Error("on purpose")
        s += y.sum()
        _ = s.realize()
        return [y + s]

    var x = _new(_data(1000, 1))
    var jit = MiniJit()
    _ = jit(step, [x])
    var live = 0
    for i in range(4):
        fail = True
        with assert_raises(check=lambda (e: TensorError): e.kind == .external):
            _ = jit(step, [x])
        if i == 0:
            live = graph()[].live_bytes
        assert_equal(graph()[].live_bytes, live)
    fail = False
    var sum = x.sum().item() * 3.0
    for i in range(3):
        var out = jit(step, [x])
        assert_close(s, [sum * Float64(i + 2)], 1e-3)
        assert_close(out[0], ((x * 3.0) + s).tolist(), 1e-3)


def test_no_inputs() raises:
    # Nothing distinguishes an empty recording from one without inputs.
    var s = _new([1.0])
    var fail = True

    def step(xs: List[Tensor]) raises {mut s, mut fail} -> List[Tensor]:
        if fail:
            raise Error("on purpose")
        s *= 2.0
        _ = s.realize()
        return []

    var jit = MiniJit()
    for _ in range(3):
        with assert_raises(check=lambda (e: TensorError): e.kind == .external):
            _ = jit(step, [])
    fail = False
    for _ in range(5):
        _ = jit(step, [])
    assert_equal(s.item(), 32.0)
    with assert_raises(check=lambda (e: TensorError): e.kind == .state):
        _ = MiniJit().replay([])


def test_step_that_does_not_raise() raises:
    """A step function without `raises` is captured and replayed too."""

    def same(inputs: List[Tensor]) -> List[Tensor]:
        return inputs.copy()

    var step = MiniJit()
    for call in range(4):
        var x = Tensor.from_list(_data(6, call), [6]).contiguous().realize()
        var out = step(same, [x])
        assert_close(out[0], x.tolist(), 0.0)


def test_state_refused() raises:
    # What a replay could not do raises at the capture, and again after.
    var lazy = Tensor.zeros(2)
    var grows = _new([1.0])
    var a = _new([1.0, 2.0])
    var b = a.detach()
    var kind = 0

    def step(
        xs: List[Tensor],
    ) raises {mut lazy, mut grows, mut a, mut b, mut kind} -> List[Tensor]:
        match kind:
            case 0:
                lazy += xs[0]
            case 1:
                grows += xs[0]
            case _:
                a += xs[0]
                b += xs[0]
        return [xs[0] * 2.0]

    var x = _new([1.0, 1.0])
    for k in range(3):
        kind = k
        var jit = MiniJit()
        jit.calls = 1  # the first call would change the state
        with assert_raises(check=lambda (e: TensorError): e.kind == .state):
            _ = jit(step, [x])
        assert_true(not jit.captured)


def test_nested() raises:
    # A step cannot call another `MiniJit` that captures or replays.
    var inner = MiniJit()
    var x = _new([1.0, 2.0])

    def step(
        xs: List[Tensor],
    ) raises TensorError {mut inner} -> List[Tensor]:
        return inner(f_double, xs)

    var outer = MiniJit()
    _ = outer(step, [x])
    with assert_raises(check=lambda (e: TensorError): e.kind == .state):
        _ = outer(step, [x])
    _ = inner(f_double, [x])
    with assert_raises(check=lambda (e: TensorError): e.kind == .state):
        _ = outer(step, [x])
    assert_close(inner(f_double, [x])[0], [2.0, 4.0])


def f_double(xs: List[Tensor]) raises -> List[Tensor]:
    return [xs[0] * 2.0]


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
