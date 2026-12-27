"""The Python extension module `minigrad._ext`: the engine's entry points
for the Python package around it (`python/minigrad/__init__.py`).

Each function takes and returns plain Python values and `Handle`s, a
Python object holding one `Tensor`. The Python package does the API work
(argument forms, broadcasting scalars, operators); this module only
converts and dispatches. Operations of one signature share an entry
point and are picked by name, so a new operation is one line here.

Build: `pixi run python-build` (writes `python/minigrad/_ext.so`).
"""

from std.memory import unsafe_memcpy
from std.os import abort
from std.python import Python, PythonObject
from std.python.bindings import PythonModuleBuilder

from minigrad.dtype import DT
from minigrad.graph import BytePtr, graph
from minigrad.jit import MiniJit
from minigrad.tensor import Tensor


struct Handle(Movable, Writable):
    """A tensor as a Python object."""

    var t: Tensor

    def __init__(out self, t: Tensor):
        self.t = t

    def write_to(self, mut writer: Some[Writer]):
        self.t.write_to(writer)

    def write_repr_to(self, mut writer: Some[Writer]):
        self.t.write_to(writer)


struct Jit(Movable, Writable):
    """A `MiniJit` as a Python object."""

    var jit: MiniJit

    def __init__(out self):
        self.jit = MiniJit()

    def write_to(self, mut writer: Some[Writer]):
        writer.write("<MiniJit>")

    def write_repr_to(self, mut writer: Some[Writer]):
        writer.write("<MiniJit>")


# ---- conversions


def _wrap(t: Tensor) raises -> PythonObject:
    return PythonObject(alloc=Handle(t))


def _t(o: PythonObject) raises -> Tensor:
    return o.downcast_value_ptr[Handle]()[].t


def _maybe(o: PythonObject) raises -> Optional[Tensor]:
    if o is Python.none():
        return None
    return _t(o)


def _ints(o: PythonObject) raises -> List[Int]:
    var n = Int(py=o.__len__())
    var out = List[Int](capacity=n)
    for i in range(n):
        out.append(Int(py=o[i]))
    return out^


def _tensors(o: PythonObject) raises -> List[Tensor]:
    var n = Int(py=o.__len__())
    var out = List[Tensor](capacity=n)
    for i in range(n):
        out.append(_t(o[i]))
    return out^


def _wrap_all(ts: List[Tensor]) raises -> PythonObject:
    var out = Python.list()
    for t in ts:
        _ = out.append(_wrap(t))
    return out


def _f(o: PythonObject) raises -> Float64:
    return Float64(py=o)


def _dt(o: PythonObject) raises -> DT:
    return DT(Int(py=o))


# ---- creation


def from_memory(
    address: PythonObject, shape: PythonObject, dtype: PythonObject
) raises -> PythonObject:
    """A new realized tensor holding a copy of row-major data at
    `address` (from NumPy or `array.array`)."""
    var t = Tensor.empty(_ints(shape), _dt(dtype))
    var n = t.numel() * t.dtype().itemsize()
    if n > 0:
        # SAFETY: `t` is new, so nothing else has its `n` bytes; the Python
        # package passes the address of a contiguous array of this shape and
        # type, which it keeps alive during the call.
        unsafe_memcpy(
            dest=t.data_ptr(),
            src=BytePtr(unsafe_from_address=Int(py=address)),
            count=n,
        )
    return _wrap(t)


def full(
    shape: PythonObject, value: PythonObject, dtype: PythonObject
) raises -> PythonObject:
    return _wrap(Tensor.full(_ints(shape), _f(value), _dt(dtype)))


def arange(
    start: PythonObject, stop: PythonObject, step: PythonObject
) raises -> PythonObject:
    return _wrap(Tensor.arange(Int(py=start), Int(py=stop), Int(py=step)))


def eye(n: PythonObject, dtype: PythonObject) raises -> PythonObject:
    return _wrap(Tensor.eye(Int(py=n), _dt(dtype)))


def manual_seed(seed: PythonObject) raises:
    Tensor.manual_seed(Int(py=seed))


def random(
    name: PythonObject, shape: PythonObject, a: PythonObject, b: PythonObject
) raises -> PythonObject:
    """`rand`, `randn`, `uniform(a, b)`, `randint(a, b)`,
    `kaiming_uniform(a)`, `glorot_uniform`."""
    var n = String(py=name)
    var s = _ints(shape)
    match n:
        case "rand":
            return _wrap(Tensor.uniform(s))
        case "uniform":
            return _wrap(Tensor.uniform(s, _f(a), _f(b)))
        case "randn":
            return _wrap(Tensor.randn(s))
        case "randint":
            return _wrap(Tensor.randint(s, Int(py=a), Int(py=b)))
        case "kaiming_uniform":
            return _wrap(Tensor.kaiming_uniform(s, _f(a)))
        case "glorot_uniform":
            return _wrap(Tensor.glorot_uniform(s))
        case _:
            raise Error(t"unknown random distribution '{n}'")


# ---- properties and data


def shape(h: PythonObject) raises -> PythonObject:
    """The shape, as a list."""
    var out = Python.list()
    for d in _t(h).shape():
        _ = out.append(PythonObject(d))
    return out


def dtype(h: PythonObject) raises -> PythonObject:
    return PythonObject(_t(h).dtype().code)


def is_realized(h: PythonObject) raises -> PythonObject:
    return PythonObject(_t(h).uop().is_realized())


def memory(h: PythonObject) raises -> PythonObject:
    """`(handle, address)`: the tensor's elements in row-major order, in
    a buffer that stays alive (and unchanged) while `handle` does."""
    var u = _t(h)._contiguous_uop()
    var addr = Int(graph()[].buffer_ptr(u.id))
    return Python.tuple(_wrap(Tensor(u)), PythonObject(addr))


def item(h: PythonObject) raises -> PythonObject:
    var t = _t(h)
    var v = t.item()
    if t.dtype().is_bool():
        return PythonObject(v != 0.0)
    if not t.dtype().is_float():
        return PythonObject(Int(v))
    return PythonObject(v)


def realize(hs: PythonObject) raises:
    Tensor.realize_all(_tensors(hs))


# ---- elementwise


def unary(name: PythonObject, h: PythonObject) raises -> PythonObject:
    var n = String(py=name)
    var x = _t(h)
    var r: Tensor
    match n:
        case "neg":
            r = x.neg()
        case "relu":
            r = x.relu()
        case "exp":
            r = x.exp()
        case "log":
            r = x.log()
        case "sqrt":
            r = x.sqrt()
        case "rsqrt":
            r = x.rsqrt()
        case "reciprocal":
            r = x.reciprocal()
        case "sigmoid":
            r = x.sigmoid()
        case "tanh":
            r = x.tanh()
        case "gelu":
            r = x.gelu()
        case "silu":
            r = x.silu()
        case "sin":
            r = x.sin()
        case "cos":
            r = x.cos()
        case "tan":
            r = x.tan()
        case "trunc":
            r = x.trunc()
        case "floor":
            r = x.floor()
        case "ceil":
            r = x.ceil()
        case "round":
            r = x.round()
        case "square":
            r = x.square()
        case "abs":
            r = x.abs()
        case "sign":
            r = x.sign()
        case "logical_not":
            r = x.logical_not()
        case "contiguous":
            r = x.contiguous()
        case "detach":
            r = x.detach()
        case _:
            raise Error(t"unknown unary operation '{n}'")
    return _wrap(r)


def binary(
    name: PythonObject, a: PythonObject, b: PythonObject
) raises -> PythonObject:
    var n = String(py=name)
    var x = _t(a)
    var y = _t(b)
    var r: Tensor
    match n:
        case "add":
            r = x.add(y)
        case "sub":
            r = x.sub(y)
        case "mul":
            r = x.mul(y)
        case "div":
            r = x.div(y)
        case "idiv":
            r = x.idiv(y)
        case "mod":
            r = x.mod(y)
        case "pow":
            r = x.pow(y)
        case "maximum":
            r = x.maximum(y)
        case "minimum":
            r = x.minimum(y)
        case "lt":
            r = x.lt(y)
        case "gt":
            r = x.gt(y)
        case "le":
            r = x.le(y)
        case "ge":
            r = x.ge(y)
        case "eq":
            r = x.eq(y)
        case "ne":
            r = x.ne(y)
        case "logical_and":
            r = x.logical_and(y)
        case "logical_or":
            r = x.logical_or(y)
        case "dot":
            r = x.dot(y)
        case "sparse_categorical_crossentropy":
            r = x.sparse_categorical_crossentropy(y)
        case _:
            raise Error(t"unknown binary operation '{n}'")
    return _wrap(r)


def scalar(
    h: PythonObject, value: PythonObject, is_int: PythonObject
) raises -> PythonObject:
    """`value` as a tensor to combine with `h`: of `h`'s type unless that
    loses the value's kind (a float with an integer tensor)."""
    return _wrap(_t(h)._scalar(_f(value), Bool(py=is_int)))


def scalar_pow(h: PythonObject, e: PythonObject) raises -> PythonObject:
    """`h ** e` for a number `e` (exact for small integer exponents)."""
    return _wrap(_t(h).pow(_f(e)))


def with_number(
    name: PythonObject, h: PythonObject, a: PythonObject, b: PythonObject
) raises -> PythonObject:
    """Operations with number arguments: `leaky_relu(a)`, `softplus(a)`,
    `clip(a, b)`, `dropout(a)`, `layernorm(axis a, eps b)`,
    `one_hot(a)`, `tril(a)`, `triu(a)`."""
    var n = String(py=name)
    var x = _t(h)
    match n:
        case "leaky_relu":
            return _wrap(x.leaky_relu(_f(a)))
        case "softplus":
            return _wrap(x.softplus(_f(a)))
        case "clip":
            return _wrap(x.clip(_f(a), _f(b)))
        case "dropout":
            return _wrap(x.dropout(_f(a)))
        case "layernorm":
            return _wrap(x.layernorm(Int(py=a), _f(b)))
        case "one_hot":
            return _wrap(x.one_hot(Int(py=a)))
        case "tril":
            return _wrap(x.tril(Int(py=a)))
        case "triu":
            return _wrap(x.triu(Int(py=a)))
        case _:
            raise Error(t"unknown operation '{n}'")


def where_(
    c: PythonObject, a: PythonObject, b: PythonObject
) raises -> PythonObject:
    return _wrap(_t(c).where(_t(a), _t(b)))


def cast(h: PythonObject, dtype: PythonObject) raises -> PythonObject:
    return _wrap(_t(h).cast(_dt(dtype)))


# ---- reductions


def reduce(
    name: PythonObject,
    h: PythonObject,
    axes: PythonObject,
    keepdim: PythonObject,
    correction: PythonObject,
) raises -> PythonObject:
    """`sum`, `max`, `min`, `mean`, `var`, `std` over `axes` (all when
    empty)."""
    var n = String(py=name)
    var x = _t(h)
    var ax = _ints(axes)
    var k = Bool(py=keepdim)
    match n:
        case "sum":
            return _wrap(x.sum(ax, k))
        case "max":
            return _wrap(x.max(ax, k))
        case "min":
            return _wrap(x.min(ax, k))
        case "mean":
            return _wrap(x.mean(ax, k))
        case "var":
            return _wrap(x.`var`(ax, k, Int(py=correction)))
        case "std":
            return _wrap(x.std(ax, k, Int(py=correction)))
        case _:
            raise Error(t"unknown reduction '{n}'")


def along(
    name: PythonObject,
    h: PythonObject,
    axis: PythonObject,
    keepdim: PythonObject,
) raises -> PythonObject:
    """Operations along one axis: `softmax`, `log_softmax`, `argmax`,
    `argmin`, `logsumexp`."""
    var n = String(py=name)
    var x = _t(h)
    var a = Int(py=axis)
    match n:
        case "softmax":
            return _wrap(x.softmax(a))
        case "log_softmax":
            return _wrap(x.log_softmax(a))
        case "argmax":
            return _wrap(x.argmax(a))
        case "argmin":
            return _wrap(x.argmin(a))
        case "logsumexp":
            return _wrap(x.logsumexp(a, Bool(py=keepdim)))
        case _:
            raise Error(t"unknown operation '{n}'")


# ---- movement


def movement(
    name: PythonObject, h: PythonObject, arg: PythonObject
) raises -> PythonObject:
    """`reshape`, `permute`, `expand`, `pad` and `shrink` (flattened
    pairs), `flip` (axes), `repeat`, each with a list of integers."""
    var n = String(py=name)
    var x = _t(h)
    var a = _ints(arg)
    match n:
        case "reshape":
            return _wrap(x.reshape(a))
        case "permute":
            return _wrap(x.permute(a))
        case "expand":
            return _wrap(x.expand(a))
        case "pad":
            return _wrap(x.pad(a))
        case "shrink":
            return _wrap(x.shrink(a))
        case "repeat":
            return _wrap(x.repeat(a))
        case "flip":
            var r = x
            for d in a:
                r = r.flip(d)
            return _wrap(r)
        case _:
            raise Error(t"unknown movement '{n}'")


def join(
    name: PythonObject, hs: PythonObject, dim: PythonObject
) raises -> PythonObject:
    """`cat` or `stack` of a list of tensors."""
    var n = String(py=name)
    match n:
        case "cat":
            return _wrap(Tensor.cat(_tensors(hs), Int(py=dim)))
        case "stack":
            return _wrap(Tensor.stack(_tensors(hs), Int(py=dim)))
        case _:
            raise Error(t"unknown join '{n}'")


# ---- layers


def conv2d(
    x: PythonObject,
    w: PythonObject,
    b: PythonObject,
    groups: PythonObject,
    stride: PythonObject,
    dilation: PythonObject,
    padding: PythonObject,
) raises -> PythonObject:
    return _wrap(
        _t(x).conv2d(
            _t(w),
            _maybe(b),
            Int(py=groups),
            Int(py=stride),
            Int(py=dilation),
            Int(py=padding),
        )
    )


def pool(
    name: PythonObject,
    h: PythonObject,
    kernel: PythonObject,
    stride: PythonObject,
) raises -> PythonObject:
    """`max_pool2d` or `avg_pool2d`."""
    var n = String(py=name)
    match n:
        case "max_pool2d":
            return _wrap(_t(h).max_pool2d(Int(py=kernel), Int(py=stride)))
        case "avg_pool2d":
            return _wrap(_t(h).avg_pool2d(Int(py=kernel), Int(py=stride)))
        case _:
            raise Error(t"unknown pooling '{n}'")


def linear(
    x: PythonObject, w: PythonObject, b: PythonObject
) raises -> PythonObject:
    return _wrap(_t(x).linear(_t(w), _maybe(b)))


def batchnorm(
    x: PythonObject,
    w: PythonObject,
    b: PythonObject,
    mean: PythonObject,
    invstd: PythonObject,
) raises -> PythonObject:
    return _wrap(_t(x).batchnorm(_t(w), _t(b), _t(mean), _t(invstd)))


def attention(
    q: PythonObject,
    k: PythonObject,
    v: PythonObject,
    mask: PythonObject,
    is_causal: PythonObject,
) raises -> PythonObject:
    return _wrap(
        _t(q).scaled_dot_product_attention(
            _t(k), _t(v), _maybe(mask), Bool(py=is_causal)
        )
    )


def train(mode: PythonObject) raises:
    Tensor.train(Bool(py=mode))


def training() raises -> PythonObject:
    return PythonObject(Tensor.training())


# ---- gradients and state


def requires_grad_(h: PythonObject, value: PythonObject) raises:
    _ = _t(h).requires_grad_(Bool(py=value))


def requires_grad(h: PythonObject) raises -> PythonObject:
    """True, False, or None when unset (an optimizer then turns it
    on)."""
    var r = _t(h).cell[].requires_grad
    if r < 0:
        return Python.none()
    return PythonObject(r == 1)


def backward(h: PythonObject) raises:
    _t(h).backward()


def grad(h: PythonObject) raises -> PythonObject:
    var t = _t(h)
    if not t.has_grad():
        return Python.none()
    return _wrap(t.grad())


def zero_grad(h: PythonObject) raises:
    _t(h).zero_grad()


def gradient(h: PythonObject, targets: PythonObject) raises -> PythonObject:
    return _wrap_all(_t(h).gradient(_tensors(targets)))


def assign(h: PythonObject, value: PythonObject) raises:
    _ = _t(h).assign(_t(value))


def update(h: PythonObject, value: PythonObject) raises:
    """Points `h` at the result of an operation in place, like `+=`."""
    _t(h)._update(_t(value))


def same(a: PythonObject, b: PythonObject) raises -> PythonObject:
    """Whether two handles hold the same tensor (not just equal
    values)."""
    return PythonObject(_t(a).cell is _t(b).cell)


# ---- indexing by tensors


def rows(h: PythonObject, index: PythonObject) raises -> PythonObject:
    """`t[index]`: rows of dimension 0; negative indices count from the
    end."""
    return _wrap(_t(h)[_t(index)])


def take_rows(h: PythonObject, index: PythonObject) raises -> PythonObject:
    """Rows of dimension 0; a negative index is an error."""
    return _wrap(_t(h).take_rows(_t(index)))


def gather(
    h: PythonObject, dim: PythonObject, index: PythonObject
) raises -> PythonObject:
    return _wrap(_t(h).gather(Int(py=dim), _t(index)))


def scatter_reduce(
    h: PythonObject,
    dim: PythonObject,
    index: PythonObject,
    src: PythonObject,
    reduce: PythonObject,
    include_self: PythonObject,
) raises -> PythonObject:
    return _wrap(
        _t(h).scatter_reduce(
            Int(py=dim),
            _t(index),
            _t(src),
            String(py=reduce),
            Bool(py=include_self),
        )
    )


# ---- eager operations


def write_(
    h: PythonObject, dim: PythonObject, start: PythonObject, value: PythonObject
) raises:
    _t(h).write_(Int(py=dim), _t(start), _t(value))


def put_rows_(h: PythonObject, rows: PythonObject, value: PythonObject) raises:
    _t(h).put_rows_(_t(rows), _t(value))


# ---- MiniJit


def jit_new() raises -> PythonObject:
    return PythonObject(alloc=Jit())


def jit_begin(j: PythonObject, inputs: PythonObject) raises:
    j.downcast_value_ptr[Jit]()[].jit.begin_capture(_tensors(inputs))


def jit_abort(j: PythonObject) raises:
    j.downcast_value_ptr[Jit]()[].jit.abort_capture()


def jit_end(j: PythonObject, outputs: PythonObject) raises -> PythonObject:
    return _wrap_all(
        j.downcast_value_ptr[Jit]()[].jit.end_capture(_tensors(outputs))
    )


def jit_replay(j: PythonObject, inputs: PythonObject) raises -> PythonObject:
    return _wrap_all(j.downcast_value_ptr[Jit]()[].jit.replay(_tensors(inputs)))


@export
def PyInit__ext() abi(.c) -> PythonObject:
    try:
        var m = PythonModuleBuilder("_ext")
        _ = m.add_type[Handle]("Handle")
        _ = m.add_type[Jit]("Jit")
        m.def_function[from_memory]("from_memory")
        m.def_function[full]("full")
        m.def_function[arange]("arange")
        m.def_function[eye]("eye")
        m.def_function[manual_seed]("manual_seed")
        m.def_function[random]("random")
        m.def_function[shape]("shape")
        m.def_function[dtype]("dtype")
        m.def_function[is_realized]("is_realized")
        m.def_function[memory]("memory")
        m.def_function[item]("item")
        m.def_function[realize]("realize")
        m.def_function[unary]("unary")
        m.def_function[binary]("binary")
        m.def_function[scalar]("scalar")
        m.def_function[scalar_pow]("scalar_pow")
        m.def_function[with_number]("with_number")
        m.def_function[where_]("where")
        m.def_function[cast]("cast")
        m.def_function[reduce]("reduce")
        m.def_function[along]("along")
        m.def_function[movement]("movement")
        m.def_function[join]("join")
        m.def_function[conv2d]("conv2d")
        m.def_function[pool]("pool")
        m.def_function[linear]("linear")
        m.def_function[batchnorm]("batchnorm")
        m.def_function[attention]("attention")
        m.def_function[train]("train")
        m.def_function[training]("training")
        m.def_function[requires_grad_]("requires_grad_")
        m.def_function[requires_grad]("requires_grad")
        m.def_function[backward]("backward")
        m.def_function[grad]("grad")
        m.def_function[zero_grad]("zero_grad")
        m.def_function[gradient]("gradient")
        m.def_function[assign]("assign")
        m.def_function[update]("update")
        m.def_function[same]("same")
        m.def_function[rows]("rows")
        m.def_function[take_rows]("take_rows")
        m.def_function[gather]("gather")
        m.def_function[scatter_reduce]("scatter_reduce")
        m.def_function[write_]("write_")
        m.def_function[put_rows_]("put_rows_")
        m.def_function[jit_new]("jit_new")
        m.def_function[jit_begin]("jit_begin")
        m.def_function[jit_abort]("jit_abort")
        m.def_function[jit_end]("jit_end")
        m.def_function[jit_replay]("jit_replay")
        return m.finalize()
    except e:
        abort(String(t"creating minigrad._ext: {e}"))
