"""The tensor API (`minigrad.tensor`).

A `Tensor` is a handle to a lazy node of the graph. Operations build
nodes and return at once; `realize()` (or reading data with `tolist()` or
`item()`) schedules and runs the kernels that compute the values.

Handles behave like Python references, as tinygrad's tensors do: a copy
of a `Tensor` is the same tensor, so assigning to one (`assign`, `+=`) or
storing a gradient in it is seen through every copy. Values, on the other
hand, are immutable: assigning points the tensor at a new value and never
overwrites memory another tensor reads. The API follows tinygrad's names
and semantics.
"""

from std.ffi import _Global
from std.math import cos, log, pi, sqrt
from std.memory import ArcPointer
from std.os import abort
from std.utils.numerics import inf

from minigrad.device import Device
from minigrad.dtype import DT, promote, sum_acc_dtype
from minigrad.errors import TensorError
from minigrad.gradient import compute_gradients
from minigrad.graph import (
    BytePtr,
    OP_ADD,
    OP_AND,
    OP_BUFFER,
    OP_CMPEQ,
    OP_CMPLT,
    OP_CMPNE,
    OP_DIV,
    OP_EXP,
    OP_LOG,
    OP_MAX,
    OP_MOD,
    OP_MUL,
    OP_NEG,
    OP_OR,
    OP_POW,
    OP_RECIP,
    OP_SIN,
    OP_SQRT,
    OP_SUB,
    OP_TRUNC,
    OP_XOR,
    REDUCE_MAX,
    REDUCE_SUM,
    graph,
)
from minigrad.runtime.blockops import mojo_dtype
from minigrad.runtime.cuda import cuda
from minigrad.runtime.kernel import (
    Instr,
    JitStep,
    STEP_COPY,
    STEP_SCATTER,
    run_copy,
    run_scatter,
    runtime,
)
from minigrad.schedule import realize
from minigrad.uop import UOp, broadcast_shapes
from minigrad.view import prod


def _read[dt: DType](p: ImmPointer[Byte, _], i: Int) -> Float64:
    # SAFETY: The caller passes a buffer of `dt`, aligned for it, with more
    # than `i` elements.
    return Float64(p.unsafe_bitcast[Scalar[dt]]().unsafe_offset(i)[])


def read_element(dt: DT, p: ImmPointer[Byte, _], i: Int) -> Float64:
    """Returns element `i` of a buffer of `dt` at `p`, as a `Float64`.

    Args:
        dt: The type of the buffer's elements.
        p: The start of the buffer, in the CPU's memory.
        i: The element's index.

    Returns:
        The element, rounded if `Float64` does not hold it, as large 64-bit
        integers.

    Safety:
        The buffer must have more than `i` elements of type `dt`; `i` must not
        be negative.
    """
    comptime for c in range(DT.COUNT):
        if dt.code == c:
            return _read[mojo_dtype(c)](p, i)
    return 0.0


def _require_cpu(u: UOp, what: String) raises TensorError:
    if u.device() != Device.CPU:
        raise TensorError(
            .device, t"{what} works on the CPU only: use to(Device.CPU)"
        )


def _record(var s: JitStep):
    """Appends an eager operation to a capturing `MiniJit`'s tape."""
    var rt = runtime()
    if not rt[].recording:
        return
    var g = graph()
    for b in s.ins:
        g[].hold(b)
    g[].hold(s.out)
    rt[].tape.append(s^)


struct JitState(Movable):
    """The inputs of a capturing `MiniJit`, and the tensors it has seen
    assigned with their values before the step."""

    var inputs: List[Tensor]
    """The step's inputs."""
    var tensors: List[Tensor]
    """The tensors assigned so far, each of them once."""
    var before: List[UOp]
    """For each of `tensors`, its node before the first assignment."""

    def __init__(out self):
        """Creates the state of a capture that has seen nothing assigned."""
        self.inputs = List[Tensor]()
        self.tensors = List[Tensor]()
        self.before = List[UOp]()

    def clear(mut self):
        """Lets go of every tensor."""
        self.inputs.clear()
        self.tensors.clear()
        self.before.clear()


def _init_jit_state() -> JitState:
    return JitState()


comptime _GELU_SCALE = 2.0 * sqrt(2.0 / pi)
comptime _GELU_CUBIC = 0.044715
"""The constants of `gelu`'s tanh approximation."""

comptime _JIT_STATE = _Global["minigrad_jit_state", _init_jit_state]


def jit_state() -> Pointer[JitState, MutUnsafeUntrackedOrigin]:
    """Returns the assignments of the current `MiniJit` capture.

    Returns:
        A pointer to the process-wide state, which is never freed. It is
        emptied when a capture begins and ends.
    """
    try:
        return _JIT_STATE.get_or_create_ptr()
    except:
        abort("minigrad: cannot create the jit state")


def _read_all[
    dt: DType
](p: ImmPointer[Byte, _], n: Int, mut out: List[Float64]):
    # SAFETY: The caller passes a buffer of `dt`, aligned for it, with at
    # least `n` elements.
    var q = p.unsafe_bitcast[Scalar[dt]]()
    for i in range(n):
        out.append(Float64(q.unsafe_offset(i)[]))


def _write[dt: DType](p: MutPointer[Byte, _], i: Int, v: Float64):
    # SAFETY: The caller passes a buffer of `dt`, aligned for it, with more
    # than `i` elements.
    p.unsafe_bitcast[Scalar[dt]]().unsafe_offset(i)[] = Scalar[dt](v)


def write_element(dt: DT, p: MutPointer[Byte, _], i: Int, v: Float64):
    """Stores `v`, converted to `dt`, as element `i` of a buffer at `p`.

    Args:
        dt: The type of the buffer's elements.
        p: The start of the buffer, in the CPU's memory.
        i: The element's index.
        v: The value. As a `bool` it is whether it is nonzero.

    Safety:
        The buffer must have more than `i` elements of type `dt`; `i` must not
        be negative.
    """
    if dt.is_bool():
        # SAFETY: The buffer has more than `i` elements, of a byte each.
        p.unsafe_offset(i)[] = 1 if v != 0 else 0
        return
    comptime for c in range(1, DT.COUNT):
        if dt.code == c:
            _write[mojo_dtype(c)](p, i, v)
            return


def _next_u64() -> UInt64:
    """The next value of the global generator (splitmix64)."""
    var g = graph()
    g[].rng_state += 0x9E3779B97F4A7C15
    var z = g[].rng_state
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9
    z = (z ^ (z >> 27)) * 0x94D049BB133111EB
    return z ^ (z >> 31)


def _next_uniform() -> Float64:
    """A uniform value in [0, 1) with 53 random bits."""
    return Float64(_next_u64() >> 11) * (1.0 / 9007199254740992.0)


def set_float32_matmul_precision(precision: String) raises TensorError:
    """Lets the GPU round the operands of `float32` products.

    Its tensor cores then multiply matrices, and convolve, several times faster.
    The results stay `float32`, and are added up in it. As in PyTorch, with its
    names.

    It holds for every product computed from now on, gradients included, and
    also for the kernels a `MiniJit` replays. The CPU and GPUs older than
    NVIDIA's Ampere do not round, and neither do products that are small or have
    16 or fewer rows or columns, which would gain nothing. The environment
    variable `MINIGRAD_MATMUL_PRECISION` sets it at the start.

    Args:
        precision: "highest" for no rounding, the default; "high" for TF32,
            which keeps 10 bits after the point; "medium" for `bfloat16`, which
            keeps 7.

    Raises:
        TensorError: If `precision` is none of these.
    """
    runtime()[].set_precision(precision)


struct TensorCell(Movable):
    """The state shared by every copy of a `Tensor`."""

    var uop: UOp
    """The node holding the tensor's value."""
    var requires_grad: Int
    """1 if `backward` computes a gradient for the tensor, 0 if not, -1
    if unset (an optimizer then turns it on)."""
    var slot: Int
    """The tensor's gradient slot in the graph, or -1."""
    var born: Int
    """`Runtime.captures` when the tensor was made: tells a `MiniJit`
    capture which tensors its step made itself."""

    def __init__(out self, uop: UOp):
        """Creates the state of a new tensor, which has no gradient.

        Args:
            uop: The node holding the tensor's value.
        """
        self.uop = uop
        self.requires_grad = -1
        self.slot = -1
        self.born = runtime()[].captures

    def __deinit__(deinit self):
        """Drops the tensor's gradient, if it takes one."""
        if self.slot >= 0:
            graph()[].free_grad_slot(self.slot)


struct Tensor(ImplicitlyCopyable, Writable):
    """A lazy n-dimensional array with automatic differentiation."""

    var cell: ArcPointer[TensorCell]
    """The state this tensor shares with its copies."""

    # ---- autocast

    def _for_product(self) -> Tensor:
        """This tensor as an operand of a product: in the 16-bit type of
        `autocast` where it is on."""
        var to = graph()[].autocast
        if to == DT.float32 or not (
            self.dtype() == DT.float32 or self.dtype().is_half()
        ):
            return self
        return self.cast(to)

    def _in_full(self) -> Tensor:
        """This tensor as an operand of what `autocast`, where it is on, has
        computed in `float32`."""
        if graph()[].autocast == DT.float32 or not self.dtype().is_half():
            return self
        return self.cast(DT.float32)

    # ---- construction

    def __init__(out self, uop: UOp):
        """Wraps a graph node.

        Args:
            uop: The node holding the tensor's value.
        """
        self.cell = ArcPointer(TensorCell(uop))

    def __init__(out self, value: Float64):
        """Creates a scalar `float32` tensor.

        Args:
            value: The tensor's one element.
        """
        self.cell = ArcPointer(
            TensorCell(UOp.const(DT.default_float, value, List[Int]()))
        )

    def __init__(out self, data: List[Float64]):
        """Creates a 1-dimensional `float32` tensor.

        Args:
            data: The elements.
        """
        self = Tensor._from_list(data, [len(data)], DT.default_float)

    def __init__(out self, data: List[List[Float64]]) raises TensorError:
        """Creates a 2-dimensional `float32` tensor.

        Args:
            data: The rows, all of the same length.

        Raises:
            TensorError: If the rows have different lengths.
        """
        var flat = List[Float64]()
        var cols = len(data[0]) if len(data) > 0 else 0
        for row in data:
            if len(row) != cols:
                raise TensorError(
                    .shape, "rows of a 2-d tensor have different lengths"
                )
            for v in row:
                flat.append(v)
        self = Tensor._from_list(flat, [len(data), cols], DT.default_float)

    def __init__(out self, data: List[Int]):
        """Creates a 1-dimensional `int32` tensor.

        Args:
            data: The elements.
        """
        var flat = List[Float64](capacity=len(data))
        for v in data:
            flat.append(Float64(v))
        self = Tensor._from_list(flat, [len(data)], DT.default_int)

    @staticmethod
    def from_list(
        data: List[Float64], shape: List[Int], dtype: DT = DT.default_float
    ) raises TensorError -> Tensor:
        """Creates a realized tensor from its elements in row-major order.

        Args:
            data: The elements, as many as `shape` has.
            shape: The size of each dimension.
            dtype: The element type the values are converted to (defaults to
                `float32`).

        Returns:
            A tensor on the CPU, in memory of its own.

        Raises:
            TensorError: If `data` has another number of elements than `shape`,
                or `shape` a negative dimension.
        """
        for n in shape:
            if n < 0:
                raise TensorError(
                    .shape, t"from_list() of negative dimension: {shape}"
                )
        if len(data) != prod(shape):
            raise TensorError(
                .shape, t"from_list() of {len(data)} elements in shape {shape}"
            )
        return Tensor._from_list(data, shape, dtype)

    @staticmethod
    def _from_list(data: List[Float64], shape: List[Int], dtype: DT) -> Tensor:
        """`from_list()` of as many elements as `shape` has."""
        var u = UOp.new_buffer(dtype, shape)
        var p = graph()[].buffer_ptr(u.id)
        # SAFETY: `u` is alive until it is returned, and its buffer has an
        # element of type `dtype` for each of `data`, as the caller promises.
        for i in range(len(data)):
            write_element(dtype, p, i, data[i])
        return Tensor(u)

    @staticmethod
    def empty(shape: List[Int], dtype: DT = DT.default_float) -> Tensor:
        """Creates a realized tensor of uninitialized memory.

        Fill it through `data_ptr()`, `write_()`, or `put_rows_()`.

        Args:
            shape: The size of each dimension.
            dtype: The element type (defaults to `float32`).

        Returns:
            A tensor on the CPU, in memory of its own.
        """
        return Tensor(UOp.new_buffer(dtype, shape))

    @staticmethod
    def full(
        shape: List[Int], value: Float64, dtype: DT = DT.default_float
    ) -> Tensor:
        """Creates a tensor whose elements are all equal.

        Args:
            shape: The size of each dimension.
            value: The value of every element, converted to `dtype`.
            dtype: The element type (defaults to `float32`).

        Returns:
            A constant, which has no memory and combines with tensors on any
            device.
        """
        return Tensor(UOp.const(dtype, value, shape))

    @staticmethod
    def zeros(*shape: Int, dtype: DT = DT.default_float) -> Tensor:
        """Creates a tensor of zeros.

        Args:
            shape: The size of each dimension.
            dtype: The element type (defaults to `float32`).

        Returns:
            A constant, which has no memory and combines with tensors on any
            device.
        """
        return Tensor(UOp.const(dtype, 0.0, _list(shape)))

    @staticmethod
    def ones(*shape: Int, dtype: DT = DT.default_float) -> Tensor:
        """Creates a tensor of ones.

        Args:
            shape: The size of each dimension.
            dtype: The element type (defaults to `float32`).

        Returns:
            A constant, which has no memory and combines with tensors on any
            device.
        """
        return Tensor(UOp.const(dtype, 1.0, _list(shape)))

    def zeros_like(self) -> Tensor:
        """Creates zeros in the form of this tensor.

        Returns:
            A constant of this tensor's shape, element type, and device.
        """
        return Tensor(self.uop().const_like(0.0))

    def ones_like(self) -> Tensor:
        """Creates ones in the form of this tensor.

        Returns:
            A constant of this tensor's shape, element type, and device.
        """
        return Tensor(self.uop().const_like(1.0))

    def full_like(self, value: Float64) -> Tensor:
        """Creates a tensor of equal elements in the form of this one.

        Args:
            value: The value of every element, converted to this tensor's type.

        Returns:
            A constant of this tensor's shape, element type, and device.
        """
        return Tensor(self.uop().const_like(value))

    @staticmethod
    def arange(stop: Int) -> Tensor:
        """Creates the integers from 0 up to `stop`.

        Args:
            stop: The end of the range, which is not included.

        Returns:
            A realized 1-dimensional `int32` tensor, empty if `stop` is not
            positive.
        """
        return Tensor.arange(0, stop, 1)

    @staticmethod
    def arange(start: Int, stop: Int, step: Int = 1) -> Tensor:
        """Creates evenly spaced integers.

        Args:
            start: The first value.
            stop: The end of the range, which is not included.
            step: The distance between values, negative to count down but not 0
                (defaults to 1).

        Returns:
            A realized 1-dimensional `int32` tensor, empty if `stop` is not past
            `start` in the direction of `step`.
        """
        var n = max(0, (stop - start + step - (1 if step > 0 else -1)) // step)
        var u = UOp.new_buffer(DT.default_int, [n])
        # SAFETY: `u`, returned below, is a new `int32` buffer of `n`
        # elements, and `i < n`.
        var p = graph()[].buffer_ptr(u.id).unsafe_bitcast[Int32]()
        for i in range(n):
            p.unsafe_offset(i)[] = Int32(start + i * step)
        return Tensor(u)

    @staticmethod
    def eye(n: Int, dtype: DT = DT.default_float) raises TensorError -> Tensor:
        """Creates an identity matrix.

        Args:
            n: The number of rows, and of columns.
            dtype: The element type (defaults to `float32`).

        Returns:
            An `n` by `n` tensor with ones on the diagonal and zeros elsewhere.

        Raises:
            TensorError: Only if `n` is negative.
        """
        var r = Tensor.arange(n)
        return (r.reshape(n, 1).eq(r.reshape(1, n))).cast(dtype)

    # ---- random

    @staticmethod
    def manual_seed(seed: Int):
        """Seeds the random numbers of `rand()`, `randn()`, and the others.

        They come from one generator for the whole process. Its numbers are not
        tinygrad's for the same seed.

        Args:
            seed: The seed. The same one gives the same numbers again.
        """
        graph()[].rng_state = UInt64(seed) * 0x9E3779B97F4A7C15 + 1

    @staticmethod
    def rand(*shape: Int) -> Tensor:
        """Draws uniform samples from [0, 1).

        Args:
            shape: The size of each dimension.

        Returns:
            A realized `float32` tensor.
        """
        return Tensor.uniform(_list(shape), 0.0, 1.0)

    @staticmethod
    def uniform(
        shape: List[Int], low: Float64 = 0.0, high: Float64 = 1.0
    ) -> Tensor:
        """Draws uniform samples from [`low`, `high`).

        Rounding to `float32` can make a sample equal `high` if the interval
        does not start at 0.

        Args:
            shape: The size of each dimension.
            low: The lower bound (defaults to 0).
            high: The upper bound (defaults to 1).

        Returns:
            A realized `float32` tensor.
        """
        var u = UOp.new_buffer(DT.float32, shape)
        # SAFETY: `u`, returned below, is a new `float32` buffer of
        # `prod(shape)` elements, and `i` is less than that.
        var p = graph()[].buffer_ptr(u.id).unsafe_bitcast[Float32]()
        for i in range(prod(shape)):
            var x = Float64(_next_u64() >> 40) * (1.0 / 16777216.0)
            p.unsafe_offset(i)[] = Float32(low + (high - low) * x)
        return Tensor(u)

    @staticmethod
    def randn(*shape: Int) -> Tensor:
        """Draws samples from the standard normal distribution.

        Args:
            shape: The size of each dimension.

        Returns:
            A realized `float32` tensor.
        """
        return Tensor.randn(_list(shape))

    @staticmethod
    def randn(sh: List[Int]) -> Tensor:
        """Draws samples from the standard normal distribution.

        Args:
            sh: The size of each dimension.

        Returns:
            A realized `float32` tensor.
        """
        var u = UOp.new_buffer(DT.float32, sh)
        var n = prod(sh)
        # SAFETY: `u`, returned below, is a new `float32` buffer of `n`
        # elements, and only indices less than `n` are written.
        var p = graph()[].buffer_ptr(u.id).unsafe_bitcast[Float32]()
        var i = 0
        while i < n:
            # Box-Muller: two normals from two uniforms.
            var u1 = 1.0 - _next_uniform()
            var u2 = _next_uniform()
            var r = sqrt(-2.0 * log(u1))
            p.unsafe_offset(i)[] = Float32(r * cos(2.0 * pi * u2))
            if i + 1 < n:
                p.unsafe_offset(i + 1)[] = Float32(
                    r * cos(2.0 * pi * u2 - pi / 2.0)
                )
            i += 2
        return Tensor(u)

    @staticmethod
    def randint(shape: List[Int], low: Int, high: Int) -> Tensor:
        """Draws uniform integers from [`low`, `high`).

        Args:
            shape: The size of each dimension.
            low: The least value.
            high: The end of the range, which is not included. It must be
                greater than `low`.

        Returns:
            A realized `int32` tensor.
        """
        var u = UOp.new_buffer(DT.int32, shape)
        # SAFETY: `u`, returned below, is a new `int32` buffer of
        # `prod(shape)` elements, and `i` is less than that.
        var p = graph()[].buffer_ptr(u.id).unsafe_bitcast[Int32]()
        var span = UInt64(high - low)
        for i in range(prod(shape)):
            p.unsafe_offset(i)[] = Int32(low + Int(_next_u64() % span))
        return Tensor(u)

    @staticmethod
    def kaiming_uniform(shape: List[Int], a: Float64 = 0.01) -> Tensor:
        """Draws uniform samples scaled for layers followed by a leaky ReLU (He
        initialization).

        They lie within `sqrt(6 / ((1 + a**2) * fan_in))` of 0, where `fan_in`
        is the product of all dimensions but the first.

        Args:
            shape: The size of each dimension, that of the layer's outputs
                first.
            a: The slope of the leaky ReLU for negative inputs (defaults to
                0.01).

        Returns:
            A realized `float32` tensor.
        """
        var fan_in = 1
        for i in range(1, len(shape)):
            fan_in *= shape[i]
        var bound = (
            sqrt(3.0) * sqrt(2.0 / (1.0 + a * a)) / sqrt(Float64(fan_in))
        )
        return Tensor.uniform(shape, -bound, bound)

    @staticmethod
    def glorot_uniform(shape: List[Int]) -> Tensor:
        """Draws uniform samples scaled by fan-in plus fan-out (Xavier
        initialization).

        They lie within `sqrt(6 / (fan_in + fan_out))` of 0, where `fan_out` is
        the first dimension and `fan_in` the product of the others.

        Args:
            shape: The size of each dimension, of which there must be at least
                one.

        Returns:
            A realized `float32` tensor.
        """
        var fan = shape[0]
        var rest = 1
        for i in range(1, len(shape)):
            rest *= shape[i]
        var bound = sqrt(6.0 / Float64(fan + rest))
        return Tensor.uniform(shape, -bound, bound)

    # ---- properties

    def uop(self) -> UOp:
        """Returns the graph node holding the tensor's value.

        Returns:
            A counted handle. `assign()` gives the tensor another node.
        """
        return self.cell[].uop

    def shape(self) -> List[Int]:
        """Returns the size of each dimension.

        Returns:
            A new list, empty for a scalar.
        """
        return self.cell[].uop.shape()

    def dtype(self) -> DT:
        """Returns the element type.

        Returns:
            The type of every element.
        """
        return self.cell[].uop.dtype()

    def device(self) -> Device:
        """Returns where the tensor's memory is, or will be.

        Returns:
            The device. For constants, which combine with tensors on any, it is
            the CPU.
        """
        return self.cell[].uop.device().or_cpu()

    def ndim(self) -> Int:
        """Returns the number of dimensions.

        Returns:
            The length of `shape()`: 0 for a scalar.
        """
        return self.cell[].uop.ndim()

    def numel(self) -> Int:
        """Returns the number of elements.

        Returns:
            The product of `shape()`: 1 for a scalar.
        """
        return self.cell[].uop.size()

    def write_to(self, mut writer: Some[Writer]):
        """Writes the shape, type, and device, and whether the tensor is
        realized.

        This does not realize the tensor. For its elements, use `to_string()`.

        Args:
            writer: Where to write.
        """
        var state = "realized" if self.uop().is_realized() else "lazy"
        writer.write(
            t"<Tensor shape={self.shape()} dtype={self.dtype()}"
            t" device={self.device()} {state}>"
        )

    def _replace(self, u: UOp):
        """Points every copy of this tensor at node `u`."""
        self.cell[].uop = u
        if self.cell[].slot >= 0:
            graph()[].grad_slots[self.cell[].slot].node = u.id

    # ---- devices

    def to(self, device: Device) raises TensorError -> Tensor:
        """Returns this tensor on `device`.

        A tensor that is there already is returned itself; otherwise the result
        is a lazy copy, through which gradients flow back.

        The operands of an operation must be on one device, except that
        constants (`zeros`, `full`, numbers) go with either.

        Args:
            device: The device the result is on.

        Returns:
            This tensor or its copy.

        Raises:
            TensorError: If the device is a GPU and there is none.

        Examples:

        ```mojo
        var x = Tensor.rand(256, 512).to(Device.CUDA)
        ```
        """
        if device == Device.CUDA:
            _ = cuda()
        if self.uop().device() == device:
            return self
        return Tensor(self.uop().to(device))

    def to(self, device: String) raises TensorError -> Tensor:
        """Returns this tensor on the device of a name.

        See the overload taking a `Device`.

        Args:
            device: The device's name, "CPU" or "CUDA", in any case.

        Returns:
            This tensor or its copy.

        Raises:
            TensorError: If there is no device of that name, or it is a GPU and
                there is none.
        """
        return self.to(Device.named(device))

    def to_(self, device: Device) raises TensorError -> Tensor:
        """Moves this tensor (every copy of it) and its gradient to `device`,
        now.

        Move a model's parameters before making its optimizer, which keeps its
        state beside them.

        Args:
            device: The device to move to.

        Returns:
            This tensor, realized.

        Raises:
            TensorError: If the device is a GPU and there is none, or it is out
                of memory, or the value cannot be computed; see `realize()`.

        Examples:

        ```mojo
        for p in model.parameters():
            _ = p.to_(Device.CUDA)
        var opt = SGD(model.parameters())
        ```
        """
        var g = graph()
        var moved = self.to(device).uop().contiguous()
        var both: List[UOp] = [moved]
        var slot = self.cell[].slot
        var had_grad = slot >= 0 and g[].grad_slots[slot].grad >= 0
        if had_grad:
            var grad = UOp(id=g[].grad_slots[slot].grad)
            both.append(grad.to(device).contiguous())
        realize(both)
        self._replace(moved)
        if had_grad:
            g[].incref(both[1].id)
            g[].decref(g[].grad_slots[slot].grad)
            g[].grad_slots[slot].grad = both[1].id
        return self

    def to_(self, device: String) raises TensorError -> Tensor:
        """Moves this tensor (every copy of it) and its gradient to the device
        of a name, now.

        See the overload taking a `Device`.

        Args:
            device: The device's name, "CPU" or "CUDA", in any case.

        Returns:
            This tensor, realized.

        Raises:
            TensorError: If there is no device of that name, it is a GPU and
                there is none, or it is out of memory, or the value cannot be
                computed; see `realize()`.
        """
        return self.to_(Device.named(device))

    # ---- realization and data

    def realize(self) raises TensorError -> Tensor:
        """Computes the tensor's value now.

        A realized tensor has no record of how it was computed: call
        `backward()` first.

        Returns:
            This tensor.

        Raises:
            TensorError: If the value cannot be computed: an index of a
                `gather()` or `scatter_reduce()` is out of range, the GPU fails
                or runs out of memory, or a value needed was lost to such an
                error before. An index that is out of range on the GPU raises
                only when memory is next copied to the CPU.
        """
        realize([self.uop()])
        return self

    @staticmethod
    def realize_all(tensors: List[Tensor]) raises TensorError:
        """Computes the values of several tensors in one schedule.

        Work they share is done once.

        Args:
            tensors: The tensors to realize.

        Raises:
            TensorError: If a value cannot be computed; see `realize()`.
        """
        var uops = List[UOp](capacity=len(tensors))
        for t in tensors:
            uops.append(t.uop())
        realize(uops)

    def _contiguous_uop(self) raises TensorError -> UOp:
        """A realized node holding the elements in row-major order."""
        var u = self.uop()
        if u.op() != OP_BUFFER:
            realize([u])
        if u.op() != OP_BUFFER:
            # Movement operations over a buffer: copy into order.
            u = u.contiguous()
            realize([u])
        return u

    def _beside(self, x: Tensor) -> Tensor:
        """`x`, made on the CPU, where this tensor is."""
        return Tensor(x.uop().to(self.uop().device()))

    def _host_uop(self) raises TensorError -> UOp:
        """A realized node holding the elements in row-major order in the
        CPU's memory: a copy if the tensor is on the GPU."""
        var u = self._contiguous_uop()
        if u.device() != Device.CPU:
            u = u.to(Device.CPU)
            realize([u])
        return u

    def tolist(self) raises TensorError -> List[Float64]:
        """Returns the elements in row-major order, realizing the tensor.

        Returns:
            Every element converted to `Float64`.

        Raises:
            TensorError: If the value cannot be computed (see `realize()`), or
                copying it from the GPU fails.
        """
        var u = self._host_uop()
        var p = graph()[].buffer_ptr(u.id)
        var dt = u.dtype()
        var out = List[Float64](capacity=u.size())
        comptime for c in range(DT.COUNT):
            if dt.code == c:
                _read_all[mojo_dtype(c)](p, u.size(), out)
        # A copy from the GPU has no other handle: keep it past the read.
        _ = u^
        return out^

    def item(self) raises TensorError -> Float64:
        """Returns the single element of a one-element tensor, realizing it.

        Returns:
            The element converted to `Float64`.

        Raises:
            TensorError: If the tensor does not have exactly one element, its
                value cannot be computed (see `realize()`), or copying it from
                the GPU fails.
        """
        if self.numel() != 1:
            raise TensorError(
                .shape, t"item() needs one element, the shape is {self.shape()}"
            )
        var u = self._host_uop()
        var v = read_element(u.dtype(), graph()[].buffer_ptr(u.id), 0)
        _ = u^  # a copy from the GPU has no other handle
        return v

    def data_ptr(self) raises TensorError -> BytePtr:
        """Returns the tensor's memory, realizing it in place.

        The pointer is valid while this tensor is alive and not reassigned.
        Write through it only to fill a tensor made by `Tensor.empty`: any other
        tensor's memory may be shared with tensors that have the same value.

        Returns:
            A pointer to the first of the elements, which are in row-major
            order.

        Raises:
            TensorError: If the tensor is a view that is not its own buffer, is
                on the GPU, or cannot be computed (see `realize()`).
        """
        var u = self.uop()
        if u.op() != OP_BUFFER:
            realize([u])
        if u.op() != OP_BUFFER:
            raise TensorError(
                .state, "data_ptr() of a view; call contiguous() first"
            )
        _require_cpu(u, "data_ptr()")
        return graph()[].buffer_ptr(u.id)

    # ---- eager operations (outside the lazy graph)

    def write_(self, dim: Int, start: Int, value: Tensor) raises TensorError:
        """Overwrites a range of indices of dimension `dim` with `value`, now.

        See the overload taking `start` as a tensor, which a `MiniJit` can
        replay at new positions; this one cannot be captured.

        Args:
            dim: The dimension to write along; negative counts from the end.
            start: The first index written.
            value: The new elements: this tensor's shape, but for dimension
                `dim`. It is realized and converted to this tensor's element
                type.

        Raises:
            TensorError: If the shapes or the range do not fit, `dim` is out of
                range, the tensor does not own its buffer or is on the GPU,
                `value` is on the GPU or cannot be computed, or a `MiniJit` is
                capturing.
        """
        if runtime()[].recording:
            raise TensorError(
                .state,
                (
                    "write_() at a host position inside a MiniJit: pass the"
                    " position as a tensor"
                ),
            )
        var at: List[Float64] = [Float64(start)]
        self.write_(dim, Tensor._from_list(at, [1], DT.int32), value)

    def write_(self, dim: Int, start: Tensor, value: Tensor) raises TensorError:
        """Overwrites a range of indices of dimension `dim` with `value`, now.

        The range is `[start, start + n)`, for `n` the size of `value` in that
        dimension.

        Only this and `put_rows_()` change memory in place, for state such as a
        key-value cache. The tensor must own its buffer: make it with
        `Tensor.empty` (or `zeros(...).contiguous()` and `realize()`). Views of
        it (slices, reshapes, ...) share its memory and see the new values; so
        do lazy tensors computed from it that are realized afterwards. Take a
        copy with `contiguous().realize()` to keep the old values.

        Args:
            dim: The dimension to write along; negative counts from the end.
            start: The first index written: an `int32` or `int64` tensor of one
                element.
            value: The new elements: this tensor's shape, with `n` in dimension
                `dim`. It is realized and converted to this tensor's element
                type.

        Raises:
            TensorError: If the tensor does not own a buffer, the shapes or the
                range do not fit, `dim` is out of range, `start` is not one
                `int32` or `int64`, or any of the three is on the GPU or cannot
                be computed.
        """
        var g = graph()
        var u = self.uop()
        if u.op() != OP_BUFFER:
            raise TensorError(
                .state, "write_() needs a realized tensor with its own buffer"
            )
        var buffer = g[].nodes[u.id].arg[0]
        if g[].buffers[buffer].rc - g[].buffers[buffer].held != 1:
            raise TensorError(
                .state, "write_() on a buffer shared with another tensor"
            )
        var d = self._axis(dim)
        var shape = u.shape()
        var vshape = value.shape()
        if len(vshape) != len(shape):
            raise TensorError(
                .shape, t"write_() of shape {vshape} into {shape}"
            )
        for i in range(len(shape)):
            if i != d and vshape[i] != shape[i]:
                raise TensorError(
                    .shape, t"write_() of shape {vshape} into {shape}"
                )
        var v = value.cast(u.dtype())._contiguous_uop()
        var at = start._contiguous_uop()
        if at.size() != 1:
            raise TensorError(
                .shape, "write_(): the start must be a one-element tensor"
            )
        for x in [u, v, at]:
            _require_cpu(x, "write_()")
        var st = JitStep(
            STEP_COPY,
            -1,
            List[Instr](),
            [g[].nodes[v.id].arg[0], g[].nodes[at.id].arg[0]],
            buffer,
        )
        st.index_dt = at.dtype()
        st.n = vshape[d]
        st.limit = shape[d]
        st.outer = 1
        for i in range(d):
            st.outer *= shape[i]
        st.row = u.dtype().itemsize()
        for i in range(d + 1, len(shape)):
            st.row *= shape[i]
        run_copy(
            g[].buffer_ptr(v.id),
            g[].buffer_ptr(at.id),
            g[].buffer_ptr(u.id),
            st,
        )
        _record(st^)
        # `x.id` is not a use of `x`: keep the handles (and so their
        # buffers) alive past the copy.
        _ = v^
        _ = at^

    def put_rows_(self, rows: Tensor, value: Tensor) raises TensorError:
        """Overwrites the given indices of dimension 0 with the rows of `value`,
        now.

        It is the inverse of `take_rows()`, in place. Like `write_()`, it
        changes memory in place, and the tensor must own its buffer; a `MiniJit`
        replays it with new indices.

        Args:
            rows: A 1-dimensional `int32` or `int64` tensor of `n` distinct
                indices into dimension 0.
            value: `n` rows: this tensor's shape with `n` in dimension 0. It is
                realized and converted to this tensor's type.

        Raises:
            TensorError: If the tensor does not own a buffer, the shapes do not
                fit, an index is out of range or not an `int32` or `int64`, or
                any of the three tensors is on the GPU or cannot be computed.
                The rows before an index that is out of range are written all
                the same.
        """
        var g = graph()
        var u = self.uop()
        if u.op() != OP_BUFFER:
            raise TensorError(
                .state,
                "put_rows_() needs a realized tensor with its own buffer",
            )
        var buffer = g[].nodes[u.id].arg[0]
        if g[].buffers[buffer].rc - g[].buffers[buffer].held != 1:
            raise TensorError(
                .state, "put_rows_() on a buffer shared with another tensor"
            )
        var shape = u.shape()
        var vshape = value.shape()
        var idx = rows._contiguous_uop()
        var ok = len(vshape) == len(shape) and len(shape) >= 1
        if ok:
            for i in range(1, len(shape)):
                if vshape[i] != shape[i]:
                    ok = False
        if not ok or idx.ndim() != 1 or idx.size() != vshape[0]:
            raise TensorError(
                .shape,
                (
                    t"put_rows_() of shape {vshape} at {idx.size()} rows into"
                    t" {shape}"
                ),
            )
        var v = value.cast(u.dtype())._contiguous_uop()
        # What is read must not be the memory that is written.
        if g[].nodes[v.id].arg[0] == buffer:
            v = Tensor(v.fresh())._contiguous_uop()
        if g[].nodes[idx.id].arg[0] == buffer:
            idx = Tensor(idx.fresh())._contiguous_uop()
        for x in [u, v, idx]:
            _require_cpu(x, "put_rows_()")
        var st = JitStep(
            STEP_SCATTER,
            -1,
            List[Instr](),
            [g[].nodes[v.id].arg[0], g[].nodes[idx.id].arg[0]],
            buffer,
        )
        st.index_dt = idx.dtype()
        st.n = vshape[0]
        st.limit = shape[0]
        st.row = u.size() // max(shape[0], 1) * u.dtype().itemsize()
        run_scatter(
            g[].buffer_ptr(v.id),
            g[].buffer_ptr(idx.id),
            g[].buffer_ptr(u.id),
            st,
        )
        _record(st^)
        _ = v^  # keep the handles alive past the scatter
        _ = idx^

    def to_string(self) raises TensorError -> String:
        """Returns the elements as nested brackets, realizing the tensor.

        Returns:
            The elements, such as `[[1.0, 2.0], [3.0, 4.0]]`; a scalar has no
            brackets, and `bool` elements are 0 or 1.

        Raises:
            TensorError: If the value cannot be computed (see `realize()`), or
                copying it from the GPU fails.
        """
        var data = self.tolist()
        var shape = self.shape()
        var out = String("")
        var is_float = self.dtype().is_float()
        _format(out, data, shape, 0, 0, is_float)
        return out

    # ---- gradients

    def requires_grad_(self, value: Bool = True) -> Tensor:
        """Sets whether `backward()` computes a gradient for this tensor.

        Args:
            value: Whether it does (defaults to true). False also discards a
                gradient the tensor has.

        Returns:
            This tensor.
        """
        var g = graph()
        self.cell[].requires_grad = 1 if value else 0
        if value and self.cell[].slot < 0:
            # The tensor needs a node of its own. A constant would be
            # folded out of whatever is computed from it, leaving nothing
            # to differentiate with respect to; and two tensors built
            # from equal expressions are one node, so if another tensor
            # already takes gradients here each would get the sum.
            var id = self.cell[].uop.id
            var shared = Bool(self.cell[].uop.const_value())
            for s in range(len(g[].grad_slots)):
                if g[].grad_slots[s].node == id:
                    shared = True
            if shared:
                var own = self.uop().fresh()
                self.cell[].uop = own
            self.cell[].slot = g[].new_grad_slot(self.cell[].uop.id)
        elif not value and self.cell[].slot >= 0:
            g[].free_grad_slot(self.cell[].slot)
            self.cell[].slot = -1
        return self

    def requires_grad(self) -> Bool:
        """Returns whether `backward()` computes a gradient for this tensor.

        Returns:
            True after `requires_grad_()`; false after `requires_grad_(False)`,
            and if neither was called.
        """
        return self.cell[].requires_grad == 1

    def backward(self) raises TensorError:
        """Differentiates this scalar with respect to every tensor that requires
        a gradient, adding the results to their gradients.

        Gradients are lazy: they are computed when realized (for example by an
        optimizer's `step()`). Tensors this one does not depend on keep the
        gradients they have.

        Raises:
            TensorError: If the tensor does not have exactly one element, or is
                already realized: a realized tensor is a buffer, with no record
                of how it was computed. Also if computing a value it depends on
                failed before.
        """
        var g = graph()
        var root = self.uop()
        if root.size() != 1:
            raise TensorError(
                .shape,
                t"backward() needs a scalar, the shape is {self.shape()}",
            )
        if root.is_realized():
            raise TensorError(
                .state,
                (
                    "backward() on a realized tensor: call it before realize(),"
                    " item(), or tolist()"
                ),
            )
        var targets = List[Int]()
        for s in range(len(g[].grad_slots)):
            var node = g[].grad_slots[s].node
            if node >= 0 and node not in targets:
                targets.append(node)
        var grads = compute_gradients(root, root.const_like(1.0), targets)
        for s in range(len(g[].grad_slots)):
            var node = g[].grad_slots[s].node
            if node < 0:
                continue
            guard case .some(var new) = grads.get(node) else:
                continue
            var old = g[].grad_slots[s].grad
            if old >= 0:
                new = UOp(id=old).alu2(OP_ADD, new)
            g[].incref(new.id)
            g[].grad_slots[s].grad = new.id
            if old >= 0:
                g[].decref(old)

    def grad(self) raises TensorError -> Tensor:
        """Returns the gradient accumulated by `backward()`.

        Returns:
            A tensor of this one's shape, lazy unless it was realized.

        Raises:
            TensorError: If the tensor has no gradient.
        """
        var slot = self.cell[].slot
        if slot < 0 or graph()[].grad_slots[slot].grad < 0:
            raise TensorError(.state, "tensor has no gradient")
        return Tensor(UOp(id=graph()[].grad_slots[slot].grad))

    def has_grad(self) -> Bool:
        """Returns whether `backward()` has stored a gradient in this tensor.

        Returns:
            True if `grad()` would return one.
        """
        var slot = self.cell[].slot
        return slot >= 0 and graph()[].grad_slots[slot].grad >= 0

    def zero_grad(self):
        """Discards the accumulated gradient."""
        var g = graph()
        var slot = self.cell[].slot
        if slot >= 0 and g[].grad_slots[slot].grad >= 0:
            var old = g[].grad_slots[slot].grad
            g[].grad_slots[slot].grad = -1
            g[].decref(old)

    def detach(self) -> Tensor:
        """Returns the same values, treated as a constant by `backward()`.

        Returns:
            A tensor through which no gradient flows back.
        """
        return Tensor(self.uop().detach())

    def gradient(
        self, targets: List[Tensor]
    ) raises TensorError -> List[Tensor]:
        """Differentiates this scalar with respect to `targets`, without
        touching their stored gradients.

        Args:
            targets: The tensors to differentiate with respect to.

        Returns:
            One gradient per target, lazy.

        Raises:
            TensorError: If this tensor does not have exactly one element, it
                does not depend on some target (as when it is realized), or
                computing a value it depends on failed before.
        """
        var root = self.uop()
        if root.size() != 1:
            raise TensorError(
                .shape,
                t"gradient() needs a scalar, the shape is {self.shape()}",
            )
        var ids = List[Int]()
        for t in targets:
            ids.append(t.uop().id)
        var grads = compute_gradients(root, root.const_like(1.0), ids)
        var out = List[Tensor]()
        for i in ids:
            guard case .some(grad) = grads.get(i) else:
                raise TensorError(
                    .state, "gradient(): the tensor does not depend on a target"
                )
            out.append(Tensor(grad))
        return out^

    # ---- assignment

    def assign(self, value: Tensor) raises TensorError -> Tensor:
        """Gives this tensor (every copy of it) a new value.

        The tensor is pointed at `value`'s node; no memory is overwritten, so
        tensors computed from the old value, realized or not, are unaffected.
        (tinygrad writes into a realized tensor's buffer instead; the values
        every tensor reads are the same.)

        Args:
            value: The new value, of the same shape and element type.

        Returns:
            This tensor.

        Raises:
            TensorError: If the shapes, element types, or devices differ.
                Constants go to the device of this tensor.
        """
        var u = self.uop()
        var v = value.uop()
        if u.shape() != v.shape():
            raise TensorError(
                .shape, t"assign of shape {v.shape()} to {u.shape()}"
            )
        if u.dtype() != v.dtype():
            raise TensorError(
                .dtype, t"assign of dtype {v.dtype()} to {u.dtype()}"
            )
        if v.device() == Device.ANY:
            v = v.to(u.device())
        elif u.device() != Device.ANY and u.device() != v.device():
            raise TensorError(
                .device, t"assign from {v.device()} to a tensor on {u.device()}"
            )
        if runtime()[].recording:
            self._remember()
        self._replace(v)
        return self

    def _remember(self):
        """Tells a `MiniJit` capture that this tensor is about to change: it
        copies the new value back to where the old one was."""
        var st = jit_state()
        for t in st[].tensors:
            if t.cell is self.cell:
                return
        st[].tensors.append(self)
        st[].before.append(self.uop())

    def _update(self, value: Tensor):
        """Points this tensor at the result of an operation in place."""
        var rt = runtime()
        # What a step makes itself is not its state: a sum, for example.
        if rt[].recording and self.cell[].born != rt[].captures:
            self._remember()
        self._replace(value.uop())

    # ---- elementwise helpers

    def _binary(self, op: Int, other: Tensor) raises TensorError -> Tensor:
        """Broadcasts and promotes both operands, then applies `op`."""
        var a = self.uop()
        var b = other.uop()
        var dt = promote(a.dtype(), b.dtype())
        var shape = broadcast_shapes(a.shape(), b.shape())
        return Tensor(
            a.cast(dt)
            .broadcast_to(shape)
            .alu2(op, b.cast(dt).broadcast_to(shape))
        )

    def _scalar(self, v: Float64, is_int: Bool) -> Tensor:
        """The scalar `v` as a tensor to combine with this one: of this
        tensor's type, unless that would lose the scalar's kind."""
        var dt = self.dtype()
        if dt.is_float():
            return Tensor(UOp.const(dt, v, List[Int]()))
        if is_int:
            if dt.is_bool():
                dt = DT.default_int
            return Tensor(UOp.const(dt, v, List[Int]()))
        return Tensor(UOp.const(DT.default_float, v, List[Int]()))

    def _unary(self, op: Int) raises TensorError -> Tensor:
        """Applies a float operation, converting integers to `float32`."""
        var u = self.uop()
        if not u.dtype().is_float():
            u = u.cast(DT.default_float)
        return Tensor(u.alu1(op))

    # ---- arithmetic

    def add(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise sum, with broadcasting.

        Args:
            other: What to add.

        Returns:
            The sum in the promoted type of the two; of two `bool` tensors,
            their logical or.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_ADD, other)

    def sub(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise difference, with broadcasting.

        Args:
            other: What to subtract.

        Returns:
            The difference in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        return self._binary(OP_SUB, other)

    def mul(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise product, with broadcasting.

        Args:
            other: What to multiply by.

        Returns:
            The product in the promoted type of the two; of two `bool` tensors,
            their logical and.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_MUL, other)

    def div(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise true quotient, with broadcasting.

        Args:
            other: The divisor.

        Returns:
            The quotient in the promoted type of the two, or `float32` if that
            is not a float.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        var a = self
        var b = other
        if not promote(a.dtype(), b.dtype()).is_float():
            a = a.cast(DT.default_float)
            b = b.cast(DT.default_float)
        return a._binary(OP_DIV, b)

    def idiv(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise quotient truncated toward zero, with
        broadcasting.

        Args:
            other: The divisor.

        Returns:
            The quotient in the promoted type of the two. An integer divided by
            0 is 0.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        if promote(self.dtype(), other.dtype()).is_float():
            return self._binary(OP_DIV, other).trunc()
        return self._binary(OP_DIV, other)

    def mod(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise remainder of truncating division, with
        broadcasting.

        Args:
            other: The divisor.

        Returns:
            The remainder in the promoted type of the two, with the sign of this
            tensor's element. For integers, that of dividing by 0 is 0.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        return self._binary(OP_MOD, other)

    def maximum(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise maximum, with broadcasting.

        Args:
            other: What to compare with.

        Returns:
            The larger elements, in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_MAX, other)

    def minimum(self, other: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise minimum, with broadcasting.

        Args:
            other: What to compare with.

        Returns:
            The smaller elements, in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        var dt = promote(self.dtype(), other.dtype())
        var x = self.cast(dt)._reversed()
        return x.maximum(other.cast(dt)._reversed())._reversed()

    def _reversed(self) raises TensorError -> Tensor:
        """The elements mapped one to one so that their order is reversed; doing
        it twice gives them back. Unlike `neg()`, it holds for every integer."""
        var u = self.uop()
        if u.dtype().is_int():
            return Tensor(u.alu2(OP_XOR, u.const_like(-1.0)))
        return self.neg()

    def neg(self) raises TensorError -> Tensor:
        """Returns the elementwise negation.

        Returns:
            A tensor of the same type: unsigned integers wrap around, and `bool`
            elements are inverted.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var u = self.uop()
        if u.dtype().is_bool():
            return self.logical_not()
        return Tensor(u.alu1(OP_NEG))

    def __add__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise sum; see `add()`.

        Args:
            rhs: What to add.

        Returns:
            The sum in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_ADD, rhs)

    def __add__(self, rhs: Float64) raises TensorError -> Tensor:
        """Adds a number to every element.

        Args:
            rhs: What to add.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._binary(OP_ADD, self._scalar(rhs, False))

    def __add__(self, rhs: Int) raises TensorError -> Tensor:
        """Adds an integer to every element.

        Args:
            rhs: What to add.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._binary(OP_ADD, self._scalar(Float64(rhs), True))

    def __radd__(self, lhs: Float64) raises TensorError -> Tensor:
        """Adds a number to every element.

        Args:
            lhs: What to add.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(lhs, False)._binary(OP_ADD, self)

    def __radd__(self, lhs: Int) raises TensorError -> Tensor:
        """Adds an integer to every element.

        Args:
            lhs: What to add.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(Float64(lhs), True)._binary(OP_ADD, self)

    def __sub__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise difference; see `sub()`.

        Args:
            rhs: What to subtract.

        Returns:
            The difference in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        return self._binary(OP_SUB, rhs)

    def __sub__(self, rhs: Float64) raises TensorError -> Tensor:
        """Subtracts a number from every element.

        Args:
            rhs: What to subtract.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._binary(OP_SUB, self._scalar(rhs, False))

    def __sub__(self, rhs: Int) raises TensorError -> Tensor:
        """Subtracts an integer from every element.

        Args:
            rhs: What to subtract.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._binary(OP_SUB, self._scalar(Float64(rhs), True))

    def __rsub__(self, lhs: Float64) raises TensorError -> Tensor:
        """Subtracts every element from a number.

        Args:
            lhs: What to subtract from.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(lhs, False)._binary(OP_SUB, self)

    def __rsub__(self, lhs: Int) raises TensorError -> Tensor:
        """Subtracts every element from an integer.

        Args:
            lhs: What to subtract from.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(Float64(lhs), True)._binary(OP_SUB, self)

    def __mul__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise product; see `mul()`.

        Args:
            rhs: What to multiply by.

        Returns:
            The product in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_MUL, rhs)

    def __mul__(self, rhs: Float64) raises TensorError -> Tensor:
        """Multiplies every element by a number.

        Args:
            rhs: The factor.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._binary(OP_MUL, self._scalar(rhs, False))

    def __mul__(self, rhs: Int) raises TensorError -> Tensor:
        """Multiplies every element by an integer.

        Args:
            rhs: The factor.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._binary(OP_MUL, self._scalar(Float64(rhs), True))

    def __rmul__(self, lhs: Float64) raises TensorError -> Tensor:
        """Multiplies every element by a number.

        Args:
            lhs: The factor.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(lhs, False)._binary(OP_MUL, self)

    def __rmul__(self, lhs: Int) raises TensorError -> Tensor:
        """Multiplies every element by an integer.

        Args:
            lhs: The factor.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(Float64(lhs), True)._binary(OP_MUL, self)

    def __truediv__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise true quotient; see `div()`.

        Args:
            rhs: The divisor.

        Returns:
            The quotient in the promoted type of the two, or `float32` if that
            is not a float.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.div(rhs)

    def __truediv__(self, rhs: Float64) raises TensorError -> Tensor:
        """Divides every element by a number.

        Args:
            rhs: The divisor.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.div(self._scalar(rhs, False))

    def __truediv__(self, rhs: Int) raises TensorError -> Tensor:
        """Divides every element by an integer, without rounding.

        Args:
            rhs: The divisor.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.div(self._scalar(Float64(rhs), True))

    def __rtruediv__(self, lhs: Float64) raises TensorError -> Tensor:
        """Divides a number by every element.

        Args:
            lhs: The dividend.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(lhs, False).div(self._in_full())

    def __rtruediv__(self, lhs: Int) raises TensorError -> Tensor:
        """Divides an integer by every element, without rounding.

        Args:
            lhs: The dividend.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._scalar(Float64(lhs), True).div(self._in_full())

    def __floordiv__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise quotient truncated toward zero; see `idiv()`.

        Unlike Python's `//`, it does not round down: -7 by 2 gives -3.

        Args:
            rhs: The divisor.

        Returns:
            The quotient in the promoted type of the two.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        return self.idiv(rhs)

    def __floordiv__(self, rhs: Int) raises TensorError -> Tensor:
        """Divides every element by an integer, truncating toward zero.

        Unlike Python's `//`, it does not round down: -7 by 2 gives -3.

        Args:
            rhs: The divisor. Integers divided by 0 are 0.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.idiv(self._scalar(Float64(rhs), True))

    def __mod__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the elementwise remainder of truncating division; see
        `mod()`.

        Args:
            rhs: The divisor.

        Returns:
            The remainder in the promoted type of the two, with the sign of this
            tensor's element.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        return self.mod(rhs)

    def __mod__(self, rhs: Int) raises TensorError -> Tensor:
        """Returns the remainder of dividing every element by an integer,
        truncating.

        Args:
            rhs: The divisor. For integers, the remainder of dividing by 0 is 0.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`. The
            remainder has the sign of this tensor's element.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.mod(self._scalar(Float64(rhs), True))

    def __neg__(self) raises TensorError -> Tensor:
        """Returns the elementwise negation; see `neg()`.

        Returns:
            A tensor of the same type: unsigned integers wrap around, and `bool`
            elements are inverted.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.neg()

    def __matmul__(self, rhs: Tensor) raises TensorError -> Tensor:
        """Returns the matrix product; see `dot()`.

        Args:
            rhs: The right operand.

        Returns:
            The product of the last dimension of this tensor and the
            second-to-last of `rhs`.

        Raises:
            TensorError: If either tensor is a scalar, the shapes do not fit, or
                the tensors are on different devices.
        """
        return self.dot(rhs)

    def __iadd__(mut self, rhs: Tensor) raises TensorError:
        """Points this tensor at its sum with `rhs`.

        Every copy of this tensor sees the new value, and no memory is
        overwritten. A `MiniJit` replay carries the new value over to the next
        step, as it does that of `assign()`.

        Args:
            rhs: What to add. If it is larger or of a wider type, the tensor
                takes the broadcast shape and promoted type.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        self._update(self + rhs)

    def __iadd__(mut self, rhs: Float64) raises TensorError:
        """Points this tensor at its sum with a number.

        Every copy of this tensor sees the new value, and no memory is
        overwritten. A `MiniJit` replay carries the new value over to the next
        step, as it does that of `assign()`.

        Args:
            rhs: What to add. An integer tensor becomes `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        self._update(self + rhs)

    def __isub__(mut self, rhs: Tensor) raises TensorError:
        """Points this tensor at its difference with `rhs`.

        Every copy of this tensor sees the new value, and no memory is
        overwritten. A `MiniJit` replay carries the new value over to the next
        step, as it does that of `assign()`.

        Args:
            rhs: What to subtract. If it is larger or of a wider type, the
                tensor takes the broadcast shape and promoted type.

        Raises:
            TensorError: If the shapes do not broadcast together, both tensors
                are `bool`, or they are on different devices.
        """
        self._update(self - rhs)

    def __isub__(mut self, rhs: Float64) raises TensorError:
        """Points this tensor at its difference with a number.

        Every copy of this tensor sees the new value, and no memory is
        overwritten. A `MiniJit` replay carries the new value over to the next
        step, as it does that of `assign()`.

        Args:
            rhs: What to subtract. An integer tensor becomes `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        self._update(self - rhs)

    def __imul__(mut self, rhs: Tensor) raises TensorError:
        """Points this tensor at its product with `rhs`.

        Every copy of this tensor sees the new value, and no memory is
        overwritten. A `MiniJit` replay carries the new value over to the next
        step, as it does that of `assign()`.

        Args:
            rhs: What to multiply by. If it is larger or of a wider type, the
                tensor takes the broadcast shape and promoted type.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        self._update(self * rhs)

    def __imul__(mut self, rhs: Float64) raises TensorError:
        """Points this tensor at its product with a number.

        Every copy of this tensor sees the new value, and no memory is
        overwritten. A `MiniJit` replay carries the new value over to the next
        step, as it does that of `assign()`.

        Args:
            rhs: The factor. An integer tensor becomes `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        self._update(self * rhs)

    def __pow__(self, e: Float64) raises TensorError -> Tensor:
        """Raises every element to a constant power; see `pow()`.

        Args:
            e: The exponent.

        Returns:
            The powers. Integers stay integers for exponents 0 to 3, and give
            `float32` for others.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.pow(e)

    def __pow__(self, e: Int) raises TensorError -> Tensor:
        """Raises every element to a constant power; see `pow()`.

        Args:
            e: The exponent.

        Returns:
            The powers. Integers stay integers for exponents 0 to 3, and give
            `float32` for others.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.pow(Float64(e))

    def __pow__(self, e: Tensor) raises TensorError -> Tensor:
        """Raises every element to the power of that of `e`; see `pow()`.

        Args:
            e: The exponents.

        Returns:
            The powers, of a float type.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.pow(e)

    def pow(self, e: Float64) raises TensorError -> Tensor:
        """Raises every element to the constant power `e`.

        Small integer powers multiply, and `0.5`, `-0.5`, and `-1` use `sqrt`
        and `reciprocal`, as in tinygrad.

        Args:
            e: The exponent.

        Returns:
            The powers. Integers stay integers for exponents 0 to 3, and give
            `float32` for others.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        if e == 0.0:
            return self.ones_like()
        if e == 1.0:
            return self
        var x = self._in_full()
        match e:
            case 2.0:
                return x * x
            case 3.0:
                return x * x * x
            case 0.5:
                return x.sqrt()
            case -0.5:
                return x.rsqrt()
            case -1.0:
                return x.reciprocal()
            case -2.0:
                return (x * x).reciprocal()
            case _:
                pass
        if not x.dtype().is_float():
            x = x.cast(DT.default_float)
        return x._binary(OP_POW, x._scalar(e, False))

    def pow(self, e: Tensor) raises TensorError -> Tensor:
        """Raises every element to the power of that of `e`, with broadcasting.

        Args:
            e: The exponents.

        Returns:
            The powers in the promoted type of the two, or `float32` if that is
            not a float.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        var x = self._in_full()
        var y = e._in_full()
        if not promote(x.dtype(), y.dtype()).is_float():
            x = x.cast(DT.default_float)
        return x._binary(OP_POW, y)

    # ---- comparison and logic

    def lt(self, other: Tensor) raises TensorError -> Tensor:
        """Compares elementwise, `self < other`, with broadcasting.

        Args:
            other: What to compare with.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_CMPLT, other)

    def gt(self, other: Tensor) raises TensorError -> Tensor:
        """Compares elementwise, `self > other`, with broadcasting.

        Args:
            other: What to compare with.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return other._binary(OP_CMPLT, self)

    def le(self, other: Tensor) raises TensorError -> Tensor:
        """Compares elementwise, `self <= other`, with broadcasting.

        It is computed as `not self > other`, so it is true where either element
        is NaN, as in tinygrad.

        Args:
            other: What to compare with.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.gt(other).logical_not()

    def ge(self, other: Tensor) raises TensorError -> Tensor:
        """Compares elementwise, `self >= other`, with broadcasting.

        It is computed as `not self < other`, so it is true where either element
        is NaN, as in tinygrad.

        Args:
            other: What to compare with.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.lt(other).logical_not()

    def eq(self, other: Tensor) raises TensorError -> Tensor:
        """Compares elementwise, `self == other`, with broadcasting.

        Args:
            other: What to compare with.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_CMPEQ, other)

    def ne(self, other: Tensor) raises TensorError -> Tensor:
        """Compares elementwise, `self != other`, with broadcasting.

        Args:
            other: What to compare with.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self._binary(OP_CMPNE, other)

    def lt(self, other: Float64) raises TensorError -> Tensor:
        """Compares every element with a number, `self < other`.

        Args:
            other: What to compare with. Integers are compared as `float32`.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.lt(self._scalar(other, False))

    def gt(self, other: Float64) raises TensorError -> Tensor:
        """Compares every element with a number, `self > other`.

        Args:
            other: What to compare with. Integers are compared as `float32`.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.gt(self._scalar(other, False))

    def le(self, other: Float64) raises TensorError -> Tensor:
        """Compares every element with a number, `self <= other`.

        Args:
            other: What to compare with. Integers are compared as `float32`.

        Returns:
            A `bool` tensor, true also where the element is NaN.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.le(self._scalar(other, False))

    def ge(self, other: Float64) raises TensorError -> Tensor:
        """Compares every element with a number, `self >= other`.

        Args:
            other: What to compare with. Integers are compared as `float32`.

        Returns:
            A `bool` tensor, true also where the element is NaN.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.ge(self._scalar(other, False))

    def eq(self, other: Float64) raises TensorError -> Tensor:
        """Compares every element with a number, `self == other`.

        Args:
            other: What to compare with. Integers are compared as `float32`.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.eq(self._scalar(other, False))

    def ne(self, other: Float64) raises TensorError -> Tensor:
        """Compares every element with a number, `self != other`.

        Args:
            other: What to compare with. Integers are compared as `float32`.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.ne(self._scalar(other, False))

    def logical_not(self) raises TensorError -> Tensor:
        """Returns whether each element is zero.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var u = self.uop()
        if u.dtype().is_bool():
            return Tensor(u.alu2(OP_XOR, u.const_like(1.0)))
        return Tensor(u.alu2(OP_CMPEQ, u.const_like(0.0)))

    def bool(self) raises TensorError -> Tensor:
        """Returns whether each element is nonzero.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.cast(DT.bool)

    def where(self, a: Tensor, b: Tensor) raises TensorError -> Tensor:
        """Selects from `a` where this tensor is true (nonzero) and from `b`
        elsewhere, broadcasting all three.

        Args:
            a: What to take where this tensor is true.
            b: What to take where it is not.

        Returns:
            The selected elements, in the promoted type of `a` and `b`.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        var c = self.uop().cast(DT.bool)
        var x = a.uop()
        var y = b.uop()
        var dt = promote(x.dtype(), y.dtype())
        var shape = broadcast_shapes(
            c.shape(), broadcast_shapes(x.shape(), y.shape())
        )
        return Tensor(
            c.broadcast_to(shape).where(
                x.cast(dt).broadcast_to(shape), y.cast(dt).broadcast_to(shape)
            )
        )

    def where(self, a: Tensor, b: Float64) raises TensorError -> Tensor:
        """Selects from `a` where this tensor is true (nonzero), and a number
        elsewhere.

        Args:
            a: What to take where this tensor is true.
            b: What to take where it is not.

        Returns:
            The selected elements, in the type of `a` if that is a float, else
            `float32`.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.where(a, a._scalar(b, False))

    def where(self, a: Float64, b: Tensor) raises TensorError -> Tensor:
        """Selects a number where this tensor is true (nonzero), and from `b`
        elsewhere.

        Args:
            a: What to take where this tensor is true.
            b: What to take where it is not.

        Returns:
            The selected elements, in the type of `b` if that is a float, else
            `float32`.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.where(b._scalar(a, False), b)

    def where(self, a: Float64, b: Float64) raises TensorError -> Tensor:
        """Selects one number where this tensor is true (nonzero), and another
        elsewhere.

        Args:
            a: What to take where this tensor is true.
            b: What to take where it is not.

        Returns:
            A `float32` tensor of this one's shape.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.where(Tensor(a), Tensor(b))

    # ---- math

    def cast(self, dtype: DT) -> Tensor:
        """Converts the elements to `dtype`.

        Floats become integers by truncation.

        Args:
            dtype: The element type of the result.

        Returns:
            This tensor if it is of that type already, else a new one.
        """
        if self.dtype() == dtype:
            return self
        return Tensor(self.uop().cast(dtype))

    def float(self) -> Tensor:
        """Converts the elements to `float32`.

        Returns:
            This tensor if it is of that type already, else a new one.
        """
        return self.cast(DT.float32)

    def half(self) -> Tensor:
        """Converts the elements to `float16`.

        Returns:
            This tensor if it is of that type already, else a new one.
        """
        return self.cast(DT.float16)

    def int(self) -> Tensor:
        """Converts the elements to `int32`, truncating.

        Returns:
            This tensor if it is of that type already, else a new one.
        """
        return self.cast(DT.int32)

    def exp(self) raises TensorError -> Tensor:
        """Returns `e ** x` for every element `x`.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._in_full()._unary(OP_EXP)

    def log(self) raises TensorError -> Tensor:
        """Returns the natural logarithm of every element.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._in_full()._unary(OP_LOG)

    def sqrt(self) raises TensorError -> Tensor:
        """Returns the square root of every element.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._unary(OP_SQRT)

    def rsqrt(self) raises TensorError -> Tensor:
        """Returns `1 / sqrt(x)` for every element `x`.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._in_full()._unary(OP_SQRT).reciprocal()

    def reciprocal(self) raises TensorError -> Tensor:
        """Returns `1 / x` for every element `x`.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._in_full()._unary(OP_RECIP)

    def sin(self) raises TensorError -> Tensor:
        """Returns the sine of every element, in radians.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self._unary(OP_SIN)

    def cos(self) raises TensorError -> Tensor:
        """Returns the cosine of every element, in radians.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return (pi / 2.0 - self).sin()

    def tan(self) raises TensorError -> Tensor:
        """Returns the tangent of every element, in radians.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var x = self._in_full()
        return x.sin() / x.cos()

    def trunc(self) raises TensorError -> Tensor:
        """Rounds every element toward zero.

        Returns:
            A tensor of the same type: this tensor itself if it is not of
            floats.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        if not self.dtype().is_float():
            return self
        return self._unary(OP_TRUNC)

    def floor(self) raises TensorError -> Tensor:
        """Rounds every element down.

        Returns:
            A tensor of the same type: this tensor itself if it is not of
            floats.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        if not self.dtype().is_float():
            return self
        var b = self.trunc()
        return self.lt(b).where(b - 1.0, b)

    def round(self) raises TensorError -> Tensor:
        """Rounds every element to the nearest integer, ties to even.

        Returns:
            A tensor of the same type: this tensor itself if it is not of
            floats.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        if not self.dtype().is_float():
            return self
        var b = self.floor()
        var d = self - b
        var odd = (b - (b * 0.5).floor() * 2.0).ne(0.0)
        var up = d.gt(0.5).logical_or(d.eq(0.5).logical_and(odd))
        return up.where(b + 1.0, b)

    def logical_and(self, other: Tensor) raises TensorError -> Tensor:
        """Returns whether both elements are nonzero, with broadcasting.

        Args:
            other: The right operand.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.bool()._binary(OP_AND, other.bool())

    def logical_or(self, other: Tensor) raises TensorError -> Tensor:
        """Returns whether either element is nonzero, with broadcasting.

        Args:
            other: The right operand.

        Returns:
            A `bool` tensor.

        Raises:
            TensorError: If the shapes do not broadcast together, or the tensors
                are on different devices.
        """
        return self.bool()._binary(OP_OR, other.bool())

    def ceil(self) raises TensorError -> Tensor:
        """Rounds every element up.

        Returns:
            A tensor of the same type: this tensor itself if it is not of
            floats.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        if not self.dtype().is_float():
            return self
        var b = self.trunc()
        return self.gt(b).where(b + 1.0, b)

    def square(self) raises TensorError -> Tensor:
        """Returns `x * x` for every element `x`.

        Returns:
            A tensor of the same type, but where `autocast` is on 16-bit floats
            give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var x = self._in_full()
        return x * x

    def abs(self) raises TensorError -> Tensor:
        """Returns the absolute value of every element.

        Returns:
            A tensor of the same type.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.lt(0.0).where(self.neg(), self)

    def sign(self) raises TensorError -> Tensor:
        """Returns the sign of every element.

        Returns:
            A tensor of the same type holding -1, 0, or 1: this tensor itself if
            it is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        if self.dtype().is_bool():
            return self
        return self.gt(0.0).cast(self.dtype()) - self.lt(0.0).cast(self.dtype())

    def relu(self) raises TensorError -> Tensor:
        """Returns `max(x, 0)` for every element `x`.

        Returns:
            A tensor of this one's type, or `int32` if that is `bool`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.maximum(self._scalar(0.0, True))

    def sigmoid(self) raises TensorError -> Tensor:
        """Returns the logistic function `1 / (1 + exp(-x))` of every element.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var x = self if self.dtype().is_float() else self.float()
        var y = (1.0 + x.neg().exp()).reciprocal()
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    def tanh(self) raises TensorError -> Tensor:
        """Returns the hyperbolic tangent of every element.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var x = self._in_full()
        var y = 2.0 * (2.0 * x).sigmoid() - 1.0
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    def gelu(self) raises TensorError -> Tensor:
        """Returns the Gaussian error linear unit of every element, by its tanh
        approximation.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        # The gradient builds the gate again from `x` (`_gelu_slope`), so
        # that `x` is all the backward pass needs kept. `detach` makes this
        # gate's nodes different from those: a node that both passes read
        # would get a buffer.
        var x = self._in_full() if self.dtype().is_float() else self.float()
        var fixed = x.detach()
        var y = Tensor((fixed * fixed._gelu_gate()).uop().as_gelu(x.uop()))
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    def _gelu_gate(self) raises TensorError -> Tensor:
        """What `gelu` multiplies `x` by: `(1 + tanh(u)) / 2`, which is
        `sigmoid(2 * u)`, for `u = sqrt(2 / pi) * (x + 0.044715 * x**3)`."""
        return (
            _GELU_SCALE * (self + _GELU_CUBIC * self * self * self)
        ).sigmoid()

    def _gelu_slope(self) raises TensorError -> Tensor:
        """The derivative of `gelu`, for `gradient`."""
        var gate = self._gelu_gate()
        # Multiplied in this order, a large `x` is made small by the gate
        # before it is squared: `x * x` overflows float16 at 256.
        var t = self * gate * (1.0 - gate) * _GELU_SCALE
        return gate + t + t * self * self * (3.0 * _GELU_CUBIC)

    def silu(self) raises TensorError -> Tensor:
        """Returns the sigmoid linear unit `x * sigmoid(x)` (swish) of every
        element.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var x = self._in_full()
        var y = x * x.sigmoid()
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    def leaky_relu(
        self, neg_slope: Float64 = 0.01
    ) raises TensorError -> Tensor:
        """Returns `x` for every element that is not negative, `neg_slope * x`
        for the others.

        Args:
            neg_slope: The slope for negative elements (defaults to 0.01).

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.lt(0.0).where(self * neg_slope, self)

    def softplus(self, beta: Float64 = 1.0) raises TensorError -> Tensor:
        """Returns `log(1 + exp(beta * x)) / beta` for every element `x`.

        Args:
            beta: How sharply the function bends at 0, itself not 0 (defaults to
                1).

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var x = self._in_full()
        return (1.0 + (x * beta).exp()).log() * (1.0 / beta)

    def clip(self, lo: Float64, hi: Float64) raises TensorError -> Tensor:
        """Limits every element to [`lo`, `hi`].

        Args:
            lo: The least value.
            hi: The greatest value. Every element becomes `hi` if it is less
                than `lo`.

        Returns:
            A tensor of this one's type if that is a float, else `float32`.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.maximum(self._scalar(lo, False)).minimum(
            self._scalar(hi, False)
        )

    # ---- movement

    def _axis(self, axis: Int) raises TensorError -> Int:
        """`axis` as a nonnegative dimension index."""
        var n = self.ndim()
        var a = axis + n if axis < 0 else axis
        if a < 0 or a >= n:
            raise TensorError(
                .index, t"axis {axis} out of range for {n} dimensions"
            )
        return a

    def reshape(self, shape: List[Int]) raises TensorError -> Tensor:
        """Reinterprets the elements, in row-major order, as another shape.

        Args:
            shape: The size of each dimension. One of them may be -1 and is
                inferred.

        Returns:
            A tensor of the new shape.

        Raises:
            TensorError: If the number of elements differs, more than one size
                is -1, or one is less than that.
        """
        var sh = shape.copy()
        var known = 1
        var infer = -1
        for i in range(len(sh)):
            if sh[i] == -1:
                if infer >= 0:
                    raise TensorError(
                        .value, "only one dimension of a reshape can be -1"
                    )
                infer = i
            else:
                known *= sh[i]
        if infer >= 0:
            if known == 0 or self.numel() % known != 0:
                raise TensorError(
                    .shape, t"cannot reshape {self.shape()} to {shape}"
                )
            sh[infer] = self.numel() // known
        return Tensor(self.uop().reshape(sh))

    def reshape(self, *shape: Int) raises TensorError -> Tensor:
        """Reinterprets the elements, in row-major order, as another shape.

        Args:
            shape: The size of each dimension. One of them may be -1 and is
                inferred.

        Returns:
            A tensor of the new shape.

        Raises:
            TensorError: If the number of elements differs, more than one size
                is -1, or one is less than that.
        """
        return self.reshape(_list(shape))

    def flatten(
        self, start: Int = 0, end: Int = -1
    ) raises TensorError -> Tensor:
        """Merges dimensions `start` through `end` into one.

        Args:
            start: The first dimension to merge (defaults to 0).
            end: The last dimension to merge (defaults to -1, the last there
                is).

        Returns:
            A tensor of the same elements. A scalar gives one dimension of size
            1.

        Raises:
            TensorError: If `start` or `end` is out of range for a tensor that
                is not a scalar.
        """
        if self.ndim() == 0:
            return self.reshape(1)
        var s = self._axis(start)
        var e = self._axis(end)
        var shape = self.shape()
        var out = List[Int]()
        var merged = 1
        for d in range(len(shape)):
            if d < s or d > e:
                out.append(shape[d])
            else:
                merged *= shape[d]
                if d == e:
                    out.append(merged)
        return Tensor(self.uop().reshape(out))

    def unsqueeze(self, dim: Int) raises TensorError -> Tensor:
        """Inserts a dimension of size 1 at `dim`.

        Args:
            dim: Its place in the result; -1 is the last.

        Returns:
            A tensor of one more dimension.

        Raises:
            TensorError: If `dim` is out of range for the result.
        """
        var n = self.ndim()
        var d = dim + n + 1 if dim < 0 else dim
        if d < 0 or d > n:
            raise TensorError(.index, t"unsqueeze dim {dim} out of range")
        var shape = self.shape()
        shape.insert(d, 1)
        return Tensor(self.uop().reshape(shape))

    def squeeze(self, dim: Int) raises TensorError -> Tensor:
        """Removes dimension `dim` if its size is 1.

        Args:
            dim: The dimension; negative counts from the end.

        Returns:
            A tensor of one dimension less, or this one if the size is not 1.

        Raises:
            TensorError: If `dim` is out of range.
        """
        var d = self._axis(dim)
        var shape = self.shape()
        if shape[d] != 1:
            return self
        _ = shape.pop(d)
        return Tensor(self.uop().reshape(shape))

    def squeeze(self) raises TensorError -> Tensor:
        """Removes every dimension of size 1.

        Returns:
            A tensor of the same elements.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var out = List[Int]()
        for s in self.shape():
            if s != 1:
                out.append(s)
        return Tensor(self.uop().reshape(out))

    def permute(self, axes: List[Int]) raises TensorError -> Tensor:
        """Reorders the dimensions.

        Args:
            axes: Every dimension once: dimension `i` of the result is
                `axes[i]`. Negative ones count from the end.

        Returns:
            A tensor of the same elements, rearranged.

        Raises:
            TensorError: If `axes` does not hold every dimension once.
        """
        var a = List[Int]()
        for x in axes:
            a.append(self._axis(x))
        return Tensor(self.uop().permute(a))

    def permute(self, *axes: Int) raises TensorError -> Tensor:
        """Reorders the dimensions.

        Args:
            axes: Every dimension once: dimension `i` of the result is
                `axes[i]`. Negative ones count from the end.

        Returns:
            A tensor of the same elements, rearranged.

        Raises:
            TensorError: If `axes` does not hold every dimension once.
        """
        return self.permute(_list(axes))

    def transpose(
        self, dim0: Int = 1, dim1: Int = 0
    ) raises TensorError -> Tensor:
        """Swaps two dimensions.

        Args:
            dim0: A dimension; negative counts from the end (defaults to 1).
            dim1: The one to swap it with (defaults to 0).

        Returns:
            A tensor of the same elements, rearranged.

        Raises:
            TensorError: If either dimension is out of range.
        """
        var a = self._axis(dim0)
        var b = self._axis(dim1)
        var axes = List[Int]()
        for d in range(self.ndim()):
            axes.append(d)
        axes[a] = b
        axes[b] = a
        return Tensor(self.uop().permute(axes))

    def T(self) raises TensorError -> Tensor:
        """Reverses the order of the dimensions, which transposes a matrix.

        Returns:
            A tensor of the same elements, rearranged.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        var axes = List[Int]()
        var n = self.ndim()
        for d in range(n):
            axes.append(n - 1 - d)
        return Tensor(self.uop().permute(axes))

    def expand(self, shape: List[Int]) raises TensorError -> Tensor:
        """Broadcasts to another shape: repeats dimensions of size 1, and adds
        leading ones.

        Args:
            shape: The size of each dimension; -1 keeps that dimension.

        Returns:
            A tensor of the new shape.

        Raises:
            TensorError: If a dimension changes whose size is not 1, there are
                fewer than before, or a new one is -1.
        """
        var mine = self.shape()
        var sh = shape.copy()
        var lead = len(sh) - len(mine)
        for i in range(len(sh)):
            if sh[i] == -1:
                if i < lead:
                    raise TensorError(
                        .value, "expand: -1 for a new leading dimension"
                    )
                sh[i] = mine[i - lead]
        return Tensor(self.uop().broadcast_to(sh))

    def expand(self, *shape: Int) raises TensorError -> Tensor:
        """Broadcasts to another shape: repeats dimensions of size 1, and adds
        leading ones.

        Args:
            shape: The size of each dimension; -1 keeps that dimension.

        Returns:
            A tensor of the new shape.

        Raises:
            TensorError: If a dimension changes whose size is not 1, there are
                fewer than before, or a new one is -1.
        """
        return self.expand(_list(shape))

    def pad(self, padding: List[Int]) raises TensorError -> Tensor:
        """Pads with zeros.

        Args:
            padding: How many go before and after, `(before, after)` for each
                dimension in order, flattened.

        Returns:
            A tensor larger by the padding.

        Raises:
            TensorError: If there are not two numbers for each dimension, or one
                is negative.
        """
        return Tensor(self.uop().pad(padding))

    def shrink(self, bounds: List[Int]) raises TensorError -> Tensor:
        """Keeps a range of the indices of each dimension.

        Args:
            bounds: The ranges `[lo, hi)`, as `(lo, hi)` for each dimension in
                order, flattened.

        Returns:
            A tensor of the elements within all ranges.

        Raises:
            TensorError: If there are not two numbers for each dimension, or a
                range is out of bounds or ends before it starts.
        """
        return Tensor(self.uop().shrink(bounds))

    def slice(
        self, dim: Int, start: Int, end: Int
    ) raises TensorError -> Tensor:
        """Keeps a range of the indices of dimension `dim`.

        Args:
            dim: The dimension; negative counts from the end.
            start: The first index kept; negative counts from the end.
            end: The end of the range, which is not included; negative counts
                from the end. One past the size is cut to it.

        Returns:
            A tensor of the elements within the range.

        Raises:
            TensorError: If `dim` is out of range, or the range starts out of
                bounds or after it ends.
        """
        var d = self._axis(dim)
        var shape = self.shape()
        var lo = start + shape[d] if start < 0 else start
        var hi = end + shape[d] if end < 0 else end
        hi = min(hi, shape[d])
        var arg = List[Int]()
        for i in range(len(shape)):
            arg.append(lo if i == d else 0)
            arg.append(hi if i == d else shape[i])
        return Tensor(self.uop().shrink(arg))

    def select(self, dim: Int, index: Int) raises TensorError -> Tensor:
        """Takes one index of dimension `dim`, dropping the dimension.

        Args:
            dim: The dimension; negative counts from the end.
            index: The index; negative counts from the end.

        Returns:
            A tensor of one dimension less.

        Raises:
            TensorError: If `dim` or `index` is out of range.
        """
        var d = self._axis(dim)
        var shape = self.shape()
        var i = index + shape[d] if index < 0 else index
        if i < 0 or i >= shape[d]:
            raise TensorError(
                .index, t"index {index} out of range for size {shape[d]}"
            )
        var s = self.slice(d, i, i + 1)
        _ = shape.pop(d)
        return s.reshape(shape)

    def gather(self, dim: Int, index: Tensor) raises TensorError -> Tensor:
        """Takes the elements at `index` along dimension `dim`.

        For a matrix and `dim` 0 it is `out[i][j] = self[index[i][j]][j]`.

        Args:
            dim: The dimension the indices are for; negative counts from the
                end.
            index: The indices, of an integer type, with as many dimensions as
                this tensor. In the dimensions other than `dim` it can be
                smaller, and then reads the first ones.

        Returns:
            A tensor of the shape of `index`. Realizing it raises an error if an
            index is negative or past the end.

        Raises:
            TensorError: If the shapes do not fit, `dim` is out of range, the
                indices are not integers, or the tensors are on different
                devices.
        """
        var d = self._axis(dim)
        var shape = self.shape()
        var index_shape = index.shape()
        if len(index_shape) != len(shape):
            raise TensorError(
                .shape,
                (
                    t"gather(): indices of shape {index_shape} for a tensor of"
                    t" shape {shape}"
                ),
            )
        var keep = List[Int]()
        for i in range(len(shape)):
            if i != d and index_shape[i] > shape[i]:
                raise TensorError(
                    .shape,
                    (
                        t"gather(): indices of shape {index_shape} for a tensor"
                        t" of shape {shape}"
                    ),
                )
            keep.append(0)
            keep.append(shape[i] if i == d else index_shape[i])
        return Tensor(self.uop().shrink(keep).gather(d, index.uop()))

    def take_rows(self, rows: Tensor) raises TensorError -> Tensor:
        """Takes the given indices of dimension 0: an embedding lookup.

        The gradient reaches this tensor, and adds up over an index that occurs
        more than once. `t[rows]` does the same and lets negative indices count
        from the end.

        Args:
            rows: Indices into dimension 0, of an integer type and any shape.

        Returns:
            A tensor of shape `(rows.shape()..., shape()[1:]...)`. Realizing it
            raises an error if an index is negative or past the end.

        Raises:
            TensorError: If this tensor is a scalar, the indices are not
                integers, or the tensors are on different devices.
        """
        var shape = self.shape()
        if len(shape) == 0:
            raise TensorError(.shape, "take_rows() of a scalar")
        # One index for each row, seen at every element of it.
        var column = List[Int](length=len(shape), fill=1)
        column[0] = rows.numel()
        var index_shape = shape.copy()
        index_shape[0] = rows.numel()
        var out_shape = rows.shape()
        for d in range(1, len(shape)):
            out_shape.append(shape[d])
        return self.gather(0, rows.reshape(column).expand(index_shape)).reshape(
            out_shape
        )

    def take_rows(self, rows: List[Int]) raises TensorError -> Tensor:
        """Takes the given indices of dimension 0.

        See the overload taking a tensor of indices, which a `MiniJit` can
        replay with new indices. This one cannot be captured.

        Args:
            rows: Indices into dimension 0.

        Returns:
            A tensor of shape `(len(rows), shape()[1:]...)`. Realizing it raises
            an error if an index is negative or past the end.

        Raises:
            TensorError: If this tensor is a scalar, or a `MiniJit` is
                capturing.
        """
        if runtime()[].recording:
            raise TensorError(
                .state,
                (
                    "take_rows() with host indices inside a MiniJit: pass the"
                    " indices as a tensor"
                ),
            )
        return self.take_rows(self._beside(Tensor(rows)))

    def scatter_reduce(
        self,
        dim: Int,
        index: Tensor,
        src: Tensor,
        reduce: String,
        include_self: Bool = True,
    ) raises TensorError -> Tensor:
        """Adds elements of `src` to this tensor's at `index` along dimension
        `dim`.

        For a matrix and `dim` 0 it is `out[index[i][j]][j] += src[i][j]`. An
        index can occur more than once.

        Args:
            dim: The dimension the indices are for; negative counts from the
                end.
            index: The indices, of an integer type, with as many dimensions as
                this tensor, and no larger than it in the dimensions other than
                `dim`.
            src: What to add, of this tensor's type, and at least as large as
                `index` in every dimension; the rest is not used.
            reduce: How to combine elements: `"sum"`, the only one there is.
            include_self: Whether elements that something is added to start from
                this tensor's value, rather than from zero (defaults to true).

        Returns:
            A tensor of this one's shape. Realizing it raises an error if an
            index is negative or past the end.

        Raises:
            TensorError: If the shapes do not fit, `dim` is out of range, the
                types differ or are `bool`, the indices are not integers,
                `reduce` is not `"sum"`, or the tensors are on different
                devices.
        """
        if reduce != "sum":
            raise TensorError(
                .value, t"scatter_reduce(): '{reduce}' is not supported"
            )
        if src.dtype() != self.dtype():
            raise TensorError(
                .dtype, t"scatter_reduce() of {src.dtype()} into {self.dtype()}"
            )
        var d = self._axis(dim)
        var shape = self.shape()
        var index_shape = index.shape()
        var src_shape = src.shape()
        var n = len(shape)
        var fits = len(index_shape) == n and len(src_shape) == n
        if fits:
            for i in range(n):
                if index_shape[i] > src_shape[i] or (
                    i != d and index_shape[i] > shape[i]
                ):
                    fits = False
        if not fits:
            raise TensorError(
                .shape,
                (
                    t"scatter_reduce() of {src_shape} into {shape} by indices"
                    t" of shape {index_shape}"
                ),
            )
        var keep = List[Int]()
        var pad = List[Int]()
        for i in range(n):
            keep.append(0)
            keep.append(index_shape[i])
            pad.append(0)
            pad.append(0 if i == d else shape[i] - index_shape[i])
        var values = src.uop().shrink(keep)
        var added = Tensor(
            values.scatter_add(d, index.uop(), shape[d]).pad(pad)
        )
        if include_self:
            return self + added
        var ones = UOp.const(DT.int32, 1.0, index_shape, values.device())
        var count = Tensor(ones.scatter_add(d, index.uop(), shape[d]).pad(pad))
        return count.gt(0).where(added, self)

    def __getitem__(self, *index: Int) raises TensorError -> Tensor:
        """Indexes the leading dimensions, dropping them.

        Args:
            index: One index for each dimension, from the first on; negative
                ones count from the end.

        Returns:
            A tensor of the dimensions that are left.

        Raises:
            TensorError: If an index is out of range, or there are more indices
                than dimensions.
        """
        var out = self
        for i in index:
            out = out.select(0, i)
        return out

    def __getitem__(self, index: Tensor) raises TensorError -> Tensor:
        """Takes the given indices of dimension 0, negative ones counting from
        the end.

        It is `take_rows()` for indices of either sign.

        Args:
            index: Indices into dimension 0, of an integer type and any shape.

        Returns:
            A tensor of shape `(index.shape()..., shape()[1:]...)`. Realizing it
            raises an error if an index is out of range.

        Raises:
            TensorError: If this tensor is a scalar, the indices are not
                integers, or the tensors are on different devices.
        """
        var dt = index.dtype()
        if self.ndim() == 0 or not dt.is_int() or dt.is_unsigned():
            return self.take_rows(index)
        var i = index.uop()._as_index()
        var n = Float64(self.shape()[0])
        # An index before the first row stays as it is, so that the error
        # names it.
        var from_end = i.alu2(OP_CMPLT, i.const_like(0.0)).alu2(
            OP_AND, i.const_like(-n - 1.0).alu2(OP_CMPLT, i)
        )
        return self.take_rows(
            Tensor(from_end.where(i.alu2(OP_ADD, i.const_like(n)), i))
        )

    def flip(self, *axes: Int) raises TensorError -> Tensor:
        """Reverses the order of the elements along the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end.

        Returns:
            A tensor of the same shape.

        Raises:
            TensorError: If a dimension is out of range.
        """
        var flags = List[Int](length=self.ndim(), fill=0)
        for a in axes:
            flags[self._axis(a)] = 1
        return Tensor(self.uop().flip(flags))

    def contiguous(self) -> Tensor:
        """Marks the tensor to be materialized in its own memory.

        Returns:
            A lazy tensor of the same value that, once realized, is a buffer
            with the elements in row-major order. It shares this tensor's node
            if that is a buffer already.
        """
        return Tensor(self.uop().contiguous())

    def repeat(self, repeats: List[Int]) raises TensorError -> Tensor:
        """Tiles the tensor along each dimension.

        Args:
            repeats: How many times, for each dimension. If there are more
                counts than dimensions, leading ones of size 1 are added.

        Returns:
            A tensor `repeats[d]` times as large in each dimension `d`.

        Raises:
            TensorError: If there are fewer counts than dimensions.
        """
        var shape = self.shape()
        var lead = len(repeats) - len(shape)
        if lead < 0:
            raise TensorError(
                .value, "repeat needs a count for every dimension"
            )
        var base = List[Int](length=lead, fill=1)
        for s in shape:
            base.append(s)
        var unsq = List[Int]()
        var exp = List[Int]()
        var final = List[Int]()
        for d in range(len(base)):
            unsq.append(1)
            unsq.append(base[d])
            exp.append(repeats[d])
            exp.append(base[d])
            final.append(repeats[d] * base[d])
        return self.reshape(unsq).expand(exp).reshape(final)

    @staticmethod
    def cat(tensors: List[Tensor], dim: Int = 0) raises TensorError -> Tensor:
        """Joins tensors along dimension `dim`.

        Args:
            tensors: The tensors, all of the same shape but for `dim`.
            dim: The dimension to join along; negative counts from the end
                (defaults to 0).

        Returns:
            A tensor of the promoted type, as large along `dim` as all together.

        Raises:
            TensorError: If there are no tensors, `dim` is out of range, their
                shapes differ in another dimension, or the tensors are on
                different devices.
        """
        if len(tensors) == 0:
            raise TensorError(.shape, "cat of no tensors")
        var d = tensors[0]._axis(dim)
        var first = tensors[0].shape()
        var total = 0
        for t in tensors:
            var shape = t.shape()
            var fits = len(shape) == len(first)
            if fits:
                for i in range(len(shape)):
                    fits = fits and (i == d or shape[i] == first[i])
            if not fits:
                raise TensorError(
                    .shape,
                    (
                        t"cannot join shapes {first} and {shape} along"
                        t" dimension {d}"
                    ),
                )
            total += shape[d]
        # Pad each to the full size at its position; the sum is the join.
        var out = tensors[0]
        var before = 0
        for i in range(len(tensors)):
            var shape = tensors[i].shape()
            var arg = List[Int](length=2 * len(shape), fill=0)
            arg[2 * d] = before
            arg[2 * d + 1] = total - before - shape[d]
            var padded = tensors[i].pad(arg)
            out = padded if i == 0 else out + padded
            before += shape[d]
        return out

    @staticmethod
    def stack(tensors: List[Tensor], dim: Int = 0) raises TensorError -> Tensor:
        """Joins tensors along a new dimension.

        Args:
            tensors: The tensors, all of the same shape.
            dim: The place of the new dimension in the result; -1 is the last
                (defaults to 0).

        Returns:
            A tensor of the promoted type, of size `len(tensors)` along `dim`.

        Raises:
            TensorError: If there are no tensors, `dim` is out of range, the
                shapes differ, or the tensors are on different devices.
        """
        var parts = List[Tensor]()
        for t in tensors:
            parts.append(t.unsqueeze(dim))
        return Tensor.cat(parts, dim)

    # ---- reduce

    def _reduce(
        self, rop: Int, axes: List[Int], keepdim: Bool
    ) raises TensorError -> Tensor:
        """Reduces over `axes` (all dimensions when empty)."""
        var n = self.ndim()
        var flags = List[Bool](length=n, fill=False)
        if len(axes) == 0:
            for d in range(n):
                flags[d] = True
        for a in axes:
            flags[self._axis(a)] = True
        var ax = List[Int]()
        var out_shape = List[Int]()
        var shape = self.shape()
        for d in range(n):
            if flags[d]:
                ax.append(d)
            else:
                out_shape.append(shape[d])
        var r = self.uop().reduce(rop, ax)
        if not keepdim:
            r = r.reshape(out_shape)
        return Tensor(r)

    def sum(
        self, *axis: Int, keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the sum over the given dimensions.

        Args:
            axis: The dimensions; negative ones count from the end. None stand
                for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The sums. Narrow integers and booleans are summed as 32-bit integers
            and stay so. 16-bit floats are summed in `float32` and converted
            back, as in tinygrad, except where `autocast` is on.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self.sum(_list(axis), keepdim)

    def sum(
        self, axes: List[Int], keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the sum over the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end. An empty
                list stands for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The sums. Narrow integers and booleans are summed as 32-bit integers
            and stay so. 16-bit floats are summed in `float32` and converted
            back, as in tinygrad, except where `autocast` is on.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        var x = self.cast(sum_acc_dtype(self.dtype()))
        var s = x._reduce(REDUCE_SUM, axes, keepdim)
        if self.dtype().is_half() and graph()[].autocast == DT.float32:
            return s.cast(self.dtype())
        return s

    def max(
        self, *axis: Int, keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the maximum over the given dimensions.

        Args:
            axis: The dimensions; negative ones count from the end. None stand
                for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The largest elements, in this tensor's type.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self._reduce(REDUCE_MAX, _list(axis), keepdim)

    def max(
        self, axes: List[Int], keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the maximum over the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end. An empty
                list stands for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The largest elements, in this tensor's type.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self._reduce(REDUCE_MAX, axes, keepdim)

    def min(
        self, *axis: Int, keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the minimum over the given dimensions.

        Args:
            axis: The dimensions; negative ones count from the end. None stand
                for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The smallest elements, in this tensor's type.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self.min(_list(axis), keepdim)

    def min(
        self, axes: List[Int], keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the minimum over the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end. An empty
                list stands for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The smallest elements, in this tensor's type.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self._reversed()._reduce(REDUCE_MAX, axes, keepdim)._reversed()

    def _count(self, axes: List[Int]) raises TensorError -> Int:
        """The number of elements reduced over `axes`."""
        if len(axes) == 0:
            return self.numel()
        var shape = self.shape()
        var flags = List[Bool](length=len(shape), fill=False)
        for a in axes:
            flags[self._axis(a)] = True
        var c = 1
        for d in range(len(shape)):
            if flags[d]:
                c *= shape[d]
        return c

    def mean(
        self, *axis: Int, keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the mean over the given dimensions.

        Args:
            axis: The dimensions; negative ones count from the end. None stand
                for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The means, computed in `float32` for integers and 16-bit floats. The
            latter are converted back.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self.mean(_list(axis), keepdim)

    def mean(
        self, axes: List[Int], keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns the mean over the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end. An empty
                list stands for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).

        Returns:
            The means, computed in `float32` for integers and 16-bit floats. The
            latter are converted back.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        var x = self
        if not x.dtype().is_float() or x.dtype().is_half():
            x = x.cast(DT.default_float)
        var y = x._reduce(REDUCE_SUM, axes, keepdim) * (
            1.0 / Float64(self._count(axes))
        )
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    def `var`(
        self, *axis: Int, keepdim: Bool = False, correction: Int = 1
    ) raises TensorError -> Tensor:
        """Returns the variance over the given dimensions.

        Args:
            axis: The dimensions; negative ones count from the end. None stand
                for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).
            correction: What to subtract from the number of elements to get the
                divisor, which is at least 1 (defaults to 1).

        Returns:
            The variances, computed in `float32` for integers and 16-bit floats.
            The latter are converted back.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self.`var`(_list(axis), keepdim, correction)

    def `var`(
        self, axes: List[Int], keepdim: Bool = False, correction: Int = 1
    ) raises TensorError -> Tensor:
        """Returns the variance over the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end. An empty
                list stands for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).
            correction: What to subtract from the number of elements to get the
                divisor, which is at least 1 (defaults to 1).

        Returns:
            The variances, computed in `float32` for integers and 16-bit floats.
            The latter are converted back.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        var x = self
        if not x.dtype().is_float() or x.dtype().is_half():
            x = x.cast(DT.default_float)
        var m = x._reduce(REDUCE_SUM, axes, True) * (
            1.0 / Float64(self._count(axes))
        )
        var d = x - m
        var n = max(1, self._count(axes) - correction)
        var y = (d * d)._reduce(REDUCE_SUM, axes, keepdim) * (1.0 / Float64(n))
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    def std(
        self, *axis: Int, keepdim: Bool = False, correction: Int = 1
    ) raises TensorError -> Tensor:
        """Returns the standard deviation over the given dimensions.

        Args:
            axis: The dimensions; negative ones count from the end. None stand
                for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).
            correction: What to subtract from the number of elements to get the
                divisor, which is at least 1 (defaults to 1).

        Returns:
            The square roots of the variances, computed in `float32` for
            integers and 16-bit floats. The latter are converted back.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        return self.std(_list(axis), keepdim, correction)

    def std(
        self, axes: List[Int], keepdim: Bool = False, correction: Int = 1
    ) raises TensorError -> Tensor:
        """Returns the standard deviation over the given dimensions.

        Args:
            axes: The dimensions; negative ones count from the end. An empty
                list stands for all.
            keepdim: Whether the dimensions stay, with size 1 (defaults to
                false).
            correction: What to subtract from the number of elements to get the
                divisor, which is at least 1 (defaults to 1).

        Returns:
            The square roots of the variances, computed in `float32` for
            integers and 16-bit floats. The latter are converted back.

        Raises:
            TensorError: If a dimension is out of range, or one that is reduced
                has size 0.
        """
        if self.dtype().is_half():
            var y = self.float().`var`(axes, keepdim, correction).sqrt()
            return y.cast(self.dtype())
        return self.`var`(axes, keepdim, correction).sqrt()

    def argmax(self, axis: Int = -1) raises TensorError -> Tensor:
        """Returns the index of the first maximum along `axis`.

        Args:
            axis: The dimension, which the result lacks; negative counts from
                the end (defaults to -1).

        Returns:
            An `int32` tensor.

        Raises:
            TensorError: If `axis` is out of range or has size 0.
        """
        var a = self._axis(axis)
        var n = self.shape()[a]
        var m = self.eq(self._reduce(REDUCE_MAX, [a], True))
        # Weight position i by n - i: the largest weight is the first hit.
        var shape = List[Int](length=self.ndim(), fill=1)
        shape[a] = n
        var w = self._beside(Tensor.arange(n, 0, -1)).reshape(shape)
        var hit = (m.cast(DT.int32) * w)._reduce(REDUCE_MAX, [a], False)
        return n - hit

    def argmin(self, axis: Int = -1) raises TensorError -> Tensor:
        """Returns the index of the first minimum along `axis`.

        Args:
            axis: The dimension, which the result lacks; negative counts from
                the end (defaults to -1).

        Returns:
            An `int32` tensor.

        Raises:
            TensorError: If `axis` is out of range or has size 0.
        """
        return self._reversed().argmax(axis)

    def _minus(self, m: Tensor) raises TensorError -> Tensor:
        """`self - m` in floats, for an `m` of the same type that no element
        exceeds: integers are subtracted as such, without overflow."""
        if self.dtype().is_float():
            return self - m
        var dt = DT.uint8  # for `bool` too
        match self.dtype().itemsize():
            case 2:
                dt = DT.uint16
            case 4:
                dt = DT.uint32
            case 8:
                dt = DT.uint64
            case _:
                pass
        return (m.cast(dt) - self.cast(dt)).float().neg()

    def logsumexp(
        self, axis: Int = -1, keepdim: Bool = False
    ) raises TensorError -> Tensor:
        """Returns `log(sum(exp(x)))` along `axis`, computed stably.

        Args:
            axis: The dimension; negative counts from the end (defaults to -1).
            keepdim: Whether the dimension stays, with size 1 (defaults to
                false).

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: If `axis` is out of range or has size 0.
        """
        var x = self._in_full()
        var m = x._reduce(REDUCE_MAX, [axis], True).detach()
        var s = x._minus(m).exp()._reduce(REDUCE_SUM, [axis], True).log() + m
        if keepdim:
            return s
        return s.squeeze(axis)

    def softmax(self, axis: Int = -1) raises TensorError -> Tensor:
        """Returns the exponentials normalized to sum to 1 along `axis`.

        Args:
            axis: The dimension; negative counts from the end (defaults to -1).

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: If `axis` is out of range or has size 0.
        """
        var x = self._in_full()
        var m = x._minus(x._reduce(REDUCE_MAX, [axis], True).detach())
        var e = m.exp()
        return e / e._reduce(REDUCE_SUM, [axis], True)

    def log_softmax(self, axis: Int = -1) raises TensorError -> Tensor:
        """Returns the logarithm of `softmax()`, computed stably.

        Args:
            axis: The dimension; negative counts from the end (defaults to -1).

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: If `axis` is out of range or has size 0.
        """
        var x = self._in_full()
        var m = x._minus(x._reduce(REDUCE_MAX, [axis], True).detach())
        return m - m.exp()._reduce(REDUCE_SUM, [axis], True).log()

    # ---- linear algebra

    def dot(self, w: Tensor) raises TensorError -> Tensor:
        """Returns the matrix product of this tensor and `w`.

        It sums over the last dimension of this tensor and the second-to-last of
        `w` (the last, if `w` is a vector), with broadcasting over the others.

        Args:
            w: The right operand.

        Returns:
            The product in the promoted type of the two. For 16-bit floats it is
            summed in `float32` and rounded once; narrow integers and booleans
            give 32-bit integers. Where `autocast` is on, `float32` operands are
            converted to its type.

        Raises:
            TensorError: If either tensor is a scalar, the shapes do not fit, or
                the tensors are on different devices.
        """
        return self._dot(w, rounded=True)

    def _dot(self, w: Tensor, *, rounded: Bool) raises TensorError -> Tensor:
        """`dot`, whose result for two 16-bit floats is the sum in `float32`
        if not `rounded`."""
        var n1 = self.ndim()
        var n2 = w.ndim()
        if n1 == 0 or n2 == 0:
            raise TensorError(
                .shape, "dot needs tensors of at least 1 dimension"
            )
        var sx = self.shape()
        var sw = w.shape()
        var k = min(n2, 2)
        if sx[n1 - 1] != sw[n2 - k]:
            raise TensorError(.shape, t"cannot multiply shapes {sx} and {sw}")
        var ones = min(min(n1 - 1, n2 - 1), 1)
        var xs = List[Int]()
        for i in range(n1 - 1):
            xs.append(sx[i])
        for _ in range(ones):
            xs.append(1)
        xs.append(sx[n1 - 1])
        var ws = List[Int]()
        for i in range(n2 - 2):
            ws.append(sw[i])
        for _ in range(ones):
            ws.append(1)
        for i in range(n2 - k, n2):
            ws.append(sw[i])
        var x = self._for_product().reshape(xs)
        var y = w._for_product().reshape(ws)
        y = y.transpose(-1, -k)
        if x.dtype().is_half() and y.dtype().is_half():
            return x._sum_product(y, [x.ndim() - 1], False, rounded=rounded)
        return (x * y).sum(-1)

    def matmul(self, w: Tensor) raises TensorError -> Tensor:
        """Returns the matrix product of this tensor and `w`; see `dot()`.

        Args:
            w: The right operand.

        Returns:
            The product of the last dimension of this tensor and the
            second-to-last of `w`.

        Raises:
            TensorError: If either tensor is a scalar, the shapes do not fit, or
                the tensors are on different devices.
        """
        return self.dot(w)

    def linear(
        self, weight: Tensor, bias: Optional[Tensor] = None
    ) raises TensorError -> Tensor:
        """Returns `self @ weight + bias`.

        Args:
            weight: The matrix, of shape (in, out).
            bias: One value per output, or `None` for none (the default).

        Returns:
            A tensor whose last dimension is of size `out` instead of `in`.

        Raises:
            TensorError: If this tensor is a scalar, the shapes do not fit, or
                the tensors are on different devices.
        """
        var y = self.dot(weight)
        if case .some(b) = bias:
            return y + b._for_product()
        return y

    def _sum_product(
        self,
        other: Tensor,
        axes: List[Int],
        keepdim: Bool,
        *,
        rounded: Bool = True,
    ) raises TensorError -> Tensor:
        """The sum of `self * other` over `axes`, in their promoted type. For
        two 16-bit floats it is computed in `float32`, which holds each
        product exactly, and rounded once, or not at all if not `rounded`.
        Its gradient is rounded either way: the products of the backward
        pass then have two 16-bit operands too, as tensor cores need."""
        var dt = promote(self.dtype(), other.dtype())
        if self.dtype().is_half() and other.dtype().is_half():
            var product = self.cast(DT.float32) * other.cast(DT.float32)
            var sum = product._reduce(REDUCE_SUM, axes, keepdim)
            return sum.cast(dt) if rounded else Tensor(sum.uop().round_grad(dt))
        return (self * other)._reduce(REDUCE_SUM, axes, keepdim)

    # ---- convolution and pooling

    def _pool(
        self, kernel: List[Int], stride: List[Int], dilation: List[Int]
    ) raises TensorError -> Tensor:
        """Sliding windows over the last `len(kernel)` dimensions: the
        leading dimensions, then the window positions, then the offsets
        within a window. Trailing input that does not fill a window is
        dropped."""
        var nk = len(kernel)
        var shape = self.shape()
        var p = len(shape) - nk
        var tiles = True
        for j in range(nk):
            if kernel[j] > stride[j] or dilation[j] != 1:
                tiles = False
        if not tiles:
            return Tensor(self.uop().window(kernel, stride, dilation))
        # Windows that do not overlap are a reshape: (o s) -> (o, s),
        # keep the first k of each s, and move the offsets last.
        var crop = List[Int]()
        var split = List[Int]()
        var keep = List[Int]()
        var axes = List[Int]()
        for i in range(p):
            crop.append(0)
            crop.append(shape[i])
            split.append(shape[i])
            keep.append(0)
            keep.append(shape[i])
            axes.append(i)
        for j in range(nk):
            if kernel[j] > shape[p + j]:
                raise TensorError(
                    .shape,
                    t"pool window {kernel} is larger than the input {shape}",
                )
            var o = (shape[p + j] - kernel[j]) // stride[j] + 1
            # The last window may end past o s - (s - k): pad to o s.
            crop.append(0)
            crop.append(min(shape[p + j], o * stride[j]))
            split.append(o)
            split.append(stride[j])
            keep.append(0)
            keep.append(o)
            keep.append(0)
            keep.append(kernel[j])
            axes.append(p + 2 * j)
        for j in range(nk):
            axes.append(p + 2 * j + 1)
        var x = self.shrink(crop)
        var pad = List[Int](length=2 * len(shape), fill=0)
        var padded = False
        for j in range(nk):
            var o = (shape[p + j] - kernel[j]) // stride[j] + 1
            var short = o * stride[j] - x.shape()[p + j]
            if short > 0:
                pad[2 * (p + j) + 1] = short
                padded = True
        if padded:
            x = x.pad(pad)
        return x.reshape(split).shrink(keep).permute(axes)

    def conv2d(
        self,
        weight: Tensor,
        bias: Optional[Tensor] = None,
        groups: Int = 1,
        stride: Int = 1,
        dilation: Int = 1,
        padding: Int = 0,
    ) raises TensorError -> Tensor:
        """Convolves this (batch, channels, spatial...) tensor with `weight`.

        Works for any number of spatial dimensions. As in tinygrad, the
        convolution is windows of the input times the broadcast weight, summed;
        the scheduler runs that as a matrix product.

        Args:
            weight: The filters, of shape (out channels, channels / groups,
                kernel...).
            bias: One value per output channel, or `None` for none (the
                default).
            groups: The number of groups the channels are split into (defaults
                to 1).
            stride: The step between windows (defaults to 1).
            dilation: The step between kernel elements (defaults to 1).
            padding: Zeros added on every side of each spatial dimension
                (defaults to 0).

        Returns:
            A tensor of shape (batch, out channels, out spatial...).

        Raises:
            TensorError: If the shapes and `groups` do not fit, a window is
                larger than the padded input, `stride` or `dilation` is less
                than 1, `padding` is negative, or the tensors are on different
                devices.
        """
        var xs = self.shape()
        var ws = weight.shape()
        var nd = len(ws) - 2
        if len(xs) != len(ws) or nd < 1:
            raise TensorError(.shape, t"conv of input {xs} with weight {ws}")
        var bs = xs[0]
        var cout = ws[0]
        var cin = ws[1]
        if groups * cin != xs[1] or cout % groups != 0:
            raise TensorError(
                .shape,
                t"conv of input {xs} with weight {ws} and {groups} groups",
            )
        var kernel = List[Int]()
        var strides = List[Int]()
        var dilations = List[Int]()
        var pad = List[Int](length=4, fill=0)
        for j in range(nd):
            kernel.append(ws[2 + j])
            strides.append(stride)
            dilations.append(dilation)
            pad.append(padding)
            pad.append(padding)
        # (bs, groups * cin, o..., k...)
        var input = self._for_product()
        var filters = weight._for_product()
        var x = input.pad(pad)._pool(kernel, strides, dilations)
        var rcout = cout // groups
        var o = List[Int]()
        var xsh = x.shape()
        for j in range(nd):
            o.append(xsh[2 + j])
        # x: (bs, groups, cin, 1, o..., k...) expanded over rcout, then
        # permuted to (bs, groups, rcout, o..., cin, k...).
        var r1: List[Int] = [bs, groups, cin, 1]
        var e1: List[Int] = [bs, groups, cin, rcout]
        var perm: List[Int] = [0, 1, 3]
        for j in range(nd):
            r1.append(o[j])
            e1.append(o[j])
            perm.append(4 + j)
        perm.append(2)
        for j in range(nd):
            r1.append(kernel[j])
            e1.append(kernel[j])
            perm.append(4 + nd + j)
        x = x.reshape(r1).expand(e1).permute(perm)
        # weight: (1, groups, rcout, 1..., cin, k...)
        var wsh: List[Int] = [1, groups, rcout]
        for _ in range(nd):
            wsh.append(1)
        wsh.append(cin)
        for j in range(nd):
            wsh.append(kernel[j])
        var axes = List[Int]()
        for j in range(1 + nd):
            axes.append(3 + nd + j)
        var out_shape: List[Int] = [bs, cout]
        for j in range(nd):
            out_shape.append(o[j])
        var ret = Tensor(
            x._sum_product(filters.reshape(wsh), axes, True)
            .reshape(out_shape)
            .uop()
            .as_conv(
                input.uop(), filters.uop(), [groups, stride, dilation, padding]
            )
        )
        if case .some(b) = bias:
            var bsh: List[Int] = [1, cout]
            for _ in range(nd):
                bsh.append(1)
            return ret + b._for_product().reshape(bsh)
        return ret

    def max_pool2d(
        self, kernel: Int = 2, stride: Int = -1
    ) raises TensorError -> Tensor:
        """Returns the maximum over square windows of the last two dimensions.

        Trailing input that does not fill a window is dropped.

        Args:
            kernel: The size of a window in each dimension (defaults to 2).
            stride: The step between windows (defaults to -1, which stands for
                `kernel`).

        Returns:
            A tensor whose last two dimensions are the windows' positions.

        Raises:
            TensorError: If a window is larger than the input, or `stride` is 0.

        Preconditions:
            The tensor has at least 2 dimensions.
        """
        var s = kernel if stride < 0 else stride
        var k: List[Int] = [kernel, kernel]
        var st: List[Int] = [s, s]
        var n = self.ndim()
        var ret = self._pool(k, st, [1, 1])._reduce(
            REDUCE_MAX, [n, n + 1], False
        )
        if kernel <= s:
            return ret
        return Tensor(ret.uop().as_max_pool(self.uop(), kernel, s))

    def avg_pool2d(
        self, kernel: Int = 2, stride: Int = -1
    ) raises TensorError -> Tensor:
        """Returns the mean over square windows of the last two dimensions.

        Trailing input that does not fill a window is dropped.

        Args:
            kernel: The size of a window in each dimension (defaults to 2).
            stride: The step between windows (defaults to -1, which stands for
                `kernel`).

        Returns:
            A tensor whose last two dimensions are the windows' positions. The
            means are computed in `float32` for integers and 16-bit floats. The
            latter are converted back.

        Raises:
            TensorError: If a window is larger than the input, or `stride` is 0.

        Preconditions:
            The tensor has at least 2 dimensions.
        """
        var s = kernel if stride < 0 else stride
        var k: List[Int] = [kernel, kernel]
        var st: List[Int] = [s, s]
        var n = self.ndim()
        return self._pool(k, st, [1, 1]).mean([n, n + 1])

    def batchnorm(
        self, weight: Tensor, bias: Tensor, mean: Tensor, invstd: Tensor
    ) raises TensorError -> Tensor:
        """Returns `(self - mean) * invstd * weight + bias`, by channels.

        The four vectors hold a value for each index of dimension 1, along which
        they are broadcast.

        Args:
            weight: The scale of each channel.
            bias: What to add to each channel at the end.
            mean: What to subtract from each channel first.
            invstd: The reciprocal of each channel's standard deviation.

        Returns:
            A tensor of this one's shape. For a 16-bit float it is computed in
            the type of the others and rounded once to this tensor's.

        Raises:
            TensorError: If the vectors do not fit dimension 1, or the tensors
                are on different devices.

        Preconditions:
            The tensor has at least 2 dimensions.
        """
        var shape = List[Int](length=self.ndim(), fill=1)
        shape[1] = self.shape()[1]
        var x = self - mean.reshape(shape)
        var y = x * (weight * invstd).reshape(shape) + bias.reshape(shape)
        return y.cast(self.dtype()) if self.dtype().is_half() else y

    # ---- attention

    def scaled_dot_product_attention(
        self,
        key: Tensor,
        value: Tensor,
        attn_mask: Optional[Tensor] = None,
        is_causal: Bool = False,
    ) raises TensorError -> Tensor:
        """Returns `softmax(self @ key.T / sqrt(d) + mask) @ value`, over the
        last two dimensions.

        This tensor holds the queries, `(..., T, d)`. For 16-bit floats, the
        scores and their softmax are in `float32`, as in PyTorch. Rounded, they
        can make the gradient useless: where the keys are nearly alike it is a
        small difference of large terms.

        Args:
            key: Keys, `(..., L, d)`.
            value: Values, `(..., L, dv)`.
            attn_mask: A `bool` tensor (true where a query may attend to a key)
                or a float tensor added to the scores; broadcast to `(..., T,
                L)`. `None` for none (the default).
            is_causal: Whether query `i` attends only to keys up to `i`, aligned
                at the end (`L - T + i`), as in a decoder with a cache (defaults
                to false). It adds to `attn_mask`.

        Returns:
            A tensor of shape `(..., T, dv)`.

        Raises:
            TensorError: If the shapes do not fit, or the tensors are on
                different devices.
        """
        var d = self.shape()[self.ndim() - 1]
        var scores = self._dot(key.transpose(-1, -2), rounded=False) * (
            1.0 / sqrt(Float64(d))
        )
        if is_causal:
            var t = self.shape()[self.ndim() - 2]
            var l = key.shape()[key.ndim() - 2]
            var allowed = (
                self._beside(Tensor.arange(l))
                .reshape(1, l)
                .le((self._beside(Tensor.arange(t)) + (l - t)).reshape(t, 1))
            )
            scores = allowed.where(scores, -inf[.float64]())
        if case .some(m) = attn_mask:
            if m.dtype().is_bool():
                scores = m.where(scores, -inf[.float64]())
            else:
                scores = scores + m
        var weights = scores.softmax(-1)
        if value.dtype().is_half():
            weights = weights.cast(value.dtype())
        return weights.dot(value)

    def tril(self, diagonal: Int = 0) raises TensorError -> Tensor:
        """Zeros the elements above a diagonal of the last two dimensions.

        Args:
            diagonal: The diagonal: 0 for the main one (the default), positive
                for those above it, negative for those below.

        Returns:
            A tensor of the same shape.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.

        Preconditions:
            The tensor has at least 2 dimensions.
        """
        var r = self.shape()[self.ndim() - 2]
        var c = self.shape()[self.ndim() - 1]
        var keep = (
            self._beside(Tensor.arange(c))
            .reshape(1, c)
            .le((self._beside(Tensor.arange(r)) + diagonal).reshape(r, 1))
        )
        return keep.where(self, self._scalar(0.0, True))

    def triu(self, diagonal: Int = 0) raises TensorError -> Tensor:
        """Zeros the elements below a diagonal of the last two dimensions.

        Args:
            diagonal: The diagonal: 0 for the main one (the default), positive
                for those above it, negative for those below.

        Returns:
            A tensor of the same shape.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.

        Preconditions:
            The tensor has at least 2 dimensions.
        """
        var r = self.shape()[self.ndim() - 2]
        var c = self.shape()[self.ndim() - 1]
        var keep = (
            self._beside(Tensor.arange(c))
            .reshape(1, c)
            .ge((self._beside(Tensor.arange(r)) + diagonal).reshape(r, 1))
        )
        return keep.where(self, self._scalar(0.0, True))

    # ---- functional

    def one_hot(self, num_classes: Int) raises TensorError -> Tensor:
        """Encodes each element, an index, as a vector that is 1 there and 0
        elsewhere.

        Args:
            num_classes: The size of the vectors.

        Returns:
            A `bool` tensor with the vectors in a new last dimension. That of an
            index out of range is all zeros.

        Raises:
            TensorError: Not raised for any input; declared because the
                operations it calls are.
        """
        return self.unsqueeze(-1).eq(self._beside(Tensor.arange(num_classes)))

    def sparse_categorical_crossentropy(
        self, target: Tensor
    ) raises TensorError -> Tensor:
        """Returns the mean cross-entropy between these logits and class labels.

        A label out of range adds 0 to the sum, but still counts in the mean.

        Args:
            target: The labels: integers, of this tensor's shape without the
                last dimension, along which the classes are.

        Returns:
            A scalar.

        Raises:
            TensorError: If the shapes do not fit, there are no classes, the
                logits are `bool`, or the tensors are on different devices.

        Preconditions:
            This tensor is not a scalar.
        """
        var classes = self.shape()[self.ndim() - 1]
        var logp = self.log_softmax(-1)
        var y = target.one_hot(classes)
        var picked = y.where(logp, 0.0)
        return picked.sum().neg() * (1.0 / Float64(target.numel()))

    def dropout(self, p: Float64 = 0.5) raises TensorError -> Tensor:
        """Zeros random elements in training mode, and scales the rest to make
        up for it.

        Out of training mode (see `train()`) it returns this tensor. A `MiniJit`
        replays the choice made in its capture.

        Args:
            p: The probability of zeroing an element (defaults to 0.5). The rest
                are multiplied by `1 / (1 - p)`; there are none if it is 1.

        Returns:
            A tensor of the same shape.

        Raises:
            TensorError: If `p` is not from 0 to 1.
        """
        if not (p >= 0.0 and p <= 1.0):
            raise TensorError(.value, t"dropout with probability {p}")
        if not graph()[].training or p == 0.0:
            return self
        var keep = self._beside(Tensor.uniform(self.shape(), 0.0, 1.0)).ge(p)
        return keep.where(self, 0.0) * (1.0 / (1.0 - p) if p < 1.0 else 1.0)

    def layernorm(
        self, axis: Int = -1, eps: Float64 = 1e-5
    ) raises TensorError -> Tensor:
        """Normalizes to zero mean and unit variance along `axis`.

        Args:
            axis: The dimension; negative counts from the end (defaults to -1).
            eps: What to add to the variance, for stability (defaults to 1e-5).

        Returns:
            A tensor of this one's type if that is a float, else `float32`.
            Where `autocast` is on, 16-bit floats also give `float32`.

        Raises:
            TensorError: If `axis` is out of range or has size 0.
        """
        var x = self._in_full()
        var y = x - x.mean(axis, keepdim=True)
        return y * ((y * y).mean(axis, keepdim=True) + eps).rsqrt()

    @staticmethod
    def train(mode: Bool = True):
        """Sets training mode, which `dropout()` and batch normalization
        consult.

        It holds for the whole process, and is off at the start.

        Args:
            mode: Whether to turn it on (defaults to true).
        """
        graph()[].training = mode

    @staticmethod
    def training() -> Bool:
        """Returns whether training mode is on.

        Returns:
            What `train()` last set.
        """
        return graph()[].training


def _list(xs: VariadicList[Int, False]) -> List[Int]:
    """A variadic argument list as a `List`."""
    var out = List[Int](capacity=len(xs))
    for x in xs:
        out.append(x)
    return out^


def _format(
    mut out: String,
    data: List[Float64],
    shape: List[Int],
    dim: Int,
    offset: Int,
    is_float: Bool,
):
    """Appends dimension `dim` of `data` at `offset` as nested brackets."""
    if dim == len(shape):
        if is_float:
            out += String(data[offset])
        else:
            out += String(Int(data[offset]))
        return
    var stride = 1
    for d in range(dim + 1, len(shape)):
        stride *= shape[d]
    out += "["
    for i in range(shape[dim]):
        if i > 0:
            out += ", "
        _format(out, data, shape, dim + 1, offset + i * stride, is_float)
    out += "]"
