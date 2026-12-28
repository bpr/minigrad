"""Handles to graph nodes and the operations that build them
(`minigrad.uop`).

A `UOp` is a counted reference to one node of the `Graph`. Its methods
append nodes: they check shapes and element types, and simplify as they
build (operations on constants fold, identities such as `x * 1` and
no-op movements return their input), so the graph a gradient produces
stays small. `Tensor` is a thin layer of broadcasting and type promotion
over these.
"""

from std.math import exp, log, sin, sqrt, trunc
from std.memory import bitcast

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import (
    OP_ADD,
    OP_AND,
    OP_BUFFER,
    OP_CAST,
    OP_CMPEQ,
    OP_CMPLT,
    OP_CMPNE,
    OP_CONST,
    OP_CONTIGUOUS,
    OP_CONV,
    OP_COPY,
    OP_DETACH,
    OP_DIV,
    OP_EXP,
    OP_EXPAND,
    OP_FLIP,
    OP_GATHER,
    OP_GELU,
    OP_LOG,
    OP_MAX,
    OP_MAX_POOL,
    OP_MUL,
    OP_NEG,
    OP_OR,
    OP_PAD,
    OP_PERMUTE,
    OP_RECIP,
    OP_REDUCE,
    OP_RESHAPE,
    OP_ROUND_GRAD,
    OP_SCATTER_ADD,
    OP_SHRINK,
    OP_SIN,
    OP_SQRT,
    OP_SUB,
    OP_TRUNC,
    OP_WHERE,
    OP_WINDOW,
    OP_XOR,
    REDUCE_SUM,
    graph,
    is_movement,
)
from minigrad.view import prod


def float_bits(v: Float64) -> Int:
    """Reinterprets the bits of a float as an integer.

    Args:
        v: The float.

    Returns:
        The bit pattern of `v`, which `bits_float` turns back into it.
    """
    return Int(bitcast[.int64](v))


def bits_float(b: Int) -> Float64:
    """Reinterprets the bits of an integer as a float.

    Args:
        b: The bit pattern, from `float_bits`.

    Returns:
        The `Float64` with that bit pattern.
    """
    return bitcast[.float64](Int64(b))


def wrap_int(dt: DT, v: Int) -> Int:
    """Reduces an integer to the range of an integer type, as storing it does.

    Args:
        dt: An integer type.
        v: The integer. For `uint64`, 2**64 less than the number it stands for
            if that is 2**63 or more.

    Returns:
        The number of type `dt` with the low bits of `v`, in the form of `v`.
    """
    var bits = 8 * dt.itemsize()
    if bits == 64:
        return v
    var low = v & ((1 << bits) - 1)
    if dt.is_unsigned() or low < 1 << (bits - 1):
        return low
    return low - (1 << bits)


def const_bits(dt: DT, v: Float64) -> Int:
    """Encodes a value as the canonical argument of a `CONST` node.

    Floats are stored as `Float64` bits, after rounding to `dt`, booleans as 0
    or 1, and integers as their value, `uint64` ones from 2**63 on less 2**64.

    Args:
        dt: The element type of the node.
        v: The value. For an integer type, its fraction is dropped, and it wraps
            around if it is out of range. NaN gives 0 there, and what does not
            fit in 64 bits the nearest number that does, before it wraps.

    Returns:
        The argument, which `bits_value` decodes.
    """
    if dt == DT.float32:
        return float_bits(Float64(Float32(v)))
    if dt == DT.float16:
        return float_bits(v.cast[.float16]().cast[.float64]())
    if dt == DT.bfloat16:
        return float_bits(v.cast[.bfloat16]().cast[.float64]())
    if dt.is_float():
        return float_bits(v)
    if dt.is_bool():
        return 1 if v != 0 else 0
    if v != v:
        return 0
    if v >= 9223372036854775808.0:  # 2**63
        if not dt.is_unsigned():
            return wrap_int(dt, Int.max)
        if v >= 18446744073709551616.0:  # 2**64
            return wrap_int(dt, -1)
        return wrap_int(dt, Int(UInt64(v)))
    if v < -9223372036854775808.0:
        return wrap_int(dt, Int.min)
    return wrap_int(dt, Int(v))


def bits_value(dt: DT, b: Int) -> Float64:
    """Decodes the argument of a `CONST` node, as `const_bits` encodes it.

    Args:
        dt: The element type of the node.
        b: The argument.

    Returns:
        The value, whatever `dt` is.
    """
    if dt.is_float():
        return bits_float(b)
    if dt == DT.uint64:
        return Float64(UInt64(b))
    return Float64(b)


def _cast_bits(src: DT, dst: DT, b: Int) -> Int:
    """The argument of a `CONST` node of type `dst` with the value that `b` is
    in one of type `src`."""
    if src.is_float():
        return const_bits(dst, bits_float(b))
    if dst.is_int():
        return wrap_int(dst, b)
    if dst == DT.float32:
        # Rounded once, not to `Float64` first.
        var v = Float32(UInt64(b)) if src == DT.uint64 else Float32(b)
        return float_bits(Float64(v))
    return const_bits(dst, bits_value(src, b))


def _fold_ints(dt: DT, op: Int, a: Int, b: Int) -> Optional[Int]:
    """`op` of two constants of an integer type, given and returned as
    arguments of `CONST` nodes (of type `bool` for comparisons), or `None` for
    an operation that is not folded."""
    var less = UInt64(a) < UInt64(b) if dt == DT.uint64 else a < b
    match op:
        case == OP_ADD:
            return wrap_int(dt, a + b)
        case == OP_SUB:
            return wrap_int(dt, a - b)
        case == OP_MUL:
            return wrap_int(dt, a * b)
        case == OP_MAX:
            return b if less else a
        case == OP_AND:
            return a & b
        case == OP_OR:
            return a | b
        case == OP_XOR:
            return a ^ b
        case == OP_CMPLT:
            return Int(less)
        case == OP_CMPNE:
            return Int(a != b)
        case == OP_CMPEQ:
            return Int(a == b)
        case _:
            return None


def broadcast_shapes(
    a: List[Int], b: List[Int]
) raises TensorError -> List[Int]:
    """Returns the shape two shapes broadcast to, by NumPy's rules.

    Args:
        a: A shape.
        b: A shape.

    Returns:
        The common shape.

    Raises:
        TensorError: If a pair of dimensions differ and neither is 1.
    """
    var n = max(len(a), len(b))
    var out = List[Int](length=n, fill=1)
    for i in range(n):
        var da = a[len(a) - n + i] if i >= n - len(a) else 1
        var db = b[len(b) - n + i] if i >= n - len(b) else 1
        if da != db and da != 1 and db != 1:
            raise TensorError(.shape, t"cannot broadcast shapes {a} and {b}")
        out[i] = db if da == 1 else da
    return out^


def _common_device(a: UOp, b: UOp) raises TensorError -> Device:
    """Where an operation on `a` and `b` runs.

    Raises:
        TensorError: If they are on different devices.
    """
    var da = a.device()
    var db = b.device()
    if da == Device.ANY or da == db:
        return db
    if db == Device.ANY:
        return da
    raise TensorError(
        .device, t"operands on different devices, {da} and {db}: use to()"
    )


struct UOp(Equatable, ImplicitlyCopyable):
    """A counted reference to a node of the graph."""

    var id: Int
    """The node's index in the graph."""

    def __init__(out self, *, id: Int):
        """Takes a new reference to a node.

        Args:
            id: The id of the node, which must be alive.
        """
        self.id = id
        graph()[].nodes[id].rc += 1

    def __init__(out self, *, copy: Self):
        """Takes another reference to the node `copy` refers to.

        Args:
            copy: The handle to copy.
        """
        self.id = copy.id
        graph()[].nodes[copy.id].rc += 1

    def __deinit__(deinit self):
        """Drops the reference. The last one frees the node."""
        graph()[].decref(self.id)

    def __eq__(self, other: Self) -> Bool:
        """Tells whether both refer to the same node.

        Args:
            other: The handle to compare with.

        Returns:
            True for the same node. Nodes of equal value may be different:
            nothing is computed.
        """
        return self.id == other.id

    def __ne__(self, other: Self) -> Bool:
        """Tells whether the two refer to different nodes.

        Args:
            other: The handle to compare with.

        Returns:
            The opposite of `self == other`.
        """
        return self.id != other.id

    # ---- accessors

    def op(self) -> Int:
        """Returns the node's operation code.

        Returns:
            An `OP_*` code. It changes to `OP_BUFFER` when the node is
            realized.
        """
        return graph()[].nodes[self.id].op

    def dtype(self) -> DT:
        """Returns the element type.

        Returns:
            The type of the elements the node computes or holds.
        """
        return graph()[].nodes[self.id].dtype

    def device(self) -> Device:
        """Returns where the array is.

        Returns:
            The device, or `ANY` if it depends on constants alone.
        """
        return graph()[].nodes[self.id].device

    def shape(self) -> List[Int]:
        """Returns the shape.

        Returns:
            A copy, which stays valid when nodes are added.
        """
        return graph()[].nodes[self.id].shape.copy()

    def ndim(self) -> Int:
        """Returns the number of dimensions.

        Returns:
            The length of the shape: 0 for a scalar.
        """
        return len(graph()[].nodes[self.id].shape)

    def size(self) -> Int:
        """Returns the number of elements.

        Returns:
            The product of the shape: 1 for a scalar.
        """
        return prod(graph()[].nodes[self.id].shape)

    def arg(self) -> List[Int]:
        """Returns the node's argument.

        Returns:
            A copy of its integers. The `OP_*` constants say what they mean.
        """
        return graph()[].nodes[self.id].arg.copy()

    def src(self, i: Int) -> UOp:
        """Returns an input of the node.

        Args:
            i: Which input: 0, 1, or 2. The node must have it.

        Returns:
            A new handle to the input.
        """
        var g = graph()
        match i:
            case 0:
                return UOp(id=g[].nodes[self.id].s0)
            case 1:
                return UOp(id=g[].nodes[self.id].s1)
            case _:
                return UOp(id=g[].nodes[self.id].s2)

    def is_realized(self) -> Bool:
        """Tells whether the node's elements exist in memory.

        Returns:
            True for a buffer, or movement operations over one.
        """
        var g = graph()
        var n = self.id
        while is_movement(g[].nodes[n].op):
            n = g[].nodes[n].s0
        return g[].nodes[n].op == OP_BUFFER

    def const_value(self) -> Optional[Float64]:
        """Returns the value, if every element is the same constant.

        Returns:
            The value of a `CONST` under movement operations other than
            padding, or `None` for any other node.
        """
        if case .some(b) = self._const_arg():
            return bits_value(self.dtype(), b)
        return None

    def _const_arg(self) -> Optional[Int]:
        """What `const_value()` returns, as the argument of the `CONST` node:
        exact for every integer."""
        var g = graph()
        var n = self.id
        while True:
            var op = g[].nodes[n].op
            if op == OP_CONST:
                return g[].nodes[n].arg[0]
            if is_movement(op) and op != OP_PAD:
                n = g[].nodes[n].s0
            else:
                return None

    # ---- construction

    # Inputs are passed as handles, never as bare ids: a handle is
    # destroyed right after its last use, so `f(x.id)` could free node
    # `x` before `f` links it. A borrowed handle lives across the call.

    @staticmethod
    def _make0(
        op: Int, dtype: DT, var shape: List[Int], var arg: List[Int]
    ) -> UOp:
        return UOp(id=graph()[].add(op, dtype, shape^, -1, -1, -1, arg^))

    @staticmethod
    def _make1(
        op: Int, dtype: DT, var shape: List[Int], var arg: List[Int], a: UOp
    ) -> UOp:
        return UOp(id=graph()[].add(op, dtype, shape^, a.id, -1, -1, arg^))

    @staticmethod
    def _make2(
        op: Int,
        dtype: DT,
        var shape: List[Int],
        var arg: List[Int],
        a: UOp,
        b: UOp,
    ) -> UOp:
        return UOp(id=graph()[].add(op, dtype, shape^, a.id, b.id, -1, arg^))

    @staticmethod
    def _make3(
        op: Int,
        dtype: DT,
        var shape: List[Int],
        var arg: List[Int],
        a: UOp,
        b: UOp,
        c: UOp,
    ) -> UOp:
        return UOp(id=graph()[].add(op, dtype, shape^, a.id, b.id, c.id, arg^))

    @staticmethod
    def const(
        dt: DT, v: Float64, shape: List[Int], device: Device = Device.ANY
    ) -> UOp:
        """Creates an array of `shape` whose elements all equal `v`.

        Args:
            dt: The element type.
            v: The value, converted to `dt`.
            shape: The shape.
            device: Where it is if it is ever materialized. On the CPU
                that is the same as `ANY`.

        Returns:
            A `CONST` node reshaped and expanded to `shape`.
        """
        return UOp._const(dt, const_bits(dt, v), shape, device)

    @staticmethod
    def _const(dt: DT, arg: Int, shape: List[Int], device: Device) -> UOp:
        """`const()` of the value that `arg` is in a `CONST` node."""
        var d = Device.ANY if device == Device.CPU else device
        var c = UOp._make0(OP_CONST, dt, List[Int](), [arg, d.code])
        if len(shape) == 0:
            return c
        var ones = List[Int](length=len(shape), fill=1)
        var r = UOp._make1(OP_RESHAPE, dt, ones.copy(), ones^, c)
        if prod(shape) == 1:
            return r
        return UOp._make1(OP_EXPAND, dt, shape.copy(), shape.copy(), r)

    def const_like(self, v: Float64) -> UOp:
        """Creates a constant with this node's shape, element type, and device.

        Args:
            v: The value, converted to the element type.

        Returns:
            An array whose elements all equal `v`.
        """
        return UOp.const(self.dtype(), v, self.shape(), self.device())

    @staticmethod
    def new_buffer(dt: DT, shape: List[Int]) -> UOp:
        """Creates a realized array of uninitialized memory on the CPU.

        Args:
            dt: The element type.
            shape: The shape.

        Returns:
            A `BUFFER` node owning new memory.
        """
        var g = graph()
        var b = g[].alloc_buffer(prod(shape) * dt.itemsize())
        g[].buffers[b].rc += 1
        return UOp._make0(OP_BUFFER, dt, shape.copy(), [b])

    @staticmethod
    def on_buffer(buffer: Int, dt: DT, shape: List[Int]) -> UOp:
        """Creates a `BUFFER` node that shares the memory of a buffer.

        Args:
            buffer: The buffer's id.
            dt: The element type to read it as.
            shape: The shape. The buffer must be large enough for it.

        Returns:
            The node, which keeps the buffer alive.
        """
        graph()[].buffers[buffer].rc += 1
        return UOp._make0(OP_BUFFER, dt, shape.copy(), [buffer])

    # ---- movement

    def reshape(self, new_shape: List[Int]) raises TensorError -> UOp:
        """Reinterprets the elements, in row-major order, as `new_shape`.

        Args:
            new_shape: The shape of the result.

        Returns:
            The reshaped array. Reshapes in a row become one.

        Raises:
            TensorError: If `new_shape` has a negative dimension or another
                number of elements.
        """
        var g = graph()
        if g[].nodes[self.id].shape == new_shape:
            return self
        for s in new_shape:
            if s < 0:
                raise TensorError(
                    .shape, t"reshape to negative dimension: {new_shape}"
                )
        if prod(new_shape) != self.size():
            raise TensorError(
                .shape,
                t"cannot reshape {self.shape()} to {new_shape}: sizes differ",
            )
        if case .some(v) = self._const_arg():
            return UOp._const(self.dtype(), v, new_shape, self.device())
        var base = self
        if g[].nodes[self.id].op == OP_RESHAPE:
            base = self.src(0)
            if g[].nodes[base.id].shape == new_shape:
                return base
        return UOp._make1(
            OP_RESHAPE, self.dtype(), new_shape.copy(), new_shape.copy(), base
        )

    def permute(self, axes: List[Int]) raises TensorError -> UOp:
        """Reorders dimensions: dimension `i` of the result is `axes[i]`.

        Args:
            axes: Every dimension of this array, once each.

        Returns:
            The permuted array.

        Raises:
            TensorError: If `axes` is not a permutation of the dimensions.
        """
        var n = self.ndim()
        if len(axes) != n:
            raise TensorError(
                .shape, t"permute {axes} of a {n}-dimensional array"
            )
        var seen = List[Bool](length=n, fill=False)
        var identity = True
        for i in range(n):
            var a = axes[i]
            if a < 0 or a >= n or seen[a]:
                raise TensorError(.value, t"invalid permutation {axes}")
            seen[a] = True
            if a != i:
                identity = False
        if identity:
            return self
        var shape = List[Int](capacity=n)
        for a in axes:
            shape.append(graph()[].nodes[self.id].shape[a])
        if case .some(v) = self._const_arg():
            return UOp._const(self.dtype(), v, shape, self.device())
        return UOp._make1(OP_PERMUTE, self.dtype(), shape^, axes.copy(), self)

    def expand(self, new_shape: List[Int]) raises TensorError -> UOp:
        """Broadcasts size-1 dimensions to the sizes in `new_shape`.

        Args:
            new_shape: The shape of the result, with as many dimensions as
                this array.

        Returns:
            The expanded array.

        Raises:
            TensorError: If the number of dimensions differs, or a size does for
                a dimension that is not of size 1.
        """
        var g = graph()
        if g[].nodes[self.id].shape == new_shape:
            return self
        var n = self.ndim()
        if len(new_shape) != n:
            raise TensorError(
                .shape, t"cannot expand {self.shape()} to {new_shape}"
            )
        for d in range(n):
            var s = g[].nodes[self.id].shape[d]
            if s != new_shape[d] and s != 1:
                raise TensorError(
                    .shape, t"cannot expand {self.shape()} to {new_shape}"
                )
        if case .some(v) = self._const_arg():
            return UOp._const(self.dtype(), v, new_shape, self.device())
        return UOp._make1(
            OP_EXPAND, self.dtype(), new_shape.copy(), new_shape.copy(), self
        )

    def broadcast_to(self, shape: List[Int]) raises TensorError -> UOp:
        """Broadcasts to `shape`, adding leading dimensions as needed.

        Args:
            shape: The shape of the result.

        Returns:
            The broadcast array.

        Raises:
            TensorError: If `shape` has fewer dimensions than this array, or,
                aligned at the last dimension, a size differs from one that is
                not 1.
        """
        var g = graph()
        if g[].nodes[self.id].shape == shape:
            return self
        var n = self.ndim()
        if n > len(shape):
            raise TensorError(
                .shape, t"cannot broadcast {self.shape()} to {shape}"
            )
        var padded = List[Int](length=len(shape) - n, fill=1)
        for s in g[].nodes[self.id].shape:
            padded.append(s)
        return self.reshape(padded).expand(shape)

    def pad(self, arg: List[Int]) raises TensorError -> UOp:
        """Pads with zeros: `arg[2d]` before and `arg[2d+1]` after
        dimension `d`.

        Args:
            arg: The padding, two entries for each dimension.

        Returns:
            The padded array.

        Raises:
            TensorError: If `arg` does not have two entries for each dimension,
                or one is negative.
        """
        var n = self.ndim()
        if len(arg) != 2 * n:
            raise TensorError(.shape, t"pad {arg} of a {n}-dimensional array")
        var any = False
        var shape = List[Int](capacity=n)
        for d in range(n):
            if arg[2 * d] < 0 or arg[2 * d + 1] < 0:
                raise TensorError(.value, t"negative padding {arg}")
            if arg[2 * d] != 0 or arg[2 * d + 1] != 0:
                any = True
            shape.append(
                graph()[].nodes[self.id].shape[d] + arg[2 * d] + arg[2 * d + 1]
            )
        if not any:
            return self
        return UOp._make1(OP_PAD, self.dtype(), shape^, arg.copy(), self)

    def shrink(self, arg: List[Int]) raises TensorError -> UOp:
        """Keeps indices `[arg[2d], arg[2d+1])` of each dimension `d`.

        Args:
            arg: The ranges, two entries for each dimension.

        Returns:
            The part of the array inside the ranges.

        Raises:
            TensorError: If `arg` does not have two entries for each dimension,
                or a range ends before it starts or leaves its dimension.
        """
        var n = self.ndim()
        if len(arg) != 2 * n:
            raise TensorError(
                .shape, t"shrink {arg} of a {n}-dimensional array"
            )
        var full = True
        var shape = List[Int](capacity=n)
        for d in range(n):
            var s = graph()[].nodes[self.id].shape[d]
            var lo = arg[2 * d]
            var hi = arg[2 * d + 1]
            if lo < 0 or hi > s or lo > hi:
                raise TensorError(
                    .index, t"shrink {arg} out of bounds for {self.shape()}"
                )
            if lo != 0 or hi != s:
                full = False
            shape.append(hi - lo)
        if full:
            return self
        if case .some(v) = self._const_arg():
            return UOp._const(self.dtype(), v, shape, self.device())
        return UOp._make1(OP_SHRINK, self.dtype(), shape^, arg.copy(), self)

    def flip(self, axes: List[Int]) raises TensorError -> UOp:
        """Reverses each dimension `d` with `axes[d] != 0`.

        Args:
            axes: One flag for each dimension, not a list of dimensions.

        Returns:
            The reversed array.

        Raises:
            TensorError: If `axes` does not have one entry for each dimension.
        """
        var n = self.ndim()
        if len(axes) != n:
            raise TensorError(.shape, t"flip {axes} of a {n}-dimensional array")
        var any = False
        for d in range(n):
            if axes[d] != 0 and graph()[].nodes[self.id].shape[d] > 1:
                any = True
        if not any or Bool(self.const_value()):
            return self
        return UOp._make1(
            OP_FLIP, self.dtype(), self.shape(), axes.copy(), self
        )

    def window(
        self, kernel: List[Int], stride: List[Int], dilation: List[Int]
    ) raises TensorError -> UOp:
        """Slides windows over the last `len(kernel)` dimensions.

        See `View.window()` for the formulas.

        Args:
            kernel: The window size for each of these dimensions.
            stride: The step between windows for each of them.
            dilation: The step between window elements for each of them.

        Returns:
            An array of the leading dimensions, then the window positions,
            then the offsets within a window.

        Raises:
            TensorError: If the three lists differ in length or are longer than
                the shape, an entry is less than 1, or a window is larger than
                its dimension.
        """
        var nk = len(kernel)
        var n = self.ndim()
        if nk > n or len(stride) != nk or len(dilation) != nk:
            raise TensorError(
                .shape, t"window {kernel} of a {n}-dimensional array"
            )
        var shape = List[Int]()
        var mine = self.shape()
        var arg = List[Int]()
        arg.append(nk)
        for i in range(n - nk):
            shape.append(mine[i])
        for j in range(nk):
            if kernel[j] < 1 or stride[j] < 1 or dilation[j] < 1:
                raise TensorError(
                    .value, "window sizes, strides, and dilations must be >= 1"
                )
            var span = dilation[j] * (kernel[j] - 1) + 1
            if span > mine[n - nk + j]:
                raise TensorError(
                    .shape,
                    (
                        t"window of extent {span} over a dimension of size"
                        t" {mine[n - nk + j]}"
                    ),
                )
            shape.append((mine[n - nk + j] - span) // stride[j] + 1)
        for j in range(nk):
            shape.append(kernel[j])
        for j in range(nk):
            arg.append(kernel[j])
        for j in range(nk):
            arg.append(stride[j])
        for j in range(nk):
            arg.append(dilation[j])
        if case .some(v) = self._const_arg():
            return UOp._const(self.dtype(), v, shape, self.device())
        return UOp._make1(OP_WINDOW, self.dtype(), shape^, arg^, self)

    # ---- elementwise

    def cast(self, dt: DT) -> UOp:
        """Converts the elements to `dt`.

        Args:
            dt: The element type of the result. Floats become integers by
                dropping the fraction, and `bool`s by whether they are nonzero.

        Returns:
            The converted array: this one if it has that type already.
        """
        if self.dtype() == dt:
            return self
        if case .some(v) = self._const_arg():
            return UOp._const(
                dt,
                _cast_bits(self.dtype(), dt, v),
                self.shape(),
                self.device(),
            )
        # Convert before a movement that does not drop elements: if the
        # cast is materialized (a contraction operand gemm cannot
        # convert), it is then the size of its source, not of a window
        # or a broadcast. Zeros a pad adds convert to zero either way.
        # Kernels of products read narrow operands as they are
        # (`is_product_operand`): there what is materialized is the
        # padded input below a window, or what is permuted below a reshape,
        # which should be narrow too.
        var op = self.op()
        var stays = (
            (
                op == OP_PAD
                or op == OP_WINDOW
                or op == OP_RESHAPE
                or op == OP_PERMUTE
            )
            and dt == DT.float32
            and self.dtype().is_product_operand()
        )
        if is_movement(op) and op != OP_SHRINK and not stays:
            return UOp._make1(
                op, dt, self.shape(), self.arg(), self.src(0).cast(dt)
            )
        return UOp._make1(OP_CAST, dt, self.shape(), List[Int](), self)

    def alu1(self, op: Int) raises TensorError -> UOp:
        """Applies the unary operation `op` to every element.

        Args:
            op: An `OP_NEG` ... `OP_TRUNC` code. For `OP_CAST` see `cast()`.

        Returns:
            The result, of the same shape and element type.

        Raises:
            TensorError: If the elements are not floats. `OP_NEG` takes integers
                too, but not `bool`s.
        """
        var dt = self.dtype()
        if op != OP_NEG and not dt.is_float():
            raise TensorError(
                .dtype, t"unary op {op} needs a float input, got {dt}"
            )
        if op == OP_NEG and dt.is_bool():
            raise TensorError(.dtype, "cannot negate a bool array")
        if dt.is_int():
            if case .some(b) = self._const_arg():
                return UOp._const(
                    dt, wrap_int(dt, -b), self.shape(), self.device()
                )
        elif case .some(v) = self.const_value():
            var r = v
            match op:
                case == OP_NEG:
                    r = -v
                case == OP_EXP:
                    r = exp(v)
                case == OP_LOG:
                    r = log(v)
                case == OP_SIN:
                    r = sin(v)
                case == OP_SQRT:
                    r = sqrt(v)
                case == OP_RECIP:
                    r = 1.0 / v
                case == OP_TRUNC:
                    r = trunc(v)
                case _:
                    pass
            return self.const_like(r)
        var g = graph()
        if op == OP_NEG and g[].nodes[self.id].op == OP_NEG:
            return self.src(0)
        return UOp._make1(op, dt, self.shape(), List[Int](), self)

    def alu2(self, op: Int, other: UOp) raises TensorError -> UOp:
        """Applies the binary operation `op` elementwise.

        Args:
            op: An `OP_ADD` ... `OP_XOR` code.
            other: The right operand, of the same shape and element type.

        Returns:
            The result; of type `bool` for comparisons.

        Raises:
            TensorError: If the shapes, element types, or devices differ, or the
                operation is not defined for the element type.
        """
        var g = graph()
        var dt = self.dtype()
        if dt != other.dtype():
            raise TensorError(
                .dtype,
                t"binary op on different dtypes {dt} and {other.dtype()}",
            )
        if g[].nodes[self.id].shape != g[].nodes[other.id].shape:
            raise TensorError(
                .shape,
                t"binary op on shapes {self.shape()} and {other.shape()}",
            )
        _ = _common_device(self, other)
        var is_cmp = op == OP_CMPLT or op == OP_CMPNE or op == OP_CMPEQ
        var is_bitwise = op == OP_AND or op == OP_OR or op == OP_XOR
        if is_bitwise and dt.is_float():
            raise TensorError(.dtype, "bitwise op on a float array")
        if dt.is_bool() and not (is_cmp or is_bitwise or op == OP_MAX):
            if op == OP_ADD:
                return self.alu2(OP_OR, other)
            if op == OP_MUL:
                return self.alu2(OP_AND, other)
            raise TensorError(.dtype, t"arithmetic op {op} on a bool array")
        var out_dt = DT.bool if is_cmp else dt

        var cx = self.const_value()
        var cy = other.const_value()
        if dt.is_int():
            if case (.some(a), .some(b)) = (
                self._const_arg(),
                other._const_arg(),
            ):
                if case .some(r) = _fold_ints(dt, op, a, b):
                    return UOp._const(
                        out_dt, r, self.shape(), _common_device(self, other)
                    )
        elif dt.is_float():
            if case (.some(a), .some(b)) = (cx, cy):
                var folded = True
                var r = 0.0
                match op:
                    case == OP_ADD:
                        r = a + b
                    case == OP_SUB:
                        r = a - b
                    case == OP_MUL:
                        r = a * b
                    case == OP_DIV:
                        r = a / b
                    case == OP_MAX:
                        r = max(a, b)
                    case == OP_CMPLT:
                        r = 1.0 if a < b else 0.0
                    case == OP_CMPNE:
                        r = 1.0 if a != b else 0.0
                    case == OP_CMPEQ:
                        r = 1.0 if a == b else 0.0
                    case _:
                        folded = False
                if folded:
                    return UOp.const(
                        out_dt, r, self.shape(), _common_device(self, other)
                    )
        if case .some(b) = cy:
            if b == 0 and (op == OP_ADD or op == OP_SUB):
                return self
            if b == 1 and (op == OP_MUL or op == OP_DIV):
                return self
            if b == 0 and op == OP_MUL:
                return other
        if case .some(a) = cx:
            if a == 0 and op == OP_ADD:
                return other
            if a == 1 and op == OP_MUL:
                return other
            if a == 0 and op == OP_MUL:
                return self
        return UOp._make2(op, out_dt, self.shape(), List[Int](), self, other)

    def where(self, a: UOp, b: UOp) raises TensorError -> UOp:
        """Selects `a` where this (boolean) array is true, else `b`.

        Args:
            a: The values to take where it is true, of this array's shape.
            b: The values to take elsewhere, of the shape and type of `a`.

        Returns:
            The selected values, of the element type of `a`.

        Raises:
            TensorError: If this array is not `bool`, `a` and `b` differ in
                element type, or any two of the three differ in shape or device.
        """
        var g = graph()
        if not self.dtype().is_bool():
            raise TensorError(.dtype, "where condition must be bool")
        if a.dtype() != b.dtype():
            raise TensorError(
                .dtype,
                t"where branches have dtypes {a.dtype()} and {b.dtype()}",
            )
        if (
            g[].nodes[self.id].shape != g[].nodes[a.id].shape
            or g[].nodes[self.id].shape != g[].nodes[b.id].shape
        ):
            raise TensorError(
                .shape,
                t"where on shapes {self.shape()}, {a.shape()}, {b.shape()}",
            )
        _ = _common_device(self, a)
        _ = _common_device(self, b)
        _ = _common_device(a, b)
        if case .some(c) = self.const_value():
            return a if c != 0 else b
        if a == b:
            return a
        return UOp._make3(
            OP_WHERE, a.dtype(), self.shape(), List[Int](), self, a, b
        )

    # ---- gather

    def _before_cast(self) -> UOp:
        """This array without the casts at the bottom of its movements:
        casting the result to this array's type gives this array."""
        var op = self.op()
        if op == OP_CAST:
            return self.src(0)
        if not is_movement(op):
            return self
        var inner = self.src(0)._before_cast()
        if inner.dtype() == self.dtype():
            return self
        return UOp._make1(op, inner.dtype(), self.shape(), self.arg(), inner)

    def gather(self, dim: Int, index: UOp) raises TensorError -> UOp:
        """Reads this array at computed indices along one dimension:
        `out[.., i, ..] = self[.., index[.., i, ..], ..]`.

        Args:
            dim: The dimension the indices are for.
            index: The indices, of an integer type. It has this array's
                shape in every dimension but `dim`.

        Returns:
            An array of the shape of `index`. Realizing it raises an
            error if an index is out of range.

        Raises:
            TensorError: If the shapes do not fit, the indices are not integers,
                or the arrays are on different devices.
        """
        var shape = self.shape()
        var index_shape = index.shape()
        var fits = len(shape) == len(index_shape) and dim < len(shape)
        if fits:
            for d in range(len(shape)):
                if d != dim and shape[d] != index_shape[d]:
                    fits = False
        if not fits:
            raise TensorError(
                .shape,
                (
                    t"gather along dimension {dim} of {shape} by indices of"
                    t" shape {index_shape}"
                ),
            )
        var dt = index.dtype()
        if not dt.is_int():
            raise TensorError(.dtype, t"gather needs integer indices, got {dt}")
        _ = _common_device(self, index)
        # A cast is done on what is read, not on all there is to read.
        var stored = self._before_cast()
        if stored.dtype() != self.dtype():
            return stored.gather(dim, index).cast(self.dtype())
        return UOp._make2(
            OP_GATHER,
            self.dtype(),
            index_shape^,
            [dim],
            self,
            index._as_index(),
        )

    def _as_index(self) -> UOp:
        """These integers in a type the executor reads indices in."""
        var dt = self.dtype()
        if dt == DT.int32 or dt == DT.int64:
            return self
        if dt == DT.uint32 or dt == DT.uint64:
            return self.cast(DT.int64)
        return self.cast(DT.int32)

    def scatter_add(
        self, dim: Int, index: UOp, size: Int
    ) raises TensorError -> UOp:
        """Adds this array's elements into zeros at computed indices along
        one dimension: `out[.., index[.., i, ..], ..] += self[.., i, ..]`.
        It is what `gradient` needs for `gather`, whose gradient it has.

        Args:
            dim: The dimension the indices are for.
            index: The indices, of an integer type and this array's shape.
            size: The size of the result in dimension `dim`.

        Returns:
            An array of this one's type and, but for `dim`, its shape.
            16-bit floats are added up in `float32`. Realizing it raises
            an error if an index is out of range.

        Raises:
            TensorError: If the shapes differ, the indices are not integers,
                this array is boolean, or the two are on different devices.
        """
        var shape = self.shape()
        if shape != index.shape() or dim >= len(shape):
            raise TensorError(
                .shape,
                (
                    t"scatter along dimension {dim} of {shape} by indices of"
                    t" shape {index.shape()}"
                ),
            )
        var dt = self.dtype()
        if not index.dtype().is_int():
            raise TensorError(
                .dtype, t"scatter needs integer indices, got {index.dtype()}"
            )
        if dt.is_bool():
            raise TensorError(.dtype, "scatter_add of a bool array")
        var device = _common_device(self, index)
        var empty = self.size() == 0
        shape[dim] = size
        if empty:
            return UOp.const(dt, 0.0, shape, device)
        if dt.is_half():
            return self.cast(DT.float32).scatter_add(dim, index, size).cast(dt)
        return UOp._make2(
            OP_SCATTER_ADD, dt, shape^, [dim, size], self, index._as_index()
        )

    # ---- reduce

    def reduce(self, rop: Int, axes: List[Int]) raises TensorError -> UOp:
        """Reduces over `axes`, keeping them as size-1 dimensions.

        Args:
            rop: `REDUCE_SUM` or `REDUCE_MAX`.
            axes: The distinct dimensions to reduce, in increasing order.

        Returns:
            The reduced array, of the same element type. 16-bit floats are
            added up in `float32`.

        Raises:
            TensorError: If an axis is out of range, or a dimension to reduce is
                empty.
        """
        if rop == REDUCE_SUM and self.dtype().is_half():
            return self.cast(DT.float32).reduce(rop, axes).cast(self.dtype())
        var n = self.ndim()
        var shape = self.shape()
        var kept = List[Int]()
        var count = 1
        for a in axes:
            if a < 0 or a >= n:
                raise TensorError(
                    .index, t"reduce axis {a} out of range for {shape}"
                )
            if shape[a] != 1:
                kept.append(a)
                count *= shape[a]
                shape[a] = 1
        if len(kept) == 0:
            return self
        if count == 0:
            raise TensorError(.shape, "reduce over an empty dimension")
        if self.dtype().is_int():
            if case .some(b) = self._const_arg():
                return UOp._const(
                    self.dtype(),
                    wrap_int(self.dtype(), b * count) if rop
                    == REDUCE_SUM else b,
                    shape,
                    self.device(),
                )
        elif case .some(var v) = self.const_value():
            if rop == REDUCE_SUM:
                v *= Float64(count)
            return UOp.const(self.dtype(), v, shape, self.device())
        var arg = List[Int](capacity=1 + len(kept))
        arg.append(rop)
        for a in kept:
            arg.append(a)
        return UOp._make1(OP_REDUCE, self.dtype(), shape^, arg^, self)

    # ---- other

    def contiguous(self) -> UOp:
        """Marks the array to be materialized in its own memory.

        Returns:
            A new node every time, unless this already is a buffer or the
            result of `contiguous()`: then it is this node.
        """
        var op = self.op()
        if op == OP_BUFFER or op == OP_CONTIGUOUS:
            return self
        return self.fresh()

    def fresh(self) -> UOp:
        """Creates a node with this node's value and memory of its own.

        Returns:
            A node that no other handle refers to: a copy, when realized.
        """
        return UOp._make1(
            OP_CONTIGUOUS, self.dtype(), self.shape(), List[Int](), self
        )

    def to(self, device: Device) -> UOp:
        """Returns this array on `device`.

        Args:
            device: Where the result is to be.

        Returns:
            This array if it is there, or constants made there, or a copy,
            which is made when realized. Anything is on `ANY` already, and
            what is on `ANY` is on the CPU too.
        """
        var here = self.device()
        if here == device or device == Device.ANY:
            return self
        if here == Device.ANY:
            if device == Device.CPU:
                return self
            if case .some(v) = self._const_arg():
                return UOp._const(self.dtype(), v, self.shape(), device)
        # The source is computed where it is, in order, and only then
        # copied: no kernel then reads one device and writes another.
        return UOp._make1(
            OP_COPY,
            self.dtype(),
            self.shape(),
            [device.code],
            self.contiguous(),
        )

    def as_conv(self, x: UOp, w: UOp, arg: List[Int]) -> UOp:
        """Records that this node is the convolution of `x` by `w`.

        Args:
            x: The input, before padding.
            w: The weight.
            arg: The groups, stride, dilation, and padding.

        Returns:
            A node with this node's value that `gradient` differentiates
            as a convolution.
        """
        return UOp._make3(
            OP_CONV, self.dtype(), self.shape(), arg.copy(), self, x, w
        )

    def as_gelu(self, x: UOp) -> UOp:
        """Records that this node is `gelu` of `x`.

        Args:
            x: The input. This node must be computed from it.

        Returns:
            A node with this node's value that `gradient` differentiates
            by `gelu`'s own rule.
        """
        if self.op() == OP_CONST:
            return self
        return UOp._make2(
            OP_GELU, self.dtype(), self.shape(), List[Int](), self, x
        )

    def as_max_pool(self, x: UOp, kernel: Int, stride: Int) -> UOp:
        """Records that this node is the maximum over windows of `x`.

        Args:
            x: The input. This node must be computed from it.
            kernel: The size of a window in each of the last two dimensions.
            stride: The step between windows.

        Returns:
            A node with this node's value that `gradient` differentiates
            by a rule of its own.
        """
        return UOp._make2(
            OP_MAX_POOL, self.dtype(), self.shape(), [kernel, stride], self, x
        )

    def round_grad(self, dt: DT) -> UOp:
        """Has `gradient` round this node's gradient.

        Args:
            dt: The type to round to. The gradient is converted back.

        Returns:
            A node with this node's value.
        """
        if self.op() == OP_CONST:
            return self
        return UOp._make2(
            OP_ROUND_GRAD, self.dtype(), self.shape(), [dt.code], self, self
        )

    def detach(self) -> UOp:
        """Stops `gradient` at this node.

        Returns:
            A node with the same values, which `gradient` treats as a
            constant.
        """
        var op = self.op()
        if op == OP_BUFFER or op == OP_DETACH or op == OP_CONST:
            return self
        return UOp._make1(
            OP_DETACH, self.dtype(), self.shape(), List[Int](), self
        )
