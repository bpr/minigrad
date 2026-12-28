"""Element data types (`minigrad.dtype`).

`DT` is a small integer code naming one of the element types a tensor can
hold. The codes are ordered by promotion priority, as tinygrad's dtypes
are, so `promote` is a lattice join computed from a table.
"""

from minigrad.errors import TensorError


struct DT(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """An element data type."""

    var code: Int
    """The type's index; see the `comptime` members."""

    comptime bool = DT(0)
    """Truth values, of a byte each."""
    comptime int8 = DT(1)
    """Signed 8-bit integers."""
    comptime uint8 = DT(2)
    """Unsigned 8-bit integers."""
    comptime int16 = DT(3)
    """Signed 16-bit integers."""
    comptime uint16 = DT(4)
    """Unsigned 16-bit integers."""
    comptime int32 = DT(5)
    """Signed 32-bit integers."""
    comptime uint32 = DT(6)
    """Unsigned 32-bit integers."""
    comptime int64 = DT(7)
    """Signed 64-bit integers."""
    comptime uint64 = DT(8)
    """Unsigned 64-bit integers."""
    comptime float16 = DT(9)
    """IEEE half-precision floats: 5 bits of exponent, 10 of fraction."""
    comptime bfloat16 = DT(10)
    """16-bit floats with the exponent range of `float32`: 8 bits of exponent, 7
    of fraction."""
    comptime float32 = DT(11)
    """IEEE single-precision floats."""
    comptime float64 = DT(12)
    """IEEE double-precision floats."""

    comptime COUNT = 13
    """The number of data types."""

    comptime default_float = DT(11)
    """The type of a float literal: `float32`."""
    comptime default_int = DT(5)
    """The type of an integer literal: `int32`."""

    def __init__(out self, code: Int):
        """Creates a type from its index.

        Args:
            code: The index, from 0 to `COUNT - 1`.
        """
        self.code = code

    def __eq__(self, other: Self) -> Bool:
        """Compares for equality.

        Args:
            other: The type to compare with.

        Returns:
            True if both are the same type.
        """
        return self.code == other.code

    def __ne__(self, other: Self) -> Bool:
        """Compares for inequality.

        Args:
            other: The type to compare with.

        Returns:
            True if the two are different types.
        """
        return self.code != other.code

    def itemsize(self) -> Int:
        """Returns the size of one element in bytes.

        Returns:
            1, 2, 4, or 8.
        """
        if self.code <= 2:
            return 1
        if self.code <= 4 or self.code == 9 or self.code == 10:
            return 2
        if self.code <= 6 or self.code == 11:
            return 4
        return 8

    def is_float(self) -> Bool:
        """Returns whether this is a floating-point type.

        Returns:
            True for the 16-bit floats, `float32`, and `float64`.
        """
        return self.code >= 9

    def is_half(self) -> Bool:
        """Returns whether this is a 16-bit float.

        Elementwise operations on them round each result to 16 bits; sums and
        matrix products are added up in `float32`.

        Returns:
            True for `float16` and `bfloat16`.
        """
        return self.code == 9 or self.code == 10

    def is_product_operand(self) -> Bool:
        """Returns whether products in `float32` can read operands stored in
        this type.

        It is narrower, and the kernels of matrix products and convolutions
        convert it as they read.

        Returns:
            True for `float16`, `bfloat16`, and `int8`.
        """
        return self.is_half() or self == DT.int8

    def is_bool(self) -> Bool:
        """Returns whether this is `bool`.

        Returns:
            True for `bool` only, which is not an integer type.
        """
        return self.code == 0

    def is_int(self) -> Bool:
        """Returns whether this is an integer type, signed or unsigned.

        Returns:
            True for the integers of 8 to 64 bits, not for `bool`.
        """
        return self.code >= 1 and self.code <= 8

    def is_unsigned(self) -> Bool:
        """Returns whether this is an unsigned integer type.

        Returns:
            True for `uint8`, `uint16`, `uint32`, and `uint64`.
        """
        return (
            self.code == 2
            or self.code == 4
            or self.code == 6
            or (self.code == 8)
        )

    def name(self) -> String:
        """Returns the type's name.

        Returns:
            The name of its `comptime` member, such as "float32". Except for
            `bfloat16`, it is also NumPy's.
        """
        match self.code:
            case 0:
                return "bool"
            case 1:
                return "int8"
            case 2:
                return "uint8"
            case 3:
                return "int16"
            case 4:
                return "uint16"
            case 5:
                return "int32"
            case 6:
                return "uint32"
            case 7:
                return "int64"
            case 8:
                return "uint64"
            case 9:
                return "float16"
            case 10:
                return "bfloat16"
            case 11:
                return "float32"
            case _:
                return "float64"

    def write_to(self, mut writer: Some[Writer]):
        """Writes the type's name.

        Args:
            writer: Where to write.
        """
        writer.write(self.name())

    def write_repr_to(self, mut writer: Some[Writer]):
        """Writes the type as an expression, such as `DT.float32`.

        Args:
            writer: Where to write.
        """
        writer.write(t"DT.{self.name()}")


def parse_dtype(name: String) raises TensorError -> DT:
    """Returns the type of a name.

    Args:
        name: The name, such as "float32" or "bfloat16", in lower case.

    Returns:
        The type whose `name()` it is.

    Raises:
        TensorError: If there is no such type.
    """
    for c in range(DT.COUNT):
        if DT(c).name() == name:
            return DT(c)
    raise TensorError(.dtype, t"unknown element type '{name}'")


def promote(a: DT, b: DT) -> DT:
    """Returns the smallest type both `a` and `b` convert to without loss of
    kind.

    This is tinygrad's `least_upper_dtype` on its promotion lattice: a signed
    and an unsigned integer of the same width join at the next signed width,
    `int64` and `uint64` join at `float32`, `float16` and `bfloat16` join at
    `float32`, and any float absorbs any integer.

    Args:
        a: A data type.
        b: A data type.

    Returns:
        The join of `a` and `b`.
    """
    if a == b:
        return a
    if a.is_half() and b.is_half():
        return DT.float32  # neither holds the other's values
    if a.is_float() or b.is_float():
        return DT(max(a.code, b.code))
    if a.is_bool():
        return b
    if b.is_bool():
        return a
    # Both are integers of different types.
    if a.is_unsigned() == b.is_unsigned():
        return DT(max(a.code, b.code))
    var s = b if a.is_unsigned() else a
    var u = a if a.is_unsigned() else b
    if s.itemsize() > u.itemsize():
        return s
    # The unsigned type is at least as wide: the next signed width.
    match u:
        case DT.uint8:
            return DT.int16
        case DT.uint16:
            return DT.int32
        case DT.uint32:
            return DT.int64
        case _:
            return DT.float32


def sum_acc_dtype(dt: DT) -> DT:
    """Returns the type a sum of `dt` elements accumulates in.

    As in tinygrad: `bool` and narrow integers widen to at least 32 bits,
    keeping their signedness, and 16-bit floats to `float32`; other types are
    unchanged.

    Args:
        dt: The element type being summed.

    Returns:
        The accumulator type.
    """
    if dt.is_bool():
        return DT.int32
    if dt.is_int() and dt.itemsize() < 4:
        return DT.uint32 if dt.is_unsigned() else DT.int32
    if dt.is_half():
        return DT.float32
    return dt
