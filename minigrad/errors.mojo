"""What minigrad raises (`minigrad.errors`): `TensorError`, with its kind, and
`JsonError`, from the JSON reader.

```mojo
from minigrad import Tensor, TensorError

def scores(x: Tensor, w: Tensor) raises TensorError -> Tensor:
    try:
        return x @ w
    except e:
        if e.kind == .shape:
            return x @ w.transpose()
        raise e^
```
"""

from std.io import IOError
from std.reflection import reflect


enum TensorErrorKind(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """Tells what went wrong, for a caller that handles some failures.

    The enum is open: later releases can add kinds, so a `match` over it needs a
    `case _` arm.
    """

    case shape
    """Shapes do not fit: of operands, of a new shape, or of a list."""
    case index
    """An index, an axis, or a position is out of range."""
    case dtype
    """An operation does not take the element type, or operands' differ."""
    case device
    """Tensors are on different devices or the wrong one, or there is no
    usable GPU."""
    case value
    """An argument is outside the values it can have."""
    case state
    """The tensor, or a capture, is not in the state the call needs: it is not
    realized, it shares its memory, or it has no gradient."""
    case lost
    """A value was dropped when computing failed earlier."""
    case memory
    """There is not enough GPU memory."""
    case driver
    """A call of the GPU's driver failed."""
    case numeric
    """A matrix is singular or not positive definite, an eigensolver did not
    converge, or a result is not finite."""
    case file
    """A file cannot be read or written."""
    case format
    """A file does not hold what it should."""
    case external
    """The caller's own code raised an error, in a step of `MiniJit`."""

    comptime _enum_is_exhaustive = False


struct TensorError(Copyable, Writable):
    """The failure of an operation on tensors, or of reading them."""

    var kind: TensorErrorKind
    """What went wrong."""
    var message: String
    """The description, with the shapes or values."""

    def __init__(out self, kind: TensorErrorKind, message: Some[Writable]):
        """Describes a failure.

        Args:
            kind: What went wrong.
            message: The description.
        """
        self.kind = kind
        self.message = String(message)

    @implicit
    def __init__(out self, error: IOError):
        """Converts the failure of a file operation: of kind `file`.

        Args:
            error: The failure.
        """
        self.kind = .file
        self.message = String(error)

    @implicit
    def __init__(out self, error: JsonError):
        """Converts the failure to read JSON: of kind `format`.

        Args:
            error: The failure.
        """
        self.kind = .format
        self.message = String(error)

    def write_to(self, mut writer: Some[Writer]):
        """Writes the description, without the kind.

        Args:
            writer: Where to write.
        """
        writer.write(self.message)


struct JsonError(Copyable, Writable):
    """A text that is not the JSON the reader expected."""

    var message: String
    """What is wrong."""
    var position: Int
    """The index of the byte where reading stopped."""

    def __init__(out self, message: Some[Writable], position: Int):
        """Describes a failure.

        Args:
            message: What is wrong.
            position: The index of the byte where reading stopped.
        """
        self.message = String(message)
        self.position = position

    def write_to(self, mut writer: Some[Writer]):
        """Writes the description and the position.

        Args:
            writer: Where to write.
        """
        writer.write(t"JSON: {self.message} at byte {self.position}")


def _from_caller[
    E: Deinitable & Movable & Writable, //
](var error: E) -> TensorError:
    """What the caller's function raised: itself if it is a `TensorError`, and
    otherwise its description, of kind `external`."""
    comptime if reflect[E].name() == reflect[TensorError].name():
        return rebind_var[TensorError](error^)
    else:
        return TensorError(.external, error)
