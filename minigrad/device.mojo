"""Where a tensor's memory is (`minigrad.device`)."""

from minigrad.errors import TensorError


struct Device(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """A place tensors live and kernels run."""

    var code: Int
    """The device's index; see the `comptime` members."""

    comptime ANY = Device(-1)
    """Constants, and what is computed from constants alone: they combine
    with tensors on any device. Realized, they are on the CPU."""
    comptime CPU = Device(0)
    """The host, where tensors are made."""
    comptime CUDA = Device(1)
    """The first NVIDIA GPU."""

    def __init__(out self, code: Int):
        """Creates a device from its index.

        Args:
            code: The index: that of `ANY`, `CPU`, or `CUDA`.
        """
        self.code = code

    @staticmethod
    def named(name: String) raises TensorError -> Device:
        """Returns the device of a name.

        Args:
            name: "CPU" or "CUDA", in any case.

        Returns:
            The device. Whether this machine has it is not checked.

        Raises:
            TensorError: If there is no such device.
        """
        match name.upper():
            case "CPU":
                return Device.CPU
            case "CUDA":
                return Device.CUDA
            case _:
                raise TensorError(
                    .device, t"unknown device '{name}': use \"CPU\" or \"CUDA\""
                )

    def __eq__(self, other: Self) -> Bool:
        """Compares for equality.

        Args:
            other: The device to compare with.

        Returns:
            True if both are the same device. `ANY` equals only itself.
        """
        return self.code == other.code

    def __ne__(self, other: Self) -> Bool:
        """Compares for inequality.

        Args:
            other: The device to compare with.

        Returns:
            True if the two are different devices. `ANY` differs from all
            others.
        """
        return self.code != other.code

    def or_cpu(self) -> Device:
        """Returns this device, or the CPU for `ANY`.

        Returns:
            The device a tensor is on once it is realized.
        """
        return Device.CPU if self == Device.ANY else self

    def write_to(self, mut writer: Some[Writer]):
        """Writes the device's name, which for `ANY` is that of the CPU.

        Args:
            writer: Where to write.
        """
        writer.write("CUDA" if self == Device.CUDA else "CPU")
