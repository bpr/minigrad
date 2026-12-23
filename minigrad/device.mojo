"""Where a tensor's memory is (`minigrad.device`)."""


struct Device(Equatable, Hashable, ImplicitlyCopyable, Writable):
    """A place tensors live and kernels run."""

    var code: Int
    """The device's index; see the `comptime` members."""

    comptime ANY = Device(-1)
    """Constants, and what is computed from constants alone: they combine
    with tensors on any device. Realized, they are on the CPU."""
    comptime CPU = Device(0)
    comptime CUDA = Device(1)
    """The first NVIDIA GPU."""

    def __init__(out self, code: Int):
        self.code = code

    @staticmethod
    def named(name: String) raises -> Device:
        """The device called `name`, "CPU" or "CUDA", in any case.

        Raises:
            If there is no such device.
        """
        var upper = name.upper()
        if upper == "CPU":
            return Device.CPU
        if upper == "CUDA":
            return Device.CUDA
        raise Error(t"unknown device '{name}': use \"CPU\" or \"CUDA\"")

    def __eq__(self, other: Self) -> Bool:
        return self.code == other.code

    def __ne__(self, other: Self) -> Bool:
        return self.code != other.code

    def or_cpu(self) -> Device:
        """This device, or the CPU for `ANY`."""
        return Device.CPU if self == Device.ANY else self

    def write_to(self, mut writer: Some[Writer]):
        writer.write("CUDA" if self == Device.CUDA else "CPU")
