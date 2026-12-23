"""A machine without a GPU: the CPU works, and asking for the GPU says
what is missing. The driver is told to hide the GPU, so this file must not
share a process with tests that use it."""

from std.os import setenv
from std.testing import TestSuite, assert_equal, assert_true

from minigrad.device import Device
from minigrad.tensor import Tensor
from helpers import assert_close


def test_no_gpu() raises:
    assert_true(setenv("CUDA_VISIBLE_DEVICES", "-1"))
    var x = Tensor.from_list([1.0, 2.0, 3.0], [3])
    assert_close(x.to(Device.CPU) * 2.0, [2.0, 4.0, 6.0])
    for _ in range(2):  # the second time from the remembered error
        var message = String("")
        try:
            _ = x.to(Device.CUDA)
        except e:
            message = String(e)
        assert_true("no NVIDIA" in message, message)
    assert_close(x + 1.0, [2.0, 3.0, 4.0])


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
