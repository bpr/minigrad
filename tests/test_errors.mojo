"""Tests `TensorError`: its text, and the errors that convert to it."""

from std.testing import TestSuite, assert_equal, assert_raises

from minigrad import JsonError, TensorError
from minigrad.json import JsonCursor


def _number() raises JsonError -> Int:
    """Reads a number from JSON that has none."""
    var text: StaticString = "true"
    var cursor = JsonCursor(List[UInt8](text.as_bytes()))
    return cursor.int()


def _bad_json() raises TensorError:
    _ = _number()


def _from_file() raises TensorError:
    with open("no/such/file", "r") as f:
        _ = f.read()


def test_text() raises:
    """An error prints its message, without the kind."""
    assert_equal(String(TensorError(.shape, t"{2} by {3}")), "2 by 3")


def test_from_json() raises:
    """JSON that cannot be read is a `JsonError`, and in a function that
    raises `TensorError`, of kind `format`."""
    with assert_raises[JsonError]():
        _ = _number()
    with assert_raises(check=lambda (e: TensorError): e.kind == .format):
        _bad_json()


def test_from_file() raises:
    """A file that cannot be opened is of kind `file`."""
    with assert_raises(check=lambda (e: TensorError): e.kind == .file):
        _from_file()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
