"""Where blocks of GPU memory go, checked against a list of them."""

from std.testing import TestSuite, assert_equal, assert_false, assert_true

from minigrad.runtime.arena import Arena, BLOCK_ALIGNMENT

comptime PAGE = 8 * BLOCK_ALIGNMENT
comptime SIZE = 64 * PAGE


struct Random:
    """Numbers that are the same every time."""

    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def below(mut self, n: Int) -> Int:
        self.state = self.state * 6364136223846793005 + 1442695040888963407
        return Int((self.state >> 33) % UInt64(n))


def _take(mut arena: Arena, size: Int) raises -> Int:
    """The address of a block for which there must be space."""
    guard case .some(address) = arena.take(size) else:
        raise Error(t"no space for {size} bytes")
    return address


def test_first_fit() raises:
    var arena = Arena(SIZE, PAGE)
    var a = _take(arena, 3 * PAGE)
    var b = _take(arena, PAGE)
    var c = _take(arena, 1)
    assert_equal(a, 0)
    assert_equal(b, 3 * PAGE)
    assert_equal(c, 4 * PAGE)
    arena.give(a, 3 * PAGE)
    # Too large for the hole, then not.
    assert_equal(_take(arena, 4 * PAGE), 4 * PAGE + BLOCK_ALIGNMENT)
    assert_equal(_take(arena, 2 * PAGE), 0)
    assert_equal(_take(arena, PAGE), 2 * PAGE)


def test_full() raises:
    var arena = Arena(SIZE, PAGE)
    assert_false(arena.take(SIZE + 1))
    assert_equal(_take(arena, SIZE), 0)
    assert_equal(len(arena.spaces), 0)
    assert_false(arena.take(1))
    arena.give(0, SIZE)
    assert_equal(_take(arena, SIZE), 0)


def test_random_blocks() raises:
    var random = Random(7)
    var arena = Arena(SIZE, PAGE)
    var starts = List[Int]()
    var sizes = List[Int]()
    var failed = 0
    for step in range(4000):
        if len(starts) > 0 and random.below(100) < 45:
            var i = random.below(len(starts))
            arena.give(starts[i], sizes[i])
            _ = starts.pop(i)
            _ = sizes.pop(i)
        else:
            var size = 1 + random.below(
                4 * PAGE if random.below(4) == 0 else PAGE // 2
            )
            if case .some(start) = arena.take(size):
                starts.append(start)
                sizes.append(size)
                # As `Cuda` does, but some memory goes elsewhere.
                for page in arena.missing(start, size):
                    arena.pages[page] = 1
            else:
                failed += 1
        if step % 16 != 0:
            continue
        _check_books(arena, starts, sizes)
    assert_true(failed > 0, "the range never filled up")
    while len(starts) > 0:
        arena.give(starts.pop(), sizes.pop())
    assert_equal(len(arena.spaces), 1)
    assert_equal(arena.spaces[0].size, SIZE)
    assert_equal(len(arena.idle(1000)), len(arena.pages))


def _check_books(arena: Arena, starts: List[Int], sizes: List[Int]) raises:
    """Every address is in one block or in one space, and a page is idle if
    no block touches it."""
    var used = List[Int](length=SIZE // BLOCK_ALIGNMENT, fill=0)
    for i in range(len(starts)):
        var end = starts[i] + sizes[i]
        for at in range(starts[i], end, BLOCK_ALIGNMENT):
            used[at // BLOCK_ALIGNMENT] += 1
    var last = -1
    for i in range(len(arena.spaces)):
        ref space = arena.spaces[i]
        assert_true(space.start > last, "spaces out of order, or not joined")
        last = space.start + space.size
        for at in range(space.start, last, BLOCK_ALIGNMENT):
            used[at // BLOCK_ALIGNMENT] += 1
    for count in used:
        assert_equal(count, 1)
    var idle = List[Int]()
    for page in range(len(arena.pages) - 1, -1, -1):
        var touched = arena.pages[page] == 0
        for i in range(len(starts)):
            if (
                starts[i] < (page + 1) * PAGE
                and starts[i] + sizes[i] > page * PAGE
            ):
                touched = True
        if not touched:
            idle.append(page)
    assert_equal(arena.idle(1000), idle)
    assert_equal(len(arena.idle(2)), min(2, len(idle)))


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
