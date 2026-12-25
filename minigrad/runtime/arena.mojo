"""Where in a range of addresses each block of GPU memory goes
(`minigrad.runtime.arena`).

The range is much larger than the memory. `Cuda` puts memory behind it a
page at a time, where blocks are, and can move a page that no block touches
to where one is missing. So free space in many small pieces does not stop a
large block from being made of it.

This module only keeps the books, and needs no GPU.
"""

comptime BLOCK_ALIGNMENT = 512
"""Blocks start at a multiple of this, and take a multiple of it."""


@fieldwise_init
struct _Space(Copyable):
    """Addresses that no block uses."""

    var start: Int
    var size: Int


def _whole(size: Int) -> Int:
    """The bytes a block of `size` takes."""
    return (size + BLOCK_ALIGNMENT - 1) // BLOCK_ALIGNMENT * BLOCK_ALIGNMENT


struct Arena(Movable):
    """A range of addresses, from 0, divided into blocks and free space."""

    var spaces: List[_Space]
    """The free space, by address. No two are adjacent."""
    var page: Int
    """The bytes in a page."""
    var pages: List[UInt64]
    """For each page, the driver's handle for the memory behind it, or 0.
    Pages past the end have none."""

    def __init__(out self, size: Int, page: Int):
        """Makes a range without blocks or memory.

        Args:
            size: The bytes in the range, a multiple of `page`.
            page: The bytes in a page.
        """
        self.spaces = [_Space(0, size)]
        self.page = page
        self.pages = List[UInt64]()

    def take(mut self, size: Int) -> Optional[Int]:
        """Makes a block at the lowest address where there is space. That
        keeps the others free for large blocks.

        Args:
            size: The bytes it needs, more than 0.

        Returns:
            Its address, or `None` if no free space is large enough.
        """
        var whole = _whole(size)
        for i in range(len(self.spaces)):
            if self.spaces[i].size < whole:
                continue
            var start = self.spaces[i].start
            if self.spaces[i].size == whole:
                _ = self.spaces.pop(i)
            else:
                self.spaces[i].start += whole
                self.spaces[i].size -= whole
            while len(self.pages) * self.page < start + whole:
                self.pages.append(0)
            return start
        return None

    def give(mut self, start: Int, size: Int):
        """Frees a block, joining it with the free space around it.

        Args:
            start: The address `take` returned.
            size: The size it was given.
        """
        var whole = _whole(size)
        # The first space after the block.
        var low = 0
        var high = len(self.spaces)
        while low < high:
            var middle = (low + high) // 2
            if self.spaces[middle].start < start:
                low = middle + 1
            else:
                high = middle
        var joins_next = (
            low < len(self.spaces) and self.spaces[low].start == start + whole
        )
        var joins_last = (
            low > 0
            and self.spaces[low - 1].start + self.spaces[low - 1].size == start
        )
        if joins_last:
            self.spaces[low - 1].size += whole
            if joins_next:
                self.spaces[low - 1].size += self.spaces[low].size
                _ = self.spaces.pop(low)
        elif joins_next:
            self.spaces[low].start = start
            self.spaces[low].size += whole
        else:
            self.spaces.insert(low, _Space(start, whole))

    def missing(self, start: Int, size: Int) -> List[Int]:
        """The pages a block touches that have no memory.

        Args:
            start: The address `take` returned.
            size: The size it was given.

        Returns:
            Their numbers, in order.
        """
        var found = List[Int]()
        for i in range(start // self.page, (start + size - 1) // self.page + 1):
            if self.pages[i] == 0:
                found.append(i)
        return found^

    def idle(self, most: Int) -> List[Int]:
        """Pages that have memory and that no block touches.

        Args:
            most: How many to return at most.

        Returns:
            Their numbers, those at the highest addresses first, as blocks
            go to the lowest.
        """
        var found = List[Int]()
        for i in range(len(self.spaces) - 1, -1, -1):
            ref space = self.spaces[i]
            var first = (space.start + self.page - 1) // self.page
            var end = min(
                (space.start + space.size) // self.page, len(self.pages)
            )
            for p in range(end - 1, first - 1, -1):
                if len(found) == most:
                    return found^
                if self.pages[p] != 0:
                    found.append(p)
        return found^
