"""A minimal JSON reader (`minigrad.json`).

Enough JSON for the files minigrad reads: safetensors headers and BPE
vocabularies. `JsonCursor` walks a byte buffer; callers ask for the value
they expect (`string()`, `int()`, `expect("{")`) or skip one
(`skip_value()`). There is no document tree.
"""

from minigrad.errors import JsonError


struct JsonCursor(Movable):
    """A position in a JSON text."""

    var data: List[UInt8]
    """The bytes of the text."""
    var pos: Int
    """The index in `data` of the next byte to read."""

    def __init__(out self, var data: List[UInt8]):
        """Starts at the beginning of a text.

        Args:
            data: The bytes of the text.
        """
        self.data = data^
        self.pos = 0

    def _fail(self, what: String) raises JsonError:
        raise JsonError(what, self.pos)

    def ws(mut self):
        """Skips whitespace."""
        while self.pos < len(self.data):
            var c = self.data[self.pos]
            if c == 32 or c == 9 or c == 10 or c == 13:
                self.pos += 1
            else:
                return

    def peek(mut self) -> UInt8:
        """Skips whitespace and returns the next byte, without consuming it.

        Returns:
            The byte, or 0 at the end of the text.
        """
        self.ws()
        if self.pos < len(self.data):
            return self.data[self.pos]
        return 0

    def accept(mut self, c: StaticString) -> Bool:
        """Consumes the one-byte token `c` if it comes next.

        Args:
            c: The token, of one byte.

        Returns:
            Whether it came next, after any whitespace.
        """
        if self.peek() == c.as_bytes()[0]:
            self.pos += 1
            return True
        return False

    def expect(mut self, c: StaticString) raises JsonError:
        """Consumes the one-byte token `c`, which must come next.

        Args:
            c: The token, of one byte.

        Raises:
            JsonError: If something else comes next, or the text ends.
        """
        if not self.accept(c):
            self._fail(String(t"expected '{c}'"))

    def string(mut self) raises JsonError -> String:
        """Reads a string, decoding escapes into UTF-8.

        Returns:
            The string, without its quotes.

        Raises:
            JsonError: If no string comes next, the text ends inside it, or a
                Unicode escape in it does not have four hexadecimal digits, or
                is half of a surrogate pair without the other.
        """
        self.expect('"')
        var out = List[UInt8]()
        while True:
            if self.pos >= len(self.data):
                self._fail("unterminated string")
            var c = self.data[self.pos]
            self.pos += 1
            if c == 34:  # "
                break
            if c != 92:  # not a backslash
                out.append(c)
                continue
            if self.pos >= len(self.data):
                self._fail("unterminated escape")
            var e = self.data[self.pos]
            self.pos += 1
            match e:
                case 117:  # u
                    var cp = self._hex4()
                    if cp >= 0xD800 and cp < 0xDC00:
                        # The first of a surrogate pair: `\u` and the second
                        # must follow.
                        if (
                            self.pos + 1 >= len(self.data)
                            or self.data[self.pos] != 92
                            or self.data[self.pos + 1] != 117
                        ):
                            self._fail("lone surrogate")
                        self.pos += 2
                        var lo = self._hex4()
                        if lo < 0xDC00 or lo > 0xDFFF:
                            self._fail("lone surrogate")
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                    elif cp >= 0xDC00 and cp <= 0xDFFF:
                        self._fail("lone surrogate")
                    _append_utf8(out, cp)
                case 110:  # n
                    out.append(10)
                case 116:  # t
                    out.append(9)
                case 114:  # r
                    out.append(13)
                case 98:  # b
                    out.append(8)
                case 102:  # f
                    out.append(12)
                case _:  # \" \\ \/
                    out.append(e)
        return String(unsafe_from_utf8=Span(out))

    def _hex4(mut self) raises JsonError -> Int:
        if self.pos + 4 > len(self.data):
            self._fail("truncated \\u escape")
        var v = 0
        for _ in range(4):
            var c = Int(self.data[self.pos])
            self.pos += 1
            var d: Int
            if c >= 48 and c <= 57:
                d = c - 48
            elif c >= 97 and c <= 102:
                d = c - 87
            elif c >= 65 and c <= 70:
                d = c - 55
            else:
                d = 0
                self._fail("bad hex digit")
            v = v * 16 + d
        return v

    def int(mut self) raises JsonError -> Int:
        """Reads an integer.

        Returns:
            The value. A fraction or an exponent is left unread.

        Raises:
            JsonError: If no integer comes next, or its magnitude does not fit
                in an `Int`.
        """
        self.ws()
        var neg = False
        if self.pos < len(self.data) and self.data[self.pos] == 45:
            neg = True
            self.pos += 1
        var start = self.pos
        var v = 0
        while self.pos < len(self.data):
            var c = Int(self.data[self.pos])
            if c < 48 or c > 57:
                break
            if v > (Int.max - (c - 48)) // 10:
                self._fail("integer too large")
            v = v * 10 + (c - 48)
            self.pos += 1
        if self.pos == start:
            self._fail("expected an integer")
        return -v if neg else v

    def int_list(mut self) raises JsonError -> List[Int]:
        """Reads an array of integers.

        Returns:
            The integers, in order.

        Raises:
            JsonError: If something else comes next, or the text ends inside it.
        """
        var out = List[Int]()
        self.expect("[")
        if self.accept("]"):
            return out^
        while True:
            out.append(self.int())
            if self.accept("]"):
                return out^
            self.expect(",")

    def skip_value(mut self) raises JsonError:
        """Skips one value of any kind.

        Numbers and names (`true`, `null`) are not checked.

        Raises:
            JsonError: If no value comes next, or a string, an array, or an
                object is malformed.
        """
        var c = self.peek()
        if c == 34:
            _ = self.string()
        elif c == 123 or c == 91:  # { [
            var close = UInt8(125) if c == 123 else UInt8(93)
            self.pos += 1
            if self.peek() == close:
                self.pos += 1
                return
            while True:
                if c == 123:
                    _ = self.string()
                    self.expect(":")
                self.skip_value()
                if self.peek() == close:
                    self.pos += 1
                    return
                self.expect(",")
        else:
            # A number, true, false, or null.
            var start = self.pos
            while self.pos < len(self.data):
                var d = self.data[self.pos]
                if d == 44 or d == 125 or d == 93 or d == 32 or d == 10:
                    break
                self.pos += 1
            if self.pos == start:
                self._fail("expected a value")


def _append_utf8(mut out: List[UInt8], cp: Int):
    """Appends the UTF-8 encoding of code point `cp`."""
    if cp < 0x80:
        out.append(UInt8(cp))
    elif cp < 0x800:
        out.append(UInt8(0xC0 | (cp >> 6)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    elif cp < 0x10000:
        out.append(UInt8(0xE0 | (cp >> 12)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
    else:
        out.append(UInt8(0xF0 | (cp >> 18)))
        out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
        out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
        out.append(UInt8(0x80 | (cp & 0x3F)))
