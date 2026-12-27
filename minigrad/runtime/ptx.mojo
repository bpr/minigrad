"""PTX for kernels (`minigrad.runtime.ptx`).

`render` writes a plan's kernel in PTX, the text NVIDIA's driver compiles.
A kernel is already a program in SSA form and PTX has as many registers as
one asks for, so most instructions become a line or two. What this module
adds is the loops, the addresses, and the functions PTX lacks: `exp`,
`log`, `sin`, and `pow`.

An unreduced kernel runs a thread per output element. A reduction runs in
one of three ways, chosen by `choose_tiling`:

- a thread per output element, which loops over the terms: for many
  outputs, or few terms;
- a block of threads per output element, or per part of its terms, which
  share the terms out and combine their results through shared memory;
- a thread per output element and part of its terms, if it is outputs that
  are adjacent in memory, not terms: the sum of every column, say. A block's
  threads then read whole rows, where those of the second way would each
  read one element out of a row.

If the terms were divided into parts, a second kernel, `combine`, reduces the
parts.

Whatever does not depend on the term is computed once, before the loop.

A kernel that scatters runs a thread per element it adds, and the threads
add to the output, which is zero at first, with atomic instructions. They
do so in any order, so sums of floats may differ in their last bits from
one run to the next.

An index that is computed is compared with the size of its dimension
before it is used. One out of range reads as zero or adds nothing, and is
noted for `Cuda.download` to raise an error.

Narrow integers are kept in 32-bit registers, extended according to their
sign, and 16-bit floats as the `float32` of the same value.
"""

from std.math import align_up, ceildiv, sqrt
from std.memory import bitcast

from minigrad.dtype import DT
from minigrad.graph import (
    OP_ADD,
    OP_AND,
    OP_CAST,
    OP_CMPEQ,
    OP_CMPLT,
    OP_CMPNE,
    OP_DIV,
    OP_EXP,
    OP_LOG,
    OP_MAX,
    OP_MOD,
    OP_MUL,
    OP_NEG,
    OP_OR,
    OP_POW,
    OP_RECIP,
    OP_SIN,
    OP_SQRT,
    OP_SUB,
    OP_TRUNC,
    OP_WHERE,
    OP_XOR,
    REDUCE_MAX,
    REDUCE_SUM,
)
from minigrad.runtime.kernel import (
    Dims,
    Instr,
    K_CONST,
    K_GATHER,
    K_LOAD,
    K_SCATTER,
    Plan,
)

comptime THREADS = 256
"""The threads in a block."""

comptime _MANY_OUTPUTS = 1 << 16
"""Outputs from which a thread for each keeps the GPU busy."""

comptime _BLOCKS_WANTED = 560
"""Blocks that keep the GPU busy: 8 for each of an RTX 5070 Ti's 70
processors."""

comptime _PARTS_AT_ONCE = 8
"""The parts a thread of `combine` reads before it reduces them."""


@fieldwise_init
struct Tiling(Copyable):
    """How a kernel's work is divided among threads."""

    var outputs: Int
    """The output elements, or, for a scatter, the elements it adds."""
    var terms: Int
    """The terms reduced into each output (1 if none are)."""
    var by_block: Bool
    """Whether a block of threads shares an output, or a part of it."""
    var parts: Int
    """The parts each output's terms are divided into."""
    var chunk: Int
    """The terms in each part but the last."""

    def blocks(self) -> Int:
        """The number of blocks to launch.

        Returns:
            The blocks of `THREADS` threads that `kernel` needs; `combine`
            is not counted.
        """
        if self.by_block:
            return self.outputs * self.parts
        return ceildiv(self.outputs, THREADS) * self.parts

    def partial_results(self) -> Int:
        """The number of results `combine` reduces, if there are parts.

        Returns:
            One for each part of each output.
        """
        return self.outputs * self.parts


def choose_tiling(plan: Plan) -> Tiling:
    """Decides how to divide a plan's work.

    Args:
        plan: The plan.

    Returns:
        The tiling: one part, unless the plan is a reduction of `THREADS`
        terms or more into fewer than `_MANY_OUTPUTS` outputs, which may
        have several.
    """
    if plan.scatter_size >= 0:
        var elements = 1
        for s in plan.dims.sizes:
            elements *= s
        return Tiling(elements, 1, False, 1, 1)
    var terms = 1
    for g in range(len(plan.dims.sizes)):
        if plan.dims.reduced[g]:
            terms *= plan.dims.sizes[g]
    var outputs = plan.out_size
    if terms < THREADS or outputs >= _MANY_OUTPUTS:
        return Tiling(outputs, terms, False, 1, terms)
    if outputs >= THREADS // 4 and _reads_rows(plan):
        # A thread waits for each of its terms in turn, and in `combine` for
        # each group of parts: the fewest steps in all.
        var parts = min(
            Int(sqrt(Float64(_PARTS_AT_ONCE * terms))),
            4 * _BLOCKS_WANTED // ceildiv(outputs, THREADS),
        )
        var chunk = ceildiv(terms, parts)
        return Tiling(outputs, terms, False, ceildiv(terms, chunk), chunk)
    var parts = min(ceildiv(_BLOCKS_WANTED, outputs), terms // (4 * THREADS))
    parts = max(parts, 1)
    var chunk = align_up(ceildiv(terms, parts), THREADS)
    return Tiling(outputs, terms, True, ceildiv(terms, chunk), chunk)


def _reads_rows(plan: Plan) -> Bool:
    """Whether outputs, and not terms, are adjacent in what a reduction reads
    the most of."""
    ref dims = plan.dims
    var rows = False
    var most = 0
    for l in range(len(dims.offsets)):
        var size = 1
        var outputs = False
        var terms = False
        for g in range(len(dims.sizes)):
            if dims.strides[l][g] == 0 or dims.sizes[g] == 1:
                continue
            size *= dims.sizes[g]
            if abs(dims.strides[l][g]) == 1:
                if dims.reduced[g]:
                    terms = True
                else:
                    outputs = True
        if size > most:
            most = size
            rows = outputs and not terms
    return rows


def computes_indices(plan: Plan) -> Bool:
    """Whether a plan gathers or scatters.

    Args:
        plan: The plan.

    Returns:
        Whether its kernel takes the address `bad_index`.
    """
    for ins in plan.instrs:
        if ins.op == K_GATHER or ins.op == K_SCATTER:
            return True
    return False


def constant_argument(dt: DT, bits: Int) -> UInt64:
    """The launch argument for a constant whose `CONST` argument is
    `bits`: the contents of the register that will hold it.

    Args:
        dt: The type of the constant.
        bits: The bits of a `float64` if `dt` is a float, else the value.

    Returns:
        The argument. A 16-bit float is rounded to its type and passed as a
        `float32`.
    """
    if not dt.is_float():
        return UInt64(bits)
    var v = bitcast[.float64](Int64(bits))
    if dt == DT.float64:
        return bitcast[.uint64](v)
    var f = Float32(v)
    if dt == DT.float16:
        f = v.cast[.float16]().cast[.float32]()
    elif dt == DT.bfloat16:
        f = v.cast[.bfloat16]().cast[.float32]()
    return UInt64(bitcast[.uint32](f))


# ---- registers

comptime _R32 = 0
comptime _R64 = 1
comptime _F32 = 2
comptime _F64 = 3
comptime _B16 = 4
comptime _PRED = 5


def _kind(dt: DT) -> Int:
    """The kind of register that holds a `dt`."""
    if dt == DT.float64:
        return _F64
    if dt.is_float():
        return _F32
    return _R64 if dt.itemsize() == 8 else _R32


def _type(dt: DT) -> String:
    """The type PTX instructions take for a `dt` in a register."""
    if dt == DT.float64:
        return "f64"
    if dt.is_float():
        return "f32"
    var sign = String("s") if dt.is_int() and not dt.is_unsigned() else "u"
    return sign + ("64" if dt.itemsize() == 8 else "32")


def _hex(v: UInt64, digits: Int) -> String:
    var out = String()
    for i in range(digits - 1, -1, -1):
        var d = Int((v >> UInt64(4 * i)) & 15)
        out += chr(ord("0") + d if d < 10 else ord("A") + d - 10)
    return out^


def _float(ty: String, v: Float64) -> String:
    """A literal of type `f32` or `f64`."""
    if ty == "f64":
        return "0d" + _hex(bitcast[.uint64](v), 16)
    return "0f" + _hex(UInt64(bitcast[.uint32](Float32(v))), 8)


struct _Renderer(Movable):
    var before: String
    """Code before the loop over terms (all of it, if there is none)."""
    var inside: String
    """The body of that loop."""
    var counts: List[Int]
    """Registers used, by kind."""

    def __init__(out self):
        self.before = String()
        self.inside = String()
        self.counts = List[Int](length=6, fill=0)

    def reg(mut self, kind: Int) -> String:
        """A new register."""
        var prefix: List[String] = ["%r", "%d", "%f", "%g", "%h", "%p"]
        self.counts[kind] += 1
        return String(t"{prefix[kind]}{self.counts[kind]}")

    def put(mut self, level: Int, line: String):
        """Adds code before the loop (level 0) or inside it (1)."""
        if level == 0:
            self.before += line + "\n"
        else:
            self.inside += line + "\n"

    def op(
        mut self, level: Int, kind: Int, name: String, args: String
    ) -> String:
        """Adds one instruction with a new register for its result."""
        var r = self.reg(kind)
        self.put(level, String(t"{name} {r}, {args};"))
        return r^

    def declarations(self) -> String:
        var types: List[String] = [
            ".b32",
            ".b64",
            ".f32",
            ".f64",
            ".b16",
            ".pred",
        ]
        var prefix: List[String] = ["%r", "%d", "%f", "%g", "%h", "%p"]
        var out = String()
        for i in range(6):
            out += String(
                t".reg {types[i]} {prefix[i]}<{self.counts[i] + 1}>;\n"
            )
        return out^

    # ---- arithmetic

    def wrap(mut self, l: Int, dt: DT, a: String) -> String:
        """A 32-bit register's low bits as an integer of type `dt`."""
        if dt.itemsize() >= 4:
            return a
        var shift = 32 - 8 * dt.itemsize()
        var up = self.op(l, _R32, "shl.b32", String(t"{a}, {shift}"))
        return self.op(l, _R32, "shr." + _type(dt), String(t"{up}, {shift}"))

    def round_half(mut self, l: Int, dt: DT, a: String) -> String:
        """A `float32` rounded to the 16-bit type `dt`; others as they
        are."""
        if dt == DT.float16:
            var h = self.op(l, _B16, "cvt.rn.f16.f32", a)
            return self.op(l, _F32, "cvt.f32.f16", h)
        if dt == DT.bfloat16:
            var bits = self.op(
                l, _R32, "shl.b32", self.bfloat_bits(l, a) + ", 16"
            )
            return self.op(l, _F32, "mov.b32", bits)
        return a

    def bfloat_bits(mut self, l: Int, a: String) -> String:
        """The bits of a `float32` rounded to `bfloat16`, ties to even."""
        var x = self.op(l, _R32, "mov.b32", a)
        var odd = self.op(l, _R32, "shr.u32", x + ", 16")
        odd = self.op(l, _R32, "and.b32", odd + ", 1")
        var sum = self.op(l, _R32, "add.u32", String(t"{x}, {odd}"))
        sum = self.op(l, _R32, "add.u32", sum + ", 32767")
        var rounded = self.op(l, _R32, "shr.u32", sum + ", 16")
        # Rounding must not carry a NaN into another number.
        var nan = self.op(l, _PRED, "setp.nan.f32", String(t"{a}, {a}"))
        return self.op(l, _R32, "selp.b32", String(t"32704, {rounded}, {nan}"))

    def select(
        mut self, l: Int, dt: DT, a: String, b: String, p: String
    ) -> String:
        """`a` where `p` holds, else `b`."""
        var bits = 64 if dt.itemsize() == 8 else 32
        var ty = _type(dt) if dt.is_float() else String(t"b{bits}")
        return self.op(l, _kind(dt), "selp." + ty, String(t"{a}, {b}, {p}"))

    def boolean(mut self, l: Int, p: String) -> String:
        """A predicate as a `bool`."""
        return self.op(l, _R32, "selp.b32", "1, 0, " + p)

    def nonzero(mut self, l: Int, dt: DT, a: String) -> String:
        """The predicate `a != 0`, which holds for NaN."""
        if dt.is_float():
            var ty = _type(dt)
            return self.op(
                l, _PRED, "setp.neu." + ty, String(t"{a}, {_float(ty, 0.0)}")
            )
        return self.op(l, _PRED, "setp.ne." + _type(dt), a + ", 0")

    def cast(mut self, l: Int, src: DT, dst: DT, a: String) -> String:
        """Converts `a` from `src` to `dst`. Float to integer truncates;
        a value that does not fit gives the nearest that does, for 32 and
        64 bits."""
        if src == dst:
            return a
        if dst.is_bool():
            return self.boolean(l, self.nonzero(l, src, a))
        var to = _type(dst)
        var from_ = _type(src)
        if dst.is_float():
            if to == from_:
                return self.round_half(l, dst, a)
            if dst == DT.float16:
                # In one step: through float32 it would round twice.
                var h = self.op(l, _B16, String(t"cvt.rn.f16.{from_}"), a)
                return self.op(l, _F32, "cvt.f32.f16", h)
            var how = String(".rn")
            if dst == DT.float64 and src.is_float():
                how = ""
            var r = self.op(l, _kind(dst), String(t"cvt{how}.{to}.{from_}"), a)
            return self.round_half(l, dst, r)
        if src.is_float():
            # Narrow types take the low bits of an int32, as on the CPU.
            var wide = to if dst.itemsize() >= 4 else String("s32")
            var r = self.op(l, _kind(dst), String(t"cvt.rzi.{wide}.{from_}"), a)
            return self.wrap(l, dst, r)
        if dst.itemsize() == 8:
            if src.itemsize() == 8:
                return a
            return self.op(l, _R64, String(t"cvt.{to}.{from_}"), a)
        if src.itemsize() == 8:
            return self.wrap(l, dst, self.op(l, _R32, "cvt.u32.u64", a))
        return self.wrap(l, dst, a)

    def unary(mut self, l: Int, op: Int, dt: DT, a: String) -> String:
        var ty = _type(dt)
        var kind = _kind(dt)
        var r: String
        match op:
            case == OP_NEG:
                if dt.is_float():
                    r = self.op(l, kind, "neg." + ty, a)
                else:
                    var bits = 64 if dt.itemsize() == 8 else 32
                    r = self.op(l, kind, String(t"neg.s{bits}"), a)
                    return self.wrap(l, dt, r)
            case == OP_SQRT:
                r = self.op(l, kind, "sqrt.rn." + ty, a)
            case == OP_RECIP:
                r = self.op(
                    l, kind, "div.rn." + ty, String(t"{_float(ty, 1.0)}, {a}")
                )
            case == OP_TRUNC:
                r = self.op(l, kind, String(t"cvt.rzi.{ty}.{ty}"), a)
            case == OP_EXP:
                r = self.exp(l, ty, a)
            case == OP_LOG:
                r = self.log(l, ty, a)
            case _:
                r = self.sin(l, ty, a)
        return self.round_half(l, dt, r)

    def binary(
        mut self, l: Int, op: Int, dt: DT, a: String, b: String
    ) -> String:
        var ty = _type(dt)
        var kind = _kind(dt)
        var args = String(t"{a}, {b}")
        if op == OP_AND or op == OP_OR or op == OP_XOR:
            var name = String("and") if op == OP_AND else (
                String("or") if op == OP_OR else String("xor")
            )
            var bits = 64 if dt.itemsize() == 8 else 32
            return self.op(l, kind, String(t"{name}.b{bits}"), args)
        if op == OP_MAX:
            return self.op(l, kind, "max." + ty, args)
        if dt.is_float():
            var r: String
            match op:
                case == OP_ADD:
                    # No rounding mode given: the driver may fuse a product
                    # and a sum, as the CPU's compiler does.
                    r = self.op(l, kind, "add." + ty, args)
                case == OP_SUB:
                    r = self.op(l, kind, "sub." + ty, args)
                case == OP_MUL:
                    r = self.op(l, kind, "mul." + ty, args)
                case == OP_DIV:
                    r = self.op(l, kind, "div.rn." + ty, args)
                case == OP_MOD:
                    var q = self.op(l, kind, "div.rn." + ty, args)
                    q = self.op(l, kind, String(t"cvt.rzi.{ty}.{ty}"), q)
                    q = self.op(l, kind, "neg." + ty, q)
                    r = self.op(
                        l, kind, "fma.rn." + ty, String(t"{q}, {b}, {a}")
                    )
                case _:
                    r = self.pow(l, dt, a, b)
            return self.round_half(l, dt, r)
        var r: String
        match op:
            case == OP_ADD:
                r = self.op(l, kind, "add." + ty, args)
            case == OP_SUB:
                r = self.op(l, kind, "sub." + ty, args)
            case == OP_MUL:
                r = self.op(l, kind, "mul.lo." + ty, args)
            case _:
                # Both truncate toward zero; by zero they give 0.
                var name = String("div.") if op == OP_DIV else String("rem.")
                r = self.op(l, kind, name + ty, args)
                var p = self.nonzero(l, dt, b)
                r = self.select(l, dt, r, "0", p)
        return self.wrap(l, dt, r)

    def compare(
        mut self, l: Int, op: Int, dt: DT, a: String, b: String
    ) -> String:
        var name = String("lt")
        if op == OP_CMPEQ:
            name = "eq"
        elif op == OP_CMPNE:
            name = "neu" if dt.is_float() else "ne"
        var p = self.op(
            l, _PRED, String(t"setp.{name}.{_type(dt)}"), String(t"{a}, {b}")
        )
        return self.boolean(l, p)

    # ---- functions

    def fma(
        mut self, l: Int, ty: String, a: String, b: String, c: String
    ) -> String:
        var kind = _F64 if ty == "f64" else _F32
        return self.op(l, kind, "fma.rn." + ty, String(t"{a}, {b}, {c}"))

    def poly(
        mut self, l: Int, ty: String, x: String, coefficients: List[Float64]
    ) -> String:
        """A polynomial in `x`, highest coefficient first."""
        var r = _float(ty, coefficients[0])
        for i in range(1, len(coefficients)):
            r = self.fma(l, ty, r, x, _float(ty, coefficients[i]))
        return r^

    def power_of_two(mut self, l: Int, ty: String, k: String) -> String:
        """2 to the int32 `k`, for exponents of normal numbers."""
        if ty == "f32":
            var e = self.op(l, _R32, "add.s32", k + ", 127")
            e = self.op(l, _R32, "shl.b32", e + ", 23")
            return self.op(l, _F32, "mov.b32", e)
        var e = self.op(l, _R32, "add.s32", k + ", 1023")
        var wide = self.op(l, _R64, "cvt.s64.s32", e)
        wide = self.op(l, _R64, "shl.b64", wide + ", 52")
        return self.op(l, _F64, "mov.b64", wide)

    def exp(mut self, l: Int, ty: String, x: String) -> String:
        """`exp(x)`: x = k ln 2 + r, a Taylor polynomial in r, scaled by
        2^k in two steps so that results below the normal range come out
        right."""
        var kind = _F64 if ty == "f64" else _F32
        var double = ty == "f64"
        # Beyond these the result is 0 or infinite.
        var least = _float(ty, -746.0 if double else -104.0)
        var most = _float(ty, 710.0 if double else 89.0)
        var c = self.op(l, kind, "max." + ty, String(t"{x}, {least}"))
        c = self.op(l, kind, "min." + ty, String(t"{c}, {most}"))
        var k = self.op(
            l,
            kind,
            "mul.rn." + ty,
            String(t"{c}, {_float(ty, 1.4426950408889634)}"),
        )
        k = self.op(l, kind, String(t"cvt.rni.{ty}.{ty}"), k)
        # ln 2 in two parts, the first with zeros at its end so that its
        # product with k is exact.
        var hi = 6.93147180369123816490e-01 if double else 0.693359375
        var lo = 1.90821492927058770002e-10 if double else -2.12194440e-4
        var r = self.fma(l, ty, k, _float(ty, -hi), c)
        r = self.fma(l, ty, k, _float(ty, -lo), r)
        var terms = 13 if double else 7
        var coefficients = List[Float64](length=terms + 1, fill=1.0)
        var factorial = 1.0
        for n in range(1, terms + 1):
            factorial *= Float64(n)
            coefficients[terms - n] = 1.0 / factorial
        var y = self.poly(l, ty, r, coefficients)
        var ki = self.op(l, _R32, "cvt.rni.s32." + ty, k)
        var k1 = self.op(l, _R32, "shr.s32", ki + ", 1")
        var k2 = self.op(l, _R32, "sub.s32", String(t"{ki}, {k1}"))
        for half in [k1, k2]:
            var scale = self.power_of_two(l, ty, half)
            y = self.op(l, kind, "mul.rn." + ty, String(t"{y}, {scale}"))
        var nan = self.op(l, _PRED, "setp.nan." + ty, String(t"{x}, {x}"))
        return self.op(l, kind, "selp." + ty, String(t"{x}, {y}, {nan}"))

    def log(mut self, l: Int, ty: String, x: String) -> String:
        """`log(x)`: x = 2^e (1 + f) with 1 + f around 1, and a polynomial
        in f (Cephes's for `float32`, fdlibm's for `float64`)."""
        var double = ty == "f64"
        var kind = _F64 if double else _F32
        # Below the normal range the exponent's bits do not say it all.
        var small = self.op(
            l,
            _PRED,
            "setp.lt." + ty,
            x
            + ", "
            + _float(ty, 2.2250738585072014e-308 if double else 1.17549435e-38),
        )
        var up = 54 if double else 25
        var scaled = self.op(
            l,
            kind,
            "mul.rn." + ty,
            String(t"{x}, {_float(ty, Float64(1 << up))}"),
        )
        var v = self.op(
            l, kind, "selp." + ty, String(t"{scaled}, {x}, {small}")
        )
        var e: String
        var m: String
        if double:
            var bits = self.op(l, _R64, "mov.b64", v)
            var top = self.op(l, _R64, "shr.u64", bits + ", 52")
            e = self.op(l, _R32, "cvt.u32.u64", top)
            var low = self.op(l, _R64, "and.b64", bits + ", 0xFFFFFFFFFFFFF")
            low = self.op(l, _R64, "or.b64", low + ", 0x3FF0000000000000")
            m = self.op(l, _F64, "mov.b64", low)
        else:
            var bits = self.op(l, _R32, "mov.b32", v)
            e = self.op(l, _R32, "shr.u32", bits + ", 23")
            var low = self.op(l, _R32, "and.b32", bits + ", 0x7FFFFF")
            low = self.op(l, _R32, "or.b32", low + ", 0x3F800000")
            m = self.op(l, _F32, "mov.b32", low)
        var bias = 1023 if double else 127
        var shift = self.op(
            l, _R32, "selp.b32", String(t"{-bias - up}, {-bias}, {small}")
        )
        e = self.op(l, _R32, "add.s32", String(t"{e}, {shift}"))
        var large = self.op(
            l,
            _PRED,
            "setp.gt." + ty,
            String(t"{m}, {_float(ty, 1.4142135623730951)}"),
        )
        var half = self.op(
            l, kind, "mul.rn." + ty, String(t"{m}, {_float(ty, 0.5)}")
        )
        m = self.op(l, kind, "selp." + ty, String(t"{half}, {m}, {large}"))
        var e1 = self.op(l, _R32, "add.s32", e + ", 1")
        e = self.op(l, _R32, "selp.b32", String(t"{e1}, {e}, {large}"))
        var k = self.op(l, kind, String(t"cvt.rn.{ty}.s32"), e)
        var f = self.op(
            l, kind, "sub.rn." + ty, String(t"{m}, {_float(ty, 1.0)}")
        )
        var z = self.op(l, kind, "mul.rn." + ty, String(t"{f}, {f}"))
        var y: String
        if double:
            var half_square = self.op(
                l, kind, "mul.rn.f64", String(t"{z}, {_float(ty, 0.5)}")
            )
            var two = self.op(
                l, kind, "add.rn.f64", String(t"{f}, {_float(ty, 2.0)}")
            )
            var s = self.op(l, kind, "div.rn.f64", String(t"{f}, {two}"))
            var w = self.op(l, kind, "mul.rn.f64", String(t"{s}, {s}"))
            var p = self.poly(
                l,
                ty,
                w,
                [
                    1.479819860511658591e-01,
                    1.531383769920937332e-01,
                    1.818357216161805012e-01,
                    2.222219843214978396e-01,
                    2.857142874366239149e-01,
                    3.999999999940941908e-01,
                    6.666666666666735130e-01,
                    0.0,
                ],
            )
            var t = self.op(
                l, kind, "add.rn.f64", String(t"{half_square}, {p}")
            )
            t = self.op(l, kind, "mul.rn.f64", String(t"{s}, {t}"))
            t = self.fma(l, ty, k, _float(ty, 1.90821492927058770002e-10), t)
            t = self.op(l, kind, "sub.rn.f64", String(t"{half_square}, {t}"))
            t = self.op(l, kind, "sub.rn.f64", String(t"{t}, {f}"))
            t = self.op(l, kind, "neg.f64", t)
            y = self.fma(l, ty, k, _float(ty, 6.93147180369123816490e-01), t)
        else:
            var p = self.poly(
                l,
                ty,
                f,
                [
                    7.0376836292e-2,
                    -1.1514610310e-1,
                    1.1676998740e-1,
                    -1.2420140846e-1,
                    1.4249322787e-1,
                    -1.6668057665e-1,
                    2.0000714765e-1,
                    -2.4999993993e-1,
                    3.3333331174e-1,
                ],
            )
            p = self.op(l, kind, "mul.rn.f32", String(t"{p}, {f}"))
            p = self.op(l, kind, "mul.rn.f32", String(t"{p}, {z}"))
            p = self.fma(l, ty, k, _float(ty, -2.12194440e-4), p)
            p = self.fma(l, ty, z, _float(ty, -0.5), p)
            p = self.op(l, kind, "add.rn.f32", String(t"{f}, {p}"))
            y = self.fma(l, ty, k, _float(ty, 0.693359375), p)
        # Zero, infinity, negative numbers, and NaN.
        var infinity = _float(ty, FloatLiteral.infinity)
        var positive = self.op(
            l, _PRED, "setp.gt." + ty, String(t"{x}, {_float(ty, 0.0)}")
        )
        var finite = self.op(
            l, _PRED, "setp.lt." + ty, String(t"{x}, {infinity}")
        )
        var usual = self.op(
            l, _PRED, "and.pred", String(t"{positive}, {finite}")
        )
        var zero = self.op(
            l, _PRED, "setp.eq." + ty, String(t"{x}, {_float(ty, 0.0)}")
        )
        var other = self.op(
            l,
            kind,
            "selp." + ty,
            String(t"{x}, {_float(ty, FloatLiteral.nan)}, {positive}"),
        )
        other = self.op(
            l,
            kind,
            "selp." + ty,
            String(
                t"{_float(ty, FloatLiteral.negative_infinity)}, {other}, {zero}"
            ),
        )
        return self.op(l, kind, "selp." + ty, String(t"{y}, {other}, {usual}"))

    def sin(mut self, l: Int, ty: String, x: String) -> String:
        """`sin(x)`: x = k pi / 2 + r, and the Taylor polynomial of the
        sine or the cosine in r. The reduction is in `float64` for both
        types: in `float32` it would lose r's digits as x grows."""
        var double = ty == "f64"
        var kind = _F64 if double else _F32
        var wide = x if double else self.op(l, _F64, "cvt.f64.f32", x)
        var k = self.op(
            l,
            _F64,
            "mul.rn.f64",
            String(t"{wide}, {_float('f64', 0.63661977236758134308)}"),
        )
        k = self.op(l, _F64, "cvt.rni.f64.f64", k)
        var r = self.fma(l, "f64", k, _float("f64", -1.5707963267948966), wide)
        r = self.fma(l, "f64", k, _float("f64", -6.123233995736766e-17), r)
        var q = self.op(l, _R64, "cvt.rni.s64.f64", k)
        if not double:
            r = self.op(l, _F32, "cvt.rn.f32.f64", r)
        var z = self.op(l, kind, "mul.rn." + ty, String(t"{r}, {r}"))
        var n = 8 if double else 4
        var for_sin = List[Float64](length=n, fill=0.0)
        var for_cos = List[Float64](length=n + 2, fill=1.0)
        var factorial = 1.0
        for i in range(1, 2 * n + 3):
            factorial *= Float64(i)
            var sign = -1.0 if (i // 2) % 2 == 1 else 1.0
            if i % 2 == 0:
                for_cos[n + 1 - i // 2] = sign / factorial
            elif i > 1 and i // 2 <= n:
                for_sin[n - i // 2] = sign / factorial
        var p = self.poly(l, ty, z, for_sin)
        p = self.op(l, kind, "mul.rn." + ty, String(t"{p}, {z}"))
        var s = self.fma(l, ty, p, r, r)
        var c = self.poly(l, ty, z, for_cos)
        var low = self.op(l, _R32, "cvt.u32.u64", q)
        var odd = self.op(l, _R32, "and.b32", low + ", 1")
        var swap = self.op(l, _PRED, "setp.ne.u32", odd + ", 0")
        var y = self.op(l, kind, "selp." + ty, String(t"{c}, {s}, {swap}"))
        var second = self.op(l, _R32, "and.b32", low + ", 2")
        var flip = self.op(l, _PRED, "setp.ne.u32", second + ", 0")
        var minus = self.op(l, kind, "neg." + ty, y)
        return self.op(l, kind, "selp." + ty, String(t"{minus}, {y}, {flip}"))

    def pow(mut self, l: Int, dt: DT, a: String, b: String) -> String:
        """`a ** b` as `exp(b log |a|)`, in `float64` for every type: the
        error of a logarithm in `float32` would be multiplied by b."""
        var ty = String("f64")
        var one = _float(ty, 1.0)
        var zero = _float(ty, 0.0)
        var x = a
        var y = b
        if dt != DT.float64:
            x = self.op(l, _F64, "cvt.f64.f32", a)
            y = self.op(l, _F64, "cvt.f64.f32", b)
        var size = self.op(l, _F64, "abs.f64", x)
        var log = self.log(l, ty, size)
        var t = self.op(l, _F64, "mul.rn.f64", String(t"{y}, {log}"))
        var r = self.exp(l, ty, t)
        # A negative base: a sign if b is odd, NaN if it is no integer.
        var whole = self.op(l, _F64, "cvt.rzi.f64.f64", y)
        var is_whole = self.op(l, _PRED, "setp.eq.f64", String(t"{whole}, {y}"))
        var half = self.op(
            l, _F64, "mul.rn.f64", String(t"{y}, {_float(ty, 0.5)}")
        )
        var half_whole = self.op(l, _F64, "cvt.rzi.f64.f64", half)
        var odd = self.op(
            l, _PRED, "setp.ne.f64", String(t"{half_whole}, {half}")
        )
        var minus = self.op(l, _F64, "neg.f64", r)
        var signed = self.op(
            l, _F64, "selp.f64", String(t"{minus}, {r}, {odd}")
        )
        signed = self.op(
            l,
            _F64,
            "selp.f64",
            String(t"{signed}, {_float(ty, FloatLiteral.nan)}, {is_whole}"),
        )
        var negative = self.op(l, _PRED, "setp.lt.f64", String(t"{x}, {zero}"))
        r = self.op(l, _F64, "selp.f64", String(t"{signed}, {r}, {negative}"))
        # 1 whatever the other operand is.
        for p in [
            self.op(l, _PRED, "setp.eq.f64", String(t"{y}, {zero}")),
            self.op(l, _PRED, "setp.eq.f64", String(t"{x}, {one}")),
        ]:
            r = self.op(l, _F64, "selp.f64", String(t"{one}, {r}, {p}"))
        if dt == DT.float64:
            return r
        return self.op(l, _F32, "cvt.rn.f32.f64", r)

    # ---- memory

    def load(
        mut self, l: Int, dt: DT, address: String, inside_mask: String
    ) -> String:
        """Reads a `dt`, or zero where the predicate `inside_mask` (if any) does
        not hold."""
        var kind = _kind(dt)
        var r: String
        if dt.is_half():
            r = self.reg(_B16)
        else:
            r = self.reg(kind)
        var on = String()
        if inside_mask:
            on = String(t"@{inside_mask} ")
            if dt.is_half():
                self.put(l, String(t"mov.b16 {r}, 0;"))
            elif dt.is_float():
                var ty = _type(dt)
                self.put(l, String(t"mov.{ty} {r}, {_float(ty, 0.0)};"))
            else:
                self.put(
                    l, String(t"mov.b{32 if kind == _R32 else 64} {r}, 0;")
                )
        self.put(l, String(t"{on}ld.global.{_storage(dt)} {r}, [{address}];"))
        if dt == DT.float16:
            return self.op(l, _F32, "cvt.f32.f16", r)
        if dt == DT.bfloat16:
            var bits = self.op(l, _R32, "cvt.u32.u16", r)
            bits = self.op(l, _R32, "shl.b32", bits + ", 16")
            return self.op(l, _F32, "mov.b32", bits)
        return r

    def store(mut self, l: Int, dt: DT, address: String, a: String):
        """Writes a `dt`."""
        var v = a
        if dt == DT.float16:
            v = self.op(l, _B16, "cvt.rn.f16.f32", a)
        elif dt == DT.bfloat16:
            v = self.op(l, _B16, "cvt.u16.u32", self.bfloat_bits(l, a))
        self.put(l, String(t"st.global.{_storage(dt)} [{address}], {v};"))

    def address(
        mut self, l: Int, base: String, index: String, size: Int
    ) -> String:
        """The address of element `index`, an int32, of `size` bytes."""
        var offset = self.op(
            l, _R64, "mul.wide.s32", String(t"{index}, {size}")
        )
        return self.op(l, _R64, "add.s64", String(t"{offset}, {base}"))


def _storage(dt: DT) -> String:
    """The type of a `dt` in memory."""
    if dt.is_half():
        return "b16"
    if dt.is_float():
        return _type(dt)
    var sign = String("s") if dt.is_int() and not dt.is_unsigned() else "u"
    return String(t"{sign}{8 * dt.itemsize()}")


def _identity(dt: DT, reduce_op: Int) -> String:
    """The literal a reduction of `dt` starts from."""
    if dt.is_float():
        return _float(
            _type(dt),
            0.0 if reduce_op == REDUCE_SUM else FloatLiteral.negative_infinity,
        )
    if reduce_op == REDUCE_SUM or not dt.is_int() or dt.is_unsigned():
        return "0"
    if dt.itemsize() == 8:
        return "0x8000000000000000"
    return String(-(1 << (8 * dt.itemsize() - 1)))


def _move(dt: DT) -> String:
    """The instruction that copies a register holding a `dt`."""
    if dt.is_float():
        return "mov." + _type(dt)
    return "mov.b64" if dt.itemsize() == 8 else "mov.b32"


def _index(
    mut w: _Renderer,
    l: Int,
    linear: String,
    stride: Int,
    size: Int,
    outer: Bool,
) -> String:
    """`linear // stride % size`; no remainder for the outermost
    dimension."""
    var r = linear
    if stride != 1:
        r = w.op(l, _R32, "div.u32", String(t"{r}, {stride}"))
    if not outer:
        r = w.op(l, _R32, "rem.u32", String(t"{r}, {size}"))
    return r^


def _thread_dims(plan: Plan) -> Dims:
    """The dimensions as the threads divide them. In a scatter each thread
    has one element of all there are, so none of them count as reduced."""
    var dims = plan.dims.copy()
    if plan.scatter_size >= 0:
        var acc = 1
        for g in range(len(dims.sizes) - 1, -1, -1):
            dims.reduced[g] = False
            dims.out_strides[g] = acc
            acc *= dims.sizes[g]
    return dims^


def render(plan: Plan, tiling: Tiling) -> String:
    """The PTX of a plan's kernel, `kernel`, and of `combine` if the
    tiling has parts.

    `kernel` takes the output's address, the address of each load's
    buffer, each constant in order (`constant_argument`), and, if
    `computes_indices`, the address for a bad index (`Cuda.index_note`),
    all as 64 bits. `combine` takes the output's address and that of the
    parts.

    Args:
        plan: The plan. It is taken as elementwise, a reduction, or a
            scatter: `contraction_ptx` and `dense_ptx` are for tiles of
            products.
        tiling: How to divide it, from `choose_tiling`.

    Returns:
        A PTX module for `sm_60` and later.
    """
    var w = _Renderer()
    var dims = _thread_dims(plan)
    var ng = len(dims.sizes)
    var dt = plan.dtype
    var scattering = plan.scatter_size >= 0
    var reducing = plan.reduce_op >= 0 and not scattering
    var folds = tiling.terms > 1 or reducing

    var head = String(
        ".version 7.0\n.target sm_60\n.address_size 64\n\n.visible .entry"
        " kernel(.param .u64 out"
    )
    for l in range(len(plan.dims.offsets)):
        head += String(t", .param .u64 in{l}")
    for i in range(len(plan.instrs)):
        if plan.instrs[i].op == K_CONST:
            head += String(t", .param .u64 c{i}")
    if computes_indices(plan):
        head += ", .param .u64 bad_index"
    head += ") {\n"

    # Which output element, and where its terms start.
    var block = w.op(0, _R32, "mov.u32", "%ctaid.x")
    var thread = w.op(0, _R32, "mov.u32", "%tid.x")
    var out_index: String
    var store_index: String
    var term = String()
    var end = String(tiling.terms)
    if tiling.by_block:
        store_index = block
        out_index = block
        term = w.op(0, _R32, "mov.b32", thread)
        if tiling.parts > 1:
            out_index = w.op(
                0, _R32, "div.u32", String(t"{block}, {tiling.parts}")
            )
            var part = w.op(
                0, _R32, "rem.u32", String(t"{block}, {tiling.parts}")
            )
            var start = w.op(
                0, _R32, "mul.lo.u32", String(t"{part}, {tiling.chunk}")
            )
            w.put(0, String(t"add.u32 {term}, {term}, {start};"))
            end = w.op(0, _R32, "add.u32", String(t"{start}, {tiling.chunk}"))
            end = w.op(0, _R32, "min.u32", String(t"{end}, {tiling.terms}"))
    else:
        var part = String()
        if tiling.parts > 1:
            part = w.op(0, _R32, "rem.u32", String(t"{block}, {tiling.parts}"))
            block = w.op(0, _R32, "div.u32", String(t"{block}, {tiling.parts}"))
        out_index = w.op(
            0, _R32, "mad.lo.u32", String(t"{block}, {THREADS}, {thread}")
        )
        store_index = out_index
        var beyond = w.op(
            0, _PRED, "setp.ge.u32", String(t"{out_index}, {tiling.outputs}")
        )
        w.put(0, String(t"@{beyond} bra done;"))
        if tiling.parts > 1:
            term = w.op(
                0, _R32, "mul.lo.u32", String(t"{part}, {tiling.chunk}")
            )
            end = w.op(0, _R32, "add.u32", String(t"{term}, {tiling.chunk}"))
            end = w.op(0, _R32, "min.u32", String(t"{end}, {tiling.terms}"))
            store_index = w.op(
                0,
                _R32,
                "mad.lo.u32",
                String(t"{part}, {tiling.outputs}, {out_index}"),
            )
        elif folds:
            term = w.op(0, _R32, "mov.b32", "0")

    # The index along each dimension, from those of the output and of the
    # term.
    var term_stride = List[Int](length=ng, fill=0)
    var acc = 1
    for g in range(ng - 1, -1, -1):
        if dims.reduced[g]:
            term_stride[g] = acc
            acc *= dims.sizes[g]
    var first_kept = True
    var first_reduced = True
    var indices = List[String]()
    for g in range(ng):
        if dims.reduced[g]:
            indices.append(
                _index(w, 1, term, term_stride[g], dims.sizes[g], first_reduced)
            )
            first_reduced = False
        else:
            indices.append(
                _index(
                    w,
                    0,
                    out_index,
                    dims.out_strides[g],
                    dims.sizes[g],
                    first_kept,
                )
            )
            first_kept = False

    var values = List[String]()
    var levels = List[Int]()
    for i in range(len(plan.instrs)):
        ref ins = plan.instrs[i]
        if ins.op == K_CONST:
            var kind = _kind(ins.dtype)
            var v = w.op(
                0, kind, "ld.param." + _type(ins.dtype), String(t"[c{i}]")
            )
            if not ins.dtype.is_float():
                v = w.wrap(0, ins.dtype, v)
            values.append(v)
            levels.append(0)
            continue
        if ins.op == K_LOAD:
            var level = 0
            values.append(
                _render_load(
                    w, dims, ins.a, ins.dtype, indices, out_index, level
                )
            )
            levels.append(level)
            continue
        if ins.op == K_GATHER:
            var level = levels[ins.a]
            ref load = plan.loads[ins.b]
            var by = _ComputedIndex(
                values[ins.a], ins.src_dtype, load.scale, load.limit
            )
            values.append(
                _render_load(
                    w, dims, ins.b, ins.dtype, indices, out_index, level, by^
                )
            )
            levels.append(level)
            continue
        if ins.op == K_SCATTER:
            _render_scatter(
                w,
                plan,
                indices,
                values[ins.a],
                _ComputedIndex(
                    values[ins.b],
                    ins.src_dtype,
                    plan.scatter_scale,
                    plan.scatter_size,
                ),
            )
            return head + w.declarations() + w.before + "done: ret;\n}\n"
        var level = levels[ins.a]
        if ins.b >= 0:
            level = max(level, levels[ins.b])
        if ins.c >= 0:
            level = max(level, levels[ins.c])
        levels.append(level)
        var a = values[ins.a]
        if ins.op == OP_CAST:
            values.append(w.cast(level, ins.src_dtype, ins.dtype, a))
        elif ins.op == OP_WHERE:
            var p = w.nonzero(level, DT.bool, a)
            values.append(
                w.select(level, ins.dtype, values[ins.b], values[ins.c], p)
            )
        elif ins.op == OP_CMPLT or ins.op == OP_CMPNE or ins.op == OP_CMPEQ:
            values.append(
                w.compare(level, ins.op, ins.src_dtype, a, values[ins.b])
            )
        elif ins.b >= 0:
            values.append(w.binary(level, ins.op, ins.dtype, a, values[ins.b]))
        else:
            values.append(w.unary(level, ins.op, ins.dtype, a))
    var result = values[len(values) - 1]

    var out_base = w.op(0, _R64, "ld.param.u64", "[out]")
    if not reducing:
        # Any "term" is the only one, so nothing is inside the loop.
        var to = w.address(0, out_base, store_index, dt.itemsize())
        w.store(0, dt, to, result)
        return head + w.declarations() + w.before + w.inside + "done: ret;\n}\n"

    # The loop, and what follows it.
    var total = w.op(0, _kind(dt), _move(dt), _identity(dt, plan.reduce_op))
    var fold = ("max." if plan.reduce_op == REDUCE_MAX else "add.") + _type(dt)
    var step = THREADS if tiling.by_block else 1
    var body = String()
    if tiling.by_block:
        body += String(
            t"{{ .reg .pred %none; setp.ge.u32 %none, {term}, {end};\n"
        )
        body += "@%none bra summed; }\n"
    body += "next:\n" + w.inside
    body += String(t"{fold} {total}, {total}, {result};\n")
    body += String(t"add.u32 {term}, {term}, {step};\n")
    body += String(t"{{ .reg .pred %more; setp.lt.u32 %more, {term}, {end};\n")
    body += "@%more bra next; }\nsummed:\n"
    var before = w.before
    w.before = String()
    var shared = String()
    var part_size = 8 if dt.itemsize() == 8 else 4
    var part_type = _type(dt)
    if tiling.by_block:
        # Halve the number of partial results until one is left.
        shared = String(
            t".shared .align 8 .b8 partial[{THREADS * part_size}];\n"
        )
        var base = w.op(0, _R64, "mov.u64", "partial")
        var mine = w.address(0, base, thread, part_size)
        var left = THREADS
        while left > 1:
            w.put(
                0,
                String(
                    t"st.shared.{part_type} [{mine}], {total};\nbar.sync 0;"
                ),
            )
            left //= 2
            var idle = w.op(
                0, _PRED, "setp.ge.u32", String(t"{thread}, {left}")
            )
            w.put(0, String(t"@{idle} bra wait{left};"))
            var other = w.op(
                0,
                _kind(dt),
                "ld.shared." + part_type,
                String(t"[{mine}+{left * part_size}]"),
            )
            w.put(0, String(t"{fold} {total}, {total}, {other};\nwait{left}:"))
        var others = w.op(0, _PRED, "setp.ne.u32", thread + ", 0")
        w.put(0, String(t"@{others} bra done;"))
    if not dt.is_float():
        total = w.wrap(0, dt, total)
    if tiling.parts == 1:
        var to = w.address(0, out_base, store_index, plan.stored.itemsize())
        w.store(0, plan.stored, to, total)
    else:
        var to = w.address(0, out_base, store_index, part_size)
        w.put(0, String(t"st.global.{part_type} [{to}], {total};"))
    var text = head + w.declarations() + shared + before + body + w.before
    text += "done: ret;\n}\n"
    if tiling.parts > 1:
        text += _render_combine(plan, fold, tiling, part_size)
    return text^


@fieldwise_init
struct _ComputedIndex(Copyable):
    """An index the kernel computed."""

    var value: String
    """The register that holds it."""
    var dtype: DT
    """`int32` or `int64`."""
    var scale: Int
    """Elements per step of the index."""
    var limit: Int
    """The number of indices there are."""


@fieldwise_init
struct _CheckedIndex(Copyable):
    """An index after the comparison with its limit."""

    var valid: String
    """The predicate that holds if the index is needed and in range."""
    var value: String
    """The index, an int32 if `valid`."""


def _check_index(
    mut w: _Renderer, l: Int, by: _ComputedIndex, needed: String
) -> _CheckedIndex:
    """Code comparing an index with its limit and noting one out of range,
    unless the predicate `needed` (if any) does not hold."""
    var wide = by.dtype.itemsize() == 8
    # As an unsigned number, a negative index is a large one.
    var valid = w.reg(_PRED)
    var bad = w.reg(_PRED)
    w.put(
        l,
        String(
            t"setp.lt{'.and' if needed else ''}.u{64 if wide else 32}"
            t" {valid}|{bad}, {by.value}, {by.limit}"
            t"{', ' if needed else ''}{needed};"
        ),
    )
    var index = by.value
    if wide:
        index = w.op(l, _R32, "cvt.u32.u64", by.value)
    # The first thread to find the note empty writes it. The label is unique,
    # as every check uses new predicates.
    var on = String(t"checked{w.counts[_PRED]}")
    w.put(l, String(t"@!{bad} bra {on};"))
    var note = w.op(l, _R64, "ld.param.u64", "[bad_index]")
    var before = w.op(
        l, _R64, "atom.global.cas.b64", String(t"[{note}], 0, {by.limit + 1}")
    )
    var late = w.op(l, _PRED, "setp.ne.u64", before + ", 0")
    w.put(l, String(t"@{late} bra {on};"))
    var whole = by.value
    if not wide:
        whole = w.op(l, _R64, "cvt.s64.s32", by.value)
    w.put(l, String(t"st.global.s64 [{note}+8], {whole};\n{on}:"))
    return _CheckedIndex(valid^, index^)


def _render_scatter(
    mut w: _Renderer,
    plan: Plan,
    indices: List[String],
    value: String,
    by: _ComputedIndex,
):
    """Code adding a thread's value to the output."""
    var dt = plan.dtype
    var checked = _check_index(w, 0, by, "")
    var at = w.op(0, _R32, "mul.lo.s32", String(t"{checked.value}, {by.scale}"))
    for g in range(len(plan.dims.sizes)):
        if not plan.dims.reduced[g]:
            at = w.op(
                0,
                _R32,
                "mad.lo.s32",
                String(t"{indices[g]}, {plan.dims.out_strides[g]}, {at}"),
            )
    var out_base = w.op(0, _R64, "ld.param.u64", "[out]")
    var to = w.address(0, out_base, at, dt.itemsize())
    # Integers wrap, so their sign does not matter.
    var ty = _type(dt) if dt.is_float() else String(t"u{8 * dt.itemsize()}")
    w.put(0, String(t"@{checked.valid} red.global.add.{ty} [{to}], {value};"))


def _render_load(
    mut w: _Renderer,
    dims: Dims,
    n: Int,
    dt: DT,
    indices: List[String],
    out_index: String,
    mut level: Int,
    by: Optional[_ComputedIndex] = None,
) -> String:
    """Code reading load `n`, of type `dt`, moved by the index `by` (if
    any), which is computed at `level`. Sets `level` to 1 if the value
    depends on the term."""
    var ng = len(dims.sizes)
    if dims.zero[n]:
        var zero = _float(_type(dt), 0.0) if dt.is_float() else String("0")
        level = 0
        return w.op(0, _kind(dt), _move(dt), zero)
    # Read in the output's own order, the output's index will do.
    var in_order = True
    for g in range(ng):
        if (
            not dims.reduced[g]
            and (dims.strides[n][g] != dims.out_strides[g])
            and dims.sizes[g] > 1
        ):
            in_order = False
    var index: String
    var inside_mask = String()
    if in_order:
        index = w.op(
            0, _R32, "add.s32", String(t"{out_index}, {dims.offsets[n]}")
        )
    else:
        index = w.op(0, _R32, "mov.b32", String(dims.offsets[n]))
    for reduced in [False, True]:
        for g in range(ng):
            if dims.reduced[g] != reduced:
                continue
            var l = 1 if reduced else 0
            var stride = dims.strides[n][g]
            if stride != 0 and (reduced or not in_order):
                level = max(level, l)
                index = w.op(
                    l,
                    _R32,
                    "mad.lo.s32",
                    String(t"{indices[g]}, {stride}, {index}"),
                )
            var lo = dims.masks[n][2 * g]
            var hi = dims.masks[n][2 * g + 1]
            if lo == 0 and hi == dims.sizes[g]:
                continue
            level = max(level, l)
            # One unsigned comparison tests both bounds.
            var shifted = w.op(
                l, _R32, "sub.s32", String(t"{indices[g]}, {lo}")
            )
            var valid = w.op(
                l, _PRED, "setp.lt.u32", String(t"{shifted}, {hi - lo}")
            )
            if inside_mask:
                valid = w.op(
                    l, _PRED, "and.pred", String(t"{inside_mask}, {valid}")
                )
            inside_mask = valid
    if case .some(computed) = by:
        var checked = _check_index(w, level, computed, inside_mask)
        inside_mask = checked.valid
        index = w.op(
            level,
            _R32,
            "mad.lo.s32",
            String(t"{checked.value}, {computed.scale}, {index}"),
        )
    var base = w.op(0, _R64, "ld.param.u64", String(t"[in{n}]"))
    var at = w.address(level, base, index, dt.itemsize())
    return w.load(level, dt, at, inside_mask)


def _render_combine(
    plan: Plan, fold: String, tiling: Tiling, part_size: Int
) -> String:
    """`combine`: a thread per output reduces its parts."""
    var dt = plan.dtype
    var w = _Renderer()
    var block = w.op(0, _R32, "mov.u32", "%ctaid.x")
    var thread = w.op(0, _R32, "mov.u32", "%tid.x")
    var i = w.op(0, _R32, "mad.lo.u32", String(t"{block}, {THREADS}, {thread}"))
    var beyond = w.op(0, _PRED, "setp.ge.u32", String(t"{i}, {tiling.outputs}"))
    w.put(0, String(t"@{beyond} bra done;"))
    var parts = w.op(0, _R64, "ld.param.u64", "[parts]")
    # Blocks write the parts of an output side by side, and threads those of
    # all outputs.
    var first = i
    var step = part_size * tiling.outputs
    if tiling.by_block:
        first = w.op(0, _R32, "mul.lo.u32", String(t"{i}, {tiling.parts}"))
        step = part_size
    var at = w.address(0, parts, first, part_size)
    var total = w.op(0, _kind(dt), _move(dt), _identity(dt, plan.reduce_op))
    # Several at once, as a thread waits as long for one as for all of them;
    # then the rest.
    var groups = tiling.parts // _PARTS_AT_ONCE
    var rest = tiling.parts % _PARTS_AT_ONCE
    for count in [_PARTS_AT_ONCE, rest]:
        var looped = count == _PARTS_AT_ONCE
        if count == 0 or (looped and groups == 0):
            continue
        var left = w.op(0, _R32, "mov.b32", String(groups))
        if looped:
            w.put(0, "next:")
        var read = List[String]()
        for q in range(count):
            read.append(
                w.op(
                    0,
                    _kind(dt),
                    "ld.global." + _type(dt),
                    String(t"[{at}+{q * step}]"),
                )
            )
        for part in read:
            w.put(0, String(t"{fold} {total}, {total}, {part};"))
        if looped:
            w.put(0, String(t"add.s64 {at}, {at}, {count * step};"))
            w.put(0, String(t"sub.u32 {left}, {left}, 1;"))
            var more = w.op(0, _PRED, "setp.ne.u32", left + ", 0")
            w.put(0, String(t"@{more} bra next;"))
    if not dt.is_float():
        total = w.wrap(0, dt, total)
    var out_base = w.op(0, _R64, "ld.param.u64", "[out]")
    var to = w.address(0, out_base, i, plan.stored.itemsize())
    w.store(0, plan.stored, to, total)
    return (
        "\n.visible .entry combine(.param .u64 out, .param .u64 parts) {\n"
        + w.declarations()
        + w.before
        + "done: ret;\n}\n"
    )
