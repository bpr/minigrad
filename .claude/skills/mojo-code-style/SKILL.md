---
name: mojo-code-style
description: "Applies Modular's Mojo standard library code style guide, with this project's exceptions, to Mojo code. Use when writing, reviewing, or refactoring Mojo in this repository: names, struct layout and banner comments, imports, copies, errors and raises, Optional handling, match, t-strings, assertions, unsafe calls, tests, and benchmarks. Use it together with mojo-syntax; for doc strings, also use mojo-docstring-style."
---

# Mojo code style

This project follows Modular's
[stdlib code style guide](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/code-style.md), copied whole in
`references/code-style.md`. This file condenses it and says where this
project departs from it. Read the reference when a rule here is unclear
or a case isn't covered, and load the `mojo-syntax` skill for the
language itself.

## Precedence

1. The compiler, for the toolchain `pixi.toml` and `pixi.lock` pin. The
   guide tracks Mojo's `main` branch; when this project's Mojo rejects a
   construct the guide prefers, write what compiles.
2. This project's rules: the "This project" section below and the files
   it names. Where they differ from the guide, they win.
3. The guide.

Apply the guide to new and changed code. Don't restyle code you aren't
otherwise changing unless the user asks: a style migration is a change of
its own.

## The guide in brief

- **Formatting.** `mojo format` (`pixi run format`) decides it; code
  stays within 80 columns. Use vertical whitespace only to separate
  logical sections.
- **Names.** `PascalCase`: structs, traits, enums, unions, type
  parameters and parameter packs, function-type parameters
  (`Cond: def() -> Bool`), `comptime` type aliases and type generators
  (in structs too), local `comptime` types. `snake_case`: functions,
  methods, fields, arguments, value and origin parameters, thin function
  parameters, enum and union cases, and `comptime` values and value
  generators. C FFI bindings may keep
  the C spelling.
- **Type parameters.** Short conventional names (`T`, `U`, `V`; `K`
  and `V` for maps; `E` for errors; `Ts` for a pack) unless several of
  them make the roles hard to tell apart. Type parameters come before
  value parameters. An inferred type parameter used only once is
  written `Some[Trait]`.
- **Struct layout.** Banner comments, in this order, leaving out empty
  ones: Comptime members, Fields, Life cycle methods, Factory methods,
  Operator dunders, Trait implementations, Methods.
- **Copies.** Copy with `value.copy()`, not `T(copy=value)`. A new type
  is `Copyable` but not `ImplicitlyCopyable` unless its copy is O(1).
- **Messages.** Build them with a t-string,
  `Error(t"expected {expected} but got {actual}")`, not variadic
  `Writable` arguments.
- **Branching.** `match` (or `comptime match`) when several branches
  test one value; `|` joins cases that share a body.
- **Optional.** Never test and then call `value()`. Use
  `opt.or_else(default)`; `guard case .some(x) = opt else:` when the
  absent case leaves the scope (and `abort("<reason>")` when it can't
  happen); `if case .some(x) = opt:`; or `match`.
- **Errors.** A library API raises a typed error (`raises ParseError`);
  plain `raises` belongs only in `main` and tests.
- **Imports.** Import each name you use, through the `std` package for
  the standard library, sorted; no `import *`.
- **Assertions.** Use `debug_assert` freely. Its message gives the
  expected and actual values and allocates nothing; put an expensive
  check in a closure.
- **Unsafe code.** Put a `# SAFETY:` comment above every `unsafe_` call,
  stating the facts that make it sound at that call site. One comment
  may cover consecutive calls made safe by the same facts.
- **Target-specific code.** A `comptime if` on a vendor never falls
  through to another vendor in `else`; end with
  `CompilationTarget.unsupported_target_error()` unless the `else` is a
  generic fallback.
- **Tests.** Files are named `test_*.mojo`, use the `std.testing`
  assertions, and run from
  `TestSuite.discover_tests[__functions_in_module()]().run()`. Check a
  raised error by type (`assert_raises[T]()`, `error=`, `check=`), never
  by message (`contains=`) or with a bare `assert_raises()`.
- **Benchmarks.** Files are named `bench_*.mojo` and use the `benchmark`
  module.

Stdlib-only rules don't apply here: the Modular license header (keep
this project's header; copy it from a neighboring file), the rule that
`std` is a leaf dependency, the `stdlib/std` and `test/` layout, and
Bazel.

## This project

- [AGENTS.md](../../../AGENTS.md), "Coding standards", adds: American
  spelling; a small struct with named fields rather than a tuple;
  tinygrad's names and semantics in the `Tensor` API unless
  `docs/differences-from-tinygrad.md` records a reason; every executor
  path tested past its size boundaries.
- **`comptime` values are `SCREAMING_SNAKE_CASE`** here (`OP_ADD` and the other opcodes in `minigrad/graph.mojo`),
  where the guide now says `snake_case`. The user decided that public
  names like these stay: the rule is mostly for internal code, and names
  that match an external API may be excepted. Existing internal ones are
  not renamed either unless the user asks.
- **The library raises `TensorError`** (`minigrad/errors.mojo`), private
  functions too: `raise TensorError(.shape, message)`. The JSON
  reader raises `JsonError`, which converts to it, as does `IOError`.
  `MiniJit` runs step functions that raise anything, and reports other
  errors as `.external`. `python/minigrad/_ext.mojo` keeps plain `Error`,
  which Mojo's Python bindings turn into exceptions.
  Tests check the kind:
  `assert_raises(check=lambda (e: TensorError): e.kind == .shape)`. A helper
  called inside that block must be `raises TensorError` as well, or the
  block raises plain `Error` and the check never sees the error.
- **Hot loops keep their spelling.** In `gemm.mojo` and `kernel.mojo`,
  run-time `ceildiv`, `align_up`, and `clamp` changed the generated
  code; compare the assembly before replacing the open-coded forms.
- **Executor buffers are not `ImmPointer`.** Its loads default to
  `invariant`, which is wrong for scratch blocks that are written again.
- **t-strings take no format specifiers** (`{x:>10}` is an error); see
  AGENTS.md, "Mojo traps this project has hit".
- **Python interop.** `python/minigrad/_ext.mojo` is a Python extension
  module; load the `mojo-python-interop` skill there.
- Run `pixi run format` and `pixi run test` before calling a change
  done.

## Refreshing the guide

`references/code-style.md` is the upstream
[`code-style.md`](https://github.com/modular/modular/blob/main/Mojo/docs/contributing/stdlib/code-style.md) at modular/modular `30aec897270`
(2026-12-27), unchanged. To update it, from the repository root:

```sh
git -C ~/src/mojo/repos/modular fetch origin main
git -C ~/src/mojo/repos/modular show \
    origin/main:Mojo/docs/contributing/stdlib/code-style.md \
    > .claude/skills/mojo-code-style/references/code-style.md
```

Then update the summary above and check "This project" for new conflicts.
