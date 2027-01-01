# AGENTS.md

Project context for AI coding assistants working on minigrad.
Tool-specific workflow instructions live in each tool's own file, e.g.
CLAUDE.md.

## What this is

minigrad is a tensor library with automatic differentiation, written in
Mojo and modeled on [tinygrad](https://github.com/tinygrad/tinygrad). It
is a new implementation with compatibility goals, not a line-by-line
port: it keeps tinygrad's mental model (a small tensor API, lazy
evaluation, an inspectable graph, gradients as graph transformations,
aggressive fusion) and replaces the implementation underneath.

- tinygrad source (the reference for API names and semantics):
  `~/src/python/tinygrad`
- The brief this project follows, including what would count as
  success: `~/markdown/tinygrad-mojo.md`
- `docs/architecture.md`: how the pieces fit, and why.
- `docs/plan.md`: what is not done yet, in rough order, and designs that
  were tried and rejected. Check it before proposing a design change.
- `docs/differences-from-tinygrad.md`: every deliberate deviation.
- `benchmarks/README.md`: the numbers, and how to reproduce them.

## Commands

All tooling runs through pixi (linux-64, linux-aarch64, and osx-arm64):

```sh
pixi install                 # Mojo 1.3.0, and molina from Mojo Forge
pixi run test                # every tests/test_*.mojo
pixi run test tests/test_view.mojo   # one file
pixi run test-gpu            # the tests that need a GPU, without one (Linux, g++ 13)
pixi run format              # mojo format
pixi run doc-check           # doc string warnings: must be none
pixi run package             # build/minigrad.mojoc
pixi run python-build        # python/minigrad/_ext.so, the Python bindings' engine
pixi run python-test         # python/tests (unittest, against NumPy)
```

Run a program against the source tree with `-I .`:

```sh
pixi run mojo run -I . examples/mnist.mojo
pixi run mojo build -I . -o build/mlp benchmarks/mlp_step.mojo
MINIGRAD_DEBUG=2 build/mlp   # print every kernel run (and MiniJit replay step), with its time
MINIGRAD_THREADS=1 build/mlp # cap the threads of every kernel
MINIGRAD_CUDA_MEMORY=1024 build/mlp # cap the GPU memory held, in MiB
                                    # (default: 75% of what is free)
MINIGRAD_MATMUL_PRECISION=medium build/mlp # round GPU products to bfloat16
                                    # ("high": TF32; default "highest": no)
```

Tests import `tests/helpers.mojo`, so they need `-I tests` as well
(`tests/run_all.sh` passes it).

## Tech stack

- Mojo 1.3 (stable), managed with pixi. The engine has one other
  dependency, and needs no MAX, no Python, no C compiler at run time.
  That one is `libc` (https://github.com/magmalake/libc.mojo), from Mojo
  Forge as sources: it declares each C function once, since Mojo rejects a
  program with two different declarations of one. Call C functions through
  it, not with `external_call`.
  `minigrad.linalg` uses the dense routines of molina
  (https://github.com/bpr/molina, a sibling checkout at `../molina`),
  the linear algebra split out of MojoDEC. It comes from Mojo Forge as
  sources, installed where Mojo finds them, so no `-I` is needed;
  `pixi update molina` takes a newer release. To work on both at once,
  set the dependency to `{ path = "../molina" }` locally and don't
  commit that. molina needs no MAX (its parallel loops run on its own
  POSIX-threads pool). The Python bindings use the pixi environment's
  Python and NumPy (NumPy is optional for the package itself).
- `.github/workflows/test.yml` runs the tests on GitHub, on Linux x86-64,
  Linux ARM, and macOS, for each push to `master` and each pull request; the
  job `nightly` runs them every Monday with the newest Mojo nightly. The
  machines have no GPU: tests that need one skip themselves in `test`, and
  run in the job `gpu` (Linux only) with `pixi run test-gpu`.
- Stdlib sources: `~/src/mojo/repos/modular/Mojo/stdlib/std`
- Language docs and changelog: `~/src/mojo/repos/modular/Mojo/docs`
  (`docs/site/reference/cheat-sheets/` is the fastest way in; check
  these when unsure of an API, the language changes monthly).
- Modular's official agent skills
  ([modular/skills](https://github.com/modular/skills)) are cloned at
  `~/src/mojo/repos/skills` and linked into `~/.claude/skills/`;
  elsewhere, install them with `npx skills add modular/skills`.
  `mojo-syntax` corrects outdated Mojo: read it before writing Mojo here;
  `mojo-python-interop` covers the extension module in `python/minigrad/`.
  This repository's own skills, `.claude/skills/mojo-code-style` and
  `.claude/skills/mojo-docstring-style`, apply Modular's stdlib code and
  docstring style guides with this project's exceptions; other agents can
  read their `SKILL.md` files directly.

## Project layout

| Path | Contents |
|---|---|
| `minigrad/errors.mojo` | `TensorError`, which everything here raises, with its kind; `JsonError` |
| `minigrad/dtype.mojo` | `DT`, the element types, and their promotion lattice |
| `minigrad/device.mojo` | `Device`: the CPU, or the first NVIDIA GPU |
| `minigrad/view.mojo` | `View`: strided, masked views; every movement op as a view-to-view map |
| `minigrad/graph.mojo` | The node arena: hash-consing, reference counts, buffers and their pool |
| `minigrad/uop.mojo` | `UOp`, a counted handle to a node, and the node-building operations (shape checks, constant folding) |
| `minigrad/gradient.mojo` | Reverse-mode differentiation as a graph transformation |
| `minigrad/schedule.mojo` | Graph to kernels: which nodes get buffers, fusion, execution order |
| `minigrad/runtime/kernel.mojo` | `Kernel`, `Plan`, `make_plan` (lowering), `run_plan` (the executor) |
| `minigrad/runtime/blockops.mojo` | Typed SIMD loops over one block: the executor's instruction set |
| `minigrad/runtime/gemm.mojo` | The tuned matrix-multiply kernel (also runs convolutions), and its matrix-vector path |
| `minigrad/runtime/ptx.mojo` | Writes a plan's kernel as PTX: elementwise and reductions |
| `minigrad/runtime/contraction.mojo` | PTX for matrix products and convolutions, in tiles, on tensor cores if they may round |
| `minigrad/runtime/dense.mojo` | PTX for products of dense `bfloat16` matrices, on tensor cores: faster, and without tables |
| `minigrad/runtime/gpu.mojo` | Compiles GPU kernels, one for each plan, and launches them |
| `minigrad/runtime/cuda.mojo` | The GPU through `libcuda`: memory in pages, copies, compiling and launching PTX |
| `minigrad/runtime/arena.mojo` | Where each GPU tensor goes in the range of addresses; needs no GPU |
| `minigrad/runtime/pool.mojo` | The persistent thread pool: `run_parallel[task](ctx, n)` |
| `minigrad/tensor.mojo` | `Tensor`: the user API |
| `minigrad/autocast.mojo` | `autocast`: mixed precision, chosen while the graph is built |
| `minigrad/nn/` | Layers (`Linear`, `Embedding`, `Conv2d`, `BatchNorm`, `LayerNorm`) and optimizers (`SGD`, `Adam`, `AdamW`) |
| `minigrad/datasets.mojo` | MNIST loader |
| `minigrad/nn/__init__.mojo` (end) | `quantize_int8`: symmetric int8 with a scale per output |
| `minigrad/jit.mojo` | `MiniJit`: capture a step function's kernels and eager operations, then replay them |
| `minigrad/linalg.mojo` | Eager dense linear algebra: `solve`, `det`, `inv`, `cholesky`, `eigh` (molina's, on tensors) |
| `minigrad/json.mojo`, `minigrad/safetensors.mojo` | A minimal JSON reader; reading safetensors weights |
| `minigrad/llm/` | `bpe.mojo` (GPT-2's tokenizer), `gpt2.mojo` (the model, with a key-value cache per slot), `batching.mojo` (`Batcher`: continuous batching) |
| `python/minigrad/` | The Python package: `_ext.mojo` (the extension module: handles and dispatch by name), `tensor.py` (tinygrad's `Tensor` API), `jit.py` (`TinyJit` over `MiniJit`), `nn/` (layers, optimizers, `state`, `datasets`). `docs/python.md` |
| `python/tests/` | The Python package against NumPy |
| `tests/` | One `test_*.mojo` per area; `helpers.mojo` has `assert_close`; `fakecuda/` runs the GPU tests without a GPU |
| `examples/` | `mnist.mojo`, `gpt2.mojo` (need `examples/get_mnist.sh`, `examples/get_gpt2.sh` first) |
| `benchmarks/` | Mojo programs and their tinygrad counterparts in `benchmarks/tinygrad/` |

## Architecture in one page

See `docs/architecture.md` for the reasoning. The path of a computation:

1. **Tensor ops build nodes.** `Tensor` wraps an `ArcPointer[TensorCell]`
   (copies of a tensor are the same tensor, like Python references); the
   cell holds a `UOp`, a counted handle to a node id in the global
   `Graph` arena. Nodes are hash-consed, so equal expressions are one
   node. Builders fold constants and identities (`x * 1`, no-op
   movements) as they go.
2. **`backward` builds more nodes.** `compute_gradients` walks the graph
   from the loss down, emitting gradient nodes per op. Gradients are
   stored per tensor in the graph's `grad_slots` (a tensor that requires
   a gradient registers a slot).
3. **`realize` schedules.** `schedule.mojo` sorts the unrealized graph,
   picks kernel roots (requested nodes, reductions, `CONTIGUOUS`, nodes
   read by more than one kernel, operands of contractions), and builds a
   `Kernel` per root: an SSA program of elementwise instructions over
   *loads*. Movement ops never become instructions: they are collected
   on the way down and applied to the identity `View` of the buffer at
   the bottom, so a load is one strided view. If a reshape (or a window
   over a padded view) cannot be expressed as one view, the node below
   it becomes a root and scheduling restarts.
4. **Kernels are lowered to plans, once.** `make_plan` turns a kernel
   into loops; plans are cached by the kernel's structure (not its
   buffers, not its constants' values), so a training loop builds each
   plan once. Three execution shapes, chosen per kernel:
   - *contraction* (`sum_k A[b,i,k] B[b,k,j]`, which covers matmul, its
     gradients, convolution, and attention): offset tables for
     `gemm.mojo`, one product per batch index `b`. Up to 16 rows, `gemm`
     streams B once (matrix-vector); otherwise it tiles;
   - *one vector dimension*: an odometer over the other dimensions, and
     blocks of 256 along the vector one;
   - *flattened*: when the best single dimension is short, trailing
     dimensions are flattened into the vector one through offset tables,
     with segmented reduction.
5. **The executor runs blocks.** Each instruction is one typed SIMD loop
   over a block (`blockops.mojo`); temporaries stay in L1.
6. **Roots become buffers in place.** `Graph.become_buffer` rewrites the
   root node into a `BUFFER` node; nodes that read it need no patching.

Design points that span several files:

- **Buffers are immutable.** There is no in-place assignment in the
  engine; `Tensor.assign` points the tensor at a new node. This is what
  makes hash-consing sound (two tensors with equal values may share a
  buffer). It was not always so: see `docs/plan.md`, rejected designs.
- **Realizing a node ends its history.** A realized node is a buffer;
  gradients do not flow through it. Nothing in a forward pass may
  realize (`BatchNorm` once did, and trained to 89% instead of 98%).
  State a layer updates is left lazy and listed in `parameters()` with
  `requires_grad_(False)`; the optimizer's step realizes it.
- **Parameters have nodes of their own.** `requires_grad_` wraps a
  constant or already-claimed node in `CONTIGUOUS` (never hash-consed),
  so equal-valued parameters get separate gradients and constants are
  not folded away.
- **`conv2d` marks its result with a `CONV` node** so `gradient` can
  build the transposed convolution instead of differentiating through
  the windows. The scheduler looks through the marker.
- **Reductions are always kernel roots**, so elementwise work after a
  reduction is a second kernel. Fusing it is in the plan.
- **Padding before a convolution is a copy.** `View.window` refuses a
  masked view, so the padded input is materialized first.
- **Constants live in the graph as `CONST` reshaped and expanded**; a
  padded constant is read from a one-element buffer through a masked
  view.
- **Reference counts**: a node's `rc` counts `UOp` handles and parent
  nodes. Gradient slots hold a raw id with a manual `incref`/`decref`.
- **In-place writes sit outside the graph**: `write_` (a range, for
  key-value caches) and `put_rows_` (scattered rows, for a batch's
  caches) run at once. Their targets must own their buffers. Views of a
  written tensor see the writes, and so does a lazy lookup in it that
  has not run yet. Both take indices as tensors so `MiniJit` replays
  them, as does the lazy `take_rows`.
- **GPT-2 batches by slots**: caches are `(batch * max_context,
  n_embd)`, slot `s` at row `s * max_context`; `forward(..., slot=s)`
  prefills one sequence, `decode_batch` steps slots `0 .. B-1`.
- **Weights in lower precision are a cast, not a format.** A
  contraction operand may be a cast of a buffer (`float16`, `bfloat16`,
  `int8` into a `float32` kernel): the scheduler leaves it unmaterialized,
  the planner makes it `gemm`'s B, and `gemm[dt, bdt]` converts B as it
  packs or streams it. `x.dot(w)` with a 16-bit `w` gets this from type
  promotion; int8 is `x.dot(q) * scale`. GPT-2's `Weight` struct wraps
  it. The test for exactness: stored natively must equal float32
  weights rounded the same way (`test_gpt2_perplexity`).
- **Schedules are cached by the graph's structure** (`realize`,
  `_signature`): a hit replays recorded kernels against the current
  nodes. Keep step graphs structurally stable: values that change every
  step belong in tensors (Adam's `b1_t`), not constants, and shapes in
  decode change only every 64 positions (`DECODE_ROWS`).
  `MINIGRAD_SCHEDULE_CACHE=0` turns the cache off for comparison.
- **`minigrad/linalg.mojo` wraps molina's `molina/dense.mojo`**
  (pivoted LU, Cholesky, `tred2`/`tql2` `eigh`): tensors go to
  `RealArray` by `tolist`, and back by `Tensor.from_list`. It replaced a
  copy of MojoDEC's `dense.mojo` (same bits); fixes go to molina, in
  `../molina`, with its tests; then, once released, `pixi update molina`.
  minigrad has no test of the wrapper.
- **`MiniJit` replays a tape** recorded in `runtime().tape` while
  `recording` is set: kernels (from `schedule._run`) and in-place writes
  (`_record` in `tensor.mojo`), by buffer id. Captured buffers are held
  (`Graph.hold`; `write_`'s ownership check subtracts holds). `assign`
  and `+=` record state during a capture (`jit_state()`), copied back after
  each replay. A tensor the step made itself (`TensorCell.born`) is not
  state for `+=`. Anything new that touches memory outside a kernel must record
  itself, or replays silently skip it.
- **A pad cannot sit over an op that turns zeros into nonzeros**
  (`exp`, `log`, reciprocal, division, modulo, `pow`, equality):
  pads move down to the loads, where masked elements read 0, so
  `pad(exp(x))` would read `exp(0)`. `_emit` forces such an op to be a
  root (`_breaks_zeros`), and the pad applies to its buffer. A new
  elementwise op with `f(0) != 0` must be added there.
- **A contraction operand stays a cast only if `gemm` converts it**
  (float16, bfloat16 or int8 into float32); any other cast
  (uint8 images, say) is materialized first, or the product falls to
  the block executor at a tenth of the speed. `UOp.cast` converts
  below movements that keep every element (all but `SHRINK`), so that
  buffer is the images, not their broadcast windows.
- **A kernel computes in one type and may store another**: `Kernel.dtype`
  and `Kernel.stored`. Sums of 16-bit floats run in `float32`, and the cast
  back is the kernel's root (`_store_narrow`). Use `stored` for sizes of
  the output.
- **`autocast` has a rule for each operation, in `tensor.mojo`**
  (`_for_product`, `_in_full`), after PyTorch's lists. A new operation that
  needs precision needs one, and a case in `tests/test_autocast.mojo`.
- **Python bindings are two layers**: `_ext.mojo` converts and
  dispatches, the Python package does the API. Anything a tensor
  method needs that the engine lacks goes in Python when it composes
  from existing operations, in Mojo (plus one `_ext` line) when not.
  Rebuild `_ext.so` after any change to the engine.
- **GPU tensors** (`docs/architecture.md`, "Every node has a device"):
  never read `Buffer.ptr` directly; `Graph.buffer_ptr` checks that the CPU
  can. Read values through `Tensor._host_uop`, and end with `_ = u^`,
  since a copy from the GPU has no other handle. An operation that makes a
  tensor of its own (`arange` in `argmax`) puts it beside its input with
  `_beside`. The GPU also drives the display here: cap memory in tests and
  keep kernels short. A new elementwise operation needs a case in
  `runtime/ptx.mojo` as well as in `blockops.mojo`, and one in
  `tests/test_gpu_kernels.mojo`. Small products run as plain reductions;
  `runtime()[].tile_all_products` sends them to the contraction kernel.
  A GPU kernel cannot raise: a bad index is noted in GPU memory and raised
  by the next `Cuda.download`. A test that expects one must read a result.
- **Threads come from one pool** (`runtime/pool.mojo`), used by `gemm`,
  batched products, and block kernels of 32K loop elements or more. Jobs
  are split into several chunks per thread where that costs nothing, so
  one preempted thread holds up only a small share. Chunks never split
  one output's sum, so results do not depend on the thread count, which
  the pool lowers by itself while other programs keep the processors busy
  (`threads_in_use`). Time CPU code on an idle machine.
- **One source for every platform**: no system calls of one system, no CPU
  intrinsics, no branches for a platform. The pool calls only POSIX functions.
  If one source can't do it, use MAX before platform-specific code. What
  threads share without a lock is `Atomic`: ARM does not keep plain writes in
  order. `mojo build --sanitize thread` finds those that are not; run the
  program under `setarch -R`.

## Mojo traps this project has hit

Each of these cost a debugging session.

- **Handles die at their last use.** Mojo destroys a value right after
  its last use, not at the end of the scope. `f(x.id)` can therefore
  free node `x` before `f` runs. Pass `UOp` handles, never bare ids, to
  anything that creates nodes (`UOp._make1(..., a)` exists for this).
  The same rule makes "at the end of the test, nothing leaked" checks
  see zero live nodes: sample inside the loop.
- **`x.id` is not a use of `x` either.** In `f(g.buffer_ptr(a.id),
  g.buffer_ptr(b.id))` the handle `a` can be destroyed (freeing its node)
  right after `a.id` is read; `write_` crashed this way. End such code
  with `_ = a^` to keep the handle to that point.
- **An address passed as an `Int` does not keep its value alive.** In
  `run_parallel[t](Int(jobs.unsafe_ptr()), n)` the conversion is the
  last use of `jobs`, so the list may be freed (or, for a stack struct,
  its stores optimized away) before the tasks read it. Write
  `_ = jobs^` after the call. It cost a crash in release builds only
  and silently wrong results (zeros) in another case. Even with
  `_ = x^`, a struct on the stack reached through `Int(Pointer(to=x))`
  was read with a stale field: `run_plan` ran every product on one
  thread from the pool's arrival until found. Keep such arguments in a `List` and pass
  `Int(list.unsafe_ptr())`, or pass plain values directly.
- **`mojo run` unmaps the program's code at exit.** Threads still
  running it then crash the process after `main` returns. The pool is
  registered with `_get_global`'s destroy hook, which stops and joins
  its threads first; any new long-lived thread needs the same.
- `fn` is still a keyword: it cannot name a parameter or a field.
- **References into the arena dangle.** `graph()[].nodes[i].shape` is a
  reference into a `List` that reallocates when a node is added. Copy
  (`x.shape()`) before calling anything that builds nodes. Passing such a
  reference to `View` methods is fine: they do not touch the graph.
- **Offset tables can be negative** (a flipped view walks backward), so
  -1 is not a usable "masked" marker: use `MASKED`.
- `out` is a keyword (an argument convention): it cannot name an
  argument.
- `for x in list` needs `Copyable` elements; iterate by index over
  `List[Kernel]` and friends, and bind with `ref`.
- t-strings take no format specifiers (`{x:>10}` is an error).
- A generic function that calls `exp`, `log`, ... needs evidence that
  its dtype is a float: `where dt.is_floating_point()`, or a
  `comptime if dt.is_floating_point():` branch.
- Runtime dispatch to a function generic over `DType` is a
  `comptime for c in range(DT.COUNT): if dt.code == c: f[mojo_dtype(c)](...)`.
- Converting pointer origins is painful; when a pointer must cross a
  thread or a struct boundary, pass its address as an `Int` and rebuild
  it with `Pointer[T, MutUnsafeUntrackedOrigin](unsafe_from_address=...)`.
- `Pointer` arithmetic is `p.unsafe_offset(i)`, and an element is
  `p.unsafe_offset(i)[]`; `+`, `p[i]`, and `p[unsafe_offset=i]` are
  deprecated in 1.3 or 1.4.
- Mojo has no global variables. The graph and the runtime are
  `std.ffi._Global` singletons (`graph()`, `runtime()`), about 5 ns per
  access: fetch the pointer once in a hot function.
- `TestSuite`'s per-test timings are not reliable (it reported 325 s for
  a test file that ran in 0.4 s); use `time` on a built binary or
  `perf_counter_ns` when measuring.
- **Benchmarks on this machine are noisy.** The CPU governor is
  `powersave` (idle cores sit at 600 MHz and a lone thread can land on
  one), and other sessions compile in bursts. Take numbers only when
  `/proc/loadavg` is below 1, report medians over many steps, and
  distrust a single-threaded figure with a large gap to its minimum.
  The benchmark machine is a laptop (`benchmarks/README.md`): under
  load it boosts for about ten seconds, then a power limit cuts the
  clock by 25-30%, so the second of two back-to-back runs looks slower.
  Compare builds with short runs, 30 s pauses, and alternating order.
- Integer division by zero in a SIMD loop traps the process; the integer
  division loops are scalar and exact for that reason.

## Coding standards

- Follow Modular's stdlib code and docstring style guides as
  `.claude/skills/mojo-code-style/SKILL.md` and
  `.claude/skills/mojo-docstring-style/SKILL.md` apply them here: they
  hold the current guides and list where this project departs from them.
- Use American spelling everywhere.
- Return a small struct with named fields rather than a tuple.
- Public symbols get Google-style doc strings (`Args:`, `Returns:`,
  `Raises:`). Comments say what the code does or why, not how it came
  to be.
- Follow tinygrad's names and semantics in the `Tensor` API unless
  `docs/differences-from-tinygrad.md` records a reason not to; record
  each new deviation there.
- Every execution path in the executor needs a test that reaches it with
  sizes past its boundaries (`tests/test_engine.mojo`); small tensors
  only exercise the trivial path.

## Testing

- Each test file ends with
  `TestSuite.discover_tests[__functions_in_module()]().run()`.
- `tests/test_view.mojo` checks the view algebra against a dense table
  of source indices over random chains of movement ops. Extend the
  reference when adding a movement op.
- `tests/test_gradient.mojo` and `tests/test_conv.mojo` check gradients
  against central finite differences in float64 (`check_grad`). A new
  differentiable op gets a case there.
- `tests/test_engine.mojo` compares the executor with plain loops on
  sizes that cross block, tile, and thread boundaries.
- `tests/test_nn.mojo` includes the loop invariants: a training loop
  must not grow the graph, the buffer table, or the plan cache.
- `tests/test_llm.mojo` covers JSON, safetensors, `write_`/`take_rows`,
  attention against a direct computation, and the pool; with
  `data/gpt2` present, the tokenizer against tiktoken's ids and GPT-2's
  greedy output against tinygrad's.
- `pixi run test-gpu [FILES]` runs the tests that need a GPU on
  `tests/fakecuda/fake.cpp`, a stand-in for `libcuda` that runs PTX on the
  CPU and checks every address. It knows only the driver calls and the
  instructions minigrad uses, and aborts on others: a kernel that uses a new
  one needs it there too, written from NVIDIA's PTX manual. It shows that
  results are right, not that `ptxas` takes the PTX, nor how fast it is. A
  new test file that uses the GPU goes in the list in
  `tests/fakecuda/run.sh`.
- Larger checks against references live in the benchmark harness:
  `benchmarks/gpt2_bench.mojo` and `benchmarks/tinygrad/gpt2_bench.py`
  have matching `logits` and `greedy` actions (see
  `benchmarks/README.md`).

## Working alongside other sessions

Other sessions run Mojo builds and tests in the sibling projects
(`../MojoDEC`, `../molina`, `../proptest`) at the same time. Never kill processes by
name or pattern (`pkill -f mojo`, `kill $(pgrep ...)`): kill only a PID
this session started, and run anything that might hang under `timeout`.
