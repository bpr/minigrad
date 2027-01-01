# Design: `gather` and its gradient

Status: agreed 2026-12-22. All steps of the order of work are done, the GPU's
kernels on 2026-12-25.

## The problem

Before this, `take_rows` looked rows up by index, but at once, on the CPU
only, and with no gradient to the table. So:

- **An embedding was trained through a one-hot product** (the Python
  package's `nn.Embedding`). For 1,024 tokens, 50,257 words, and width
  768 that builds a 206 MB matrix and does 40 billion multiply-adds, to
  copy 3 MB. The gradient costs as much again.
- **On the GPU it raised.** The table had to be on the CPU.
- **Nothing fused with it**, and `x[index]` worked along dimension 0 only.

## Proposal in brief

Two graph operations, each the other's gradient:

| Operation | Value |
|---|---|
| `GATHER(x, index)`, dimension `d` | `out[.., i, ..] = x[.., index[.., i, ..], ..]` |
| `SCATTER_ADD(src, index)`, dimension `d`, size `V` | `out[.., index[.., i, ..], ..] += src[.., i, ..]`, from zeros |

Both become ordinary kernels. `GATHER` is a new kind of *load*, whose
position includes a value the kernel computed. `SCATTER_ADD` is a sum
whose *output* position does. The schedule cache, plan cache, and
`MiniJit` then need no new cases, and a `MiniJit` replay reads new indices
because the index is an input buffer like any other.

## The operations

**`index` has the shape of the result.** `x` has the same number of
dimensions, and the same sizes except along `d`. This one form covers the
rest, because the missing dimensions are added by `expand`, which costs
nothing:

- Embedding, `x` of `(V, D)` and `index` of `(B, T)`: reshape `index` to
  `(B T, 1)`, expand to `(B T, D)`, gather along 0, reshape to
  `(B, T, D)`. The kernel sees an index with stride 0 along `D`, so it
  copies whole rows.
- `torch.gather` where `index` is smaller than `x` in other dimensions:
  shrink `x` first.

**An index out of range is an error**, as in PyTorch, where tinygrad reads
zero. Pool threads cannot raise, so a kernel reads zero there, sets a flag,
and `run_kernel` raises once its threads are done. The error therefore
comes when the result is computed, not at the call. Negative indices are
out of range too: only `t[index]` counts them from the end. On the GPU the
value is zero; see there for the flag.

**Types.** `index` is `int32` or `int64`; the builder converts other
integers. `SCATTER_ADD` adds in the type `sum` would (`sum_acc_dtype`:
`float32` for 16-bit floats), and the result is converted back.

**Casts.** A gather from a cast is built as the cast of a gather, so
`w.float()[i]` with `int8` weights converts the rows it reads and not the
table. A gather from a constant is not folded to that constant, which
would skip the check of its indices.

## Gradients

In `_input_grads`:

- `GATHER`: `SCATTER_ADD(ctx, index)` for `x`, nothing for `index`.
- `SCATTER_ADD`: `GATHER(ctx, index)` for `src`, nothing for `index`.
  If `ctx` is a constant, so is this.

An index used twice gets both contributions, and second derivatives work.
The gradient of a table is dense, as it is now, and so is what the
optimizer does with it.

## Scheduling

**`GATHER` fuses like an elementwise operation**, with one restriction:
what `x` is made of, below its movements, must be a buffer. `group` makes
it a root otherwise, as it does for the operands of a contraction. The
index is any expression, so `(i < 0).where(i + V, i)` fuses.

**In `_emit`,** a `GATHER` seen through a chain emits its index through the
same chain. The view of `x` is that of the buffer below it after `x`'s own
movements, `v`, then these steps, then the chain's movements:

1. Keep `scale = v.strides[d]` and `limit = V`.
2. If `v` is masked, fail: `x` becomes a root and scheduling starts again,
   as for a reshape that does not fuse. A load has one mask, and it is
   needed for the pads above, where the index is not checked.
3. Shrink `d` to its first element and expand it to the index's size.

The load then reads `view(position) + index * scale`. A transposed,
flipped, or sliced table works, and every load is still one strided view.

A pad above a gather is safe to push down: the load is masked there and
reads zero. The mask must be tested before the index is used, since a
masked index means nothing.

**`SCATTER_ADD` is always a root**, like `REDUCE`. Its iteration shape is
the index's, with `d` reduced. What it adds and its index are both fused
into the kernel.

## Kernels and plans

- `Load` gains `scale` and `limit` (0 for an ordinary load).
- A new instruction, `K_GATHER`: load `b` at the position instruction `a`
  computes. Slot assignment and PTX levels treat every operand as an
  instruction, so they need a case for `b` (`Instr.operand`).
- Another, `K_SCATTER`, ends the program of a `SCATTER_ADD`: it adds the
  value of `a` to the output, moved by the index `b` computes. Being an
  instruction, it keeps both blocks alive until then.
- `Kernel` gains `scatter_size`, the output's size along `d`. `out_size`
  and the output's strides use it, as the output's shape no longer follows
  from the iteration's.
- `Kernel.key` includes all of these.

The index is itself a load, so two dimensions merge only if it too walks
them contiguously. For a scatter they must be neighbors in the output as
well: with one index along `d`, the dimensions around `d` are neighbors in
the iteration and not there.

## On the CPU

The odometer already keeps each load's position and mask. Added per block:

- **`K_GATHER`, index constant along the block** (embeddings): test the
  range once, then treat the row as an ordinary load. With stride 1 the
  register points into the table and nothing is copied twice.
- **`K_GATHER`, index varies**: a loop over the block that tests and reads
  each element.
- **`SCATTER_ADD`** has the same two cases: `accumulate_block` into the
  output's row, or a loop.

**Threads.** The two splits `run_plan` has are enough. A gather is split by
outer positions. A scatter is split by kept dimensions before `d`, or else
by blocks of the vector dimension: every thread walks all the indices and
adds to its own columns. No two threads touch one output, and each output
is summed in the same order as on one thread, so results still do not
depend on the thread count. The limit: columns are split in whole blocks of
256, so the gradient of a table narrower than 512 runs on one thread.

**Small rows.** Flattening short trailing dimensions through offset tables
is left out at first for these kernels, so a table of width 16 pays about
20 ns a row, where copying the row takes one or two. It can follow if
something needs it.

**Indices that are computed** are computed for every element of a block,
also when a whole row has the same one. So `t[index]`, which adds the
size to negative indices, takes about twice as long as `take_rows`
(59 µs instead of 26 for 1,024 rows of 768).

## On the GPU

- `K_GATHER` is `_render_load` with one more term in the address and one
  more condition in the mask. `can_run` counts `limit * scale` toward the
  32-bit reach.
- `SCATTER_ADD` runs a thread per element of the iteration and ends in
  `red.global.add` instead of a store. PTX has that instruction for 32 and
  64 bits. 16-bit floats are not needed, as sums are in `float32`; 8 and
  16-bit integers run on the CPU, on copies. The `f32` form flushes
  subnormal numbers to zero, which the CPU does not. The output is filled
  with zeros first (`Cuda.clear`).

**The order of atomic adds is not fixed**, so `float` gradients of a table
with repeated indices may differ in the last bits between two runs on the
GPU. Every other GPU kernel gives the same bits every time. PyTorch documents
the same of its `index_add_`. Sorting the indices first would avoid it, at
a cost.

**An index out of range** reads as zero or adds nothing. The first thread
to meet one notes it, with the size of its dimension, in GPU memory. The
next copy to the CPU (`Cuda.download`) raises the CPU's error and clears
the note. So the error comes late, maybe while an unrelated tensor is
read, and comes once: tensors computed with the bad index stay, with zeros
in its place. The GPU stays usable, which it does not after PyTorch's
device-side assert. The note is only read if a kernel that computes indices
has run since the last copy.

**Tested without a GPU**, by a stand-in for `libcuda`
(`tests/fakecuda`) that runs PTX on the CPU and checks every address, and by
compiling the programs with NVIDIA's `ptxas`. Then the tests passed on an A10 and `benchmarks/gpu_kernels.mojo`
ran there (2026-12-25): looking up 65,536 tokens of width 768 takes 0.93 ms,
and its gradient 1.62 ms, against 10.6 and 48.2 on 8 threads of its CPU.

## API

| | |
|---|---|
| `t.gather(dim, index)` | tinygrad's and PyTorch's |
| `t.scatter_reduce(dim, index, src, "sum")` | tinygrad's; other reductions raise |
| `t[index]`, an integer tensor of any shape | rows of dimension 0; negative indices count from the end |
| `t.take_rows(rows)` | kept, and lazy; indices of any shape, none negative |
| `nn.Embedding(vocab, width)` | new in Mojo; `weight` drawn as tinygrad draws it |

In Python, `Tensor.__getitem__` and `nn.Embedding` use these. There,
several tensors can index at once: they become one index into their
dimensions taken together. Each is first looked up in `arange` of its
dimension's size, in the same kernel, which counts it from the end and
checks it against its own dimension. Without that, `t[0, 5]` on a tensor
4 by 5 would read `t[1, 0]`.

`put_rows_` and `write_` stay as they are: they change memory in place,
which the graph never does. `sparse_categorical_crossentropy` keeps its
one-hot mask, which fuses; for a large vocabulary a gather may be faster,
but that wants measuring.

## Order of work

Each step leaves every test passing. All tests are small and on the CPU,
with `CUDA_VISIBLE_DEVICES=-1`.

1. **`GATHER`**: node, builder, scheduler, executor, `Tensor.gather`.
   Tests compare with plain loops over random shapes and dimensions; a
   table that is transposed, flipped, sliced, or padded along `d` and
   along others; pads above; an index that is an expression; repeated and
   out-of-range indices; a table of one row; and sizes past a block and
   past the threading threshold.
2. **`SCATTER_ADD` and both gradients.** `check_grad` with repeated
   indices, second derivatives, and equal bits at 1 and 8 threads.
3. **API**: `t[index]`, `nn.Embedding`, `take_rows` made lazy, with the
   `STEP_GATHER` tape step removed. Tests: an embedding trains, and
   matches the one-hot product; `MiniJit` replays with new indices; a
   training loop does not grow the graph or the plan cache; GPT-2's tests
   still pass.
4. **Python**, and the documents.
5. **PTX**, with tests that skip without a GPU, to run on a machine where
   that is safe.

## Considered and rejected

- **A kernel of its own for each, outside the planner** (the present
  `run_gather`, made lazy). Less to change in the planner, but nothing
  fuses, and the schedule cache, `MiniJit`, staging, and the GPU each need
  a second kind of step.
- **Recognizing a one-hot product and rewriting it**, as tinygrad does. It
  needs the symbolic simplifier tinygrad has and minigrad does not, and
  leaves the cost wherever the pattern is missed.
- **`SCATTER_ADD` as a sum over a one-hot mask.** It needs no new
  operation, but it is `V` times the work.
- **Sparse gradients.** Every optimizer would need a second path.

## Decisions

1. **An index out of range raises on the CPU**, as in PyTorch, when the
   result is computed. tinygrad reads zero, which hides mistakes. To be
   recorded in `docs/differences-from-tinygrad.md`.
2. **`take_rows` becomes lazy**, in step 3. It gains a gradient and works on
   the GPU, and a bad index still raises, but later. A lookup in a buffer
   that `write_` changes before the result is realized sees the new values,
   as every lazy operation does. GPT-2 looks up only weights, so it is not
   affected.
3. **The GPU's scatter may differ in the last bits between runs.** Recorded
   in `docs/differences-from-tinygrad.md`.
