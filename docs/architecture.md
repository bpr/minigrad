# Architecture

minigrad keeps tinygrad's model of computation and changes what it is
made of. This page follows one computation from the user's code to
machine loops and says, at each step, what the design is and why.

```
Tensor ops ──► graph of nodes ──► kernels ──► plans ──► block loops / gemm
   (tensor)     (graph, uop)     (schedule)   (kernel)   (blockops, gemm)
                    ▲
                    └── backward adds gradient nodes (gradient)
```

## The graph

Every operation appends a `Node` to one process-wide arena
(`minigrad/graph.mojo`). A node is an operation code, an element type, a
shape, up to three input ids, and a few integers of argument. Three
properties of the arena carry most of the design.

**Integer ids, dense arrays.** Traversals (`toposort`) mark visits in an
array indexed by node id and stamped with an epoch, and record each
node's position in the order in a second array. The scheduler's per-node
state is then plain lists indexed by position: no hashing in the inner
loops.

**Hash-consing.** `Graph.add` looks the node up by (operation, type,
inputs, argument) before creating it, so building an expression twice
yields one node. A gradient graph repeats large parts of the forward
graph (the ReLU mask, the softmax, every broadcast); they are shared as
they are built, with no separate common-subexpression pass.

**Reference counting.** A node's count is the number of `UOp` handles
and parent nodes that refer to it. When it drops to zero the slot goes
on a free list and its inputs are released, iteratively. A training loop
therefore runs in a bounded arena; `tests/test_nn.mojo` checks that the
node count, buffer count, and plan count are identical at steps 5
and 19.

Mojo structs cannot refer to themselves through `ArcPointer` (the
compiler cannot derive the destructor of a recursive type), which is one
reason the graph is an arena of ids rather than a web of
reference-counted objects. The other reasons are the three above.

### Realization rewrites nodes in place

When a node is computed, `become_buffer` turns that same node into a
`BUFFER` node. Everything that had it as an input now reads memory. There
is no substitution map and no second graph.

### Buffers never change

Nothing writes to a buffer after the kernel that fills it. `Tensor.assign`
points the tensor at a new node. This is a deliberate difference from
tinygrad, and the reason is hash-consing: two tensors built from equal
expressions are one node and so share one buffer, and an in-place write
through one would change the other. (The first version had in-place
assignment; it broke `BatchNorm`, whose `bias` and `running_mean` are both
"three zeros".) The cost is that an optimizer step writes parameters to
fresh memory from the pool rather than over the old values.

### Every node has a device

A node is on the device of its inputs; `COPY`, which `Tensor.to` builds,
is the one node on another. Mixing devices raises when the graph is built,
as a shape mismatch does. Constants are on no device (`Device.ANY`) and
combine with either; what is computed from them alone lands on the CPU,
and a GPU kernel that reads it gets a copy.

A `COPY` always reads a buffer or a `CONTIGUOUS`, so rearranging happens
on the source's device and the copy itself is one transfer. All kernels
pass through `schedule.run_kernel`, which is where a device is chosen.

GPU kernels are generated from the same plans, but from `Plan.dims`, the
merged dimensions before loops are chosen for the CPU. `runtime/ptx.mojo`
writes the text, and `runtime/gpu.mojo` compiles it on a plan's first run
and keeps it. Large `float32` products take the kernel of
`runtime/contraction.mojo` instead, which reads the plan's offset tables.
If `set_float32_matmul_precision` allows it to round the operands, that
kernel runs on tensor cores (NVIDIA's Ampere or newer). The precision is
looked up when a kernel is launched, so plans, schedules, and captured
steps do not depend on it. Operands that fit in the 16 bits tensor cores
read (`bfloat16`, `int8`, and in TF32 `float16`) lose nothing there, and
always run on them. Two dense `bfloat16` matrices, which is what linear
layers multiply under `autocast`, have a kernel of their own,
`runtime/dense.mojo`: it needs no tables, so it loads 8 elements at a time.
The other kernel, which loads them one by one, takes up to 4 times as long. For the same reason `UOp.cast` leaves a
conversion to `float32` above reshapes and permutations: what is stored for a
product is then the `bfloat16` below it.

A reduction reads memory in rows whichever dimension it is over
(`choose_tiling`): the sum of each column is divided among threads that each
add up a part of one column, beside threads that have its neighbors.

A kernel whose indices do not fit in 32 bits, or that scatters 8 or 16-bit
integers, runs on the CPU, on copies (`Stats.kernels_staged`).

The devices agree up to rounding, not to the bit: sums add in another
order, and `exp`, `log`, `sin`, and `pow` are other approximations (`exp`
of minus infinity is 0 on the GPU and about 4e-39 on the CPU).

## Tensors are references; values are immutable

`Tensor` holds an `ArcPointer[TensorCell]`, and the cell holds the `UOp`.
Copying a `Tensor` copies the pointer, so a parameter stored in a layer
and in an optimizer is one tensor: when the optimizer assigns it a new
value, the layer sees it. A tensor that requires a gradient registers a
*gradient slot* in the graph; `backward` finds the slots whose node the
loss depends on and stores (or accumulates) a gradient node there.

## Gradients are graph transformations

`compute_gradients` (`minigrad/gradient.mojo`) sorts the graph below the
loss, and walking it from the loss down asks each node for the gradients
of its inputs given the gradient of its output. The answers are ordinary
nodes built with the same `UOp` operations as the forward pass, so they
are folded, hash-consed, scheduled, fused, and differentiable again.
Nothing is recorded while the forward pass is built.

### Realizing a node ends its history

Because realization rewrites the node, a realized tensor is a buffer
with no record of how it was computed. `backward` on a realized loss
raises, and a tensor realized in the middle of a computation is a
constant to any gradient taken through it afterwards (tinygrad behaves
the same way there). This is why nothing in a forward pass may realize:
`BatchNorm` leaves its running estimates lazy and lists them for the
optimizer's step to realize, as tinygrad does.

### Parameters have nodes of their own

Hash-consing would make two parameters that start equal (two biases of
zeros) one node, and each would then receive the sum of both gradients;
and a parameter that is a lazy constant would be folded out of whatever
is computed from it. `requires_grad_` therefore gives such a tensor a
`CONTIGUOUS` node, which is never shared.

### Convolution is differentiated as a convolution

The forward pass builds a convolution from windows, a multiply, and a
sum, and differentiating those operations one by one is correct but
wasteful: the gradient with respect to the windows is a tensor the size
of the input times the kernel (650 MB for the second layer of the MNIST
model at batch 512), which is then folded back. So `conv2d` wraps its
result in a `CONV` node that names the input and the weight. The
scheduler looks through it; `gradient` stops at it and builds the
transposed convolution for the input and the direct contraction for the
weight, both of which are again convolutions made of the same
operations.

### `gelu` keeps only its input

An elementwise node that two kernels read gets a buffer, unless it is
cheap (see "Cheap values are computed again"), so every costly
intermediate value a gradient rule refers to is kept from the forward
pass to the backward pass. For `relu` that is the input; for `gelu`, built
from a cubic, an exponential, and a reciprocal, it was several more
tensors of the same size. `gelu` therefore wraps its result in a `GELU`
node that names the input. The scheduler looks through it, as through
`CONV`, and `gradient` builds the slope from the input alone, at the cost
of computing the exponential again. The slope is made of ordinary
operations, so second derivatives work. The forward pass computes from the
detached input: otherwise the slope's first nodes would be the forward
pass's own (nodes are hash-consed), read by two kernels, and kept.

### Overlapping `max_pool2d` spreads its gradient in one kernel

The gradient of overlapping windows is, like a convolution's, a tensor the
size of the input times the window, folded back by one padded term per
offset within the window (`_window_grad`). For a 3 by 3 pool that was nine
tensors as large as the input or twice that, and three quarters of the
memory of a training step of mojepa's `ac_video_jepa`. A `MAX_POOL` node
names the input, and `_max_pool_grad` turns the sum around: it lays the
windows' gradients and maxima out where the windows start, so the windows
an input element is in are a window over those, and one kernel compares
and adds. Pooling whose windows do not overlap is a reshape and needs no
rule, and `avg_pool2d` still uses `_window_grad`.

These are the only three gradients that are not derived from the primitive
operations.

## Movement operations are views

Reshape, permute, expand, pad, shrink, flip, and sliding windows never
move data. `View` (`minigrad/view.mojo`) describes how an index maps to a
buffer element: an offset, a stride per dimension, and an optional mask
(indices outside it read as zero, which is how padding costs nothing).
Each movement op maps a view to a view.

Two of them can fail to produce a single view: a reshape that regroups
dimensions a permutation has interleaved, and windows over a masked
view. tinygrad's original answer was a stack of views per load; minigrad
instead materializes the input of the offending op and continues from
the copy. Every load in every kernel is therefore one strided view,
which is what lets the executor walk it with an odometer and lets `gemm`
address it with offset tables.

Sliding windows are a movement op here (`OP_WINDOW`) rather than a
composition of reshapes and expands as in tinygrad, because as one
strided view they are trivially a single view: position `p` and offset
`q` read element `p * stride + q * dilation`. Convolution is then
"windows of the input, times the broadcast weight, summed", as in
tinygrad, and that sum is a contraction.

## Scheduling

`realize` (`minigrad/schedule.mojo`) decides which nodes get buffers and
fuses the rest.

Roots are: the requested nodes; every reduction; `CONTIGUOUS` nodes; an
elementwise node that more than one kernel reads, unless it is cheap to
compute again (see below; the readers are found by propagating
"which kernel reads me" from parents to inputs; movement nodes pass the
mark through); and both operands of a contraction, so that the kernel is
exactly two loads and a multiply. An operand that is a cast of a buffer
stays unmaterialized when `gemm` can convert it as it reads (16-bit
floats or int8 into float32); any other cast is a root.
Such a root is the size of the images, not of their windows: the cast
builder converts before any movement that keeps every element
(`UOp.cast`), so `cast(expand(window(x)))` is built as
`expand(window(cast(x)))`. Before this, the uint8 images of
`beautiful_mnist.py` became a 59-million-element buffer per step, 32
copies of each window.

A kernel is built by walking down from its root. Elementwise nodes
become instructions. Movement nodes are pushed on a chain; at a buffer
(or another root, which will be a buffer by then) the chain is applied,
innermost first, to the buffer's identity view. The result is an SSA
program whose leaves are `(buffer, view)` loads and constants.

A `GATHER` is a load too. Its index is computed by the same program, and
the load reads `view(position) + index * scale`: the view is that of the
buffer with the gathered dimension cut to its first element, and `scale`
is the stride that dimension had. A pad above it masks the load, and the
index is not looked at where the mask hides it. An index out of range
reads as zero and is noted by the thread that met it; `run_plan` raises
when all are done. When the index is constant along the vector dimension
(rows of an embedding) the load then costs what any other does. The
reasons for this form are in [gather.md](gather.md).

`SCATTER_ADD`, the gradient of a gather, is a sum whose *output* position
includes an index: its program ends in an instruction that adds a block
to the output there. Threads split the dimensions other than the indexed
one, each walking all the indices, so no two add to the same element and
the order of a sum's terms is fixed.

On the GPU a gather is a load with one more condition. A scatter has a
thread for each element it adds, and they add with atomic instructions, in
no fixed order. A GPU kernel cannot raise, so it notes a bad index in GPU
memory, and the next copy to the CPU raises.

Pushing a pad down to the loads is right only if every operation in
between keeps zeros zero: the masked loads read 0, so the kernel
computes `f(0)` where the pad should give 0. `exp`, `log`, reciprocals,
division, modulo, `pow` and equality do not; when the walk meets one
under a pad, that node is made a root and scheduling restarts, as for a
reshape that does not fuse (tinygrad has the same rule, its "unsafe pad
ops"). Constants under a pad are padded too, so `pad(x + 1)` fuses.

### Cheap values are computed again, not kept

Storing every value that several kernels read keeps too much for the
backward pass. Of a batch normalization that was the centered input
(twice: once for the variance, where the mean is a constant to
`gradient`) and the output, which `relu`'s gradient compares with 0. All
three are a few cheap operations on the input, which is a buffer already.
So a value is left to each kernel that reads it (`_recompute`) if it has
at least `RECOMPUTE_ELEMENTS` elements, is at most `RECOMPUTE_OPS` cheap
operations away from buffers, and those buffers are together at most an
eighth larger than it is, so that keeping them instead costs next to
nothing even where nothing else needs them.

### The order of kernels

Any topological order gives the same values, but not the same memory. The
graph's own order computes the gradient of every layer before that of the
weights, so all activations and all gradients are in memory together.
`order_kernels` keeps that order except that a kernel which frees at least
as much as it writes, or writes next to nothing, runs right after the last
kernel it depends on.

A marker (`CONV`, `GELU`, `MAX_POOL`) refers to inputs that only `gradient` uses, and
would keep them until the last kernel that reads the marker's value.
Before the kernels run, `_drop_marks` removes those references from the
markers that no handle outside the schedule leads to.

A training step of mojepa's `video_jepa`, at a batch of 4, went from 6.7
to 4.3 GB with these three, and its time did not grow.
`Stats.bytes_peak` is the most memory buffers have held.

### Values are dropped and computed again

What the backward pass reads must be in memory when it does, not in
between. The input of a convolution is `relu` of a normalization of the
output of the convolution before, and padded: a few cheap operations from
a value that the normalization's gradient needs in any case. PyTorch keeps
both. `plan_recomputation` looks, once the order is known, for kernels
that are elementwise, cheap, and large, whose output is not read for more
than `RECOMPUTE_GAP` kernels while memory is above half its peak, and whose
inputs are in memory when it is read next, small, or can themselves be
computed again (up to `RECOMPUTE_DEPTH` in a row). The schedule then drops
the output after its last reader before the gap, and runs the same kernel
on the same inputs before the next one, so the results are the same bits.

It is a property of the schedule, so it is cached with it, and holds on
any device. Schedules that need less than `Runtime.recompute_above` (64 MB)
are left alone, and so are those it would save less than a tenth. A
`MiniJit` capture keeps every buffer it uses, so nothing is dropped in one.
While its buffer is gone a node is `DROPPED`; if a kernel fails then, what
was to be computed from it raises an error when asked for.

At a batch of 4, `video_jepa`'s buffers went from 3.9 to 2.3 GB at their
peak, and its time did not change measurably. PyTorch's process takes 4.1
GB there and minigrad's 3.0.

### Freed memory is kept for reuse, up to a point

Buffers are reused by exact size, so that a training step takes no fresh
pages from the system. Sizes that are not asked for again would pile up:
before new memory is allocated, `_trim_pool` gives back that of the sizes
used least recently, until the pool and the buffers in use are together no
larger than those in use have been at their peak (or the pool is below
`POOL_KEEP_BYTES`).

On the GPU memory is scarcer, and is not kept by size. `Cuda` reserves a
range of addresses and puts memory behind it in pages of 2 MiB, where there
are tensors. `Arena` (`runtime/arena.mojo`) puts each tensor at the lowest
address with room, and joins free space that is adjacent. When a tensor
needs pages and the program may hold no more, idle ones are moved from
where they are to where they are needed, so free memory in many pieces is
as good as in one. The program has to wait for the GPU before it moves
pages, so it does that only when memory runs out. Memory goes back to the
driver only through `Cuda.empty_pool`.

Held for training steps of mojepa's models, in MiB, measured with a driver
that runs nothing (the lowest limit that was tried and worked is given;
"before" is a pool by size, up to 2 GB):

| Model and batch | Tensors at their peak | Before | Now | Now, with a limit |
|---|---|---|---|---|
| `ac_video_jepa`, 32 | 736 | 2,310 | 1,108 | 830 |
| `ac_video_jepa`, 384 | 8,345 | 11,010 | 12,430 | 9,400 |
| `image_jepa`, 128 | 1,304 | 2,410 | 1,534 | 1,400 |
| `image_jepa`, 256 | 2,393 | 4,166 | 2,902 | 2,800 |
| `video_jepa`, 64 | 34,969 | 37,964 | 39,866 | 37,800 |

On an A10, giving a page memory or moving it takes about 0.07 ms, and a
tensor whose pages are there under 2 µs. So `ac_video_jepa`'s step at a
batch of 384 takes 0.73 s without a limit, 0.87 with one of 11,000 MiB, and
1.08 with one of 9,400; its loss is the same.

A driver that cannot move pages gets a request for each tensor instead,
which is slow.

### Schedules are cached by structure

A training loop or a decode loop builds a graph of the same structure
every step: only which buffers sit at the leaves, and so what they hold,
changes. Before scheduling, `realize` computes a signature of the graph:
each node's operation, element type, shape, argument, and inputs, by
position in the topological order, with buffers anonymous. A signature
seen before replays the recorded kernels (each kept as a plan, its
root's position, its inputs' positions, and its program) against the
current graph's nodes, skipping root selection, kernel building, and
plan lookups. The signature includes constants' values, so a step whose
constants change (Adam's bias correction, if it were a number) misses;
Adam keeps that correction in tensors for this reason, as tinygrad does.
Set `MINIGRAD_SCHEDULE_CACHE=0` to schedule every time.

What a hit still costs is building the graph: the user's code runs every
step, creating about 2,500 nodes for a GPT-2 decode step (about 0.65 ms).

### Batches of sequences

`GPT2(..., batch=B)` keeps `B` slots: each layer's caches are
`(B * max_context, n_embd)`, slot `s` at rows `s * max_context ...`, and
the mask is one flat `(B * max_context)` buffer (flat because only a
tensor that owns its buffer can be written in place). `generate_batch`
processes each prompt into its own slot with the single-sequence path,
then `decode_batch` advances every sequence by one token per step, each
at its own position: the new keys and values go to scattered rows by
`put_rows_` (`take_rows` the other way, in place, and replayable by
`MiniJit`), and each sequence attends to the first `n` rows of its slot
(`n` from the longest sequence, in blocks of 64) with its own row of the
mask hiding the rest.

`Batcher` (`minigrad/llm/batching.mojo`) runs requests continuously on
top of this: each step admits waiting requests to the lowest free slots
(processing their prompts), then advances every slot by one token, so
the step's shape changes only every 64 positions and `MiniJit` captures
it once per block; free slots compute a dummy token at their own
position 1, which the next prompt in that slot overwrites. A request that reaches its token limit, `<|endoftext|>`, or
the end of the context frees its slot. There is no paging and no
copying of caches: a slot is `max_context` rows whether used or not.

The point of batching is that each step reads the weights once for all
sequences, so a step of 8 should cost little more than a step of 1:
with one row a product is limited by reading the weights, and the extra
rows' arithmetic is spread over the cores. `gemm` has three paths for
few rows:

- up to 3 rows, the matrix-vector path streams B's rows once, with each
  row's sums in memory;
- 4 rows to two panels of the tiled kernel (16 rows with AVX-512, 8
  with AVX2), with B stored
  `(in, out)`, the tiled kernel reads B in place instead of packing it.
  Packing pays for itself only when many row panels reuse a packed
  panel; here it would add a pass over B, and for int8 weights a copy
  four times their size. The in-place microkernel walks down a strip of
  B's columns, a few lines per row, which the hardware prefetcher does
  not follow from memory, so it prefetches 32 rows ahead;
- as many rows with B stored `(out, in)` (the output projection,
  `x @ wte.T`), tiles of one panel's rows by 3 columns of dot products,
  vectorized along the terms. Packing that layout went element by
  element and took 29 of a 45 ms step.

### Capture and replay

`MiniJit` (`minigrad/jit.mojo`) removes that too, as tinygrad's `TinyJit`
does: it
runs a step function once, runs it again while the runtime records a
tape of everything that touches memory, and from then on replays the
tape without running the function. The tape has three kinds of step: a
kernel (plan, program, input and output buffers), a copy (`write_`), and
a scatter of rows (`put_rows_`). The function's input tensors are
substituted by buffer; everything else it read is read from the same
buffers again, which the capture holds (`Buffer.held`) so they are not
recycled.

Two things differ from tinygrad because buffers here are immutable.
State such as weights and optimizer moments is updated by `assign`,
which in minigrad points the tensor at a new buffer; a replay would go on
reading the old one. So `assign` (and `+=`, `-=`, `*=` on tensors older
than the capture) records each tensor's node before the step, and every
replay copies the new value back into its buffer at the end (tinygrad's
`assign` writes in place, so it needs no copy). Those copies, and the
next replay's inputs, must not change what another copy or an output
reads: while the tape is still recording, `end_capture` moves each new
value and output that lies in an input's or a state's old buffer to one
of its own. And values that change every call must be tensors: the
lookup `take_rows(rows: Tensor)` and the eager `write_(dim, start:
Tensor, ...)` take their indices from tensors, and their host-integer
forms raise during a capture rather than baking a stale value into the
tape. GPT-2's `decode` keeps one `MiniJit` per block of 64 positions,
since attention's shapes change at each block.

## Plans

`make_plan` (`minigrad/runtime/kernel.mojo`) lowers a kernel to loops.
It drops size-1 dimensions, merges adjacent dimensions that every load
walks contiguously (a contiguous elementwise kernel becomes one loop),
and then picks an execution shape by estimated cost:

- **A contraction** goes to `gemm`. The test is structural: a sum of the
  product of two unmasked loads in which every output dimension has
  stride zero in exactly one of them. Dimensions are sorted into I (only
  A varies), J (only B varies), and K (summed); each set becomes an
  offset table, so I, J, and K can each be several dimensions with
  arbitrary strides. A matrix product, a batch of them sharing one
  matrix, the three gradients of a linear layer, and convolution with
  its weight gradient are all this shape.
- **One vector dimension**: the innermost output dimension or a reduced
  one, preferring long dimensions that loads walk with stride 0 or 1.
- **Flattened**: when the best dimension is short (the 2 by 2 window of
  a pooling layer), trailing dimensions are flattened into the vector
  dimension. Loads read through a table of offsets over the flattened
  index, and runs of reduced elements fold into consecutive outputs.

Plans are cached by the kernel's structure. Buffer identities and the
values of constants are not part of the key: the second step of a
training loop builds no plans, and neither does a step whose learning
rate changed.

## Execution

`run_plan` walks the outer dimensions with an odometer and, at each
position, runs the kernel's instructions over the vector dimension one
block (256 elements) at a time. An instruction is one call to a typed
SIMD loop in `blockops.mojo`. A load with stride 1 is not copied: its
register points into the buffer. The last instruction of an unreduced
kernel writes straight into the output.

A kernel of at least 32K loop elements runs as chunks on the thread
pool (`_run_blocks` runs any range of outer positions and of the vector
dimension, with its own block temporaries). Chunks never share an
output element: they are ranges of outer positions when no outer
dimension is reduced, or else ranges of the vector dimension in whole
blocks and whole groups of a segmented reduction, when it is not
reduced. A reduction over outer dimensions (batch normalization's
statistics: `(N, C, H, W)` summed over N, H, and W) has its kept outer
dimensions moved ahead of the reduced ones in the plan, and is split by
ranges of those (by channel). Each output is then summed in the same
order as on one thread, so results do not depend on the thread count,
and the reordering does not change them either. Only a kernel that
reduces every outer dimension and its vector one stays on one thread.

A sum of floats with more than `COMPENSATED_TERMS` (256) terms per output
is compensated: each block's contribution is added by Kahan's method, with
what rounding added kept beside the output (`add_compensated_block`).
Terms that are equal, such as an image's background, round the same way
every time, and without this the mean of 2.6 million of them was off by up
to 3%. It cost 2% of the time of a training step of a convolutional
network. The GPU's kernels do not do it.

This is an interpreter with a block as its unit of work, in the manner
of numexpr, rather than a code generator. It has no compile step (the
first step of a training loop costs what the hundredth does, plus plan
building measured in microseconds), needs no C compiler or JIT at run
time, and its loops are memory-bound for long vectors. Its weakness is
short vectors, where the cost per run of the loop dominates; flattening
is the answer to that, and `gemm` is the answer where it matters most.

`gemm` (`minigrad/runtime/gemm.mojo`) is a Goto/BLIS-style kernel: pack
blocks through the offset tables, accumulate tiles of the output in
vector registers with fused multiply-adds, split the work over the
thread pool (by columns where it can, so B is packed once). The first
block of terms stores its sums and later ones add to them, so nobody
clears the output first. Weights stored `(out, in)`, as in `x @ w.T`,
are packed by transposing squares of them in registers. A tile is
two vectors wide and as tall as the registers allow: 8 rows with
AVX-512's 32 registers, 4 with AVX2's 16 (8 rows spill there, and ran
at 60% of the speed). On the development machine (Ryzen 7 9800X3D,
AVX-512) it runs at about 290 GFLOPS on one thread, close to the
processor's peak; on an AVX2 laptop (i7-12700H), at about 115 GFLOPS,
80% of its peak.

A convolution is one product with the batch folded into the columns,
and its tables are not one run per panel, so two cases matter there.
B's panels are windows over image rows: a few runs of consecutive
columns, which are packed run by run with vector loads (a run shorter
than a vector is loaded whole, the excess overwritten by the next run,
never reading past B's last element). A weight gradient's A has terms
in runs of one image's positions; blocks of terms are cut where those
runs end, so A is read in place instead of packed, and every thread no
longer packs all of A. Cutting adds an update of C per tile per block,
so short runs (under 64 terms) are cut only when C's columns are
consecutive.

## Inference

GPT-2 (`minigrad/llm/gpt2.mojo`) uses the same engine; three things
were added for it.

**Lookups and in-place writes.** `take_rows` looks up embeddings with a
`GATHER`, since a lookup as one-hot times the table would be a
50,257-wide matrix product. The two tables' rows are read, converted, and
added in one kernel. `write_`, which is eager, copies new keys
and values into each layer's cache, a `(max_context, 768)` tensor the
layer owns. It is the only in-place write in the system, and it sits
outside the lazy graph on purpose: the immutable-buffer argument above
applies to values the graph shares, and a cache made by `Tensor.empty`
is never shared (`write_` checks). Writing realizes the new keys and
values, so a step is realized in a dozen pieces, one per layer.

**Matrix-vector products.** At batch size one, a linear layer's
contraction has no row dimension, so it was not recognized as a
contraction and ran in the block executor at 5 to 9 GB/s. Contractions
with only one side are now contractions, and `gemm` handles up to 16
rows by streaming B once without packing it: a dot product per column
when B's terms are contiguous (the output projection reads `wte`
transposed), a scaled row per term when its columns are (Hugging Face
stores GPT-2's linear layers as `(in, out)`). Columns are split over the
pool. Every weight is then read at about 60 GB/s, this machine's memory
bandwidth: 497 MB of float32 weights per token sets a floor of about 8
ms per token, and a step takes about 10.7.

**Batched products.** Attention multiplies per head: the head dimension
is shared by both operands and the output. Such dimensions are now
*batch* dimensions of a contraction, with their own offset tables, and
the executor runs one `gemm` per batch index, spread over the pool when
each is small. Before this, a 527-token prompt took 3.6 s (attention in
the block executor at 1.4 GFLOPS); after, 0.19 s.

**The thread pool** (`minigrad/runtime/pool.mojo`) replaced threads
created per call, which cost about 50 µs each and made small products
serial. Workers claim tasks with a compare-and-swap on a counter tagged
with the job's generation; between jobs they spin for 2 ms, then sleep
on a condition variable. Products split into several column chunks per thread, so a
thread the system preempts delays only its chunk; except when A must be
packed (its terms not consecutive, as in a weight gradient), since each
column chunk packs all of A: then one chunk per thread.

Other programs can still make a job wait for its last thread, for the 3 ms
that Linux usually lets a program run at a time; a planning round of mojepa
is 720 jobs of 15 to 170 µs. Three things limit that. The caller sleeps if
the last tasks take long, instead of keeping a processor from them. Threads
that spin offer their turn to others (`sched_yield`): beside 12 busy programs
that does as much for such a round as asking Linux for turns of 0.1 ms
(`sched_setattr`), which the pool did before it ran on other systems. And when
jobs lose time, `_account` tries other numbers of threads now and then and
uses the one that gets the most done; on a machine that is not busy that is
always all of them.

**Lower-precision weights.** Decode reads every weight once per token,
so storing them in fewer bytes is the largest lever left. There is no
quantized-matmul kernel and no weight format: a weight stored as
`float16`, `bfloat16`, or `int8` is an ordinary tensor, and `x.dot(w)`
promotes `w` to `float32` with a `CAST` node. The scheduler recognizes a
contraction operand that is a cast of a buffer and does not materialize
the cast; the planner accepts `load, cast, mul` where it accepted
`load, mul`, puts the converted operand in B, and records its stored
type; `gemm`, given a second type parameter for B, converts as it packs
B (tiled path) or streams it (matrix-vector path). The arithmetic is
float32 throughout. For `int8`, `quantize_int8` keeps one scale per
output, which factors out of the sum: `x.dot(q) * scale`, a contraction
followed by an elementwise multiply. Scales that vary along the summed
dimension (group-wise quantization, as llama.cpp uses for 4-bit
weights) do not factor out and would need more than this.

**16-bit activations.** A product of two 16-bit floats is built as
`CAST(REDUCE(CAST(a) * CAST(b)))`: multiplied and summed in `float32`,
rounded once. It is still one kernel. Both operands stay unmaterialized
casts, and the `CAST` above the reduction, if it alone reads it, is the
kernel's root in its place (`_store_narrow`), so that the `float32` sums
never get a buffer. `Kernel.dtype` is what the kernel computes in,
`Kernel.stored` what it writes. GPU kernels read and write 16 bits. On
the CPU, `gemm` converts one operand as it packs it, and `run_plan` the
other and the output, through temporary memory.

`autocast` (`minigrad/autocast.mojo`) only chooses types while the graph
is built: `Tensor.dot` and `conv2d` cast their operands, `exp` and its
like cast theirs back. `compute_gradients` turns it off, so that a
gradient operation computes in the type of the one it belongs to.

A decode step attends to the cache's first rows rounded up to a
multiple of 64, with a mask buffer (0 for rows written, -inf after) that
`write_` keeps current. Within each block of 64 positions every step
builds a graph of the same shapes, so the schedule cache replays it, and
plans exist only per block. tinygrad masks the whole cache instead; here
that read 72 MB of cache per token and cost more than scheduling saved.

## What to read first

`minigrad/view.mojo`, then `minigrad/graph.mojo` and `uop.mojo`, then
`schedule.mojo`, then `runtime/kernel.mojo`. Set `MINIGRAD_DEBUG=2` to
watch kernels run.
