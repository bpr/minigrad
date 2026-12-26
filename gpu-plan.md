# A GPU backend for minigrad

What it would take, what stands in the way, and in what order to do it.
Written 2026-12-22 from the source at `32c0dba` and from prototypes run
on an RTX 5070 Ti (driver 595) with Mojo 1.4.0.dev2026122205.

## Short answer

- **The design is mostly amenable.** The graph, gradients, scheduler, and
  schedule cache do not care where a kernel runs. A `Kernel` is close to
  ideal input for a GPU: a pure expression over single strided views.
- **Mojo lacks one thing that matters: a compiler at run time.** minigrad
  decides what to fuse while the program runs. Mojo compiles GPU kernels
  ahead of time. The CPU backend bridges that gap by interpreting blocks
  of 256 elements, and that trick does not carry over to a GPU (measured
  below).
- **There is a way around it that needs no MAX.** Generate PTX, NVIDIA's
  assembly text, at run time, as tinygrad does, and give it to the CUDA
  driver. The prototype ran at the speed of a kernel compiled by Mojo.
- **The largest piece of work is neither of these.** It is a fast matrix
  product and convolution, which take about 70% of a CNN step on the CPU
  here. A prototype without MAX now runs them 13 times faster than the
  CPU, in full precision (below).

## What Mojo provides, and what it does not

| Need | Status |
|---|---|
| GPU kernels written in Mojo | Yes, for NVIDIA, AMD, and Apple, but only with the `max-core` package. Without it the compiler stops with "please install MAX for accelerator support" |
| Host API: memory, streams, launches | `max.gpu.host.DeviceContext`, also in `max-core`. Without MAX: the driver's C API (`libcuda.so.1`) through `std.ffi` |
| Compiling Mojo to a GPU kernel at run time | No. `compile_info` and `enqueue_function` take the function as a compile-time parameter |
| Loading a kernel made at run time | Yes: `DeviceExternalFunction` takes PTX text, and so does the driver's `cuModuleLoadData` |
| A tuned matrix product | Yes, in MAX (`linalg.matmul`), for contiguous matrices |
| A tuned convolution | For `float32` on this card, only by calling NVIDIA's cuDNN, a separate install (`nn.conv`). MAX's own convolution kernels for it take `bfloat16` |

The engine has no MAX dependency for now; MAX may be an optional extra (see
Decisions). `max-core` adds about 100 MB to download and is
proprietary. The GPU backend below does not need it.

## Measurements

All on 2^24 `float32` elements, 12 operations over two inputs, unless
noted. Single runs on a desktop that was also driving the display, so
read them as ratios.

| How the kernel is made | Time |
|---|---:|
| Fused, written in Mojo, compiled ahead of time (MAX) | 257 us |
| Fused, PTX generated at run time, run through `libcuda` (no MAX) | 263 us |
| 12 separate kernels, one per operation | 3,098 us |
| One interpreter kernel reading the program from a buffer | 4,411 us |

- 260 us is about 770 GB/s, near the card's memory bandwidth: fused
  kernels here are limited by memory, so generated code need not be
  clever.
- The generated kernel's output equaled the CPU's bit for bit.
- Generating the PTX took 7 to 35 us, and the driver about 5 ms to
  compile it (80 ms for the first, which includes starting its compiler).
- Launching a tiny kernel cost 2 us.

| 1024 x 1024 product, `float32` | Time | Rate |
|---|---:|---:|
| MAX's `matmul` | 0.050 ms | 43 TFLOPS |
| One dot product per thread | 1.17 ms | 1.8 TFLOPS |

MAX's product gets there on the tensor cores, by rounding `float32` inputs
to TF32 (10-bit mantissas): on this card, 1 + 2^-14 times 1 gave exactly 1.
Its option for full precision, `use_tf32=False`, is implemented only for
SM100 (data center Blackwell) kernels.
PyTorch does not use TF32 for matrix products unless asked.

A step of `benchmarks/convnet_step.mojo` (batch 128, CPU) runs 147
kernels, 15 of them contractions, which take 16.6 of 23.2 ms of kernel
time. The run built 110 plans in all.

- At 2 us each, 147 launches cost 0.3 ms per step: acceptable.
- At 5 ms each, 110 compilations cost about 0.6 s once. The driver also
  caches compiled kernels on disk between runs.

## Which way to make kernels

**An interpreter on the GPU: no.** `docs/plan.md` used to suggest this
("the block instruction set and `gemm` become GPU kernels"). On the CPU
one dispatch serves 256 elements held in L1. On the GPU each thread
dispatches for its own element, and its registers become memory, because
they are indexed at run time. It was 17 times slower than a fused kernel.
The prototype was simple and could be improved, but it would have to gain
that factor only to match generated code.

**One Mojo kernel per operation: no.** It gives up fusion, and with it
the point of the scheduler: 12 times slower on this expression.

**Fused kernels written in Mojo ahead of time: only for fixed shapes of
work.** Good for a matrix product. The set of elementwise expressions is
open-ended.

**PTX generated at run time: yes.** A `Kernel` is already an SSA program,
and PTX is a register language with unlimited registers, so most
instructions become one line. No MAX, no compiler on the user's machine.
The price is NVIDIA only, which is accepted: AMD and Apple would each need
another text format and driver binding.

## What in minigrad helps

- **Every load is one strided view with an optional mask.** An index is a
  few multiply-adds and comparisons. There is no stack of views to
  render.
- **Constants are not part of a kernel's key.** They become launch
  arguments, so a changing constant compiles nothing.
- **Buffers never change after they are filled.** There are no hazards to
  track. With one stream, launches run in order, and memory returned to
  the pool can be reused at once by a later kernel.
- **Schedules and plans are cached by structure**, so a training loop
  compiles each kernel once.
- **All computation passes through one function**, `schedule._run`, with
  `MiniJit` replaying the same records.

## What has to change

1. **Buffers need a device.** (Done.) `Buffer.ptr` was host memory, and
   about 30 places read it. Most are in `tensor.mojo`: `tolist`, `item`,
   `data_ptr`, `from_list`, random numbers, `take_rows`, `write_`, and
   `put_rows_`. Each needs to copy, wait, or run on the device. This is
   the most widespread change, and none of it is difficult.
2. **Lowering splits before `make_plan`.** Its merging of dimensions is
   useful to both backends. Choosing a vector dimension, block
   temporaries, and offset tables is CPU work. The GPU should take the
   `Kernel` after dimensions are merged.
3. **Contractions keep their offset tables.** The plan describes a
   product by lists of offsets, one per row, column, and term. The
   prototype copies them to the GPU and reads them there, which works;
   computing them from the strides instead may save a little.
4. **Random numbers and embedding lookups run on the host.** Dropout
   would cross the bus every step. A counter-based generator in the graph
   (already wanted for `MiniJit`) and a lazy `gather` (already in
   `docs/plan.md`) fix both devices at once.
5. **Results will differ from the CPU in the last bits.** Sums are
   grouped differently. Tests of the GPU need tolerances, and "the same
   bits at any thread count" becomes a promise about the CPU only.
6. **Memory is scarcer.** The CPU's pool keeps 2 GB of freed buffers in
   exact size classes. A 16 GB card needs its own limit and an allocator
   that wastes less. Done: pages that move (`docs/architecture.md`).

## The hard part: products and convolutions

minigrad writes a convolution as a matrix product whose second operand is
a windowed view of the image. A tuned matrix product wants a contiguous
matrix, so the windows would be copied out first. That is large: the
first stage of ResNet-18 as eb_jepa builds it (64 channels, 3 x 3
windows, 34 x 34 positions, batch 256) needs 170 million elements, 680 MB,
for one layer.

So the generated contraction kernel should read through views: each
thread block computes a tile of the output, and copies its rows of A and
B, windows included, into shared memory a slice of K at a time. It then
serves products, convolutions, and both of their gradients, like `gemm`.
The prototype, next, does this.

### The prototype

The prototype generated PTX for one contraction kernel, without MAX, and
ran all the contractions of mojepa's ResNet-18 step (batch 256, two
views) on it and on the CPU's `gemm`. Its operands were random, and every
result matched the CPU's to within 4e-6 of the largest entry. Its code is
not in this repository; the kernel is now `runtime/contraction.mojo`.

| All contractions of a step | Time | Precision |
|---|---:|---|
| CPU, `gemm`, 8 cores | 1,850 ms | `float32` |
| GPU, the prototype | 139 ms | `float32` |
| GPU, MAX's `matmul`, windows already copied out | 76 ms | TF32 |
| Copying the windows out, by a simple kernel | 102 ms | |

- **13 times faster than the CPU.** Single contractions gain 5 to 36
  times, and the costliest, `[256, 256, 11, 11]` from 512 channels (the
  input gradient of the 3 x 3 convolution from 256 to 512), goes from 38
  to 2.9 ms.
- **It averages 20 TFLOPS, and 25 at best.** On three of these shapes,
  as dense matrices, NVIDIA's cuBLAS ran at 24 to 26 in full precision,
  where the prototype ran at 20 to 25. There is little left to gain
  without tensor cores.
- **MAX's product is 1.8 times faster only if the copy is free.** With
  the simple copy it is slower. A better copy would narrow that.
- **MAX's own convolutions are cuDNN's on this card**, a library of
  NVIDIA's that MAX opens if it is installed; see below.
- **Tensor cores do not need MAX.** PTX has instructions for them, so the
  generated kernel could use them on request, reading windows directly.
  Not tried. cuBLAS gains 1.8 to 2 times from TF32 on these three shapes.
- Slowest relative to their size are 1 x 1 convolutions and the first
  layer (3 to 15 TFLOPS), which do little arithmetic per value read. They
  are a small part of the step.

With cuDNN 9.29, the nine distinct forward convolutions of the step take,
once each:

| Forward convolutions | Time | Precision |
|---|---:|---|
| The prototype | 8.8 ms | `float32` |
| MAX, through cuDNN | 4.0 ms | mostly TF32 |
| MAX, through cuDNN | 1.7 ms | `bfloat16` |

- cuDNN rounds the 3 x 3 convolutions' `float32` inputs to TF32 even in
  its default mode, which is what MAX asks for: 1 + 2^-14 came out as 1.
  The 1 x 1 convolution kept full precision.
- Without cuDNN, MAX aborts in both types. Its own convolution kernels are
  for data center Blackwell cards.
- MAX has no kernel for the gradient of a convolution's weights. cuDNN
  does.
- So the speed to be had here is cuDNN's, and a program can open it as it
  opens `libcuda`, without MAX. Not tried. It adds about 420 MB to
  download, and cuBLAS.

What made it fast: tiles of 128 x 128 or 256 x 64 per block of 128
threads, so that two blocks share a processor and one computes while the
other waits for memory; two slices in shared memory, one read while the
next is written; and splitting K among blocks when the output is small, as
in weight gradients. An earlier version with 256 threads
per block and one slice took 154 ms.

What it does not show: it times contractions alone, repeated on data
already on the GPU. The other kernels of a step, and the step as a whole,
are not measured. The CPU time is lower than the 2.5 s logged inside a
real step. The list has 142 contractions where the step logged 136; the
convolutions agree, and small dense products make up the difference.

MAX's `matmul` is an optional second path for large contiguous products,
in a package of its own (`minigrad_max`, say) so that the engine stays
free of MAX. Three things to settle when it is built:

- How the engine calls it: a hook the package registers, which receives a
  contraction's shapes, strides, and device pointers, and may decline.
- Sharing memory with buffers from `libcuda`. It looks possible
  (`DeviceBuffer` wraps an existing pointer) but was not tried.
- Precision. TF32 is what it offers on this card, so its use has to be
  asked for, as in PyTorch.

`max-core` must be the same version as `mojo`, so the package pins both.

## Order of work

Each step ends with something that can be tested against the CPU.

1. **Driver binding.** Done: `runtime/cuda.mojo` opens `libcuda.so.1`
   when a device is asked for, allocates, copies, compiles, launches, and
   waits. Without a GPU the CPU works as before.
2. **Devices on buffers.** Done: `Tensor.to` and `to_`, a pool per
   device, copies in `tolist` and `item`. Mixing devices in an operation
   is an error. A kernel the GPU cannot run is run by the CPU on copies of
   its inputs; `Stats.kernels_staged` counts them. Since step 4 those are
   only kernels whose indices do not fit in 32 bits.
3. **Elementwise kernels.** Done: `runtime/ptx.mojo` writes them and
   `runtime/gpu.mojo` compiles each plan once and launches it, with its
   constants as arguments. `exp`, `log`, and `sin` are written out, as PTX
   has only low-precision ones; they are within 1 ulp of the C library.
   `pow` goes through `float64`: exact to the last bit in the `float32`
   cases tested, within 300 ulp in `float64`.
4. **Reductions.** Done: a thread per output where there are many outputs
   or few terms, else blocks that combine through shared memory, and a
   second kernel across blocks. Everything runs on the GPU now, products
   as plain reductions: a 3 x 3 convolution (64 channels, batch 32) takes
   2.3 ms, no faster than the CPU.

   `benchmarks/gpu_kernels.mojo`, activations 256 x 64 x 32 x 32 in
   `float32`, 8 cores against an RTX 5070 Ti, in ms:

   | Kernel | CPU | GPU |
   |---|---|---|
   | relu | 1.24 | 0.18 |
   | momentum update | 2.73 | 0.26 |
   | exp, log, and sin | 14.1 | 0.34 |
   | sum of a product | 2.06 | 0.18 |
   | mean per channel | 0.82 | 0.09 |
   | sum over the batch | 0.45 | 0.09 |

   All but the third are limited by the card's memory: they move 750 to
   800 GB/s.
5. **The contraction kernel.** Done: `runtime/contraction.mojo`, the
   prototype's kernel, with batches and with operands stored in 16-bit
   floats or `int8`. `float64` products, narrow ones, and those of fewer
   than 8 million multiply-adds stay plain reductions, which timed faster
   there. One training step:

   | Step | CPU, 8 cores | GPU | PyTorch 2.11, GPU |
   |---|---:|---:|---:|
   | MNIST network, batch 128 | 20 ms | 2.1 ms | |
   | MNIST network, batch 512 | 83 ms | 5.7 ms | |
   | ResNet-18, two views of 256 | 3.4 s | 0.22 s | 0.149 s |

   PyTorch's time is in full `float32`, as minigrad's. By default it
   rounds convolutions' inputs to TF32 and takes 0.112 s; under `bfloat16`
   autocast with channels last, 0.046 s. Not compared: `torch.compile`,
   which did not run here. A training run of `image_jepa` takes 0.24 s a
   step with its augmentation, about 4 hours for 300 epochs.

   Of the step's 0.22 s, 136 contractions take 142 ms, 1,147 other
   kernels about 57, limited by the card's memory, and the rest is
   scheduling and launching. The run held at most 8.7 GB of the card, where
   PyTorch's step peaks at 3.3. (Before memory came in pages.)
   **Narrow products** (2026-12-23). On an RTX 3050 Laptop, plain reductions
   did 80 billion multiply-adds a second whatever their shape, and tiles
   800 to 1,800 for C of 32 or more columns, so the convolutions of 16
   channels took half of the time of `ac_video_jepa`'s step. Products of 16
   to 31 columns and 64 or more terms now run in tiles too. Their kernel
   used to spill registers, as `ptxas -v` shows; slices of 8 terms instead
   of 16 stopped that. Its results are checked, in an interpreter of PTX on
   the CPU. On an A10 (2026-12-25), `ac_video_jepa`'s step at a batch of
   64 went from 0.27 to 0.17 s; those of `image_jepa` and `video_jepa` changed
   by less than 4%.
6. **Tensor cores** (2026-12-25). Done for products and convolutions of
   `float32`: `set_float32_matmul_precision("high")` lets the GPU round
   their operands to TF32, and "medium" to `bfloat16`, as in PyTorch.
   Nothing rounds unless asked. Step times in ms, and in brackets the part
   spent in products, timed one kernel at a time; on a cloud A10:

   | Step, batch | highest | high | medium |
   |---|---:|---:|---:|
   | `image_jepa`, ResNet-18, 256 | 720 (300) | 603 (186) | 568 (148) |
   | `image_jepa`, ViT-S, 512 | 1,153 (299) | 1,074 (230) | 1,036 (192) |
   | `ac_video_jepa`, 384 | 728 (374) | 679 (329) | 641 (287) |
   | `video_jepa`, 16 | 1,211 (562) | 988 (361) | 935 (309) |

   So products take 1.3 to 2 times less, and steps 10 to 23% less. In the
   `image_jepa` steps, the CPU's augmentation is a large part of the rest:
   245 ms for 256 images on the cloud machine, in one thread, where the
   desktop takes 23.

   **Activations in `bfloat16`** (2026-12-26): `autocast`, as in PyTorch.
   Products read and write 16 bits, and so do most kernels between them.
   On an A10, on made-up data, step times in ms and the GPU memory held in
   MiB:

   | Step, batch | highest | medium | `autocast` | held before | with it |
   |---|---:|---:|---:|---:|---:|
   | `image_jepa`, ResNet-18, 256 | 418 | 261 | 214 | 2,974 | 1,592 |
   | `ac_video_jepa`, 384 | 700 | 603 | 488 | 12,430 | 6,892 |
   | `image_jepa`, ViT-S, 512 | 491 | 364 | 355 | 5,634 | 4,412 |
   | `video_jepa`, 16 | 1,018 | 744 | | 10,032 | |

   The transformer gains less, as its residual stream stays in `float32`, as
   in PyTorch. The times in the table before this one, and all others from
   that cloud until 2026-12-26, are too long by up to 0.3 s: its sandbox made
   allocating memory slow, which mojepa's `tools/gpu_cloud.py` now avoids.
7. **What the measurements ask for.** Likely candidates: fusing the elementwise tail of a reduction (worth little on
   the CPU, more where each pass goes to memory); random numbers on the
   device.

Step 5 decided whether the backend is worth having, so a prototype of it
came first (above). The optional MAX package comes next only if it is to
fill the gap to PyTorch: that gap is mostly tensor cores and `bfloat16`,
which PTX and cuDNN offer without MAX, and memory.

## Several GPUs

Today there is one: `Device.CUDA` is the first, and `cuda()` its only state.
The goal is what tinygrad and PyTorch offer. In order, each step useful by
itself:

1. **Numbered devices.** `Device` gets an index, "CUDA:1" as in both.
   Memory, compiled kernels, and the note of a bad index become one per GPU.
   The driver ties a context to a thread, so each call has to select its own
   first. `to` copies from GPU to GPU without passing through the CPU. A
   schedule may then hold kernels of several devices; launches do not wait,
   so one thread can keep all of them busy.
2. **A copy of the model on each GPU** (PyTorch's
   `DistributedDataParallel`). Each takes a part of the batch, and the
   gradients are summed over the GPUs before the optimizer's step.
   Normalization over a batch, and losses that compare its samples, as
   mojepa's do, see only their part unless they are summed too: decide this
   per layer, as PyTorch does with `SyncBatchNorm`.
3. **`Tensor.shard(devices, axis)`** (tinygrad). A tensor is split along an
   axis or copied to every device, and each operation works out how its
   result is split. tinygrad does this as a rewrite of the graph, in about
   330 lines (`schedule/multi.py`, `schedule/allreduce.py`). minigrad's
   builders would do it as nodes are made. It includes step 2 as a special
   case, and allows models larger than one GPU, which is what PyTorch's
   `FullyShardedDataParallel` is for.
4. **Faster sums**: in a ring, or all to all, from 3 GPUs on.
5. **Several machines** (PyTorch, over NCCL). tinygrad also has some of it.
   Not planned until someone needs it.

To test it without GPUs, the stand-in driver can pretend to have several.
Modal rents machines with up to 8.

## When

After mojepa's `image_jepa` trains end to end on the CPU, and before its
first full training run. That point was reached on 2026-12-22.

- **Not needed before.** Loading data, augmenting it, and checking against
  PyTorch use a few small steps, which the CPU handles.
- **Needed then.** A step of eb_jepa's default configuration (ResNet-18,
  two views of 256 images, VICReg, LARS) takes 3 to 4 s on 8 cores, where
  PyTorch's CPU build takes 2.4 s. At 195 steps an epoch, 300 epochs are
  two to three days, for one setting of the hyperparameters.
- **A better target.** By then there is a real program with known results
  to measure, instead of a benchmark.

In that step, 136 contractions take 2.5 of 3.4 s of kernel time. The other
1,143 kernels would cost about 2 ms to launch. Its peak memory is 8.6 GB on
the CPU, which fits the 16 GB card, but not by much once `gemm`'s scratch
and the display are counted.

## Decisions

Made on 2026-12-22:

- **MAX is allowed as an optional extra** for now. Making it a requirement
  is open: it would be acceptable if MAX proved indispensable, and is to be
  evaluated first. What would settle it: the convolution prototype, without
  MAX, against MAX's kernels on the same problem, and what else MAX would
  replace (the driver binding, other vendors) or cost (the download, its
  license, a version tied to `mojo`'s). The first part is now measured:
  for convolutions on this card MAX is not indispensable, and its faster
  ones are cuDNN's. Large dense products in TF32 or `bfloat16` are where
  it still leads.
- **NVIDIA alone is enough.**
- **mojepa comes first**, so convolutions decide step 5's design. Large
  products and `bfloat16`, for language models, follow.
