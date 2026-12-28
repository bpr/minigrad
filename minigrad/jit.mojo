"""Capture and replay of a step function (`minigrad.jit`).

`MiniJit` runs a function of tensors the way tinygrad's `TinyJit` does:
the first call runs it normally, the second runs it while recording
every kernel and eager operation it causes, and every later call replays
the recording with the new inputs' buffers, without running the
function's code at all. No graph is built, scheduled, or planned.

```mojo
var jit = MiniJit()
def step(xs: List[Tensor]) raises -> List[Tensor]:
    opt.zero_grad()
    var loss = model(xs[0]).sparse_categorical_crossentropy(xs[1])
    loss.backward()
    opt.step([loss])
    return [loss]
for batch in batches:
    var loss = jit(step, [batch.x, batch.y])[0].item()
```

What a replay does, and so what the function may do:

- **Inputs** are the tensors passed in. Every call must pass tensors of
  the shapes, element types, and devices of the second call. Anything else the
  function reads (weights, a cache) is read from the buffers it had
  during the capture.
- **Host values are fixed at the capture.** Python-style numbers, loop
  counts, and branches are not re-evaluated: a learning rate or a shape
  stays what it was. Values that change belong in tensors: pass them as
  inputs. `take_rows` and `write_` take their indices as tensors for
  this; their host-integer forms raise during a capture.
- **State is updated with `assign`**, or `+=`, `-=`, and `*=`. Each tensor
  updated during the capture (parameters, optimizer moments) keeps the
  buffer it had before; a replay computes the new value and copies it back
  there. So state must be realized before the capture, best by the step
  itself, as optimizers do, and keep its shape and element type. A tensor
  that shares its memory, like a `detach` made before, sees the new values.
  An input may be updated too: a replay updates the tensor it is given.
- **Outputs** are tensors on the capture's output buffers: the next call
  overwrites them. Read or copy them before calling again.
- The function must not read values on the host (`item`, `tolist`), or call
  another `MiniJit` that captures or replays.

A call that raises captures nothing: the next one runs the function again.
"""

from std.time import perf_counter_ns

from minigrad.device import Device
from minigrad.dtype import DT
from minigrad.errors import TensorError, TensorErrorKind, _from_caller
from minigrad.graph import OP_BUFFER, graph
from minigrad.runtime.kernel import (
    JitStep,
    STEP_KERNEL,
    STEP_SCATTER,
    run_copy,
    run_scatter,
    runtime,
)
from minigrad.schedule import realize, run_kernel
from minigrad.tensor import Tensor, jit_state
from minigrad.uop import UOp
from minigrad.view import prod


struct _State(Copyable):
    """A tensor that the step updates."""

    var input: Int
    """Which input it is, or -1."""
    var before: Int
    """The buffer the tape reads its value from, if it is not an input."""
    var after: Int
    """The buffer the tape writes its new value to, used for nothing else."""
    var shape: List[Int]
    """The new value's shape."""
    var dtype: DT
    """The new value's element type."""

    def __init__(out self, input: Int, before: Int, after: UOp):
        self.input = input
        self.before = before
        self.after = _buffer(after)
        self.shape = after.shape()
        self.dtype = after.dtype()

    def store(self, inputs: List[Tensor]) raises TensorError:
        """Gives the tensor its new value, once the tape has run.

        Args:
            inputs: The inputs the tape ran on.
        """
        if self.input < 0:
            _copy_buffer(self.after, self.before)
            return
        # Others may share the input's buffer, and the next replay overwrites
        # `after`: the input gets a buffer of its own.
        var g = graph()
        var device = g[].buffers[self.after].device
        var size = prod(self.shape) * self.dtype.itemsize()
        var own = g[].alloc_buffer(size, device)
        var u = UOp.on_buffer(own, self.dtype, self.shape)
        _copy_buffer(self.after, own)
        inputs[self.input]._replace(u)


struct MiniJit(Movable):
    """A captured step function; see the module docstring."""

    var calls: Int
    """How many times `__call__` returned: it captures at the second."""
    var recording: Bool
    """Whether a capture was begun and not yet ended."""
    var captured: Bool
    """Whether there is a recording to replay."""
    var tape: List[JitStep]
    """The recorded kernels and eager operations, in order."""
    var inputs: List[Int]
    """The buffer of each input during the capture."""
    var in_shapes: List[List[Int]]
    """The shape of each input, which a replay's must have."""
    var in_dtypes: List[DT]
    """The element type of each input, which a replay's must have."""
    var in_devices: List[Device]
    """The device of each input, where a replay's must be."""
    var outputs: List[Int]
    """The buffer of each output."""
    var out_shapes: List[List[Int]]
    """The shape of each output."""
    var out_dtypes: List[DT]
    """The element type of each output."""
    var state: List[_State]
    """The tensors that the step updates."""
    var held: List[Int]
    """Buffers the capture keeps alive (one entry per hold)."""

    def __init__(out self):
        """Creates a `MiniJit` that has captured nothing."""
        self.calls = 0
        self.recording = False
        self.captured = False
        self.tape = List[JitStep]()
        self.inputs = List[Int]()
        self.in_shapes = List[List[Int]]()
        self.in_dtypes = List[DT]()
        self.in_devices = List[Device]()
        self.outputs = List[Int]()
        self.out_shapes = List[List[Int]]()
        self.out_dtypes = List[DT]()
        self.state = List[_State]()
        self.held = List[Int]()

    def __deinit__(deinit self):
        """Lets go of the buffers the capture keeps alive."""
        if self.recording:
            _stop_recording()
        var g = graph()
        for b in self.held:
            g[].unhold(b)

    def __call__[
        E: Deinitable & Movable & Writable,
        F: def(List[Tensor]) raises E -> List[Tensor],
        //,
    ](mut self, f: F, inputs: List[Tensor]) raises TensorError -> List[Tensor]:
        """Runs, captures, or replays `f` on `inputs`.

        Parameters:
            E: The type of `f`'s errors.
            F: The function's type.

        Args:
            f: The step function. Pass the same one on every call.
            inputs: Its tensor inputs.

        Returns:
            Its outputs, realized.

        Raises:
            TensorError: If `f` raises (of kind `external`, with the same
                message, unless `f` raises a `TensorError`) or a kernel fails,
                if a replay's inputs differ in number, shape, type, or device
                from the capture's, or if `f` does something that cannot be
                captured.
        """
        # Counted when they return: one that raises is made again.
        var out: List[Tensor]
        if self.captured:
            out = self.replay(inputs)
        elif self.calls > 0:
            self.begin_capture(inputs)
            try:
                out = f(inputs)
            except e:
                self.abort_capture()
                raise _from_caller(e^)
            out = self.end_capture(out)
        else:
            try:
                out = f(inputs)
            except e:
                raise _from_caller(e^)
            Tensor.realize_all(out)
        self.calls += 1
        return out^

    def __call__[
        F: def(List[Tensor]) -> List[Tensor], //
    ](mut self, f: F, inputs: List[Tensor]) raises TensorError -> List[Tensor]:
        """Runs, captures, or replays `f`, which does not raise, on `inputs`.

        Parameters:
            F: The function's type.

        Args:
            f: The step function. Pass the same one on every call.
            inputs: Its tensor inputs.

        Returns:
            Its outputs, realized.

        Raises:
            TensorError: As for a function that raises.
        """

        def step(xs: List[Tensor]) raises TensorError {imm} -> List[Tensor]:
            return f(xs)

        return self(step, inputs)

    def begin_capture(mut self, inputs: List[Tensor]) raises TensorError:
        """Starts recording a step on `inputs`: what `__call__` does on
        its second call, for callers that run the step themselves (the
        Python bindings). End with `end_capture`, or `abort_capture` if
        the step fails.

        Args:
            inputs: The step's inputs. Each is realized in its own memory.

        Raises:
            TensorError: If realizing an input fails, or another capture is
                going on.
        """
        var rt = runtime()
        if rt[].recording:
            raise TensorError(
                .state, "MiniJit: a capture inside the capture of another step"
            )
        self._forget()
        try:
            for x in inputs:
                self.inputs.append(_buffer_of(x))
                self.in_shapes.append(x.shape())
                self.in_dtypes.append(x.dtype())
                self.in_devices.append(x.device())
        except e:
            self._forget()
            raise e^
        jit_state()[].clear()
        jit_state()[].inputs = inputs.copy()
        rt[].captures += 1
        rt[].recording = True
        self.recording = True

    def abort_capture(mut self):
        """Stops a recording without keeping it. Does nothing if this
        `MiniJit` is not recording."""
        if self.recording:
            _stop_recording()
            self.recording = False
            self._forget()

    def _forget(mut self):
        """Drops the recording, and the buffers it keeps alive."""
        var g = graph()
        for b in self.held:
            g[].unhold(b)
        self.held.clear()
        self.captured = False
        self.tape.clear()
        self.inputs.clear()
        self.in_shapes.clear()
        self.in_dtypes.clear()
        self.in_devices.clear()
        self.outputs.clear()
        self.out_shapes.clear()
        self.out_dtypes.clear()
        self.state.clear()

    def end_capture(
        mut self, outputs: List[Tensor]
    ) raises TensorError -> List[Tensor]:
        """Finishes the recording begun by `begin_capture`.

        Args:
            outputs: The step's outputs.

        Returns:
            The outputs, realized.

        Raises:
            TensorError: If no recording was begun, realizing the outputs or the
                tensors updated in the step fails, or one of the latter was not
                realized before the step, shares its memory with another or with
                an input, or changes its shape or element type. The recording is
                dropped then.
        """
        if not self.recording:
            raise TensorError(
                .state, "MiniJit: end_capture() without begin_capture()"
            )
        var out: List[Tensor]
        try:
            out = self._finish(outputs)
        except e:
            self.abort_capture()
            raise e^
        self.recording = False
        self.captured = True
        return out^

    def _finish(
        mut self, outputs: List[Tensor]
    ) raises TensorError -> List[Tensor]:
        """Completes the tape and takes it from the runtime."""
        var rt = runtime()
        var st = jit_state()
        Tensor.realize_all(outputs)
        Tensor.realize_all(st[].tensors)
        # Where each tensor updated in the step was before it. Replays write
        # there, so it must be the tensor's alone.
        var which = List[Int]()
        var before = List[Int]()
        for i in range(len(st[].tensors)):
            which.append(self._input_index(st[].tensors[i]))
            before.append(self._state_buffer(i, which[i], before))
        # The tape is still recording: a new value or an output that lies in a
        # buffer which replays write, or replace by that of the new input, is
        # copied to one of its own.
        for i in range(len(st[].tensors)):
            var u = st[].tensors[i]._contiguous_uop()
            if _buffer(u) == before[i]:
                continue  # it has its old value again
            u = self._settled(u, before)
            self.state.append(_State(which[i], before[i], u))
            self._hold(self.state[len(self.state) - 1].after)
            if which[i] < 0:
                self._hold(before[i])
        var out = List[Tensor]()
        for t in outputs:
            var u = self._settled(t._contiguous_uop(), before)
            self._hold(_buffer(u))
            self.outputs.append(_buffer(u))
            self.out_shapes.append(u.shape())
            self.out_dtypes.append(u.dtype())
            out.append(Tensor(u))
        # The tape holds each buffer at every step that uses it; keep one hold
        # for each that is not an input's, as inputs change every call.
        var tape = rt[].tape.copy()
        for s in tape:
            for b in s.ins:
                if b not in self.inputs:
                    self._hold(b)
            if s.out not in self.inputs:
                self._hold(s.out)
        self.tape = tape^
        # The tensors go back to the buffers the tape reads, which now get the
        # new values.
        var tensors = st[].tensors.copy()
        var nodes = st[].before.copy()
        var inputs = st[].inputs.copy()
        _stop_recording()
        for s in self.state:
            s.store(inputs)
        for i in range(len(tensors)):
            if which[i] < 0:
                tensors[i]._replace(nodes[i])
        return out^

    def _hold(mut self, buffer: Int):
        """Keeps a buffer alive as long as the recording."""
        if buffer not in self.held:
            graph()[].hold(buffer)
            self.held.append(buffer)

    def _input_index(self, t: Tensor) -> Int:
        """Which input `t` is, or -1."""
        ref inputs = jit_state()[].inputs
        for i in range(len(inputs)):
            if inputs[i].cell is t.cell:
                return i
        return -1

    def _state_buffer(
        self, i: Int, input: Int, others: List[Int]
    ) raises TensorError -> Int:
        """The buffer that the `i`-th tensor updated in the step had before
        it, checked to be one that a replay can write."""
        var st = jit_state()
        ref old = st[].before[i]
        ref t = st[].tensors[i]
        var unrealized = old.op() != OP_BUFFER
        var buffer = -1 if unrealized else _buffer(old)
        for s in runtime()[].tape:
            # Lazy before the step, and computed in it.
            if s.kind == STEP_KERNEL and s.out == buffer:
                unrealized = True
        if unrealized:
            raise TensorError(
                .state,
                (
                    "MiniJit: a tensor updated in the step must be realized"
                    " before the capture, in memory of its own: call realize()"
                    " on it in the step"
                ),
            )
        if input >= 0:
            return buffer
        if buffer in others or buffer in self.inputs:
            raise TensorError(
                .state,
                (
                    "MiniJit: a tensor updated in the step shares its memory"
                    " with an input or another such tensor; give it a copy of"
                    " its own"
                ),
            )
        if t.shape() != old.shape() or t.dtype() != old.dtype():
            raise TensorError(
                .state,
                (
                    t"MiniJit: a tensor updated in the step changes from"
                    t" {old.dtype()} {old.shape()} to {t.dtype()} {t.shape()}"
                ),
            )
        return buffer

    def _settled(self, u: UOp, before: List[Int]) raises TensorError -> UOp:
        """`u`, or a copy of it if its buffer is one of `before` or an
        input's."""
        if _buffer(u) not in before and _buffer(u) not in self.inputs:
            return u
        var copy = u.fresh()
        realize([copy])
        return copy

    def replay(self, inputs: List[Tensor]) raises TensorError -> List[Tensor]:
        """Runs the recorded step on `inputs`: what `__call__` does from
        its third call on.

        Args:
            inputs: The new inputs, like those of the capture.

        Returns:
            The outputs, on the capture's output buffers.

        Raises:
            TensorError: If nothing was captured, another step's capture is
                going on (it would miss what this one does), the inputs differ
                in number, shape, type, or device from the capture's, or a
                kernel or an eager operation fails (an index out of range, for
                example).
        """
        var g = graph()
        var rt = runtime()
        if not self.captured:
            raise TensorError(.state, "MiniJit: nothing was captured to replay")
        if rt[].recording:
            raise TensorError(
                .state, "MiniJit: a replay inside the capture of another step"
            )
        if len(inputs) != len(self.inputs):
            raise TensorError(
                .shape,
                (
                    t"MiniJit: {len(inputs)} inputs, captured with"
                    t" {len(self.inputs)}"
                ),
            )
        var now = Dict[Int, Int]()
        for i in range(len(inputs)):
            if (
                inputs[i].shape() != self.in_shapes[i]
                or inputs[i].dtype() != self.in_dtypes[i]
            ):
                var same_type = inputs[i].dtype() == self.in_dtypes[i]
                raise TensorError(
                    TensorErrorKind.shape if same_type else TensorErrorKind.dtype,
                    (
                        t"MiniJit: input {i} is {inputs[i].dtype()}"
                        t" {inputs[i].shape()}, captured as {self.in_dtypes[i]}"
                        t" {self.in_shapes[i]}"
                    ),
                )
            if inputs[i].device() != self.in_devices[i]:
                raise TensorError(
                    .device,
                    (
                        t"MiniJit: input {i} is on {inputs[i].device()},"
                        t" captured on {self.in_devices[i]}"
                    ),
                )
            now[self.inputs[i]] = _buffer_of(inputs[i])
        var bufs = List[Int]()
        var trace = rt[].debug >= 2
        var start = perf_counter_ns()
        for s in self.tape:
            var t0 = perf_counter_ns() if trace else 0
            bufs.clear()
            for b in s.ins:
                bufs.append(now.get(b, b))
            var out_buf = now.get(s.out, s.out)
            if s.kind == STEP_KERNEL:
                if s.plan >= 0:
                    run_kernel(s.plan, out_buf, bufs, s.instrs)
            else:
                # Eager operations: `Tensor` ran them on the CPU only.
                var a = g[].buffers[bufs[0]].ptr
                var index = g[].buffers[bufs[1]].ptr
                var dst = g[].buffers[out_buf].ptr
                if s.kind == STEP_SCATTER:
                    run_scatter(a, index, dst, s)
                else:
                    run_copy(a, index, dst, s)
            if trace:
                var us = Float64(perf_counter_ns() - t0) / 1e3
                if s.kind == STEP_KERNEL and s.plan >= 0:
                    ref plan = rt[].plans[s.plan]
                    var kind = String("gemm  ") if plan.gemm else String(
                        "blocks"
                    )
                    print(t"replay {kind} {us} us  loops {plan.sizes}")
                else:
                    print(t"replay step{s.kind} {us} us")
        for s in self.state:
            s.store(inputs)
        g[].stats.ns_execute += Int(perf_counter_ns() - start)
        var out = List[Tensor]()
        for i in range(len(self.outputs)):
            out.append(
                Tensor(
                    UOp.on_buffer(
                        self.outputs[i], self.out_dtypes[i], self.out_shapes[i]
                    )
                )
            )
        return out^


def _stop_recording():
    """Ends the runtime's recording, with the holds of its tape."""
    var g = graph()
    var rt = runtime()
    rt[].recording = False
    for s in rt[].tape:
        for b in s.ins:
            g[].unhold(b)
        g[].unhold(s.out)
    rt[].tape.clear()
    jit_state()[].clear()


def _buffer(u: UOp) -> Int:
    """The buffer of a `BUFFER` node."""
    return graph()[].nodes[u.id].arg[0]


def _buffer_of(t: Tensor) raises TensorError -> Int:
    """The buffer holding `t`, realizing it in its own memory if need be.
    A view is copied, and `t` is pointed at the copy, so the step and
    later replays read the buffer the capture recorded."""
    var u = t._contiguous_uop()
    if u.id != t.uop().id:
        t._replace(u)
    return _buffer(u)


def _copy_buffer(src: Int, dst: Int) raises TensorError:
    var g = graph()
    g[].copy_buffer(
        src, dst, min(g[].buffers[src].nbytes, g[].buffers[dst].nbytes)
    )
