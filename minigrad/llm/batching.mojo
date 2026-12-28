"""Continuous batching for GPT-2 (`minigrad.llm.batching`).

A `Batcher` serves a stream of generation requests with one model. It
keeps up to `model.batch` requests running, one per cache slot, and
advances all of them by a token per step; a request that finishes frees
its slot, and a waiting one takes it at the next step. Requests can be
submitted at any time.

```mojo
var b = Batcher(GPT2("data/gpt2/model.safetensors", batch=8))
var a = b.submit(prompt_a, 40)
var c = b.submit(prompt_c, 10)
while b.step():
    pass                   # submit more here as they arrive
print(b.output(a))
```

A step advances every slot through `GPT2.decode_batch`, so its shape
changes only with the longest position and `MiniJit` needs one capture
per block of 64 positions. Free slots compute a dummy token at their own
position 1, which the next prompt admitted to that slot overwrites.
"""

from std.collections import Deque
from std.os import abort

from minigrad.errors import TensorError
from minigrad.llm.bpe import BPETokenizer
from minigrad.llm.gpt2 import GPT2, sample


struct Batcher(Movable):
    """Runs generation requests together; see the module docstring."""

    var model: GPT2
    """The model every request runs on."""
    var temperature: Float64
    """The sampling temperature, for every request; 0 is greedy."""
    var top_k: Int
    """How many of the likeliest tokens sampling considers; 0 is all."""
    var stop_at_eot: Bool
    """Whether a request ends when it produces `<|endoftext|>`."""
    var prompts: List[List[Int]]
    """Every request's prompt, by request id."""
    var limits: List[Int]
    """Every request's most new tokens."""
    var outputs: List[List[Int]]
    """Every request's new tokens so far."""
    var done: List[Bool]
    """Whether each request is complete, by request id."""
    var waiting: Deque[Int]
    """The ids of the requests not yet in a slot, oldest first."""
    var slot_request: List[Int]
    """The request in each slot, or -1."""
    var slot_pos: List[Int]
    """The position of each slot's next token."""

    def __init__(
        out self,
        var model: GPT2,
        temperature: Float64 = 0.0,
        top_k: Int = 0,
        stop_at_eot: Bool = True,
    ):
        """Creates a batcher with `model.batch` slots, all free.

        Args:
            model: The model; its `batch` sets how many requests run at
                once.
            temperature: As for `GPT2.generate()`, for every request
                (defaults to 0.0).
            top_k: As for `GPT2.generate()` (defaults to 0).
            stop_at_eot: Whether to end a request at `<|endoftext|>`, which
                its output keeps (defaults to `True`).
        """
        var slots = model.batch
        self.model = model^
        self.temperature = temperature
        self.top_k = top_k
        self.stop_at_eot = stop_at_eot
        self.prompts = List[List[Int]]()
        self.limits = List[Int]()
        self.outputs = List[List[Int]]()
        self.done = List[Bool]()
        self.waiting = Deque[Int]()
        self.slot_request = List[Int](length=slots, fill=-1)
        self.slot_pos = List[Int](length=slots, fill=0)

    def submit(
        mut self, prompt: List[Int], max_new_tokens: Int
    ) raises TensorError -> Int:
        """Queues a request.

        Args:
            prompt: At least one token of the model's vocabulary, with room
                after them within its context.
            max_new_tokens: The most tokens to generate (at least 1).

        Returns:
            The request's id, for `output()` and `finished()`.

        Raises:
            TensorError: If the prompt is empty, fills the model's context, or
                has a token outside its vocabulary, or `max_new_tokens` is below
                1.
        """
        if len(prompt) < 1 or len(prompt) >= self.model.max_context:
            raise TensorError(
                .value,
                (
                    t"Batcher: a prompt of {len(prompt)} tokens for a context"
                    t" of {self.model.max_context}"
                ),
            )
        for token in prompt:
            if token < 0 or token >= self.model.config.vocab_size:
                raise TensorError(
                    .index,
                    (
                        t"Batcher: token {token} outside a vocabulary of"
                        t" {self.model.config.vocab_size}"
                    ),
                )
        if max_new_tokens < 1:
            raise TensorError(
                .value, "Batcher: max_new_tokens must be at least 1"
            )
        self.prompts.append(prompt.copy())
        self.limits.append(max_new_tokens)
        self.outputs.append(List[Int]())
        self.done.append(False)
        var id = len(self.prompts) - 1
        self.waiting.append(id)
        return id

    def output(self, id: Int) -> List[Int]:
        """Returns the tokens a request has generated so far.

        Args:
            id: An id that `submit()` returned.

        Returns:
            A copy of the new tokens, without the prompt; empty while the
            request waits for a slot.
        """
        return self.outputs[id].copy()

    def finished(self, id: Int) -> Bool:
        """Returns whether a request is complete.

        Args:
            id: An id that `submit()` returned.

        Returns:
            `True` once the request has reached its limit of new tokens, the
            end of the context, or, with `stop_at_eot`, `<|endoftext|>`.
        """
        return self.done[id]

    def active(self) -> Int:
        """Counts the requests running now.

        Returns:
            The number of occupied slots; waiting requests don't count.
        """
        var n = 0
        for r in self.slot_request:
            if r >= 0:
                n += 1
        return n

    def step(mut self) raises TensorError -> Bool:
        """Admits waiting requests to free slots, then advances every
        running request by one token.

        A request gets its first token when it is admitted and, unless that
        completes it, its second in the same step.

        Returns:
            Whether any request is still running or waiting.

        Raises:
            TensorError: If the model cannot be computed; see
                `Tensor.realize()`. No request is lost: the next call goes on
                from where this one was.
        """
        # Admit: process each new prompt into the lowest free slot; its
        # logits give its first token.
        for s in range(len(self.slot_request)):
            if self.slot_request[s] >= 0 or len(self.waiting) == 0:
                continue
            # It leaves the queue only once the model has run.
            var id = self.waiting[0]
            var logits = self.model.forward(
                self.prompts[id], 0, slot=s
            ).tolist()
            try:
                _ = self.waiting.popleft()
            except:
                abort("Batcher: the queue lost its first request")
            self.slot_request[s] = id
            self.slot_pos[s] = len(self.prompts[id])
            self._emit(s, sample(logits, self.temperature, self.top_k))
        # Advance every slot.
        var h = len(self.slot_request)
        if self.active() > 0:
            var tokens = List[Int](capacity=h)
            var positions = List[Int](capacity=h)
            for s in range(h):
                var id = self.slot_request[s]
                if id >= 0:
                    tokens.append(self.outputs[id][len(self.outputs[id]) - 1])
                    positions.append(self.slot_pos[s])
                else:
                    tokens.append(0)
                    positions.append(1)
            var all = self.model.decode_batch(tokens, positions).tolist()
            var v = self.model.config.vocab_size
            for s in range(h):
                if self.slot_request[s] < 0:
                    continue
                var row = List[Float64](capacity=v)
                for j in range(v):
                    row.append(all[s * v + j])
                self.slot_pos[s] += 1
                self._emit(s, sample(row, self.temperature, self.top_k))
        return self.active() > 0 or len(self.waiting) > 0

    def _emit(mut self, s: Int, token: Int):
        """Appends `token` to the request in slot `s`, freeing the slot
        if that completes it."""
        var id = self.slot_request[s]
        self.outputs[id].append(token)
        if (
            len(self.outputs[id]) >= self.limits[id]
            or (self.stop_at_eot and token == BPETokenizer.EOT)
            or self.slot_pos[s] >= self.model.max_context
        ):
            self.done[id] = True
            self.slot_request[s] = -1
