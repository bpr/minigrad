"""GPT-2 inference (`minigrad.llm.gpt2`).

The model of tinygrad's `examples/gpt2.py`, loading Hugging Face's
safetensors weights. Each layer keeps a key-value cache: one
`(max_context, n_embd)` tensor each for keys and values, which `write_`
fills row by row, so a step processes only the new tokens. A prompt of
`T > 1` tokens at position `p` attends to the cache's first `p + T`
rows. A single token attends to the cache's first `p + 1` rows rounded up
to a multiple of `DECODE_ROWS`, through a mask that hides the rows not
yet written (tinygrad masks the whole cache). Decode steps then build
graphs of the same shapes for `DECODE_ROWS` steps at a time, which the
schedule cache replays without scheduling them again, while reading
little more of the cache than they need.

The large matrices can be stored in `float16`, `bfloat16`, or `int8`
(with a scale per output); everything is computed in `float32`. `gemm`
converts the weights as it reads them, so lower precision means less
memory traffic and nothing else.
"""

from std.math import align_up, exp
from std.utils.numerics import inf

from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.jit import MiniJit
from minigrad.nn import quantize_int8
from minigrad.safetensors import safe_load
from minigrad.tensor import Tensor, _next_uniform


def _take(
    mut w: Dict[String, Tensor], name: String
) raises TensorError -> Tensor:
    """Removes and returns a weight."""
    try:
        return w.pop(name)
    except:
        raise TensorError(.format, t"GPT2: no tensor '{name}' in the weights")


@fieldwise_init
struct GPT2Config(Copyable, Writable):
    """The sizes of a GPT-2 model."""

    var n_layer: Int
    """The number of transformer layers."""
    var n_head: Int
    """The attention heads of each layer, 64 dimensions wide each."""
    var n_embd: Int
    """The width of the embeddings and of every layer's output."""
    var vocab_size: Int
    """The number of tokens, and so of logits."""
    var n_ctx: Int
    """The longest sequence the position embedding covers."""


comptime DECODE_ROWS = 64
"""Decode attends to a multiple of this many cache rows."""


struct Weight(Copyable):
    """A weight matrix, perhaps stored in lower precision."""

    var w: Tensor
    """`float32`, a 16-bit float, or `int8`."""
    var scale: Optional[Tensor]
    """For `int8`: the scale of each output, shaped to broadcast."""

    def __init__(
        out self, w: Tensor, dtype: DT, out_axis: Int
    ) raises TensorError:
        """Converts `w` to `dtype`, and realizes the result.

        Args:
            w: The weight, in `float32`.
            dtype: How to store it.
            out_axis: The dimension indexing outputs, which `int8` gives
                a scale each.

        Raises:
            TensorError: If `w` is lazy and realizing it fails.
        """
        if dtype == DT.int8:
            var qs = quantize_int8(w, out_axis)
            self.w = qs.q
            self.scale = qs.scale
        else:
            self.w = w.cast(dtype).realize()
            self.scale = None

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Multiplies by the weight: `x @ w`, for one stored `(in, out)`.

        Args:
            x: The inputs, of shape `(..., in)`.

        Returns:
            The products, of shape `(..., out)`, with any scale applied.

        Raises:
            TensorError: If the last dimension of `x` is not `in`.
        """
        var y = x.dot(self.w)
        if case .some(scale) = self.scale:
            return y * scale
        return y


struct Block(Copyable):
    """One transformer layer, with its key-value cache."""

    var ln1_w: Tensor
    """The gain of the normalization before attention, `(n_embd,)`."""
    var ln1_b: Tensor
    """The bias of the normalization before attention, `(n_embd,)`."""
    var attn_w: Weight
    """`(n_embd, 3 n_embd)`: queries, keys, values side by side."""
    var attn_b: Tensor
    """The bias added to queries, keys, and values, `(3 n_embd,)`."""
    var proj_w: Weight
    """The projection of attention's output, `(n_embd, n_embd)`."""
    var proj_b: Tensor
    """The bias of the projection of attention's output, `(n_embd,)`."""
    var ln2_w: Tensor
    """The gain of the normalization before the MLP, `(n_embd,)`."""
    var ln2_b: Tensor
    """The bias of the normalization before the MLP, `(n_embd,)`."""
    var fc_w: Weight
    """The MLP's first matrix, `(n_embd, 4 n_embd)`."""
    var fc_b: Tensor
    """The bias of the MLP's first matrix, `(4 n_embd,)`."""
    var fc_proj_w: Weight
    """The MLP's second matrix, `(4 n_embd, n_embd)`."""
    var fc_proj_b: Tensor
    """The bias of the MLP's second matrix, `(n_embd,)`."""
    var k_cache: Tensor
    """`(slots * max_context, n_embd)`: the keys of every position so
    far, `max_context` rows per sequence."""
    var v_cache: Tensor
    """The values of every position so far, laid out as `k_cache` is."""
    var max_context: Int
    """The cache rows of each sequence."""

    def __init__(
        out self,
        mut w: Dict[String, Tensor],
        prefix: String,
        max_context: Int,
        slots: Int,
        n_embd: Int,
        dtype: DT,
    ) raises TensorError:
        """Takes a layer's weights out of `w`, and allocates its cache.

        Args:
            w: The model's weights by name; the layer's are removed.
            prefix: What the names of the layer's weights start with, such
                as `h.0.`.
            max_context: The longest sequence, in tokens.
            slots: The number of sequences the cache holds.
            n_embd: The width of the embeddings.
            dtype: How to store the layer's matrices.

        Raises:
            TensorError: If one of the layer's weights is not in `w`.
        """
        self.ln1_w = _take(w, prefix + "ln_1.weight")
        self.ln1_b = _take(w, prefix + "ln_1.bias")
        self.attn_w = Weight(_take(w, prefix + "attn.c_attn.weight"), dtype, 1)
        self.attn_b = _take(w, prefix + "attn.c_attn.bias")
        self.proj_w = Weight(_take(w, prefix + "attn.c_proj.weight"), dtype, 1)
        self.proj_b = _take(w, prefix + "attn.c_proj.bias")
        self.ln2_w = _take(w, prefix + "ln_2.weight")
        self.ln2_b = _take(w, prefix + "ln_2.bias")
        self.fc_w = Weight(_take(w, prefix + "mlp.c_fc.weight"), dtype, 1)
        self.fc_b = _take(w, prefix + "mlp.c_fc.bias")
        self.fc_proj_w = Weight(
            _take(w, prefix + "mlp.c_proj.weight"), dtype, 1
        )
        self.fc_proj_b = _take(w, prefix + "mlp.c_proj.bias")
        # Zeros: rows not yet written are masked, and must not be NaN.
        self.k_cache = (
            Tensor.zeros(slots * max_context, n_embd).contiguous().realize()
        )
        self.v_cache = (
            Tensor.zeros(slots * max_context, n_embd).contiguous().realize()
        )
        self.max_context = max_context

    def prefill(
        self,
        x: Tensor,
        row: Int,
        start: Tensor,
        n_head: Int,
    ) raises TensorError -> Tensor:
        """Applies the layer to consecutive tokens of one sequence.

        Their keys and values go to the cache, at rows `row ...`. The tokens
        attend, causally, to the rows of their slot up to their own; the slot
        begins at a multiple of `max_context`.

        Args:
            x: The layer's inputs, `(T, n_embd)`.
            row: The cache row of the first token.
            start: The same row, as a one-element integer tensor.
            n_head: The number of attention heads.

        Returns:
            The layer's outputs, `(T, n_embd)`.

        Raises:
            TensorError: If `x` is not `n_embd` wide, or the rows run past the
                end of the cache.
        """
        var t = x.shape()[0]
        var c = x.shape()[1]
        var hd = c // n_head
        var qkv = x.layernorm(-1, 1e-5) * self.ln1_w + self.ln1_b
        qkv = self.attn_w(qkv) + self.attn_b
        self.k_cache.write_(0, start, qkv.slice(1, c, 2 * c))
        self.v_cache.write_(0, start, qkv.slice(1, 2 * c, 3 * c))
        var q = qkv.slice(1, 0, c).reshape(t, n_head, hd).permute(1, 0, 2)
        var first = row // self.max_context * self.max_context
        var k = self.k_cache.slice(0, first, row + t).reshape(-1, n_head, hd)
        var v = self.v_cache.slice(0, first, row + t).reshape(-1, n_head, hd)
        var a = q.scaled_dot_product_attention(
            k.permute(1, 0, 2), v.permute(1, 0, 2), None, is_causal=True
        )
        return self._finish(x, a.permute(1, 0, 2).reshape(t, c))

    def decode(
        self,
        x: Tensor,
        rows: Tensor,
        n: Int,
        n_head: Int,
        mask: Tensor,
    ) raises TensorError -> Tensor:
        """Applies the layer to one new token of each of several sequences,
        those in slots `0 .. B-1`.

        Args:
            x: The layer's inputs, `(B, n_embd)`.
            rows: The cache row for each token's keys and values: a `(B,)`
                integer tensor.
            n: How many rows of its slot each token attends to.
            n_head: The number of attention heads.
            mask: What to add to the attention scores, `(slots,
                max_context)`: -inf hides a row not yet written.

        Returns:
            The layer's outputs, `(B, n_embd)`.

        Raises:
            TensorError: If the shapes do not fit, or a row is past the end of
                the cache.
        """
        var b = x.shape()[0]
        var c = x.shape()[1]
        var hd = c // n_head
        var qkv = x.layernorm(-1, 1e-5) * self.ln1_w + self.ln1_b
        qkv = self.attn_w(qkv) + self.attn_b
        self.k_cache.put_rows_(rows, qkv.slice(1, c, 2 * c))
        self.v_cache.put_rows_(rows, qkv.slice(1, 2 * c, 3 * c))
        var q = qkv.slice(1, 0, c).reshape(b, 1, n_head, hd).permute(0, 2, 1, 3)
        var slots = self.k_cache.shape()[0] // self.max_context
        var k = self.k_cache.reshape(slots, self.max_context, n_head, hd)
        var v = self.v_cache.reshape(slots, self.max_context, n_head, hd)
        k = k.slice(0, 0, b).slice(1, 0, n).permute(0, 2, 1, 3)
        v = v.slice(0, 0, b).slice(1, 0, n).permute(0, 2, 1, 3)
        var m = mask.slice(0, 0, b).slice(1, 0, n).reshape(b, 1, 1, n)
        var a = q.scaled_dot_product_attention(k, v, m)
        return self._finish(x, a.permute(0, 2, 1, 3).reshape(b, c))

    def _finish(self, x: Tensor, a: Tensor) raises TensorError -> Tensor:
        """The rest of the layer after attention: projection, residual,
        and the MLP."""
        var h = x + (self.proj_w(a) + self.proj_b)
        var m = h.layernorm(-1, 1e-5) * self.ln2_w + self.ln2_b
        m = (self.fc_w(m) + self.fc_b).gelu()
        return h + (self.fc_proj_w(m) + self.fc_proj_b)


struct GPT2(Movable):
    """A GPT-2 model with its key-value caches."""

    var config: GPT2Config
    """The model's sizes, read from its weights."""
    var wte: Weight
    """The token embedding, `(vocab_size, n_embd)`, also the output
    projection (so its `int8` scales are per token)."""
    var wpe: Tensor
    """The position embedding, `(n_ctx, n_embd)`."""
    var blocks: List[Block]
    """The transformer layers, first to last."""
    var lnf_w: Tensor
    """The gain of the final normalization, `(n_embd,)`."""
    var lnf_b: Tensor
    """The bias of the final normalization, `(n_embd,)`."""
    var max_context: Int
    """The longest sequence, in tokens: the cache rows of each slot."""
    var batch: Int
    """The most sequences generated at once: the caches' slots."""
    var mask: Tensor
    """`(batch * max_context,)`: 0 at the positions a slot's cache
    holds, -inf after. Flat, because only a tensor that owns its buffer
    can be written in place."""
    var jits: Dict[Int, MiniJit]
    """Captured decode steps, one per block of `DECODE_ROWS` positions."""

    def __init__(
        out self,
        path: String,
        max_context: Int = 1024,
        dtype: DT = DT.float32,
        batch: Int = 1,
    ) raises TensorError:
        """Loads a model from a Hugging Face `model.safetensors`.

        The sizes are read from the weights, so any of GPT-2's four
        sizes loads.

        Args:
            path: The weights file.
            max_context: The longest sequence to generate (defaults to
                1024), cut to the positions the weights cover; the caches
                take `2 * n_layer * batch * max_context * n_embd` floats.
            dtype: How to store the token embedding and the layers'
                matrices: `float32`, `float16`, `bfloat16`, or `int8`.
                Biases, normalizations, and the position embedding stay
                `float32` (defaults to `float32`).
            batch: The most sequences to generate at once (defaults to 1).

        Raises:
            TensorError: If `dtype` is none of those, or the file cannot be
                read, is malformed, or lacks one of GPT-2's weights.
        """
        if not (dtype == DT.float32 or dtype.is_half() or dtype == DT.int8):
            raise TensorError(.dtype, t"GPT2: cannot store weights as {dtype}")
        var w = safe_load(path, skip_suffix=".attn.bias")
        # Some exports prefix every name with "transformer.".
        if "transformer.wte.weight" in w:
            var renamed = Dict[String, Tensor]()
            for e in w.items():
                if e.key.startswith("transformer."):
                    var short = String(e.key[byte=12:])
                    renamed[short] = e.value
                else:
                    renamed[e.key] = e.value
            w = renamed^
        var n_layer = 0
        while String(t"h.{n_layer}.ln_1.weight") in w:
            n_layer += 1
        var wte = _take(w, "wte.weight")
        self.wpe = _take(w, "wpe.weight")
        var n_embd = wte.shape()[1]
        self.config = GPT2Config(
            n_layer,
            n_embd // 64,
            n_embd,
            wte.shape()[0],
            self.wpe.shape()[0],
        )
        self.wte = Weight(wte, dtype, 0)
        self.max_context = min(max_context, self.config.n_ctx)
        self.blocks = List[Block]()
        for i in range(n_layer):
            self.blocks.append(
                Block(
                    w,
                    String(t"h.{i}."),
                    self.max_context,
                    batch,
                    n_embd,
                    dtype,
                )
            )
        self.lnf_w = _take(w, "ln_f.weight")
        self.lnf_b = _take(w, "ln_f.bias")
        self.batch = batch
        self.mask = Tensor.empty([batch * self.max_context])
        self.jits = Dict[Int, MiniJit]()

    def forward(
        self,
        tokens: List[Int],
        start_pos: Int,
        all_positions: Bool = False,
        slot: Int = 0,
    ) raises TensorError -> Tensor:
        """Computes the logits of the token after `tokens`.

        The tokens sit at positions `start_pos ...` of the sequence in
        `slot`, and the cache must hold every earlier position of it.

        Args:
            tokens: The new tokens, at least one.
            start_pos: The position of the first.
            all_positions: Whether to return the logits after every token,
                not only the last, as for measuring perplexity (defaults to
                `False`).
            slot: Which of the `batch` sequences these tokens belong to
                (defaults to 0).

        Returns:
            A realized `(vocab_size,)` tensor, or `(T, vocab_size)` with
            `all_positions`.

        Raises:
            TensorError: If the tokens run past `max_context`, `slot` is not in
                `[0, batch)`, or a token is outside the vocabulary.
        """
        var t = len(tokens)
        if start_pos + t > self.max_context:
            raise TensorError(
                .index,
                (
                    t"GPT2: position {start_pos + t} is past the context of"
                    t" {self.max_context}"
                ),
            )
        if slot < 0 or slot >= self.batch:
            raise TensorError(.index, t"GPT2: slot {slot} of {self.batch}")
        var positions = List[Int]()
        for i in range(start_pos, start_pos + t):
            positions.append(i)
        var row = slot * self.max_context + start_pos
        if start_pos == 0:
            self.mask.write_(
                0,
                row,
                Tensor.full([self.max_context], -inf[.float64]()),
            )
        self.mask.write_(0, row, Tensor.zeros(t))
        var x = self._embed(Tensor(tokens), Tensor(positions))
        var start = Tensor([row])
        for i in range(len(self.blocks)):
            x = self.blocks[i].prefill(x, row, start, self.config.n_head)
        if not all_positions:
            x = x.slice(0, t - 1, t)
        var logits = self._logits(x)
        if not all_positions:
            logits = logits.reshape(self.config.vocab_size)
        return logits.realize()

    def decode(mut self, token: Int, pos: Int) raises TensorError -> Tensor:
        """Computes `forward([token], pos)` for the sequence in slot 0,
        through a `MiniJit`; see `decode_batch()`.

        Args:
            token: The new token.
            pos: Its position in the sequence, at least 1; the cache must
                hold every earlier one.

        Returns:
            The `(vocab_size,)` logits, in a buffer the next decode
            overwrites: read them first.

        Raises:
            TensorError: If `pos` is not in `[1, max_context)`, or the token is
                outside the vocabulary.
        """
        return self.decode_batch([token], [pos]).reshape(self.config.vocab_size)

    def decode_batch(
        mut self, tokens: List[Int], positions: List[Int]
    ) raises TensorError -> Tensor:
        """Advances the sequences in slots `0 .. B-1` by one token each.

        The logits are those of the token after `tokens[b]`, which sits at
        `positions[b]` of sequence `b`. The sequences may be of different
        lengths.

        Runs through a `MiniJit` per batch size and block of
        `DECODE_ROWS` positions (of the longest sequence): after two
        steps, a step replays the recorded kernels without building or
        scheduling a graph. The weights are read once for the whole
        batch, so a step of `B` sequences costs little more than one.

        Args:
            tokens: The new token of each sequence, 1 to `batch` of them.
            positions: Each token's position in its sequence, at least 1;
                the cache must hold every earlier one.

        Returns:
            `(B, vocab_size)` logits, in a buffer the next decode
            overwrites: read them first.

        Raises:
            TensorError: If `tokens` is empty, longer than `batch`, or not as
                long as `positions`; a position is not in `[1, max_context)`; or
                a token is outside the vocabulary.
        """
        var b = len(tokens)
        if b < 1 or b > self.batch or len(positions) != b:
            raise TensorError(
                .shape,
                (
                    t"GPT2.decode_batch: {b} tokens and {len(positions)}"
                    t" positions for {self.batch} slots"
                ),
            )
        var longest = 0
        var rows = List[Int]()
        for i in range(b):
            if positions[i] < 1 or positions[i] >= self.max_context:
                raise TensorError(
                    .index,
                    t"GPT2.decode_batch: position {positions[i]} out of range",
                )
            longest = max(longest, positions[i])
            rows.append(i * self.max_context + positions[i])
        var n = min(align_up(longest + 1, DECODE_ROWS), self.max_context)
        var key = b * 65536 + n
        var jit = self.jits.pop(key, MiniJit())

        def step(
            xs: List[Tensor],
        ) raises TensorError {ref self, var n} -> List[Tensor]:
            self.mask.put_rows_(xs[2], Tensor.zeros(xs[2].shape()[0]))
            var mask = self.mask.reshape(self.batch, self.max_context)
            var x = self._embed(xs[0], xs[1])
            for i in range(len(self.blocks)):
                x = self.blocks[i].decode(x, xs[2], n, self.config.n_head, mask)
            return [self._logits(x)]

        var out = jit(step, [Tensor(tokens), Tensor(positions), Tensor(rows)])
        self.jits[key] = jit^
        return out[0]

    def _embed(
        self, tokens: Tensor, positions: Tensor
    ) raises TensorError -> Tensor:
        """The token plus position embeddings; both are `int32` tensors."""
        var x = self.wte.w.take_rows(tokens).float()
        if case .some(scale) = self.wte.scale:
            x = x * scale.take_rows(tokens)
        return x + self.wpe.take_rows(positions)

    def _logits(self, x: Tensor) raises TensorError -> Tensor:
        """The final normalization and the output projection."""
        var h = x.layernorm(-1, 1e-5) * self.lnf_w + self.lnf_b
        var logits = h.dot(self.wte.w.T())
        if case .some(scale) = self.wte.scale:
            logits = logits * scale.reshape(1, self.config.vocab_size)
        return logits

    def perplexity(self, tokens: List[Int]) raises TensorError -> Float64:
        """Measures the model's perplexity on `tokens`: `exp` of the mean
        negative log-likelihood of each token after the first, given those
        before it.

        Overwrites the cache of slot 0, from position 0.

        Args:
            tokens: The text, at least two tokens.

        Returns:
            The perplexity.

        Raises:
            TensorError: If there are more than `max_context` tokens, or one is
                outside the vocabulary.
        """
        var logits = self.forward(tokens, 0, all_positions=True)
        var t = len(tokens)
        var targets = List[Int]()
        for i in range(1, t):
            targets.append(tokens[i])
        var nll = logits.slice(0, 0, t - 1).sparse_categorical_crossentropy(
            Tensor(targets)
        )
        return exp(nll.item())

    def generate(
        mut self,
        prompt: List[Int],
        count: Int,
        temperature: Float64 = 0.0,
        top_k: Int = 0,
    ) raises TensorError -> List[Int]:
        """Continues `prompt` by `count` tokens.

        Args:
            prompt: The tokens to start from (at least one).
            count: How many tokens to add.
            temperature: 0 picks the most likely token every time;
                otherwise tokens are sampled from the softmax of
                `logits / temperature`, with the generator that
                `Tensor.manual_seed()` seeds (defaults to 0.0).
            top_k: When sampling, how many of the most likely tokens to
                consider; 0 is all (defaults to 0).

        Returns:
            The new tokens.

        Raises:
            TensorError: If the prompt and all but the last new token do not fit
                in `max_context`, or a token of the prompt is outside the
                vocabulary.
        """
        var out = List[Int]()
        var logits = self.forward(prompt, 0)
        var pos = len(prompt)
        for i in range(count):
            var next = sample(logits.tolist(), temperature, top_k)
            out.append(next)
            if i + 1 < count:
                logits = self.decode(next, pos)
                pos += 1
        return out^

    def generate_batch(
        mut self,
        prompts: List[List[Int]],
        count: Int,
        temperature: Float64 = 0.0,
        top_k: Int = 0,
    ) raises TensorError -> List[List[Int]]:
        """Continues each prompt by `count` tokens, all at once.

        Each prompt is processed in its own slot; then every step adds
        one token to every sequence. A sequence that produces
        `<|endoftext|>` keeps going (trim it afterwards).

        Args:
            prompts: Up to `batch` prompts, each at least one token,
                each with room for `count` more within `max_context`.
            count: How many tokens to add to each: none if it is not positive.
            temperature: As for `generate()` (defaults to 0.0).
            top_k: As for `generate()` (defaults to 0).

        Returns:
            The new tokens of each prompt.

        Raises:
            TensorError: If there are no prompts or more than `batch`, one does
                not fit in `max_context` with all but the last of its new
                tokens, or a token is outside the vocabulary.
        """
        var b = len(prompts)
        if b < 1 or b > self.batch:
            raise TensorError(
                .shape, t"GPT2: {b} prompts for {self.batch} slots"
            )
        var out = List[List[Int]]()
        var next = List[Int]()
        var positions = List[Int]()
        for i in range(b):
            var logits = self.forward(prompts[i], 0, slot=i)
            if count < 1:
                out.append(List[Int]())
                continue
            next.append(sample(logits.tolist(), temperature, top_k))
            positions.append(len(prompts[i]))
            out.append([next[i]])
        var v = self.config.vocab_size
        for _ in range(count - 1):
            var all = self.decode_batch(next, positions).tolist()
            for i in range(b):
                var row = List[Float64](capacity=v)
                for j in range(v):
                    row.append(all[i * v + j])
                next[i] = sample(row, temperature, top_k)
                out[i].append(next[i])
                positions[i] += 1
        return out^


def sample(logits: List[Float64], temperature: Float64, top_k: Int) -> Int:
    """Chooses a token from its logits.

    Args:
        logits: The logit of each token, at least one.
        temperature: At 0 or below, the most likely token is chosen;
            otherwise one is sampled from `softmax(logits / temperature)`,
            with the generator that `Tensor.manual_seed()` seeds.
        top_k: When sampling, how many of the most likely tokens to consider;
            0 is all.

    Returns:
        The chosen token's id.
    """
    var best = 0
    for i in range(1, len(logits)):
        if logits[i] > logits[best]:
            best = i
    if temperature <= 0.0:
        return best
    var cutoff = -1e300
    if top_k > 0 and top_k < len(logits):
        var sorted = logits.copy()
        sort(sorted)
        cutoff = sorted[len(sorted) - top_k]
    var total = 0.0
    var w = List[Float64](capacity=len(logits))
    for v in logits:
        var p = exp((v - logits[best]) / temperature) if v >= cutoff else 0.0
        w.append(p)
        total += p
    var r = _next_uniform() * total
    for i in range(len(w)):
        r -= w[i]
        if r <= 0.0 and w[i] > 0.0:
            return i
    return best
