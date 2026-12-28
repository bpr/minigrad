"""Mixed precision (`minigrad.autocast`): matrix products and convolutions
in a 16-bit float, and what needs more in `float32`, as PyTorch chooses.
"""

from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.graph import graph


struct autocast(Movable):
    """A context in which operations choose the precision they compute in,
    PyTorch's `torch.autocast`.

    - Matrix products, convolutions, and `linear` convert `float32` operands
      to `dtype`, and so return it. Their terms are still added up in
      `float32`. On NVIDIA's Ampere GPUs and later they run on tensor cores,
      whatever `set_float32_matmul_precision` says.
    - `exp`, `log`, `pow`, `square`, `reciprocal`, `rsqrt`, `tan`,
      `softplus`, `softmax`, `log_softmax`, `logsumexp`, `sum`, and
      `layernorm` convert 16-bit floats to `float32`, and return that.
    - `scaled_dot_product_attention` is made of products, but keeps its
      scores in `float32`.
    - Everything else computes in the type of its operands, the wider one if
      they differ: an activation stays in 16 bits. `mean`, `var`, `std`,
      `batchnorm`, `sigmoid`, `tanh`, `gelu`, and `silu` compute in `float32`
      and round their results only.

    Parameters stay in `float32`, and so do their gradients. Other gradients
    have the type of the value they are for. `backward()` belongs after the
    context, but may be called in it, where it does the same. `bfloat16` has
    the range of `float32`; `float16` does not, and losses would have to be
    scaled for its gradients not to vanish, which nothing here does.

    Contexts nest, and leaving one, also by an error, restores what was
    before. `float64` operands stay as they are.

    Examples:

    ```mojo
    with autocast():
        var loss = model(x).sparse_categorical_crossentropy(y)
    loss.backward()
    optimizer.step([loss])
    ```
    """

    var dtype: DT
    """The type of products: `float32` if this turns autocasting off."""
    var _before: DT

    def __init__(
        out self, dtype: DT = DT.bfloat16, *, enabled: Bool = True
    ) raises TensorError:
        """Creates the context; entering it has the effect.

        Args:
            dtype: The type for products, `bfloat16` (the default) or
                `float16`.
            enabled: False to turn autocasting off within an outer context
                (defaults to true).

        Raises:
            TensorError: If `dtype` is another type.
        """
        if not dtype.is_half():
            raise TensorError(
                .dtype, t"autocast to {dtype}, not to a 16-bit float"
            )
        self.dtype = dtype if enabled else DT.float32
        self._before = DT.float32

    def __enter__(mut self):
        """Turns autocasting on, or off if not `enabled`."""
        self._before = graph()[].autocast
        graph()[].autocast = self.dtype

    def __exit__(mut self):
        """Restores what was before the context."""
        graph()[].autocast = self._before
