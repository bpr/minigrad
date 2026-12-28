"""Neural network layers (`minigrad.nn`).

Layers are plain structs holding their parameter tensors. Each implements
`Module`, whose `parameters()` lists the tensors an optimizer trains; a
model built from layers implements it by concatenating its layers' lists
(see `collect`).
"""

from std.math import sqrt

from minigrad.dtype import DT
from minigrad.errors import TensorError
from minigrad.tensor import Tensor
from .optim import Adam, AdamW, SGD


trait Module:
    """Something with tensors an optimizer manages."""

    def parameters(self) -> List[Tensor]:
        """Returns the tensors an optimizer manages.

        Returns:
            Those it should train, and any marked `requires_grad_(False)` that
            it should only realize each step.
        """
        ...


def collect[*Ms: Module](*modules: *Ms) -> List[Tensor]:
    """Returns the parameters of several modules, in order.

    Parameters:
        Ms: The types of the modules, which are inferred.

    Args:
        modules: The modules.

    Returns:
        Every module's parameters, concatenated.
    """
    var out = List[Tensor]()
    comptime for i in range(modules.__len__()):
        for p in modules[i].parameters():
            out.append(p)
    return out^


struct Linear(Copyable, Module):
    """An affine map `y = x @ weight.T + bias`."""

    var weight: Tensor
    """Shape (out_features, in_features)."""
    var bias: Optional[Tensor]
    """Shape (out_features), or `None`."""

    def __init__(
        out self, in_features: Int, out_features: Int, bias: Bool = True
    ):
        """Initializes weights and bias uniformly in
        `±1 / sqrt(in_features)`, as tinygrad and PyTorch do.

        Args:
            in_features: The size of the last dimension of the input.
            out_features: The size of the last dimension of the output.
            bias: Whether to add a learned bias (defaults to true).
        """
        var bound = 1.0 / sqrt(Float64(in_features))
        self.weight = Tensor.uniform([out_features, in_features], -bound, bound)
        if bias:
            self.bias = Tensor.uniform([out_features], -bound, bound)
        else:
            self.bias = None

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Applies the layer to the last dimension of `x`.

        Args:
            x: The input, of shape (..., in_features).

        Returns:
            A tensor of shape (..., out_features).

        Raises:
            TensorError: If the last dimension of `x` is not `in_features`, or
                `x` and the layer are on different devices.
        """
        return x.linear(self.weight.transpose(), self.bias)

    def parameters(self) -> List[Tensor]:
        """Returns the tensors to train.

        Returns:
            The weight, and the bias if there is one.
        """
        var out = List[Tensor]()
        out.append(self.weight)
        if case .some(bias) = self.bias:
            out.append(bias)
        return out^


struct Embedding(Copyable, Module):
    """A table of vectors looked up by index, such as one for each token
    of a vocabulary."""

    var weight: Tensor
    """Shape (vocab_size, embed_size)."""

    def __init__(out self, vocab_size: Int, embed_size: Int):
        """Initializes the table with `Tensor.glorot_uniform`, as tinygrad
        does.

        Args:
            vocab_size: The number of vectors.
            embed_size: The size of each.
        """
        self.weight = Tensor.glorot_uniform([vocab_size, embed_size])

    def __call__(self, index: Tensor) raises TensorError -> Tensor:
        """Looks up vectors.

        Args:
            index: Which ones: integers, of any shape.

        Returns:
            The vectors, in a new last dimension. Realizing them raises an error
            if an index is negative or past the end.

        Raises:
            TensorError: If the indices are not integers, or they and the table
                are on different devices.
        """
        return self.weight.take_rows(index)

    def parameters(self) -> List[Tensor]:
        """Returns the tensors to train.

        Returns:
            A list of `weight` alone.
        """
        return [self.weight]


struct Conv2d(Copyable, Module):
    """A 2-dimensional convolution."""

    var weight: Tensor
    """Shape (out_channels, in_channels / groups, kernel, kernel)."""
    var bias: Optional[Tensor]
    """Shape (out_channels), or `None`."""
    var stride: Int
    """The step between windows, in both dimensions."""
    var padding: Int
    """The number of zeros added on every side of the input."""
    var dilation: Int
    """The step between kernel elements, in both dimensions."""
    var groups: Int
    """The number of groups the channels are split into."""

    def __init__(
        out self,
        in_channels: Int,
        out_channels: Int,
        kernel_size: Int,
        stride: Int = 1,
        padding: Int = 0,
        dilation: Int = 1,
        groups: Int = 1,
        bias: Bool = True,
    ):
        """Initializes weights and bias uniformly in
        `±1 / sqrt(in_channels / groups * kernel_size**2)`.

        Args:
            in_channels: The channels of the input.
            out_channels: The number of filters.
            kernel_size: The side of the square kernel.
            stride: The step between windows (defaults to 1).
            padding: Zeros added on every side (defaults to 0).
            dilation: The step between kernel elements (defaults to 1).
            groups: The number of groups the channels are split into (defaults
                to 1).
            bias: Whether to add a learned bias per filter (defaults to true).
        """
        var fan = in_channels // groups * kernel_size * kernel_size
        var bound = 1.0 / sqrt(Float64(fan))
        self.weight = Tensor.uniform(
            [out_channels, in_channels // groups, kernel_size, kernel_size],
            -bound,
            bound,
        )
        if bias:
            self.bias = Tensor.uniform([out_channels], -bound, bound)
        else:
            self.bias = None
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Convolves `x` with the filters.

        Args:
            x: The input, of shape (batch, in_channels, height, width).

        Returns:
            A tensor of shape (batch, out_channels, out height, out width).

        Raises:
            TensorError: If `x` is not of that shape, the kernel is larger than
                the padded input, or `x` and the layer are on different devices.
        """
        return x.conv2d(
            self.weight,
            self.bias,
            self.groups,
            self.stride,
            self.dilation,
            self.padding,
        )

    def parameters(self) -> List[Tensor]:
        """Returns the tensors to train.

        Returns:
            The weight, and the bias if there is one.
        """
        var out = List[Tensor]()
        out.append(self.weight)
        if case .some(bias) = self.bias:
            out.append(bias)
        return out^


struct BatchNorm(Copyable, Module):
    """Batch normalization over every dimension but 1 (the channels).

    In training mode (`Tensor.train()`) it normalizes by the batch's
    statistics and updates running estimates of them; otherwise it
    normalizes by the running estimates.

    The running estimates are updated lazily, like everything else, and
    are listed by `parameters()` marked `requires_grad_(False)`, so an
    optimizer's `step` realizes them. Without an optimizer, realize
    `running_mean` and `running_var` after each training call, or each
    call stacks another update on the last. (They must not be realized
    inside the call: that would cut the gradient through the batch
    statistics.)
    """

    var weight: Tensor
    """The learned scale of each channel, of shape (features)."""
    var bias: Tensor
    """The learned shift of each channel, of shape (features)."""
    var running_mean: Tensor
    """The running estimate of each channel's mean, which is not trained."""
    var running_var: Tensor
    """The running estimate of each channel's variance, which is not trained."""
    var eps: Float64
    """What is added to the variance for stability."""
    var momentum: Float64
    """The weight of a new batch in the running estimates."""

    def __init__(
        out self, features: Int, eps: Float64 = 1e-5, momentum: Float64 = 0.1
    ) raises TensorError:
        """Starts with scale 1, shift 0, mean 0, and variance 1.

        Args:
            features: The number of channels.
            eps: Added to the variance for stability (defaults to 1e-5).
            momentum: The weight of a new batch in the running estimates
                (defaults to 0.1).

        Raises:
            TensorError: Not raised for any input; declared because realizing
                the running estimates can.
        """
        self.weight = Tensor.ones(features).contiguous()
        self.bias = Tensor.zeros(features).contiguous()
        self.running_mean = Tensor.zeros(features).contiguous().realize()
        self.running_var = Tensor.ones(features).contiguous().realize()
        _ = self.running_mean.requires_grad_(False)
        _ = self.running_var.requires_grad_(False)
        self.eps = eps
        self.momentum = momentum

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Normalizes `x`, and in training mode updates the running estimates.

        Args:
            x: The input, of shape (batch, features, ...).

        Returns:
            A tensor of the shape of `x`.

        Raises:
            TensorError: If dimension 1 of `x` is not of size `features`, `x`
                and the layer are on different devices, or, in training mode,
                `x` is empty.

        Preconditions:
            The input has at least 2 dimensions.
        """
        if not Tensor.training():
            return x.batchnorm(
                self.weight,
                self.bias,
                self.running_mean,
                (self.running_var + self.eps).rsqrt(),
            )
        var n = x.ndim()
        var shape = List[Int](length=n, fill=1)
        shape[1] = x.shape()[1]
        var axes = List[Int]()
        for d in range(n):
            if d != 1:
                axes.append(d)
        var count = x.numel() // x.shape()[1]
        # The statistics, and what is computed from them, are not rounded to
        # 16 bits where `x` is.
        var wide = x.float() if x.dtype().is_half() else x
        var mean = wide._reduce(0, axes, False) * (1.0 / Float64(count))
        # d(var)/d(mean) is zero: the mean is detached, as in tinygrad.
        var y = wide - mean.detach().reshape(shape)
        var variance = (y * y)._reduce(0, axes, False) * (1.0 / Float64(count))
        var unbiased = Float64(count) / Float64(max(1, count - 1))
        # The estimates keep their type, whatever that of `x`.
        var stored = self.running_mean.dtype()
        _ = self.running_mean.assign(
            self.running_mean * (1.0 - self.momentum)
            + mean.detach().cast(stored) * self.momentum
        )
        _ = self.running_var.assign(
            self.running_var * (1.0 - self.momentum)
            + variance.detach().cast(stored) * (self.momentum * unbiased)
        )
        return x.batchnorm(
            self.weight, self.bias, mean, (variance + self.eps).rsqrt()
        )

    def parameters(self) -> List[Tensor]:
        """Returns the tensors an optimizer manages.

        Returns:
            The scale and shift, to train, and the running estimates, only to
            realize.
        """
        return [self.weight, self.bias, self.running_mean, self.running_var]


struct LayerNorm(Copyable, Module):
    """Normalization over the last dimension with a learned scale and
    shift."""

    var weight: Tensor
    """The learned scale, of shape (features)."""
    var bias: Tensor
    """The learned shift, of shape (features)."""
    var eps: Float64
    """What is added to the variance for stability."""

    def __init__(out self, features: Int, eps: Float64 = 1e-5):
        """Starts as the plain normalization: scale 1, shift 0.

        Args:
            features: The size of the last dimension.
            eps: Added to the variance for stability (defaults to 1e-5).
        """
        self.weight = Tensor.ones(features).contiguous()
        self.bias = Tensor.zeros(features).contiguous()
        self.eps = eps

    def __call__(self, x: Tensor) raises TensorError -> Tensor:
        """Normalizes the last dimension of `x`, then scales and shifts it.

        Args:
            x: The input, of shape (..., features).

        Returns:
            A tensor of the shape of `x`.

        Raises:
            TensorError: If the last dimension of `x` does not fit `features`,
                or `x` and the layer are on different devices.
        """
        return x.layernorm(-1, self.eps) * self.weight + self.bias

    def parameters(self) -> List[Tensor]:
        """Returns the tensors to train.

        Returns:
            The scale and the shift.
        """
        return [self.weight, self.bias]


@fieldwise_init
struct Quantized(Copyable):
    """Integers and their scales: the original is `q * scale`."""

    var q: Tensor
    """`int8` values, of the original's shape."""
    var scale: Tensor
    """`float32`, of the original's shape with size 1 everywhere but
    the quantized axis."""


def quantize_int8(w: Tensor, axis: Int) raises TensorError -> Quantized:
    """Quantizes a tensor to `int8`, symmetrically, with one scale per index of
    `axis`.

    Each slice along `axis` is scaled so its largest magnitude maps to 127 and
    rounded. The result is realized.

    Args:
        w: The tensor to quantize.
        axis: The dimension that keeps its own scales (a layer's output
            dimension, so each output has one); negative counts from the end.

    Returns:
        The integers and the scales.

    Raises:
        TensorError: If `axis` is out of range, or `w` is empty or cannot be
            computed; see `Tensor.realize()`.
    """
    var others = List[Int]()
    var a = w._axis(axis)
    for d in range(w.ndim()):
        if d != a:
            others.append(d)
    var amax = w.abs()._reduce(1, others, True)  # REDUCE_MAX
    var scale = amax.eq(0.0).where(1.0, amax * (1.0 / 127.0))
    var q = (w / scale).round().clip(-127.0, 127.0).cast(DT.int8)
    Tensor.realize_all([q, scale])
    return Quantized(q, scale)
