"""Optimizers (`minigrad.nn.optim`).

An optimizer holds copies of the parameter tensors (copies of a `Tensor`
are the same tensor, so the model sees the updates): `step()` assigns
each parameter its new value and realizes all of them in one schedule,
which is also what runs the forward and backward passes. Pass the loss
to `step` to have it computed in the same schedule: `opt.step([loss])`.

Tensors in the parameter list that are marked `requires_grad_(False)`
are not trained but are realized by every step. `BatchNorm` lists its
running estimates this way.

The update rules are tinygrad's.
"""

from minigrad.errors import TensorError
from minigrad.tensor import Tensor


def _trainable(params: List[Tensor]) -> List[Tensor]:
    """The parameters to train: those not marked `requires_grad_(False)`,
    with the unmarked ones turned on."""
    var out = List[Tensor]()
    for p in params:
        if p.cell[].requires_grad == -1:
            _ = p.requires_grad_()
        if p.requires_grad():
            out.append(p)
    return out^


def _buffers(params: List[Tensor]) -> List[Tensor]:
    """The tensors marked `requires_grad_(False)`: state a model updates
    itself, such as batch normalization's running estimates. A step
    realizes them along with the parameters."""
    var out = List[Tensor]()
    for p in params:
        if p.cell[].requires_grad == 0:
            out.append(p)
    return out^


struct SGD(Movable):
    """Stochastic gradient descent with optional momentum and weight
    decay."""

    var params: List[Tensor]
    """The tensors to train: those not marked `requires_grad_(False)`."""
    var lr: Float64
    """The learning rate. It can be changed between steps."""
    var momentum: Float64
    """The momentum coefficient; 0 for none. The buffers exist only if it was
    nonzero at the start."""
    var weight_decay: Float64
    """The L2 penalty coefficient."""
    var nesterov: Bool
    """Whether momentum is Nesterov's."""
    var b: List[Tensor]
    """The momentum buffer of each parameter (empty without momentum)."""
    var buffers: List[Tensor]
    """Untrained tensors each step realizes."""

    def __init__(
        out self,
        params: List[Tensor],
        lr: Float64 = 0.001,
        momentum: Float64 = 0.0,
        weight_decay: Float64 = 0.0,
        nesterov: Bool = False,
    ) raises TensorError:
        """Turns on gradients for `params` and allocates momentum buffers.

        Args:
            params: The tensors to train.
            lr: The learning rate (defaults to 0.001).
            momentum: The momentum coefficient; 0 (the default) disables it.
            weight_decay: The L2 penalty coefficient (defaults to 0).
            nesterov: Whether to use Nesterov momentum (defaults to false).

        Raises:
            TensorError: If the GPU has no memory for the momentum buffers.
        """
        self.params = _trainable(params)
        self.buffers = _buffers(params)
        self.lr = lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.nesterov = nesterov
        self.b = List[Tensor]()
        if momentum != 0.0:
            for p in self.params:
                self.b.append(p.zeros_like().contiguous().realize())

    def zero_grad(self):
        """Discards every parameter's gradient."""
        for p in self.params:
            p.zero_grad()

    def step(self) raises TensorError:
        """Updates the parameters from their gradients and realizes them.

        Parameters without a gradient stay as they are.

        Raises:
            TensorError: If a value cannot be computed (see `Tensor.realize()`),
                or a parameter is on another device than the optimizer's state
                for it.
        """
        self.step(List[Tensor]())

    def step(self, also: List[Tensor]) raises TensorError:
        """Updates the parameters from their gradients and realizes them, with
        other tensors.

        Parameters without a gradient stay as they are.

        Args:
            also: Tensors to compute in the same schedule (the loss, typically).

        Raises:
            TensorError: If a value cannot be computed (see `Tensor.realize()`),
                or a parameter is on another device than the optimizer's state
                for it.
        """
        var out = also.copy()
        for b in self.buffers:
            out.append(b)
        for i in range(len(self.params)):
            var t = self.params[i]
            if not t.has_grad():
                continue
            var g = t.grad()
            if self.weight_decay != 0.0:
                g = g + t.detach() * self.weight_decay
            if self.momentum != 0.0:
                _ = self.b[i].assign(self.b[i] * self.momentum + g)
                g = (
                    g + self.b[i] * self.momentum
                ) if self.nesterov else self.b[i]
                out.append(self.b[i])
            _ = t.assign(t.detach() - g * self.lr)
            out.append(t)
        Tensor.realize_all(out)


struct Adam(Movable):
    """Adam, and AdamW when `weight_decay` is nonzero (the decay is
    decoupled from the gradient)."""

    var params: List[Tensor]
    """The tensors to train: those not marked `requires_grad_(False)`."""
    var lr: Float64
    """The learning rate. It can be changed between steps."""
    var b1: Float64
    """The decay of the gradient mean."""
    var b2: Float64
    """The decay of the squared-gradient mean."""
    var eps: Float64
    """What is added to the denominator for stability."""
    var weight_decay: Float64
    """The decoupled weight decay coefficient."""
    var b1_t: Tensor
    """`b1` to the power of the number of steps taken. A tensor, not a
    number, as in tinygrad: every step then builds a graph of the same
    structure, which the schedule cache recognizes."""
    var b2_t: Tensor
    """`b2` to the power of the number of steps taken, a tensor as `b1_t` is."""
    var m: List[Tensor]
    """The running mean of each parameter's gradient."""
    var v: List[Tensor]
    """The running mean of each parameter's squared gradient."""
    var buffers: List[Tensor]
    """Untrained tensors each step realizes."""

    def __init__(
        out self,
        params: List[Tensor],
        lr: Float64 = 0.001,
        b1: Float64 = 0.9,
        b2: Float64 = 0.999,
        eps: Float64 = 1e-8,
        weight_decay: Float64 = 0.0,
    ) raises TensorError:
        """Turns on gradients for `params` and allocates moment buffers.

        Args:
            params: The tensors to train.
            lr: The learning rate (defaults to 0.001).
            b1: The decay of the gradient mean (defaults to 0.9).
            b2: The decay of the squared-gradient mean (defaults to 0.999).
            eps: Added to the denominator for stability (defaults to 1e-8).
            weight_decay: The decoupled weight decay coefficient (defaults to
                0).

        Raises:
            TensorError: If the GPU has no memory for the moment buffers.
        """
        self.params = _trainable(params)
        self.buffers = _buffers(params)
        self.lr = lr
        self.b1 = b1
        self.b2 = b2
        self.eps = eps
        self.weight_decay = weight_decay
        # Beside the parameters: every operand must be on one device.
        var one = Tensor.full([], 1.0)
        if len(self.params) > 0:
            one = one.to(self.params[0].device())
        self.b1_t = one.contiguous().realize()
        self.b2_t = one.contiguous().realize()
        self.m = List[Tensor]()
        self.v = List[Tensor]()
        for p in self.params:
            self.m.append(p.zeros_like().contiguous().realize())
            self.v.append(p.zeros_like().contiguous().realize())

    def zero_grad(self):
        """Discards every parameter's gradient."""
        for p in self.params:
            p.zero_grad()

    def step(mut self) raises TensorError:
        """Updates the parameters from their gradients and realizes them.

        Parameters without a gradient stay as they are.

        Raises:
            TensorError: If a value cannot be computed (see `Tensor.realize()`),
                or a parameter is on another device than the optimizer's state
                for it.
        """
        self.step(List[Tensor]())

    def step(mut self, also: List[Tensor]) raises TensorError:
        """Updates the parameters from their gradients and realizes them, with
        other tensors.

        Parameters without a gradient stay as they are.

        Args:
            also: Tensors to compute in the same schedule (the loss, typically).

        Raises:
            TensorError: If a value cannot be computed (see `Tensor.realize()`),
                or a parameter is on another device than the optimizer's state
                for it.
        """
        _ = self.b1_t.assign(self.b1_t * self.b1)
        _ = self.b2_t.assign(self.b2_t * self.b2)
        var out = also.copy()
        out.append(self.b1_t)
        out.append(self.b2_t)
        for b in self.buffers:
            out.append(b)
        for i in range(len(self.params)):
            var t = self.params[i]
            if not t.has_grad():
                continue
            var g = t.grad()
            _ = self.m[i].assign(self.m[i] * self.b1 + g * (1.0 - self.b1))
            _ = self.v[i].assign(
                self.v[i] * self.b2 + (g * g) * (1.0 - self.b2)
            )
            var m_hat = self.m[i] / (1.0 - self.b1_t)
            var v_hat = self.v[i] / (1.0 - self.b2_t)
            var up = m_hat / (v_hat.sqrt() + self.eps)
            if self.weight_decay != 0.0:
                up = up + t.detach() * self.weight_decay
            _ = t.assign(t.detach() - up * self.lr)
            out.append(self.m[i])
            out.append(self.v[i])
            out.append(t)
        Tensor.realize_all(out)


def AdamW(
    params: List[Tensor],
    lr: Float64 = 0.001,
    b1: Float64 = 0.9,
    b2: Float64 = 0.999,
    eps: Float64 = 1e-8,
    weight_decay: Float64 = 0.01,
) raises TensorError -> Adam:
    """Creates an `Adam` whose weight decay is on by default.

    Args:
        params: The tensors to train.
        lr: The learning rate (defaults to 0.001).
        b1: The decay of the gradient mean (defaults to 0.9).
        b2: The decay of the squared-gradient mean (defaults to 0.999).
        eps: Added to the denominator for stability (defaults to 1e-8).
        weight_decay: The decoupled weight decay coefficient (defaults to 0.01).

    Returns:
        The optimizer.

    Raises:
        TensorError: If the GPU has no memory for the moment buffers.
    """
    return Adam(params, lr, b1, b2, eps, weight_decay)
