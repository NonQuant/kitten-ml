from collections.abc import Iterable

from kittenlearn._core import Tensor, sgd_step
from kittenlearn.optim.optimizer import Optimizer, zeros_like
from kittenlearn.utils.validation import check_number


class SGD(Optimizer):
    """Stochastic gradient descent with momentum, as in PyTorch.

    Parameters
    ----------
    params : iterable of Tensor
        Usually ``module.parameters()``.
    lr : float
        Learning rate.
    momentum : float, default=0.0
        In [0, 1).
    weight_decay : float, default=0.0
        L2 penalty, added to each gradient as ``weight_decay * param``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float,
        momentum: float = 0.0,
        weight_decay: float = 0.0,
    ) -> None:
        check_number("momentum", momentum, minimum=0)
        if momentum >= 1:
            raise ValueError(f"momentum must be below 1, got {momentum!r}")
        super().__init__(params, lr, weight_decay)
        self.momentum = momentum

    def _update(self, index: int, param: Tensor) -> None:
        if index not in self._state:
            self._state[index] = zeros_like(param)
        sgd_step(param, self._state[index], self.lr, self.momentum, self.weight_decay)
