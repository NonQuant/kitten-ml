from collections.abc import Iterable

from kittenlearn._core import Tensor, adam_step
from kittenlearn.optim.optimizer import Optimizer, zeros_like
from kittenlearn.utils.validation import check_number


class Adam(Optimizer):
    """Adam, as in PyTorch.

    Parameters
    ----------
    params : iterable of Tensor
        Usually ``module.parameters()``.
    lr : float, default=1e-3
        Learning rate.
    betas : tuple of float, default=(0.9, 0.999)
        Decay rates of the gradient and squared-gradient averages, in [0, 1).
    eps : float, default=1e-8
    weight_decay : float, default=0.0
        L2 penalty, added to each gradient as ``weight_decay * param``.
    """

    def __init__(
        self,
        params: Iterable[Tensor],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        if len(betas) != 2:
            raise ValueError(f"betas must be a pair, got {betas!r}")
        for beta in betas:
            check_number("betas", beta, minimum=0)
            if beta >= 1:
                raise ValueError(f"betas must be below 1, got {betas!r}")
        check_number("eps", eps, positive=True)
        super().__init__(params, lr, weight_decay)
        self.betas = tuple(betas)
        self.eps = eps

    def _update(self, index: int, param: Tensor) -> None:
        if index not in self._state:
            self._state[index] = [zeros_like(param), zeros_like(param), 0]
        state = self._state[index]
        state[2] += 1
        adam_step(param, *state, self.lr, *self.betas, self.eps, self.weight_decay)
