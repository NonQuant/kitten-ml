from collections.abc import Iterable
from typing import Any

import numpy as np

from kittenlearn._core import Tensor, has_grad
from kittenlearn.utils.validation import check_number


class Optimizer:
    """Base class of the optimizers, which update parameters in place."""

    def __init__(
        self, params: Iterable[Tensor], lr: float, weight_decay: float
    ) -> None:
        params = list(params)
        if not params:
            raise ValueError("params is empty; pass module.parameters()")
        for param in params:
            if not (isinstance(param, Tensor) and param.requires_grad):
                raise TypeError(
                    "params must be tensors that require gradients, such as "
                    f"module.parameters(), got {param!r}"
                )
        if len({id(param) for param in params}) != len(params):
            raise ValueError("params holds the same parameter twice")
        check_number("lr", lr, positive=True)
        check_number("weight_decay", weight_decay, minimum=0)
        self.params = params
        self.lr = lr
        self.weight_decay = weight_decay
        self._state: dict[int, Any] = {}

    def options(self) -> dict[str, Any]:
        """Return the settings, such as ``lr``, without the parameters."""
        return {
            name: value
            for name, value in vars(self).items()
            if name not in ("params", "_state")
        }

    def zero_grad(self) -> None:
        for param in self.params:
            param.zero_grad()

    def step(self) -> None:
        """Update every parameter that has a gradient."""
        for index, param in enumerate(self.params):
            if has_grad(param):
                self._update(index, param)

    def _update(self, index: int, param: Tensor) -> None:
        raise NotImplementedError


def zeros_like(param: Tensor) -> Tensor:
    return Tensor(np.zeros(param.shape, dtype=np.float32))
