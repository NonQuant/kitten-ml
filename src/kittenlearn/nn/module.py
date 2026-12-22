from collections.abc import Iterator

import numpy as np
from numpy.typing import ArrayLike

from kittenlearn._core import Tensor
from kittenlearn.utils.validation import check_array


class Parameter(Tensor):
    """A tensor that a module trains; it always records gradients.

    Parameters
    ----------
    data : array-like
        Initial values, copied and converted to float32.
    """

    def __init__(self, data: ArrayLike) -> None:
        super().__init__(np.asarray(data, dtype=np.float32), requires_grad=True)


class Module:
    """Base class of layers and networks.

    Assign ``Parameter`` and ``Module`` objects to attributes and define
    ``forward``. ``parameters`` finds them in the order they were assigned;
    objects kept inside a list or dict are not found, so use ``Sequential``.
    """

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} must define forward")

    def __call__(self, x: Tensor | ArrayLike) -> Tensor:
        """Run ``forward`` on a Tensor or a 2-D array."""
        if not isinstance(x, Tensor):
            x = Tensor(check_array(x, name="x"))
        return self.forward(x)

    def parameters(self) -> list[Parameter]:
        return [parameter for _, parameter in self.named_parameters()]

    def named_parameters(self) -> list[tuple[str, Parameter]]:
        """Return ``(name, parameter)`` pairs, listing a shared parameter once."""
        unique: dict[int, tuple[str, Parameter]] = {}
        for name, parameter in self._walk_parameters(""):
            unique.setdefault(id(parameter), (name, parameter))
        return list(unique.values())

    def _walk_parameters(self, prefix: str) -> Iterator[tuple[str, Parameter]]:
        for name, value in vars(self).items():
            if isinstance(value, Parameter):
                yield prefix + name, value
            elif isinstance(value, Module):
                yield from value._walk_parameters(f"{prefix}{name}.")

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"
