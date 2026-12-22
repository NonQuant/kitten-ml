from collections.abc import Iterator, Mapping
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from kittenlearn._core import Tensor, assign
from kittenlearn.exceptions import ShapeError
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

    def __deepcopy__(self, memo: dict) -> Self:
        return type(self)(self.numpy())


class Module:
    """Base class of layers and networks.

    Assign ``Parameter`` and ``Module`` objects to attributes and define
    ``forward``. ``parameters`` finds them in the order they were assigned;
    objects kept inside a list or dict are not found, so use ``Sequential``.
    """

    training = True

    def forward(self, x: Tensor) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} must define forward")

    def __call__(self, x: Tensor | ArrayLike) -> Tensor:
        """Run ``forward`` on a Tensor or a 2-D array."""
        if not isinstance(x, Tensor):
            x = Tensor(check_array(x, name="x"))
        return self.forward(x)

    def train(self, mode: bool = True) -> Self:
        """Set ``training`` on this module and every submodule."""
        self.training = mode
        for value in vars(self).values():
            if isinstance(value, Module):
                value.train(mode)
        return self

    def eval(self) -> Self:
        return self.train(False)

    def zero_grad(self) -> None:
        for parameter in self.parameters():
            parameter.zero_grad()

    def state_dict(self) -> dict[str, np.ndarray]:
        """Return a copy of every parameter's values under its name."""
        return {name: value.numpy() for name, value in self.named_parameters()}

    def load_state_dict(self, state: Mapping[str, ArrayLike]) -> None:
        """Copy the values of a ``state_dict`` into the parameters.

        Raises
        ------
        ShapeError
            If the names or shapes differ; no parameter is changed then.
        """
        parameters = dict(self.named_parameters())
        missing = sorted(parameters.keys() - state.keys())
        unexpected = sorted(state.keys() - parameters.keys())
        if missing or unexpected:
            raise ShapeError(
                f"state does not match {type(self).__name__}: missing {missing}, "
                f"unexpected {unexpected}"
            )
        values = {
            name: np.asarray(state[name], dtype=np.float32, order="C")
            for name in parameters
        }
        for name, value in values.items():
            if value.shape != parameters[name].shape:
                raise ShapeError(
                    f"parameter {name!r} has shape {parameters[name].shape}, but the "
                    f"state holds shape {value.shape}"
                )
        for name, value in values.items():
            assign(parameters[name], value)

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
