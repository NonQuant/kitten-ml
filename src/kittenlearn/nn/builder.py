from collections.abc import Sequence
from dataclasses import dataclass

from kittenlearn.nn.layers import Linear, ReLU, Sequential, Sigmoid, Tanh
from kittenlearn.utils.validation import check_number

ACTIVATIONS = {"relu": ReLU, "sigmoid": Sigmoid, "tanh": Tanh}


@dataclass(frozen=True)
class MLPBuilder:
    """A multilayer perceptron whose input and output sizes are not yet known.

    Make one with ``mlp``; ``NeuralNet.fit`` calls ``build`` with the sizes of
    the dataset.
    """

    hidden: tuple[int, ...]
    activation: str

    def build(self, in_features: int, out_features: int, seed: int = 0) -> Sequential:
        """Return the layers, seeding the ``i``-th linear layer with ``seed + i``."""
        widths = [in_features, *self.hidden, out_features]
        layers = []
        for index, (width_in, width_out) in enumerate(zip(widths, widths[1:])):
            if index:
                layers.append(ACTIVATIONS[self.activation]())
            layers.append(Linear(width_in, width_out, seed=(seed + index) % 2**32))
        return Sequential(*layers)


def mlp(hidden: Sequence[int], activation: str = "relu") -> MLPBuilder:
    """Describe a multilayer perceptron for ``NeuralNet``.

    Parameters
    ----------
    hidden : sequence of int
        Width of each hidden layer; empty for a single linear layer.
    activation : {"relu", "sigmoid", "tanh"}, default="relu"
        Applied after every hidden layer.
    """
    for width in hidden:
        check_number("hidden", width, integer=True, positive=True)
    if activation not in ACTIVATIONS:
        raise ValueError(
            f"activation must be one of {list(ACTIVATIONS)}, got {activation!r}"
        )
    return MLPBuilder(tuple(int(width) for width in hidden), activation)
