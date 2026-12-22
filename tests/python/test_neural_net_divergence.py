import numpy as np
import pytest

from kittenlearn import nn
from kittenlearn.datasets import make_blobs, make_regression
from kittenlearn.exceptions import DivergenceError, NotFittedError
from kittenlearn.neural_network import NeuralNet


class BreaksInEval(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(2, 2, seed=0)

    def forward(self, x):
        out = self.layer(x)
        return out if self.training else out * float("inf")


@pytest.mark.guard("G12")
@pytest.mark.parametrize(
    "data, lr, what",
    [
        (make_regression(100, n_features=3, seed=0), 1e30, "an output"),
        (make_blobs(100, centers=3, seed=0), 1e39, "a weight"),
    ],
    ids=["regression", "classification"],
)
def test_an_exploding_learning_rate_raises_naming_epoch_and_batch(data, lr, what):
    net = NeuralNet(nn.mlp([8]), optimizer="sgd", lr=lr)
    message = f"diverged at epoch 1, batch [12]: {what} became NaN or infinite"
    with pytest.raises(DivergenceError, match=message):
        net.fit(data, epochs=5, verbose=0)
    with pytest.raises(NotFittedError):
        net.evaluate(data.train)


@pytest.mark.guard("G12")
def test_a_non_finite_output_in_a_batch_is_caught():
    X = np.full((8, 2), 3e38, dtype=np.float32)
    net = NeuralNet(nn.Linear(2, 2, seed=0))
    with pytest.raises(DivergenceError, match="epoch 1, batch 1: an output"):
        net.fit(X, np.arange(8) % 2, epochs=1, verbose=0)


@pytest.mark.guard("G12")
def test_a_non_finite_validation_output_is_caught():
    data = make_blobs(60, centers=2, seed=0).split(seed=0)
    with pytest.raises(DivergenceError, match="epoch 1, on the val split"):
        NeuralNet(BreaksInEval()).fit(data, epochs=3, verbose=0)
