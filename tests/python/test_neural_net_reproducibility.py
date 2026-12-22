import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import Dataset, nn
from kittenlearn.datasets import make_moons
from kittenlearn.neural_network import NeuralNet

X = make_moons(120, noise=0.2, seed=0).train.X.copy()
Y = make_moons(120, noise=0.2, seed=0).train.y.copy()


class TorchLike:
    """Stands in for a torch tensor, so torch is not needed to run the test."""

    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


def as_float64(array):
    return array.astype(np.float64)


def trained(X, y, module=None, **options):
    ds = Dataset(X, y).split(seed=1)
    net = NeuralNet(module or nn.mlp([8]), **options)
    return net.fit(ds, epochs=4, batch_size=16, verbose=0), ds


def assert_identical(first, second):
    assert dict(first.history_) == dict(second.history_)
    state = second.module_.state_dict()
    for name, values in first.module_.state_dict().items():
        np.testing.assert_array_equal(values, state[name])


@pytest.mark.guard("G11")
@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_the_same_seed_gives_identical_weights_and_history(optimizer):
    first, _ = trained(X, Y, optimizer=optimizer, seed=5)
    second, _ = trained(X, Y, optimizer=optimizer, seed=5)
    assert_identical(first, second)


@pytest.mark.guard("G11")
def test_another_seed_gives_other_weights():
    first, _ = trained(X, Y, seed=5)
    second, _ = trained(X, Y, seed=6)
    assert dict(first.history_) != dict(second.history_)


@pytest.mark.guard("G11")
def test_fitting_the_same_net_twice_gives_the_same_result():
    kl.manual_seed(0)
    net, ds = trained(X, Y, module=nn.Linear(2, 2))
    history, weights = dict(net.history_), net.module_.weight.numpy()
    net.fit(ds, epochs=4, batch_size=16, verbose=0)
    assert dict(net.history_) == history
    np.testing.assert_array_equal(net.module_.weight.numpy(), weights)


@pytest.mark.guard("G11")
@pytest.mark.parametrize(
    "convert",
    [as_float64, np.ndarray.tolist, TorchLike],
    ids=["float64", "list", "torch"],
)
def test_other_input_types_give_identical_results(convert):
    reference, ds = trained(X, Y)
    other, _ = trained(convert(X), Y if convert is as_float64 else convert(Y))
    assert_identical(reference, other)
    np.testing.assert_array_equal(
        other.predict_proba(convert(ds.test.X.copy())),
        reference.predict_proba(ds.test),
    )
