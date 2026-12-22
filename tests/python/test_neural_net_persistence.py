import json
import zipfile

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn, optim
from kittenlearn.datasets import make_blobs, make_regression
from kittenlearn.exceptions import (
    DataError,
    DataLeakageError,
    NotFittedError,
    ShapeError,
)
from kittenlearn.neural_network import NeuralNet
from kittenlearn.preprocessing import StandardScaler

DS = (
    make_blobs(90, centers=3, n_features=4, seed=0)
    .split(seed=0)
    .preprocess(StandardScaler())
)


class Residual(nn.Module):
    def __init__(self, width=8):
        self.inner = nn.Linear(4, width)
        self.outer = nn.Linear(width, 3)
        self.scale = nn.Parameter([1.0])

    def forward(self, x):
        return self.outer(self.inner(x).relu()) * self.scale


def fitted(module, data=DS, **options):
    return NeuralNet(module, **options).fit(data, epochs=3, verbose=0)


def round_trip(net, path, **options):
    net.save(path / "net.kl")
    return kl.load(path / "net.kl", **options)


def assert_same_predictions(loaded, net, data=DS):
    np.testing.assert_array_equal(loaded.predict(data.test), net.predict(data.test))
    np.testing.assert_array_equal(
        loaded.predict_proba(data.test), net.predict_proba(data.test)
    )


@pytest.mark.guard("G14")
@pytest.mark.parametrize(
    "module",
    [
        nn.mlp([8, 4], activation="tanh"),
        nn.Linear(4, 3, seed=1),
        nn.Sequential(
            nn.Linear(4, 6, seed=1),
            nn.Sigmoid(),
            nn.Sequential(nn.ReLU(), nn.Linear(6, 3, seed=2)),
        ),
    ],
    ids=["mlp", "linear", "nested"],
)
def test_built_in_layers_load_and_predict_bit_identically(module, tmp_path):
    net = fitted(module)
    loaded = round_trip(net, tmp_path)
    assert_same_predictions(loaded, net)
    np.testing.assert_array_equal(loaded.predict(DS.val.X), net.predict(DS.val.X))


@pytest.mark.guard("G14")
def test_a_custom_module_loads_into_an_instance_of_it(tmp_path):
    net = fitted(Residual())
    template = Residual()
    loaded = round_trip(net, tmp_path, module=template)
    assert_same_predictions(loaded, net)
    assert loaded.module is template and loaded.module_ is not template


def test_a_custom_module_needs_the_module_argument(tmp_path):
    net = fitted(Residual())
    with pytest.raises(DataError, match=r"load\(path, module=Residual\(...\)\)"):
        round_trip(net, tmp_path)


def test_a_module_that_does_not_match_the_weights_is_refused(tmp_path):
    net = fitted(Residual())
    with pytest.raises(ShapeError, match="inner.weight"):
        round_trip(net, tmp_path, module=Residual(width=5))


def test_module_is_refused_for_other_models(tmp_path):
    scaler = StandardScaler().fit(DS.train)
    scaler.save(tmp_path / "scaler.kl")
    with pytest.raises(ValueError, match="holds a StandardScaler"):
        kl.load(tmp_path / "scaler.kl", module=nn.Linear(1, 1))


def test_shared_weights_are_treated_as_a_custom_module(tmp_path):
    shared = nn.Linear(4, 4, seed=0)
    module = nn.Sequential(shared, nn.ReLU(), shared, nn.Linear(4, 3, seed=1))
    net = fitted(module)
    with pytest.raises(DataError, match="custom Sequential"):
        round_trip(net, tmp_path)
    assert_same_predictions(kl.load(tmp_path / "net.kl", module=module), net)


def test_history_classes_and_guards_are_kept(tmp_path):
    net = fitted(nn.mlp([4]))
    loaded = round_trip(net, tmp_path)
    assert dict(loaded.history_) == dict(net.history_)
    np.testing.assert_array_equal(loaded.classes_, net.classes_)
    assert loaded.preprocessing_[0].n_features_in_ == 4
    with pytest.raises(DataLeakageError):
        loaded.evaluate(DS.train)


def test_settings_come_back_so_that_a_refit_gives_the_same_weights(tmp_path):
    module = nn.Linear(4, 3, seed=0)
    net = fitted(
        module,
        optimizer=optim.Adam(module.parameters(), lr=0.05, betas=(0.8, 0.9)),
        loss=nn.BCEWithLogitsLoss(),
        seed=4,
    )
    loaded = round_trip(net, tmp_path)
    assert loaded.optimizer.options() == net.optimizer.options()
    assert loaded.optimizer.params[0] is loaded.module.weight
    assert isinstance(loaded.loss, nn.BCEWithLogitsLoss)
    assert_same_predictions(loaded.clone().fit(DS, epochs=3, verbose=0), net)


def test_a_regressor_round_trips(tmp_path):
    data = make_regression(60, n_features=3, seed=0).split(seed=0)
    net = fitted(nn.mlp([4]), data, optimizer="sgd", lr=0.01)
    loaded = round_trip(net, tmp_path)
    np.testing.assert_array_equal(loaded.predict(data.test), net.predict(data.test))


def test_loading_does_not_advance_the_seed_sequence(tmp_path):
    round_trip(fitted(nn.Linear(4, 3, seed=0)), tmp_path)
    kl.manual_seed(0)
    kl.load(tmp_path / "net.kl")
    np.testing.assert_array_equal(
        nn.Linear(2, 2).weight.numpy(), nn.Linear(2, 2, seed=0).weight.numpy()
    )


def test_meta_records_the_architecture(tmp_path):
    fitted(nn.mlp([4])).save(tmp_path / "net.kl")
    with zipfile.ZipFile(tmp_path / "net.kl") as archive:
        meta = json.loads(archive.read("meta.json"))
    attributes = meta["estimator"]["attributes"]["dict"]
    layers = attributes["module_"]["dict"]["layers"]["dict"]
    assert layers["layer"] == {"value": "Sequential"}


def test_saving_an_unfitted_net_raises(tmp_path):
    with pytest.raises(NotFittedError):
        NeuralNet(nn.mlp([4])).save(tmp_path / "net.kl")


def test_a_file_cannot_name_another_callable_as_the_loss(tmp_path):
    fitted(nn.mlp([4]), loss=nn.CrossEntropyLoss()).save(tmp_path / "net.kl")
    with zipfile.ZipFile(tmp_path / "net.kl") as archive:
        meta = json.loads(archive.read("meta.json"))
        arrays = archive.read("arrays.npz")
    meta["estimator"]["params"]["dict"]["loss"] = {"value": "manual_seed"}
    with zipfile.ZipFile(tmp_path / "evil.kl", "w") as archive:
        archive.writestr("meta.json", json.dumps(meta))
        archive.writestr("arrays.npz", arrays)
    with pytest.raises(KeyError, match="manual_seed"):
        kl.load(tmp_path / "evil.kl")
