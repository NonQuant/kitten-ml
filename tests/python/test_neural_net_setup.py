import numpy as np
import pytest

from kittenlearn import Dataset, nn, optim
from kittenlearn.datasets import make_blobs, make_regression
from kittenlearn.exceptions import (
    DataError,
    NaNError,
    NaNNotSupportedError,
    NotFittedError,
    ShapeError,
    TaskMismatchError,
)
from kittenlearn.neural_network import NeuralNet

DS = make_blobs(60, centers=3, n_features=4, seed=0).split(seed=0)


def fit(net, data=DS, **options):
    return net.fit(data, epochs=1, **options)


def test_parameters_are_stored_unchanged():
    module = nn.mlp([4])
    net = NeuralNet(module, lr=0.1, seed=3)
    assert net.get_params() == {
        "module": module,
        "optimizer": "adam",
        "lr": 0.1,
        "loss": None,
        "weight_decay": 0.0,
        "seed": 3,
    }


def test_clone_keeps_an_optimizer_on_the_parameters_of_its_module():
    module = nn.Linear(4, 3)
    net = NeuralNet(module, optimizer=optim.SGD(module.parameters(), lr=0.1))
    clone = net.clone()
    assert clone.module is not module
    assert clone.optimizer.params[0] is clone.module.weight


def test_fit_leaves_the_module_and_optimizer_passed_in_alone():
    module = nn.Linear(4, 3, seed=0)
    net = NeuralNet(module, optimizer=optim.SGD(module.parameters(), lr=0.1))
    fit(net)
    assert net.module is module and net.module_ is not module
    assert all(parameter.grad is None for parameter in module.parameters())


@pytest.mark.parametrize(
    "data, kind",
    [(DS, "classifier"), (make_regression(40, seed=0), "regressor")],
)
def test_the_task_of_the_data_decides_the_kind(data, kind):
    net = fit(NeuralNet(nn.mlp([4])), data)
    assert net._estimator_type == kind


def test_arrays_get_the_task_a_dataset_would_infer():
    X = np.random.default_rng(0).normal(size=(30, 2))
    net = NeuralNet(nn.mlp([4])).fit(X, np.arange(30) % 3, epochs=1)
    assert list(net.classes_) == [0, 1, 2]
    with pytest.raises(TaskMismatchError, match="pass task="):
        NeuralNet(nn.mlp([4])).fit(X, np.arange(30) % 3 + 0.5, epochs=1)


@pytest.mark.parametrize(
    "module, message",
    [
        (nn.Linear(5, 3), r"4 features: Linear\(5, 3\) takes 5 columns, got 4"),
        (nn.Linear(4, 2), r"shape \(2, 2\).*needs \(2, 3\)"),
    ],
)
def test_a_module_of_the_wrong_width_raises_naming_both_numbers(module, message):
    with pytest.raises(ShapeError, match=message):
        fit(NeuralNet(module))


@pytest.mark.parametrize(
    "arguments, error, message",
    [
        ({"module": "mlp"}, TypeError, "nn.Module or nn.mlp"),
        ({"module": nn.ReLU()}, ValueError, "no parameters to train"),
        ({"optimizer": "rmsprop"}, ValueError, "optimizer must be one of"),
        ({"loss": "mse"}, TypeError, "loss must be"),
        ({"loss": nn.MSELoss()}, TaskMismatchError, "does not apply"),
        ({"lr": -1.0}, ValueError, "lr"),
        ({"seed": -1}, ValueError, "seed"),
    ],
)
def test_invalid_configuration_is_refused_at_fit(arguments, error, message):
    with pytest.raises(error, match=message):
        fit(NeuralNet(**{"module": nn.mlp([4])} | arguments))


def test_an_optimizer_has_to_hold_the_parameters_of_the_module():
    module, other = nn.Linear(4, 3), nn.Linear(4, 3)
    stray = optim.Adam(other.parameters())
    with pytest.raises(ValueError, match="does not hold the module's parameters"):
        fit(NeuralNet(module, optimizer=stray))
    with pytest.raises(ValueError, match="nn.mlp creates its layers at fit"):
        fit(NeuralNet(nn.mlp([4]), optimizer=stray))


@pytest.mark.parametrize("arguments", [{"lr": 0.5}, {"weight_decay": 0.1}])
def test_lr_and_weight_decay_are_not_silently_ignored(arguments):
    module = nn.Linear(4, 3)
    net = NeuralNet(module, optimizer=optim.Adam(module.parameters()), **arguments)
    with pytest.raises(ValueError, match="set them on your optimizer"):
        fit(net)


@pytest.mark.parametrize("options", [{"epochs": 0}, {"epochs": 1, "batch_size": 0}])
def test_epochs_and_batch_size_must_be_positive(options):
    with pytest.raises(ValueError, match=list(options)[-1]):
        NeuralNet(nn.mlp([4])).fit(DS, **options)


def test_epochs_has_no_default():
    with pytest.raises(TypeError, match="epochs"):
        NeuralNet(nn.mlp([4])).fit(DS)


def test_missing_values_are_refused_even_when_the_dataset_allows_them():
    X = np.random.default_rng(0).normal(size=(30, 2))
    X[::3, 0] = np.nan
    y = np.arange(30) % 2
    with pytest.raises(NaNError, match="SimpleImputer"):
        fit(NeuralNet(nn.mlp([4])), Dataset(X, y))
    with pytest.raises(NaNNotSupportedError, match="NeuralNet cannot handle"):
        fit(NeuralNet(nn.mlp([4])), Dataset(X, y, allow_nan=True))


def test_an_unsupervised_dataset_is_refused():
    with pytest.raises(TaskMismatchError, match="give the Dataset a y"):
        fit(NeuralNet(nn.mlp([4])), Dataset(np.ones((4, 2))))


def test_arrays_without_a_target_are_refused():
    with pytest.raises(DataError, match="needs y"):
        NeuralNet(nn.mlp([4])).fit(np.ones((4, 2)), epochs=1)


def test_a_failed_fit_keeps_the_earlier_one():
    net = fit(NeuralNet(nn.mlp([4])))
    trained = net.module_
    with pytest.raises(NaNError):
        fit(net, Dataset(np.full((6, 4), np.nan), [0, 1] * 3))
    assert net.module_ is trained and net.n_features_in_ == 4


def test_a_net_whose_first_fit_failed_is_not_fitted():
    net = NeuralNet(nn.Linear(9, 3))
    with pytest.raises(ShapeError):
        fit(net)
    with pytest.raises(NotFittedError):
        net.evaluate(DS.val)


def test_refitting_on_a_regression_task_drops_the_classes():
    net = fit(NeuralNet(nn.mlp([4])))
    fit(net, make_regression(40, n_features=4, seed=0))
    assert net._estimator_type == "regressor" and not hasattr(net, "classes_")
