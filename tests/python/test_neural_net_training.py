import numpy as np
import pytest

from kittenlearn import Dataset, nn
from kittenlearn.datasets import make_blobs, make_regression, make_xor
from kittenlearn.exceptions import SplitError
from kittenlearn.neural_network import Callback, EarlyStopping, NeuralNet


class Watcher(Callback):
    def on_train_begin(self, net, names):
        self.names, self.modes, self.weights = names, [], []

    def on_epoch_end(self, net, epoch, logs):
        self.logged = tuple(logs)
        self.weights.append(net.module_.state_dict()["0.weight"])


class Modes(nn.Module):
    def __init__(self):
        self.layer = nn.Linear(2, 2, seed=0)
        self.seen = []

    def forward(self, x):
        self.seen.append((self.training, x.requires_grad, x.shape[0]))
        return self.layer(x)


def xor():
    return make_xor(200, noise=0.05, seed=1).split(seed=1)


def test_the_loss_falls_on_xor():
    net = NeuralNet(nn.mlp([16]), lr=0.02).fit(xor(), epochs=30, verbose=0)
    assert net.history_["loss"][-1] < 0.3 * net.history_["loss"][0]
    assert net.history_["val_accuracy"][-1] == 1


def test_history_holds_the_validation_metrics_of_the_task():
    watcher = Watcher()
    net = NeuralNet(nn.mlp([4])).fit(xor(), epochs=2, callbacks=[watcher], verbose=0)
    expected = (
        "loss",
        "val_loss",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_roc_auc",
    )
    assert watcher.names == watcher.logged == tuple(net.history_) == expected
    assert net.history_.epochs == 2


def test_regression_reports_error_metrics():
    ds = make_regression(100, n_features=3, seed=0).split(seed=0)
    net = NeuralNet(nn.mlp([8])).fit(ds, epochs=2, verbose=0)
    assert list(net.history_)[1:] == [
        "val_loss",
        "val_mse",
        "val_rmse",
        "val_mae",
        "val_r2",
    ]
    assert net.history_["val_loss"] == pytest.approx(net.history_["val_mse"], rel=1e-4)


@pytest.mark.parametrize(
    "data", [make_blobs(40, centers=2, seed=0), make_blobs(40, seed=0).split(val=0)]
)
def test_without_a_val_split_only_the_training_loss_is_recorded(data):
    net = NeuralNet(nn.mlp([4])).fit(data, epochs=2, verbose=0)
    assert list(net.history_) == ["loss"]
    with pytest.raises(SplitError, match="needs a validation split"):
        net.fit(data, epochs=2, callbacks=[EarlyStopping()])


def test_batches_train_in_train_mode_and_validation_runs_without_gradients():
    X = np.random.default_rng(0).normal(size=(20, 2))
    ds = Dataset(X, np.arange(20) % 2).split(test=0.2, val=0.2, seed=0)
    net = NeuralNet(Modes()).fit(ds, epochs=1, batch_size=5, verbose=0)
    probe, *batches, validation = net.module_.seen
    assert probe == (False, False, 2)
    assert batches == [(True, False, 5), (True, False, 5), (True, False, 2)]
    assert validation == (False, False, 4)
    assert not net.module_.training


def test_the_epoch_seed_orders_the_batches():
    ds = xor()
    first, second, other = (
        NeuralNet(nn.Linear(2, 2, seed=0), optimizer="sgd", lr=0.5, seed=seed)
        .fit(ds, epochs=2, verbose=0)
        .module_.weight.numpy()
        for seed in (3, 3, 4)
    )
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, other)


def test_without_shuffling_the_seed_changes_nothing():
    ds = xor()
    first, second = (
        NeuralNet(nn.Linear(2, 2, seed=0), seed=seed)
        .fit(ds, epochs=2, shuffle=False, verbose=0)
        .module_.weight.numpy()
        for seed in (3, 4)
    )
    np.testing.assert_array_equal(first, second)


def test_early_stopping_ends_training_with_the_best_weights():
    watcher = Watcher()
    stopping = EarlyStopping(patience=2, min_delta=10)
    net = NeuralNet(nn.mlp([4])).fit(
        xor(), epochs=50, callbacks=[watcher, stopping], verbose=0
    )
    assert net.history_.epochs == 3
    np.testing.assert_array_equal(net.module_[0].weight.numpy(), watcher.weights[0])


def test_bce_loss_trains_on_one_hot_targets():
    net = NeuralNet(nn.mlp([16]), loss=nn.BCEWithLogitsLoss(), lr=0.02)
    net.fit(xor(), epochs=30, verbose=0)
    assert net.history_["val_accuracy"][-1] == 1
    assert net.history_["val_roc_auc"][-1] == 1


def test_one_line_is_printed_per_epoch(capsys):
    NeuralNet(nn.mlp([4])).fit(xor(), epochs=2)
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("epoch 2/2  loss=")
    assert "val_loss=" in lines[1] and "val_accuracy=" in lines[1]


def test_verbose_zero_prints_nothing(capsys):
    NeuralNet(nn.mlp([4])).fit(xor(), epochs=1, verbose=0)
    assert not capsys.readouterr().out


def test_callbacks_must_be_callbacks():
    with pytest.raises(TypeError, match="Callback instances"):
        NeuralNet(nn.mlp([4])).fit(xor(), epochs=1, callbacks=[print])
