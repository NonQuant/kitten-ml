from types import SimpleNamespace

import numpy as np
import pytest

from kittenlearn import nn
from kittenlearn.exceptions import SplitError
from kittenlearn.neural_network import EarlyStopping

NAMES = ("loss", "val_loss", "val_accuracy")


def run(callback, values, name="val_loss"):
    """Feed one value per epoch, writing the epoch number into the weights."""
    net = SimpleNamespace(module_=nn.Linear(1, 1))
    callback.on_train_begin(net, NAMES)
    for epoch, value in enumerate(values):
        net.module_.load_state_dict({"weight": [[epoch]], "bias": [0]})
        if callback.on_epoch_end(net, epoch, {name: value}):
            break
    callback.on_train_end(net)
    return epoch, net.module_.weight.numpy().item()


def test_a_plateau_stops_training_and_restores_the_best_weights():
    callback = EarlyStopping(patience=3)
    last_epoch, weight = run(callback, [3, 2, 2, 2.5, 2, 1, 0])
    assert (last_epoch, weight, callback.best_epoch) == (4, 1, 1)


def test_improvements_smaller_than_min_delta_do_not_count():
    last_epoch, weight = run(EarlyStopping(patience=2, min_delta=0.5), [3, 2.8, 2.6, 0])
    assert (last_epoch, weight) == (2, 0)


def test_scores_must_rise():
    callback = EarlyStopping(patience=2, monitor="val_accuracy")
    last_epoch, weight = run(callback, [0.5, 0.9, 0.8, 0.7, 1.0], "val_accuracy")
    assert (last_epoch, weight) == (3, 1)


def test_without_a_plateau_the_best_weights_are_still_restored():
    last_epoch, weight = run(EarlyStopping(patience=5), [2, 1, 3])
    assert (last_epoch, weight) == (2, 1)


def test_the_callback_can_be_used_again():
    callback = EarlyStopping(patience=1)
    run(callback, [1, 2])
    assert run(callback, [5, 4, 3])[1] == 2


def test_weights_are_kept_when_no_value_is_a_number():
    last_epoch, weight = run(EarlyStopping(patience=2), [np.nan, np.nan, 1])
    assert (last_epoch, weight) == (1, 1)


def test_no_validation_split_raises_before_training():
    with pytest.raises(SplitError, match="needs a validation split"):
        EarlyStopping().on_train_begin(None, ("loss",))


def test_an_unknown_monitor_name_is_refused():
    with pytest.raises(ValueError, match="monitor must be one of"):
        EarlyStopping(monitor="val_los").on_train_begin(None, NAMES)


@pytest.mark.parametrize("arguments", [{"patience": 0}, {"min_delta": -1}])
def test_invalid_arguments_are_refused(arguments):
    with pytest.raises(ValueError, match=next(iter(arguments))):
        EarlyStopping(**arguments)
