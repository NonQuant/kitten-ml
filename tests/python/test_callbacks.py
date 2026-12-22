import pytest

from kittenlearn.neural_network import Callback, History
from kittenlearn.neural_network.callbacks import CallbackList


class Recorder(Callback):
    def __init__(self, stop_at=None):
        self.stop_at = stop_at
        self.calls = []

    def on_train_begin(self, net, names):
        self.calls.append(("begin", names))

    def on_epoch_end(self, net, epoch, logs):
        self.calls.append(("epoch", epoch, dict(logs)))
        return epoch == self.stop_at

    def on_train_end(self, net):
        self.calls.append(("end",))


def test_every_hook_reaches_every_callback():
    first, second = Recorder(), Recorder()
    callbacks = CallbackList([first, second])
    callbacks.on_train_begin(None, ("loss",))
    assert not callbacks.on_epoch_end(None, 0, {"loss": 1.0})
    callbacks.on_train_end(None)
    assert first.calls == second.calls
    assert first.calls == [
        ("begin", ("loss",)),
        ("epoch", 0, {"loss": 1.0}),
        ("end",),
    ]


def test_one_callback_asking_to_stop_is_enough_and_the_rest_still_run():
    stopper, recorder = Recorder(stop_at=0), Recorder()
    assert CallbackList([stopper, recorder]).on_epoch_end(None, 0, {})
    assert recorder.calls


def test_the_base_callback_never_stops_training():
    assert not CallbackList([Callback()]).on_epoch_end(None, 0, {})


def test_something_that_is_not_a_callback_is_refused():
    with pytest.raises(TypeError, match="got function"):
        CallbackList([lambda: None])


def test_history_records_one_value_per_epoch_and_name():
    history = History()
    history.append({"loss": 2, "val_loss": 3})
    history.append({"loss": 1, "val_loss": 2})
    assert history["loss"] == [2.0, 1.0]
    assert history.epochs == 2
    assert dict(history) == {"loss": [2.0, 1.0], "val_loss": [3.0, 2.0]}
    assert repr(history) == "History(epochs=2, values=['loss', 'val_loss'])"


def test_editing_a_series_leaves_the_history_unchanged():
    history = History({"loss": [1.0]})
    history["loss"].append(0.0)
    assert history["loss"] == [1.0]


def test_an_epoch_with_other_names_is_refused():
    history = History({"loss": [1.0]})
    with pytest.raises(ValueError, match="an epoch must record"):
        history.append({"val_loss": 1.0})
