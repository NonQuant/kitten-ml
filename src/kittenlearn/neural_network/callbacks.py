from collections.abc import Iterable, Mapping
from typing import Any


class Callback:
    """Hooks that ``NeuralNet.fit`` calls while training; override any of them."""

    def on_train_begin(self, net: Any, names: tuple[str, ...]) -> None:
        """Called before the first epoch with the names of the values to come."""

    def on_epoch_end(
        self, net: Any, epoch: int, logs: Mapping[str, float]
    ) -> bool | None:
        """Called after each epoch, counted from 0; return True to stop training."""

    def on_train_end(self, net: Any) -> None:
        """Called after the last epoch, unless training failed."""


class CallbackList(Callback):
    """Calls several callbacks in order, stopping if any of them asks to."""

    def __init__(self, callbacks: Iterable[Callback]) -> None:
        self.callbacks = tuple(callbacks)
        for callback in self.callbacks:
            if not isinstance(callback, Callback):
                raise TypeError(
                    "callbacks must be Callback instances, got "
                    f"{type(callback).__name__}"
                )

    def on_train_begin(self, net: Any, names: tuple[str, ...]) -> None:
        for callback in self.callbacks:
            callback.on_train_begin(net, names)

    def on_epoch_end(self, net: Any, epoch: int, logs: Mapping[str, float]) -> bool:
        stops = [callback.on_epoch_end(net, epoch, logs) for callback in self.callbacks]
        return any(stops)

    def on_train_end(self, net: Any) -> None:
        for callback in self.callbacks:
            callback.on_train_end(net)
