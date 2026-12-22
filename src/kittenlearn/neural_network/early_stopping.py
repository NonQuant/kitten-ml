from collections.abc import Mapping
from typing import Any

from kittenlearn.exceptions import SplitError
from kittenlearn.neural_network.callbacks import Callback
from kittenlearn.utils.validation import check_number

HIGHER_IS_BETTER = ("accuracy", "precision", "recall", "f1", "roc_auc", "r2")


class EarlyStopping(Callback):
    """Stop when a value stops improving, and restore the best weights.

    It needs a validation split.

    Parameters
    ----------
    patience : int, default=10
        Epochs without improvement before training stops.
    min_delta : float, default=0.0
        Smallest change that counts as an improvement.
    monitor : str, default="val_loss"
        Name in ``history_``. Scores such as ``val_accuracy`` must rise,
        losses and errors must fall.

    Attributes
    ----------
    best_epoch : int or None
        Epoch, counted from 0, whose weights were kept.
    """

    def __init__(
        self, patience: int = 10, min_delta: float = 0.0, monitor: str = "val_loss"
    ) -> None:
        check_number("patience", patience, integer=True, positive=True)
        check_number("min_delta", min_delta, minimum=0)
        self.patience = patience
        self.min_delta = min_delta
        self.monitor = monitor
        self.best_epoch: int | None = None

    def on_train_begin(self, net: Any, names: tuple[str, ...]) -> None:
        if not any(name.startswith("val_") for name in names):
            raise SplitError(
                "EarlyStopping needs a validation split; pass a Dataset split with "
                "val > 0, such as ds.split(val=0.1)"
            )
        if self.monitor not in names:
            raise ValueError(
                f"monitor must be one of {list(names)}, got {self.monitor!r}"
            )
        self.best_epoch = None
        self._sign = 1 if self.monitor.removeprefix("val_") in HIGHER_IS_BETTER else -1
        self._best = float("-inf")
        self._weights = None
        self._waited = 0

    def on_epoch_end(self, net: Any, epoch: int, logs: Mapping[str, float]) -> bool:
        score = self._sign * logs[self.monitor]
        if score > self._best + self.min_delta:
            self._best, self.best_epoch = score, epoch
            self._weights = net.module_.state_dict()
            self._waited = 0
        else:
            self._waited += 1
        return self._waited >= self.patience

    def on_train_end(self, net: Any) -> None:
        if self._weights is not None:
            net.module_.load_state_dict(self._weights)
