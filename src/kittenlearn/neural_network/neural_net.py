import copy
from collections.abc import Iterable
from typing import Any, Self

import numpy as np

from kittenlearn import nn, optim
from kittenlearn._core import Tensor, all_finite, no_grad
from kittenlearn.base import DEFAULT_METRICS, Model, TrainingData, _Outputs, _scorer
from kittenlearn.datasets import Dataset, Split
from kittenlearn.exceptions import DivergenceError, ShapeError, TaskMismatchError
from kittenlearn.metrics import accuracy_score, r2_score
from kittenlearn.neural_network.callbacks import Callback, CallbackList
from kittenlearn.neural_network.history import History
from kittenlearn.nn.architecture import describe, rebuild
from kittenlearn.nn.seed import check_seed
from kittenlearn.utils.validation import check_is_fitted, check_number

OPTIMIZERS = {"adam": optim.Adam, "sgd": optim.SGD}
LOSSES = {
    loss.__name__: loss
    for loss in (nn.MSELoss, nn.CrossEntropyLoss, nn.BCEWithLogitsLoss)
}
# Saved files name classes; only these are ever built from a name.
OPTIMIZER_CLASSES = {optimizer.__name__: optimizer for optimizer in OPTIMIZERS.values()}
DEFAULT_LR = 1e-3
PROGRESS = ("loss", "val_loss", "val_accuracy", "val_r2")


class NeuralNet(Model):
    """Train a network on a Dataset with the interface of the other models.

    It is a classifier or a regressor according to the task of the data it is
    fitted on. ``fit`` trains a copy of ``module``, starting from its current
    weights, and keeps it as ``module_``; the objects passed in are not changed.

    Parameters
    ----------
    module : nn.Module or nn.mlp(...)
        Takes ``(n_rows, n_features)`` and returns ``(n_rows, n_outputs)``: one
        output per class, or one for regression. ``nn.mlp`` gets both sizes
        from the data.
    optimizer : {"adam", "sgd"} or optim.Optimizer, default="adam"
        An instance must hold the parameters of ``module``.
    lr : float, default=1e-3
        Learning rate, for ``"adam"`` and ``"sgd"``.
    loss : nn.MSELoss, nn.CrossEntropyLoss or nn.BCEWithLogitsLoss, default=None
        ``None`` is cross-entropy for classification and mean squared error for
        regression. With ``BCEWithLogitsLoss`` each class output is scored
        against 0 or 1.
    weight_decay : float, default=0.0
        L2 penalty on every parameter, for ``"adam"`` and ``"sgd"``.
    seed : int, default=0
        Seeds the batch order and the weights of an ``nn.mlp``.

    Attributes
    ----------
    module_ : nn.Module
        The trained network.
    history_ : History
        ``loss`` of each epoch and, with a val split, ``val_loss`` and the
        validation metrics such as ``val_accuracy``.
    classes_ : ndarray of shape (n_classes,), for classification
    n_features_in_ : int
    feature_names_in_ : ndarray of str
    """

    _uses_val = True

    def __init__(
        self,
        module: nn.Module | nn.MLPBuilder,
        *,
        optimizer: str | optim.Optimizer = "adam",
        lr: float = DEFAULT_LR,
        loss: nn.loss.Loss | None = None,
        weight_decay: float = 0.0,
        seed: int = 0,
    ) -> None:
        self.module = module
        self.optimizer = optimizer
        self.lr = lr
        self.loss = loss
        self.weight_decay = weight_decay
        self.seed = seed

    def clone(self) -> Self:
        # One deepcopy keeps an optimizer holding the parameters of its module.
        return type(self)(**copy.deepcopy(self.get_params(deep=False)))

    def _saved_state(self) -> tuple[dict[str, Any], dict[str, Any]]:
        params, attributes = super()._saved_state()
        params["module"] = describe(self.module)
        if type(self.optimizer) in OPTIMIZERS.values():
            params["optimizer"] = {
                "class": type(self.optimizer).__name__,
                "options": self.optimizer.options(),
            }
        if self.loss is not None:
            params["loss"] = type(self.loss).__name__
        attributes["module_"] = describe(self.module_)
        attributes["history_"] = dict(self.history_)
        return params, attributes

    @classmethod
    def _from_saved(
        cls,
        params: dict[str, Any],
        attributes: dict[str, Any],
        module: nn.Module | None = None,
    ) -> Self:
        trained = attributes["module_"]
        if module is None:
            params["module"] = rebuild(params["module"])
            network = rebuild(trained)
        else:
            params["module"] = module
            network = copy.deepcopy(module)
            network.load_state_dict(trained["state"])
        attributes["module_"] = network.eval()
        attributes["history_"] = History(attributes["history_"])
        if params["loss"] is not None:
            params["loss"] = LOSSES[params["loss"]]()
        optimizer = params["optimizer"]
        if isinstance(optimizer, dict):
            params["optimizer"] = OPTIMIZER_CLASSES[optimizer["class"]](
                params["module"].parameters(), **optimizer["options"]
            )
        return super()._from_saved(params, attributes)

    def fit(
        self,
        X: Any,
        y: Any = None,
        *,
        epochs: int,
        batch_size: int = 32,
        shuffle: bool = True,
        callbacks: Iterable[Callback] = (),
        verbose: int = 1,
    ) -> Self:
        """Fit on a Dataset, using its val split if it has one, or on ``(X, y)``.

        Parameters
        ----------
        X : Dataset or array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,), default=None
            Needed with an array ``X``; the task is inferred as by ``Dataset``.
        epochs : int
            Passes over the training rows.
        batch_size : int, default=32
        shuffle : bool, default=True
            Visit the rows in a new order each epoch, drawn from ``seed``.
        callbacks : iterable of Callback, default=()
            For example ``EarlyStopping()``.
        verbose : int, default=1
            0 trains silently; otherwise one line is printed per epoch.

        Raises
        ------
        ShapeError
            If the module does not fit the number of features or outputs.
        DivergenceError
            If an output, loss or weight becomes NaN or infinite; lower ``lr``.
        """
        check_number("epochs", epochs, integer=True, positive=True)
        check_number("batch_size", batch_size, integer=True, positive=True)
        check_seed(self.seed)
        callbacks = CallbackList(callbacks)
        dataset = self._as_dataset(X, y)
        before = dict(vars(self))
        try:
            self._train(dataset, epochs, batch_size, shuffle, callbacks, verbose)
        except BaseException:
            # A failed fit must not leave a half-fitted model behind.
            vars(self).clear()
            vars(self).update(before)
            raise
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Predict for raw rows (preprocessed as at fit) or a Split.

        Returns
        -------
        ndarray of shape (n_samples,)
            Values of ``classes_`` for classification, float32 for regression.
        """
        features = self._predict_input(X)
        outputs = self._forward(features)
        if self._estimator_type == "regressor":
            return outputs.numpy()[:, 0]
        return self._labels(outputs)

    def predict_proba(self, X: Any) -> np.ndarray:
        """Predict class probabilities, one column per class in ``classes_``.

        Returns
        -------
        ndarray of float32, shape (n_samples, n_classes)

        Raises
        ------
        TaskMismatchError
            If the net was fitted on a regression task.
        """
        check_is_fitted(self)
        if self._estimator_type == "regressor":
            raise TaskMismatchError(
                "predict_proba needs a classifier, but this NeuralNet was fitted "
                "on a regression task"
            )
        return self._probabilities(self._forward(self._predict_input(X)))

    def score(self, X: Any, y: Any) -> float:
        """Return the accuracy or R² of ``predict(X)``, for scikit-learn interop."""
        predicted = self.predict(X)
        metric = r2_score if self._estimator_type == "regressor" else accuracy_score
        return metric(y, predicted)

    def _train(
        self,
        dataset: Dataset,
        epochs: int,
        batch_size: int,
        shuffle: bool,
        callbacks: CallbackList,
        verbose: int,
    ) -> None:
        data, loss, optimizer = self._set_up(dataset)
        self.history_ = History()
        callbacks.on_train_begin(self, self._log_names(data.val))
        for epoch in range(epochs):
            order_seed = (self.seed + epoch) % 2**32
            batches = dataset.train.batches(batch_size, shuffle, order_seed)
            logs = {"loss": self._run_epoch(epoch, batches, loss, optimizer)}
            if data.val is not None:
                logs.update(self._validate(epoch, data.val, loss))
            self.history_.append(logs)
            if verbose:
                print(_progress(epoch, epochs, logs))
            if callbacks.on_epoch_end(self, epoch, logs):
                break
        callbacks.on_train_end(self)
        self.module_.eval()

    def _set_up(
        self, dataset: Dataset
    ) -> tuple[TrainingData, nn.loss.Loss, optim.Optimizer]:
        if dataset.task == "unsupervised":
            raise TaskMismatchError("NeuralNet learns a target; give the Dataset a y")
        is_regression = dataset.task == "regression"
        self._estimator_type = "regressor" if is_regression else "classifier"
        if is_regression:
            # Left over if the last fit was a classification.
            vars(self).pop("classes_", None)
        data = self._fit_input(dataset)
        loss = self._resolve_loss(dataset.task)
        self.module_, optimizer = self._build(data.X.shape[1], dataset.n_outputs)
        self._check_widths(data.X.shape[1], dataset.n_outputs)
        return data, loss, optimizer

    def _resolve_loss(self, task: str) -> nn.loss.Loss:
        regression = task == "regression"
        if self.loss is None:
            return nn.MSELoss() if regression else nn.CrossEntropyLoss()
        if type(self.loss) not in LOSSES.values():
            raise TypeError(
                "loss must be MSELoss, CrossEntropyLoss or BCEWithLogitsLoss, got "
                f"{type(self.loss).__name__}; write the training loop yourself to "
                "use another one"
            )
        if isinstance(self.loss, nn.MSELoss) != regression:
            raise TaskMismatchError(f"{self.loss!r} does not apply to a {task} task")
        return self.loss

    def _build(
        self, n_features: int, n_outputs: int
    ) -> tuple[nn.Module, optim.Optimizer]:
        if isinstance(self.module, nn.MLPBuilder):
            if isinstance(self.optimizer, optim.Optimizer):
                raise ValueError(
                    "nn.mlp creates its layers at fit, so an optimizer cannot hold "
                    "them yet; pass optimizer='adam' or 'sgd'"
                )
            module = self.module.build(n_features, n_outputs, self.seed)
            optimizer = self.optimizer
        elif isinstance(self.module, nn.Module):
            module, optimizer = copy.deepcopy((self.module, self.optimizer))
        else:
            raise TypeError(
                f"module must be an nn.Module or nn.mlp(...), got "
                f"{type(self.module).__name__}"
            )
        return module, self._resolve_optimizer(optimizer, module.parameters())

    def _resolve_optimizer(
        self, optimizer: str | optim.Optimizer, parameters: list[nn.Parameter]
    ) -> optim.Optimizer:
        if not parameters:
            raise ValueError(
                "module has no parameters to train; assign layers to attributes or "
                "Sequential, not to a list"
            )
        if isinstance(optimizer, optim.Optimizer):
            if self.lr != DEFAULT_LR or self.weight_decay:
                raise ValueError(
                    "lr and weight_decay apply to optimizer='adam' or 'sgd'; set "
                    "them on your optimizer instead"
                )
            if {id(p) for p in optimizer.params} != {id(p) for p in parameters}:
                raise ValueError(
                    "optimizer does not hold the module's parameters; build it with "
                    "module.parameters()"
                )
            return optimizer
        if optimizer not in OPTIMIZERS:
            raise ValueError(
                f"optimizer must be one of {list(OPTIMIZERS)} or an optim instance, "
                f"got {optimizer!r}"
            )
        return OPTIMIZERS[optimizer](
            parameters, lr=self.lr, weight_decay=self.weight_decay
        )

    def _check_widths(self, n_features: int, n_outputs: int) -> None:
        try:
            outputs = self._forward(np.zeros((2, n_features), dtype=np.float32))
        except ValueError as error:
            raise ShapeError(
                f"module does not accept the dataset's {n_features} features: {error}"
            ) from error
        if outputs.shape != (2, n_outputs):
            raise ShapeError(
                f"module gives outputs of shape {outputs.shape} for 2 rows, but the "
                f"dataset needs (2, {n_outputs}); make the last layer {n_outputs} wide"
            )

    def _run_epoch(
        self,
        epoch: int,
        batches: Iterable[tuple[Tensor, np.ndarray]],
        loss: nn.loss.Loss,
        optimizer: optim.Optimizer,
    ) -> float:
        self.module_.train()
        total, rows = 0.0, 0
        for batch, (features, targets) in enumerate(batches, start=1):
            where = f"epoch {epoch + 1}, batch {batch}"
            outputs = self.module_(features)
            _require_finite(all_finite(outputs), "an output", where)
            value = loss(outputs, self._loss_targets(loss, targets))
            _require_finite(np.isfinite(value.item()), "the loss", where)
            optimizer.zero_grad()
            value.backward()
            optimizer.step()
            _require_finite(all(map(all_finite, optimizer.params)), "a weight", where)
            total += value.item() * len(targets)
            rows += len(targets)
        return total / rows

    def _loss_targets(self, loss: nn.loss.Loss, targets: np.ndarray) -> np.ndarray:
        if isinstance(loss, nn.BCEWithLogitsLoss):
            return np.eye(len(self.classes_), dtype=np.float32)[targets]
        return targets

    def _log_names(self, val: Split | None) -> tuple[str, ...]:
        if val is None:
            return ("loss",)
        metrics = DEFAULT_METRICS[self._evaluation_task()]
        return ("loss", "val_loss", *(f"val_{name}" for name in metrics))

    def _validate(self, epoch: int, val: Split, loss: nn.loss.Loss) -> dict[str, float]:
        where = f"epoch {epoch + 1}, on the val split"
        outputs = self._forward(val.X)
        _require_finite(all_finite(outputs), "an output", where)
        task = self._evaluation_task()
        value = loss(outputs, self._loss_targets(loss, val.y_encoded))
        _require_finite(np.isfinite(value.item()), "the loss", where)
        if task == "regression":
            results = _Outputs(self, val, predicted=outputs.numpy()[:, 0])
        else:
            results = _Outputs(
                self,
                val,
                predicted=self._labels(outputs),
                probabilities=self._probabilities(outputs),
            )
        values = {"val_loss": value.item()}
        for name in DEFAULT_METRICS[task]:
            values[f"val_{name}"] = _scorer(name, task)(results)
        return values

    def _labels(self, outputs: Tensor) -> np.ndarray:
        return self.classes_[outputs.numpy().argmax(axis=1)]

    def _probabilities(self, outputs: Tensor) -> np.ndarray:
        if isinstance(self.loss, nn.BCEWithLogitsLoss):
            # Each column is its own sigmoid; this rescales a row to sum to 1.
            return outputs.sigmoid().log().softmax(axis=1).numpy()
        return outputs.softmax(axis=1).numpy()

    def _forward(self, features: np.ndarray) -> Tensor:
        was_training = self.module_.training
        self.module_.eval()
        try:
            with no_grad():
                return self.module_(features)
        finally:
            self.module_.train(was_training)

    def _is_unsupervised(self) -> bool:
        return False

    def _raw_task(self, y: Any) -> None:
        return None


def _require_finite(finite: bool, what: str, where: str) -> None:
    if not finite:
        raise DivergenceError(
            f"NeuralNet diverged at {where}: {what} became NaN or infinite; lower "
            "lr, or standardise the features with StandardScaler"
        )


def _progress(epoch: int, epochs: int, logs: dict[str, float]) -> str:
    shown = "  ".join(f"{name}={logs[name]:.4f}" for name in PROGRESS if name in logs)
    return f"epoch {epoch + 1}/{epochs}  {shown}"
