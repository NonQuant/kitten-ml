import numpy as np
import pytest
from sklearn.metrics import log_loss, mean_squared_error

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.exceptions import DataError, ShapeError

RNG = np.random.default_rng(1)
LOGITS = RNG.normal(size=(20, 3)).astype(np.float32)
LABELS = RNG.integers(0, 3, 20)


def softmax(x):
    return np.exp(x) / np.exp(x).sum(axis=1, keepdims=True)


def test_mse_loss_matches_sklearn():
    target = RNG.normal(size=(20, 3))
    loss = nn.MSELoss()(kl.Tensor(LOGITS), target)
    assert loss.item() == pytest.approx(mean_squared_error(target, LOGITS), rel=1e-5)


def test_mse_loss_takes_a_1d_target_for_one_output():
    loss = nn.MSELoss()(kl.Tensor(LOGITS[:, :1]), LOGITS[:, 1])
    assert loss.item() == pytest.approx(
        mean_squared_error(LOGITS[:, 1], LOGITS[:, 0]), rel=1e-5
    )


def test_cross_entropy_loss_matches_sklearn_log_loss():
    loss = nn.CrossEntropyLoss()(kl.Tensor(LOGITS), LABELS)
    assert loss.item() == pytest.approx(
        log_loss(LABELS, softmax(LOGITS.astype(np.float64))), rel=1e-5
    )


def test_bce_with_logits_loss_matches_sklearn_log_loss():
    target = LABELS[:, None] % 2
    loss = nn.BCEWithLogitsLoss()(kl.Tensor(LOGITS[:, :1]), target)
    probability = 1 / (1 + np.exp(-LOGITS[:, 0].astype(np.float64)))
    assert loss.item() == pytest.approx(log_loss(target[:, 0], probability), rel=1e-5)


@pytest.mark.parametrize(
    "loss, target, error, message",
    [
        (nn.MSELoss(), np.zeros(20), ShapeError, "target has shape"),
        (nn.BCEWithLogitsLoss(), np.zeros((20, 2)), ShapeError, "target has shape"),
        (nn.CrossEntropyLoss(), LABELS[:-1], ShapeError, "target has 19"),
        (nn.CrossEntropyLoss(), np.zeros((20, 3)), ShapeError, "1-D labels"),
        (nn.CrossEntropyLoss(), LABELS * 1.0, DataError, "must be integers"),
        (nn.CrossEntropyLoss(), LABELS + 1, DataError, r"in \[0, 3\)"),
    ],
)
def test_targets_that_do_not_fit_are_refused(loss, target, error, message):
    with pytest.raises(error, match=message):
        loss(kl.Tensor(LOGITS), target)
