import numpy as np
import pytest

from kittenlearn import Tensor, _core
from kittenlearn.exceptions import KittenLearnError

RNG = np.random.default_rng(0)
LOGITS = RNG.normal(size=(5, 3)).astype(np.float32)
LABELS = np.array([0, 2, 1, 1, 0], dtype=np.int32)


def parameter(values, gradient):
    tensor = Tensor(np.array(values, dtype=np.float32), requires_grad=True)
    (tensor * Tensor(np.array(gradient, dtype=np.float32))).sum().backward()
    return tensor


def zeros(shape):
    return Tensor(np.zeros(shape, dtype=np.float32))


def test_mse_loss_and_its_gradient_match_numpy():
    target = RNG.normal(size=(5, 3)).astype(np.float32)
    prediction = Tensor(LOGITS, requires_grad=True)
    loss = _core.mse_loss(prediction, Tensor(target))
    loss.backward()
    assert loss.item() == pytest.approx(np.mean((LOGITS - target) ** 2))
    np.testing.assert_allclose(
        prediction.grad.numpy(), 2 * (LOGITS - target) / target.size, rtol=1e-5
    )


def test_cross_entropy_takes_int_labels():
    logits = Tensor(LOGITS, requires_grad=True)
    loss = _core.cross_entropy(logits, LABELS)
    loss.backward()
    softmax = np.exp(LOGITS) / np.exp(LOGITS).sum(axis=1, keepdims=True)
    one_hot = np.eye(3)[LABELS]
    assert loss.item() == pytest.approx(
        -np.mean(np.log(softmax[np.arange(5), LABELS])), rel=1e-5
    )
    np.testing.assert_allclose(logits.grad.numpy(), (softmax - one_hot) / 5, rtol=1e-5)


def test_cross_entropy_refuses_a_label_outside_the_columns():
    with pytest.raises(ValueError, match="class index out of range"):
        _core.cross_entropy(Tensor(LOGITS), np.array([0, 1, 2, 3, 0], np.int32))


def test_bce_with_logits_matches_numpy():
    target = RNG.uniform(size=(5, 3)).astype(np.float32)
    loss = _core.bce_with_logits(Tensor(LOGITS), Tensor(target))
    probability = 1 / (1 + np.exp(-LOGITS))
    expected = -np.mean(
        target * np.log(probability) + (1 - target) * np.log(1 - probability)
    )
    assert loss.item() == pytest.approx(expected, rel=1e-5)


def test_sgd_step_applies_momentum_and_weight_decay():
    weight = parameter([1.0, -2.0], [0.5, 0.5])
    velocity = zeros(2)
    _core.sgd_step(weight, velocity, 0.1, 0.9, 0.1)
    np.testing.assert_allclose(velocity.numpy(), [0.6, 0.3], rtol=1e-6)
    np.testing.assert_allclose(weight.numpy(), [0.94, -2.03], rtol=1e-6)
    _core.sgd_step(weight, velocity, 0.1, 0.9, 0.0)
    np.testing.assert_allclose(velocity.numpy(), [1.04, 0.77], rtol=1e-6)
    np.testing.assert_allclose(weight.numpy(), [0.836, -2.107], rtol=1e-6)


def test_first_adam_step_moves_each_value_by_the_learning_rate():
    weight = parameter([1.0, -2.0], [3.0, -0.01])
    first, second = zeros(2), zeros(2)
    _core.adam_step(weight, first, second, 1, 0.1, 0.9, 0.999, 1e-8, 0.0)
    np.testing.assert_allclose(weight.numpy(), [0.9, -1.9], rtol=1e-5)
    np.testing.assert_allclose(first.numpy(), [0.3, -0.001], rtol=1e-5)


def test_a_parameter_without_a_gradient_cannot_be_stepped():
    weight = Tensor(np.ones(2, dtype=np.float32), requires_grad=True)
    assert not _core.has_grad(weight)
    with pytest.raises(KittenLearnError, match="gradient is not allocated"):
        _core.sgd_step(weight, zeros(2), 0.1, 0.0, 0.0)
