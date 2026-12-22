import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn, optim

CURVATURE = np.array([1.0, 4.0], dtype=np.float32)


def quadratic_step(weight, optimizer):
    optimizer.zero_grad()
    (weight * weight * kl.Tensor(CURVATURE)).sum().backward()
    optimizer.step()


def test_a_quadratic_converges_to_its_minimum():
    weight = nn.Parameter([3.0, -2.0])
    optimizer = optim.SGD([weight], lr=0.1)
    for _ in range(100):
        quadratic_step(weight, optimizer)
    np.testing.assert_allclose(weight.numpy(), 0, atol=1e-6)


def test_momentum_and_weight_decay_match_a_reference_loop():
    weight = nn.Parameter([3.0, -2.0])
    optimizer = optim.SGD([weight], lr=0.05, momentum=0.9, weight_decay=0.1)
    value, velocity = np.array([3.0, -2.0]), np.zeros(2)
    for _ in range(20):
        quadratic_step(weight, optimizer)
        velocity = 0.9 * velocity + 2 * CURVATURE * value + 0.1 * value
        value = value - 0.05 * velocity
    np.testing.assert_allclose(weight.numpy(), value, rtol=1e-5)


def test_parameters_without_a_gradient_are_left_alone():
    used, unused = nn.Parameter([1.0]), nn.Parameter([1.0])
    optimizer = optim.SGD([used, unused], lr=0.5, weight_decay=0.5)
    used.sum().backward()
    optimizer.step()
    assert used.numpy() != [1]
    assert unused.numpy() == [1]


@pytest.mark.parametrize(
    "arguments, error, message",
    [
        ({"params": []}, ValueError, "params is empty"),
        ({"params": [kl.Tensor(np.ones(1))]}, TypeError, "require gradients"),
        ({"lr": 0}, ValueError, "lr"),
        ({"momentum": 1.0}, ValueError, "momentum must be below 1"),
        ({"weight_decay": -1}, ValueError, "weight_decay"),
    ],
)
def test_invalid_arguments_are_refused(arguments, error, message):
    with pytest.raises(error, match=message):
        optim.SGD(**{"params": [nn.Parameter([1.0])], "lr": 0.1} | arguments)


def test_the_same_parameter_twice_is_refused():
    weight = nn.Parameter([1.0])
    with pytest.raises(ValueError, match="same parameter twice"):
        optim.SGD([weight, weight], lr=0.1)
