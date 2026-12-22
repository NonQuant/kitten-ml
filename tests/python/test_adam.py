import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn, optim

CURVATURE = np.array([[1.0, 4.0], [0.5, 2.0]], dtype=np.float32)
START = np.array([[3.0, -2.0], [1.0, 5.0]])


def numpy_adam(value, steps, lr, beta1, beta2, eps, weight_decay):
    first, second = np.zeros_like(value), np.zeros_like(value)
    for step in range(1, steps + 1):
        gradient = 2 * CURVATURE * value + weight_decay * value
        first = beta1 * first + (1 - beta1) * gradient
        second = beta2 * second + (1 - beta2) * gradient**2
        corrected = np.sqrt(second / (1 - beta2**step)) + eps
        value = value - lr * first / (1 - beta1**step) / corrected
    return value


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"lr": 0.1, "betas": (0.8, 0.95), "eps": 1e-4, "weight_decay": 0.2},
    ],
)
def test_twenty_steps_match_a_numpy_reference(options):
    weight = nn.Parameter(START)
    optimizer = optim.Adam([weight], **options)
    for _ in range(20):
        optimizer.zero_grad()
        (weight * weight * kl.Tensor(CURVATURE)).sum().backward()
        optimizer.step()
    lr = options.get("lr", 1e-3)
    beta1, beta2 = options.get("betas", (0.9, 0.999))
    expected = numpy_adam(
        START,
        20,
        lr,
        beta1,
        beta2,
        options.get("eps", 1e-8),
        options.get("weight_decay", 0.0),
    )
    np.testing.assert_allclose(weight.numpy(), expected, rtol=1e-5)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"betas": (0.9,)}, "betas must be a pair"),
        ({"betas": (0.9, 1.0)}, "betas must be below 1"),
        ({"betas": (-0.1, 0.9)}, "betas"),
        ({"eps": 0}, "eps"),
        ({"lr": float("nan")}, "lr"),
    ],
)
def test_invalid_arguments_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        optim.Adam([nn.Parameter([1.0])], **arguments)
