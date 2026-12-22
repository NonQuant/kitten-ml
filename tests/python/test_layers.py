import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.nn import functional as F

VALUES = np.array([[-2.0, 0.0, 1.0]], dtype=np.float32)
SIGMOID = 1 / (1 + np.exp(-VALUES))


@pytest.mark.parametrize(
    "layer, function, output, gradient",
    [
        (nn.ReLU(), F.relu, [[0, 0, 1]], [[0, 0, 1]]),
        (nn.Sigmoid(), F.sigmoid, SIGMOID, SIGMOID * (1 - SIGMOID)),
        (nn.Tanh(), F.tanh, np.tanh(VALUES), 1 - np.tanh(VALUES) ** 2),
    ],
)
def test_activations_and_their_gradients(layer, function, output, gradient):
    x = kl.Tensor(VALUES, requires_grad=True)
    y = layer(x)
    y.sum().backward()
    np.testing.assert_allclose(y.numpy(), output, rtol=1e-6)
    np.testing.assert_allclose(x.grad.numpy(), gradient, rtol=1e-6)
    np.testing.assert_array_equal(function(x).numpy(), y.numpy())


def test_softmax_and_log_softmax_aliases():
    x = kl.Tensor(VALUES)
    np.testing.assert_allclose(F.softmax(x).numpy().sum(), 1, rtol=1e-6)
    np.testing.assert_allclose(
        F.log_softmax(x).numpy(), np.log(F.softmax(x).numpy()), rtol=1e-6
    )


def test_sequential_applies_layers_in_order():
    first, second = nn.Linear(3, 4, seed=0), nn.Linear(4, 2, seed=1)
    net = nn.Sequential(first, nn.ReLU(), second)
    expected = second(first(VALUES).relu())
    np.testing.assert_array_equal(net(VALUES).numpy(), expected.numpy())
    assert len(net) == 3 and net[0] is first and list(net)[2] is second
    assert [name for name, _ in net.named_parameters()] == [
        "0.weight",
        "0.bias",
        "2.weight",
        "2.bias",
    ]
    assert repr(net) == "Sequential(Linear(3, 4), ReLU(), Linear(4, 2))"


def test_sequential_refuses_something_that_is_not_a_module():
    with pytest.raises(TypeError, match="function at position 1"):
        nn.Sequential(nn.ReLU(), F.relu)
