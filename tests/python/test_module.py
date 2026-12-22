import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.exceptions import DataError


class Scale(nn.Module):
    def __init__(self, value):
        self.factor = nn.Parameter([value])

    def forward(self, x):
        return x * self.factor


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = Scale(2.0)
        self.offset = nn.Parameter(np.zeros(3))
        self.second = Scale(3.0)
        self.name = "not a parameter"

    def forward(self, x):
        return self.second(self.first(x)) + self.offset


def test_parameter_is_a_float32_tensor_that_requires_grad():
    parameter = nn.Parameter([[1, 2], [3, 4]])
    assert isinstance(parameter, kl.Tensor)
    assert parameter.requires_grad
    assert parameter.dtype == np.float32


def test_parameters_of_nested_modules_are_named_in_assignment_order():
    net = Net()
    names = [name for name, _ in net.named_parameters()]
    assert names == ["first.factor", "offset", "second.factor"]
    assert net.parameters()[1] is net.offset


def test_a_shared_parameter_is_listed_once():
    net = Net()
    net.second.factor = net.first.factor
    assert [name for name, _ in net.named_parameters()] == ["first.factor", "offset"]


def test_replacing_an_attribute_removes_its_parameters():
    net = Net()
    net.first = None
    assert [name for name, _ in net.named_parameters()] == ["offset", "second.factor"]


def test_calling_a_module_accepts_arrays_and_tensors():
    rows = np.ones((2, 3))
    np.testing.assert_array_equal(Net()(rows).numpy(), np.full((2, 3), 6))
    np.testing.assert_array_equal(Net()(kl.Tensor(rows)).numpy(), np.full((2, 3), 6))


def test_calling_a_module_with_a_single_row_as_1d_raises():
    with pytest.raises(DataError, match="x.reshape"):
        Net()(np.ones(3))


def test_a_module_without_forward_says_so():
    with pytest.raises(NotImplementedError, match="must define forward"):
        nn.Module()(np.ones((1, 1)))
