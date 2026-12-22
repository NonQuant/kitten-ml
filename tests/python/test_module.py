import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.exceptions import DataError, ShapeError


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


def test_train_and_eval_reach_every_submodule():
    net = Net().eval()
    assert not (net.training or net.first.training or net.second.training)
    net.train()
    assert net.training and net.first.training and net.second.training


def test_zero_grad_clears_every_parameter():
    net = Net()
    net(np.ones((2, 3))).sum().backward()
    assert all(parameter.grad is not None for parameter in net.parameters())
    net.zero_grad()
    assert all(parameter.grad is None for parameter in net.parameters())


def test_state_dict_round_trips_into_the_same_parameter_objects():
    source, target = Net(), Net()
    source.first.factor = nn.Parameter([7.0])
    parameters = target.parameters()
    target.load_state_dict(source.state_dict())
    assert target.first.factor.numpy() == [7]
    assert all(a is b for a, b in zip(parameters, target.parameters()))


def test_state_dict_holds_copies():
    net = Net()
    net.state_dict()["offset"][0] = 5
    assert net.offset.numpy()[0] == 0


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda state: state.pop("offset"), "missing \\['offset'\\]"),
        (lambda state: state.update(extra=[1]), "unexpected \\['extra'\\]"),
        (lambda state: state.update(offset=np.ones(4)), "shape \\(4,\\)"),
    ],
)
def test_loading_a_state_that_does_not_match_changes_nothing(change, message):
    net = Net()
    state = net.state_dict()
    state["first.factor"] = np.array([9.0])
    change(state)
    with pytest.raises(ShapeError, match=message):
        net.load_state_dict(state)
    assert net.first.factor.numpy() == [2]
