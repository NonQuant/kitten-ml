import numpy as np
import pytest

from kittenlearn import nn


def test_the_builder_takes_its_outer_sizes_at_build():
    net = nn.mlp(hidden=[8, 4], activation="tanh").build(5, 3)
    assert repr(net) == (
        "Sequential(Linear(5, 8), Tanh(), Linear(8, 4), Tanh(), Linear(4, 3))"
    )


def test_no_hidden_layers_gives_one_linear_layer():
    assert repr(nn.mlp([]).build(5, 2)) == "Sequential(Linear(5, 2))"


def test_the_seed_alone_decides_the_weights():
    builder = nn.mlp([6])
    first, second = builder.build(4, 2, seed=7), builder.build(4, 2, seed=7)
    for name, values in first.state_dict().items():
        np.testing.assert_array_equal(values, second.state_dict()[name])
    np.testing.assert_array_equal(
        first[2].weight.numpy(), nn.Linear(6, 2, seed=8).weight.numpy()
    )


@pytest.mark.parametrize(
    "arguments, message",
    [
        (([8], "gelu"), "activation must be one of"),
        (([0],), "hidden"),
        (([2.5],), "hidden"),
    ],
)
def test_invalid_arguments_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        nn.mlp(*arguments)
