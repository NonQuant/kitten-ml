import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn import nn
from kittenlearn.exceptions import ShapeError

ROWS = np.random.default_rng(0).normal(size=(4, 3)).astype(np.float32)


def test_forward_is_an_affine_map():
    layer = nn.Linear(3, 2, seed=1)
    layer.load_state_dict({"weight": np.arange(6).reshape(3, 2), "bias": [1, -1]})
    np.testing.assert_allclose(
        layer(ROWS).numpy(), ROWS @ np.arange(6).reshape(3, 2) + [1, -1], rtol=1e-6
    )


def test_gradients_match_the_hand_computed_ones():
    layer = nn.Linear(3, 2, seed=1)
    layer(ROWS).sum().backward()
    np.testing.assert_allclose(
        layer.weight.grad.numpy(), np.tile(ROWS.sum(axis=0), (2, 1)).T, rtol=1e-6
    )
    np.testing.assert_array_equal(layer.bias.grad.numpy(), [4, 4])


def test_weights_are_kaiming_normal_and_bias_is_zero():
    layer = nn.Linear(200, 300, seed=0)
    assert layer.weight.numpy().std() == pytest.approx(np.sqrt(2 / 200), rel=0.05)
    assert not layer.bias.numpy().any()


@pytest.mark.guard("G11")
def test_the_same_manual_seed_gives_the_same_weights():
    kl.manual_seed(3)
    first = [nn.Linear(3, 3).weight.numpy() for _ in range(2)]
    kl.manual_seed(3)
    second = [nn.Linear(3, 3).weight.numpy() for _ in range(2)]
    np.testing.assert_array_equal(first, second)


def test_successive_layers_and_the_sequence_of_seeds():
    kl.manual_seed(5)
    first, second = nn.Linear(3, 3), nn.Linear(3, 3)
    assert not np.array_equal(first.weight.numpy(), second.weight.numpy())
    np.testing.assert_array_equal(
        second.weight.numpy(), nn.Linear(3, 3, seed=6).weight.numpy()
    )


def test_an_explicit_seed_does_not_advance_the_sequence():
    kl.manual_seed(0)
    nn.Linear(2, 2, seed=40)
    np.testing.assert_array_equal(
        nn.Linear(2, 2).weight.numpy(), nn.Linear(2, 2, seed=0).weight.numpy()
    )


def test_wrong_input_width_names_both_numbers():
    with pytest.raises(ShapeError, match=r"Linear\(4, 2\) takes 4 columns, got 3"):
        nn.Linear(4, 2)(ROWS)


@pytest.mark.parametrize(
    "arguments, message",
    [
        ((0, 2), "in_features"),
        ((2, 1.5), "out_features"),
        ((2, 2, -1), "seed"),
        ((2, 2, 2**32), "seed"),
    ],
)
def test_invalid_arguments_are_refused(arguments, message):
    with pytest.raises(ValueError, match=message):
        nn.Linear(*arguments)


def test_manual_seed_refuses_a_negative_seed():
    with pytest.raises(ValueError, match="seed"):
        kl.manual_seed(-1)
