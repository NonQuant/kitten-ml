import copy

import numpy as np
import pytest

import kittenlearn as kl


@pytest.mark.parametrize("shape", [(), (4,), (2, 3), (2, 3, 4), (0, 3)])
def test_tensor_round_trips_any_shape(shape):
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    tensor = kl.Tensor(data)
    assert tensor.shape == shape
    np.testing.assert_array_equal(tensor.numpy(), data)


@pytest.mark.parametrize(
    "data",
    [
        np.array([[1.5, 2.0], [3.0, 4.0]], dtype=np.float64),
        np.array([[1, 2], [3, 4]], dtype=np.int64),
        np.arange(6, dtype=np.float32).reshape(2, 3).T,
    ],
    ids=["float64", "int64", "non-contiguous"],
)
def test_tensor_converts_to_contiguous_float32(data):
    tensor = kl.Tensor(data)
    assert tensor.dtype == np.float32
    np.testing.assert_array_equal(tensor.numpy(), data.astype(np.float32))


def test_editing_the_source_array_leaves_the_tensor_unchanged():
    data = np.zeros(3, dtype=np.float32)
    tensor = kl.Tensor(data)
    data[0] = 1
    assert tensor.numpy()[0] == 0


def test_numpy_returns_a_copy():
    tensor = kl.Tensor(np.zeros(3, dtype=np.float32))
    tensor.numpy()[0] = 1
    assert tensor.numpy()[0] == 0


def test_item_returns_a_single_value():
    assert kl.Tensor(np.array([[2.5]])).item() == 2.5


def test_item_refuses_several_values():
    with pytest.raises(ValueError, match="exactly one element"):
        kl.Tensor(np.zeros(2)).item()


def test_repr_shows_shape_and_dtype():
    assert repr(kl.Tensor(np.zeros((2, 3)))) == "Tensor(shape=(2, 3), dtype=float32)"


def test_tensor_refuses_text():
    with pytest.raises(TypeError):
        kl.Tensor(np.array(["a", "b"]))


def test_deepcopy_gives_an_independent_tensor():
    tensor = kl.Tensor(np.zeros(2), requires_grad=True)
    clone = copy.deepcopy(tensor)
    (clone * 2).sum().backward()
    assert clone.requires_grad and clone.grad is not None
    assert tensor.grad is None
