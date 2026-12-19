import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import KittenLearnError


def leaf(values):
    return kl.Tensor(np.array(values, dtype=np.float32), requires_grad=True)


def test_backward_matches_hand_computed_gradients():
    x = leaf([1.0, 2.0])
    w = leaf([3.0, 4.0])
    ((x * w).sum() + (x * x).sum()).backward()
    np.testing.assert_allclose(x.grad.numpy(), [5.0, 8.0])
    np.testing.assert_allclose(w.grad.numpy(), [1.0, 2.0])


def test_matmul_gradients_keep_the_operand_shapes():
    weights = leaf([[1.0, 2.0], [3.0, 4.0]])
    x = leaf([5.0, 6.0])
    (x @ weights).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [3.0, 7.0])
    np.testing.assert_allclose(weights.grad.numpy(), [[5.0, 5.0], [6.0, 6.0]])


def test_gradients_flow_through_matrix_operands():
    x = leaf([[1.0, 2.0], [3.0, 4.0]])
    w = leaf([[5.0, 6.0], [7.0, 8.0]])
    ((x * w).sum() + (x @ w).sum()).backward()
    np.testing.assert_allclose(x.grad.numpy(), [[16.0, 21.0], [18.0, 23.0]])
    np.testing.assert_allclose(w.grad.numpy(), [[5.0, 6.0], [9.0, 10.0]])


def test_broadcast_gradients_are_summed_back_to_the_input_shape():
    bias = leaf([1.0, 2.0, 3.0])
    (kl.Tensor(np.ones((2, 3))) + bias).sum().backward()
    np.testing.assert_allclose(bias.grad.numpy(), [2.0, 2.0, 2.0])


def test_mean_gradient_is_shared_between_elements():
    x = leaf([1.0, 2.0, 3.0, 4.0])
    x.mean().backward()
    np.testing.assert_allclose(x.grad.numpy(), [0.25] * 4)


def test_gradients_accumulate_until_cleared():
    x = leaf([2.0])
    x.sum().backward()
    x.sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [2.0])
    x.zero_grad()
    assert x.grad is None


def test_grad_is_a_copy():
    x = leaf([2.0])
    x.sum().backward()
    x.grad.numpy()[0] = 10
    assert x.grad.numpy()[0] == 1


def test_detach_stops_tracking():
    x = leaf([2.0])
    detached = x.detach()
    assert not detached.requires_grad
    assert not (detached * detached).requires_grad


def test_no_grad_records_nothing():
    x = leaf([2.0])
    with kl.no_grad():
        y = x * x
    assert not y.requires_grad
    assert (x * x).requires_grad


def test_no_grad_can_be_nested():
    x = leaf([2.0])
    guard = kl.no_grad()
    with guard:
        with guard:
            pass
        assert not (x * x).requires_grad
    assert (x * x).requires_grad


def test_no_grad_is_restored_after_an_error():
    x = leaf([2.0])
    with pytest.raises(KeyError), kl.no_grad():
        raise KeyError
    assert (x * x).requires_grad


def test_requires_grad_shows_in_the_repr():
    assert repr(leaf([1.0])).endswith("requires_grad=True)")


def test_backward_needs_a_tracked_tensor():
    with pytest.raises(KittenLearnError, match="does not require gradients"):
        kl.Tensor(np.ones(2)).backward()
