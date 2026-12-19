import operator

import numpy as np
import pytest

import kittenlearn as kl


def positive(shape, seed=0):
    return np.random.default_rng(seed).uniform(0.5, 2.0, shape).astype(np.float32)


def assert_matches(tensor, expected):
    assert tensor.shape == np.shape(expected)
    np.testing.assert_allclose(tensor.numpy(), expected, rtol=1e-5)


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv]
)
@pytest.mark.parametrize(
    "left, right",
    [
        ((2, 3), (2, 3)),
        ((2, 3), (3,)),
        ((3,), (2, 3)),
        ((2, 1), (3,)),
        ((3, 1), (1, 4)),
        ((4,), (4,)),
        ((2, 3), ()),
        ((), ()),
    ],
)
def test_binary_ops_broadcast_like_numpy(op, left, right):
    a, b = positive(left), positive(right, seed=1)
    assert_matches(op(kl.Tensor(a), kl.Tensor(b)), op(a, b))


@pytest.mark.parametrize(
    "op", [operator.add, operator.sub, operator.mul, operator.truediv]
)
def test_scalars_work_on_either_side(op):
    a = positive((2, 3))
    assert_matches(op(kl.Tensor(a), 2), op(a, 2))
    assert_matches(op(2, kl.Tensor(a)), op(2, a))


@pytest.mark.parametrize(
    "name, reference",
    [
        ("relu", lambda x: np.maximum(x, 0)),
        ("sigmoid", lambda x: 1 / (1 + np.exp(-x))),
        ("tanh", np.tanh),
        ("exp", np.exp),
        ("log", np.log),
    ],
)
def test_elementwise_functions_match_numpy(name, reference):
    a = positive((2, 3))
    assert_matches(getattr(kl.Tensor(a), name)(), reference(a))


def test_negation_and_powers_match_numpy():
    a = positive((2, 3))
    assert_matches(-kl.Tensor(a), -a)
    assert_matches(kl.Tensor(a).pow(3), a**3)
    assert_matches(kl.Tensor(a) ** 0.5, a**0.5)


@pytest.mark.parametrize(
    "left, right", [((2, 3), (3, 4)), ((3,), (3, 2)), ((2, 3), (3,)), ((3,), (3,))]
)
def test_matmul_matches_numpy(left, right):
    a, b = positive(left), positive(right, seed=1)
    assert_matches(kl.Tensor(a) @ kl.Tensor(b), a @ b)


@pytest.mark.parametrize("shape", [(2, 3), (4,)])
def test_transpose_matches_numpy(shape):
    a = positive(shape)
    assert_matches(kl.Tensor(a).transpose(), a.T)


@pytest.mark.parametrize("name", ["sum", "mean"])
@pytest.mark.parametrize(
    "shape, axis",
    [((2, 3), None), ((2, 3), 0), ((2, 3), 1), ((2, 3), -1), ((4,), 0), ((4,), None)],
)
def test_reductions_match_numpy(name, shape, axis):
    a = positive(shape)
    assert_matches(getattr(kl.Tensor(a), name)(axis), getattr(a, name)(axis=axis))


@pytest.mark.parametrize("shape, axis", [((2, 3), 0), ((2, 3), -1), ((4,), -1)])
def test_softmax_matches_numpy(shape, axis):
    a = positive(shape)
    expected = np.exp(a) / np.exp(a).sum(axis=axis, keepdims=True)
    assert_matches(kl.Tensor(a).softmax(axis), expected)
    assert_matches(kl.Tensor(a).log_softmax(axis), np.log(expected))


def test_reshape_matches_numpy():
    a = positive((2, 3))
    assert_matches(kl.Tensor(a).reshape((3, 2)), a.reshape(3, 2))


@pytest.mark.parametrize(
    "operation, message",
    [
        (lambda t: t + kl.Tensor(np.ones(4)), "incompatible broadcast"),
        (lambda t: t @ t, "incompatible matmul"),
        (lambda t: t.sum(2), "out of range"),
        (lambda t: t.reshape((4,)), "changes tensor size"),
    ],
)
def test_shape_mistakes_raise(operation, message):
    with pytest.raises(ValueError, match=message):
        operation(kl.Tensor(np.ones((2, 3))))


@pytest.mark.parametrize(
    "operation", [lambda t, a: t + a, lambda t, a: a + t, lambda t, a: a * t]
)
def test_numpy_arrays_are_not_silently_mixed_with_tensors(operation):
    with pytest.raises(TypeError):
        operation(kl.Tensor(np.ones(2)), np.ones(2))
