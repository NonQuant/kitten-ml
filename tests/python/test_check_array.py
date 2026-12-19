import numpy as np
import pytest

from kittenlearn.exceptions import DataError
from kittenlearn.utils import check_array


class TorchLike:
    """Stands in for a torch tensor, so torch is not needed to run the test."""

    def __init__(self, values):
        self.values = values

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.values


@pytest.mark.guard("G7")
@pytest.mark.parametrize(
    "data, message",
    [
        ([["a", "b"]], "must be numeric"),
        ([[1.0, None]], "must be numeric"),
        ([[1 + 2j]], "must be numeric"),
        (np.array([["2026-01-01"]], dtype="datetime64[D]"), "must be numeric"),
        ([[1, 2], [3]], "rectangular"),
        ([1.0, 2.0], "must be 2-D, got 1-D"),
        (np.zeros((2, 2, 2)), "must be 2-D, got 3-D"),
        (5.0, "must be 2-D, got 0-D"),
        (np.zeros((0, 3)), "must not be empty"),
        ([[]], "must not be empty"),
        ([[np.inf]], "infinity"),
        ([[-np.inf]], "infinity"),
        (np.array([[1e300]]), "too large for float32"),
    ],
)
def test_malformed_input_is_refused(data, message):
    with pytest.raises(DataError, match=message):
        check_array(data)


def test_error_names_the_argument():
    with pytest.raises(DataError, match="^sample_weight must be 1-D"):
        check_array([[1.0]], name="sample_weight", ndim=1)


@pytest.mark.parametrize(
    "data",
    [
        [[1, 2], [3, 4]],
        np.array([[1, 2], [3, 4]], dtype=np.int64),
        np.array([[1, 2], [3, 4]], dtype=np.float64),
        np.asfortranarray(np.array([[1, 2], [3, 4]], dtype=np.float32)),
        np.array([[True, False], [False, True]]),
    ],
    ids=["list", "int64", "float64", "fortran", "bool"],
)
def test_input_is_converted_to_contiguous_float32(data):
    result = check_array(data)
    assert result.dtype == np.float32
    assert result.flags.c_contiguous
    np.testing.assert_array_equal(result, np.asarray(data, dtype=np.float32))


@pytest.mark.guard("G7")
def test_contiguous_float32_is_not_copied():
    data = np.zeros((2, 2), dtype=np.float32)
    assert check_array(data) is data


@pytest.mark.parametrize(
    "wrap", [lambda a: a, TorchLike, memoryview], ids=["numpy", "torch", "buffer"]
)
def test_copy_never_shares_memory_with_the_caller(wrap):
    data = np.zeros((2, 2), dtype=np.float32)
    result = check_array(wrap(data), copy=True)
    assert not np.shares_memory(result, data)


def test_torch_like_tensors_are_detached_and_converted():
    values = np.array([[1.0, 2.0]])
    np.testing.assert_array_equal(check_array(TorchLike(values)), values)


def test_missing_values_are_kept():
    assert np.isnan(check_array([[np.nan, 1.0]])[0, 0])


def test_data_frames_are_accepted():
    pd = pytest.importorskip("pandas")
    frame = pd.DataFrame({"a": [1, 2], "b": [0.5, 1.5]})
    np.testing.assert_array_equal(check_array(frame), [[1, 0.5], [2, 1.5]])
