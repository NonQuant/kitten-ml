import numpy as np
import pytest

import kittenlearn as kl

FEATURES = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=np.float32)
LABELS = np.array([0, 1, 0])


class TorchLike:
    """Stands in for a torch tensor, so torch is not needed to run the test."""

    def __init__(self, values):
        self.values = values
        self.calls = []

    def detach(self):
        self.calls.append("detach")
        return self

    def cpu(self):
        self.calls.append("cpu")
        return self

    def numpy(self):
        self.calls.append("numpy")
        return self.values


def test_tensors_are_detached_moved_to_cpu_and_converted():
    X, y = TorchLike(FEATURES), TorchLike(LABELS)
    ds = kl.Dataset(X, y)
    assert X.calls == y.calls == ["detach", "cpu", "numpy"]
    np.testing.assert_array_equal(ds.train.X, FEATURES)
    np.testing.assert_array_equal(ds.classes_, [0, 1])


@pytest.mark.guard("G10")
def test_tensor_memory_is_not_shared_with_the_dataset():
    features, labels = FEATURES.copy(), LABELS.copy()
    ds = kl.Dataset(TorchLike(features), TorchLike(labels))
    features[0, 0] = -1
    labels[0] = 1
    assert ds.train.X[0, 0] == 1
    assert ds.train.y[0] == 0


def test_real_torch_tensors_are_accepted():
    torch = pytest.importorskip("torch")
    X = torch.tensor(FEATURES, requires_grad=True)
    ds = kl.Dataset(X, torch.tensor(LABELS))
    np.testing.assert_array_equal(ds.train.X, FEATURES)
    assert ds.task == "binary"
