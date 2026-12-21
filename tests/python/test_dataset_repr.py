import numpy as np

import kittenlearn as kl
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler

N = 40


def mixed_dataset():
    rows = np.empty((N, 2), dtype=object)
    rows[:, 0] = np.where(np.arange(N) % 2 == 0, "m", "f")
    rows[:, 1] = np.arange(N, dtype=float)
    labels = np.where(np.arange(N) % 4 == 0, "yes", "no")
    return kl.Dataset(rows, labels, feature_names=["sex", "age"])


def test_repr_of_an_unsplit_dataset():
    assert repr(mixed_dataset()) == (
        "Dataset(task='binary', rows=40, features=2)\n"
        "  classes: ['no', 'yes']\n"
        "  splits: none, call split()\n"
        "  preprocessing: none"
    )


def test_repr_of_a_split_and_preprocessed_dataset():
    ds = (
        mixed_dataset()
        .split(seed=1)
        .preprocess(SimpleImputer(strategy="median"), OneHotEncoder(), StandardScaler())
    )
    assert repr(ds) == (
        "Dataset(task='binary', rows=40, features=2 -> 3)\n"
        "  classes: ['no', 'yes']\n"
        "  splits: train=28, val=4, test=8\n"
        "  preprocessing: SimpleImputer(strategy='median') -> OneHotEncoder() "
        "-> StandardScaler()"
    )


def test_repr_without_classes_or_validation():
    X = np.arange(N, dtype=np.float32).reshape(-1, 1)
    ds = kl.Dataset(X, np.linspace(0, 1, N)).split(val=0)
    assert repr(ds) == (
        "Dataset(task='regression', rows=40, features=1)\n"
        "  splits: train=32, test=8\n"
        "  preprocessing: none"
    )


def test_repr_shortens_long_class_lists():
    X = np.zeros((60, 1), dtype=np.float32)
    ds = kl.Dataset(X, np.arange(60) % 12)
    assert "  classes: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, ... 2 more]" in repr(ds)
