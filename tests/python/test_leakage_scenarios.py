"""Mistakes a user could make with a dataset, and how each one is stopped."""

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import (
    DataLeakageError,
    DuplicateRowsWarning,
    SplitError,
    TaskMismatchError,
)
from kittenlearn.preprocessing import OneHotEncoder, SimpleImputer, StandardScaler

pd = pytest.importorskip("pandas")
N = 120


def patients():
    rng = np.random.default_rng(3)
    return pd.DataFrame(
        {
            "age": rng.normal(55, 9, N),
            "chol": np.where(np.arange(N) % 9 == 0, np.nan, rng.normal(240, 40, N)),
            "sex": np.where(np.arange(N) % 2 == 0, "m", "f"),
            "disease": np.where(np.arange(N) % 3 == 0, "yes", "no"),
        }
    )


def heart():
    return kl.Dataset.from_pandas(patients(), target="disease")


@pytest.mark.guard("G2")
def test_preprocessing_before_splitting_is_stopped():
    with pytest.raises(SplitError, match="split"):
        heart().preprocess(SimpleImputer(), OneHotEncoder(), StandardScaler())


@pytest.mark.guard("G2")
def test_splitting_an_already_split_dataset_is_stopped():
    ds = heart().split(seed=1)
    with pytest.raises(SplitError, match="already split"):
        ds.split(test=0.3)


@pytest.mark.guard("G1")
def test_scaling_on_held_out_rows_is_stopped():
    ds = heart().split().preprocess(SimpleImputer(), OneHotEncoder())
    with pytest.raises(DataLeakageError, match="test split"):
        StandardScaler().fit(ds.test)


@pytest.mark.guard("G1")
def test_scaler_statistics_ignore_rows_outside_train():
    ds = heart().split().preprocess(SimpleImputer(), OneHotEncoder())
    scaled = ds.preprocess(StandardScaler())
    all_rows = np.vstack([ds.train.X, ds.val.X, ds.test.X])
    train_mean = ds.train.X.mean(axis=0)
    np.testing.assert_allclose(scaled.preprocessing[-1].mean_, train_mean, rtol=1e-6)
    assert not np.allclose(train_mean, all_rows.mean(axis=0))


@pytest.mark.guard("G1")
def test_tweaking_test_rows_does_not_change_the_imputer():
    frame = patients()
    base = kl.Dataset.from_pandas(frame, target="disease").split()
    test_ages = set(base.test.X[:, 0].tolist())
    tweaked = frame.copy()
    tweaked.loc[tweaked["age"].isin(test_ages), "chol"] = 10_000.0
    changed = kl.Dataset.from_pandas(tweaked, target="disease").split()
    steps = (SimpleImputer(), OneHotEncoder())
    first = base.preprocess(*steps).preprocessing[0]
    second = changed.preprocess(*steps).preprocessing[0]
    np.testing.assert_array_equal(first.statistics_, second.statistics_)


@pytest.mark.guard("G4")
def test_rows_entered_twice_are_reported():
    frame = pd.concat([patients(), patients().iloc[:30]], ignore_index=True)
    with pytest.warns(DuplicateRowsWarning, match="also appear in train"):
        kl.Dataset.from_pandas(frame, target="disease").split()


@pytest.mark.guard("G5")
def test_a_class_with_two_patients_cannot_be_split_three_ways():
    frame = patients()
    frame.loc[:1, "disease"] = "rare"
    with pytest.raises(SplitError, match="class 'rare' has 2 rows"):
        kl.Dataset.from_pandas(frame, target="disease").split()


@pytest.mark.guard("G6")
def test_text_labels_survive_splitting_and_preprocessing():
    ds = heart().split().preprocess(SimpleImputer(), OneHotEncoder(), StandardScaler())
    for split in (ds.train, ds.val, ds.test):
        np.testing.assert_array_equal(ds.decode(split.y_encoded), split.y)
    assert ds.classes_.tolist() == ["no", "yes"]


@pytest.mark.guard("G10")
def test_editing_the_data_frame_afterwards_changes_nothing():
    frame = patients()
    ds = kl.Dataset.from_pandas(frame, target="disease")
    frame.loc[0, "age"] = -1
    frame.loc[0, "disease"] = "maybe"
    assert ds.train.X[0, 0] != -1
    assert "maybe" not in ds.classes_


@pytest.mark.guard("G10")
def test_writing_into_a_split_is_stopped():
    ds = heart().split()
    with pytest.raises(ValueError, match="read-only"):
        ds.test.X[0, 0] = 0


@pytest.mark.guard("G13")
def test_a_zero_one_float_target_is_not_guessed():
    frame = patients()
    frame["disease"] = (frame["disease"] == "yes").astype(float)
    with pytest.raises(TaskMismatchError, match="task="):
        kl.Dataset.from_pandas(frame, target="disease")
    assert kl.Dataset.from_pandas(frame, "disease", task="binary").task == "binary"
