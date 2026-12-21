import sys

import numpy as np
import pytest

import kittenlearn as kl
from kittenlearn.exceptions import DataError, NaNError

pd = pytest.importorskip("pandas")


def frame():
    return pd.DataFrame(
        {
            "age": [61, 45, 52, None],
            "sex": ["m", "f", "f", "m"],
            "disease": ["yes", "no", "no", "yes"],
        }
    )


def test_from_pandas_keeps_column_names_and_splits_off_the_target():
    ds = kl.Dataset.from_pandas(frame(), target="disease")
    assert ds.feature_names == ("age", "sex")
    np.testing.assert_array_equal(ds.classes_, ["no", "yes"])
    assert ds.task == "binary"


def test_from_pandas_keeps_text_columns_and_missing_values():
    X = kl.Dataset.from_pandas(frame(), target="disease").train.X
    assert X.dtype == object
    assert X[0, 1] == "m"
    assert np.isnan(X[3, 0])


def test_from_pandas_turns_nullable_missing_values_into_nan():
    data = frame().astype({"age": "Int64", "sex": "string"})
    data.loc[1, "sex"] = pd.NA
    X = kl.Dataset.from_pandas(data, target="disease").train.X
    assert np.isnan(X[3, 0])
    assert np.isnan(X[1, 1])


def test_from_pandas_with_numeric_columns_gives_float32():
    data = pd.DataFrame({"a": [1, 2, 3], "b": [0.5, 1.5, 2.5], "t": [0, 1, 0]})
    ds = kl.Dataset.from_pandas(data, target="t")
    assert ds.train.X.dtype == np.float32


def test_from_pandas_passes_the_task_through():
    data = pd.DataFrame({"a": [1.0, 2.0, 3.0], "t": [0.0, 1.0, 0.0]})
    assert kl.Dataset.from_pandas(data, "t", task="regression").task == "regression"


def test_from_pandas_refuses_an_unknown_target():
    with pytest.raises(DataError, match="target 'label' is not a column"):
        kl.Dataset.from_pandas(frame(), target="label")


def test_from_pandas_refuses_other_objects():
    with pytest.raises(DataError, match="must be a pandas DataFrame"):
        kl.Dataset.from_pandas(np.zeros((2, 2)), target="a")


def test_from_pandas_refuses_missing_targets():
    data = frame()
    data.loc[0, "disease"] = None
    with pytest.raises(NaNError, match="y has missing values"):
        kl.Dataset.from_pandas(data, target="disease")


def test_from_csv_reads_the_file(tmp_path):
    path = tmp_path / "heart.csv"
    frame().to_csv(path, index=False)
    ds = kl.Dataset.from_csv(path, target="disease")
    assert ds.feature_names == ("age", "sex")
    assert ds.n_samples == 4


def test_from_csv_forwards_read_csv_options(tmp_path):
    path = tmp_path / "heart.csv"
    frame().to_csv(path, index=False, sep=";")
    ds = kl.Dataset.from_csv(
        path, target="disease", sep=";", usecols=["sex", "disease"]
    )
    assert ds.feature_names == ("sex",)


def test_from_csv_without_pandas_points_to_the_extra(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "pandas", None)
    with pytest.raises(ImportError, match=r"kitten-learn\[pandas\]"):
        kl.Dataset.from_csv(tmp_path / "missing.csv", target="t")
