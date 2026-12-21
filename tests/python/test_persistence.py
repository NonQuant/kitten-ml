import json
import pickle
import zipfile

import numpy as np
import pandas as pd
import pytest
from doubles import MeanRegressor, NearestMeanClassifier

import kittenlearn as kl
from kittenlearn import Dataset
from kittenlearn.exceptions import DataError, FormatVersionError, NotFittedError
from kittenlearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    SimpleImputer,
    StandardScaler,
)

RNG = np.random.default_rng(6)
FRAME = pd.DataFrame(
    {
        "size": RNG.normal(10, 3, 90),
        "shape": RNG.choice(["round", "square", "flat"], 90),
        "weight": RNG.normal(2, 1, 90),
    }
)
FRAME.loc[::5, "shape"] = None
FRAME.loc[::4, "weight"] = np.nan
LABELS = np.where(FRAME["size"] > 10, "big", "small")


def fitted_classifier():
    ds = (
        Dataset(FRAME, LABELS)
        .split(seed=7)
        .preprocess(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
            MinMaxScaler(feature_range=(-1, 1)),
        )
    )
    return NearestMeanClassifier().fit(ds), ds


@pytest.mark.guard("G14")
def test_loaded_model_predicts_bit_identically(tmp_path):
    model, ds = fitted_classifier()
    model.save(tmp_path / "model.kl")
    loaded = kl.load(tmp_path / "model.kl")
    np.testing.assert_array_equal(
        loaded.predict_proba(ds.test), model.predict_proba(ds.test)
    )
    np.testing.assert_array_equal(loaded.predict(FRAME), model.predict(FRAME))


def test_loaded_model_keeps_parameters_classes_and_guards(tmp_path):
    model, ds = fitted_classifier()
    model.save(tmp_path / "model.kl")
    loaded = kl.load(tmp_path / "model.kl")
    assert type(loaded) is NearestMeanClassifier
    np.testing.assert_array_equal(loaded.classes_, model.classes_)
    assert loaded.preprocessing_[2].feature_range == (-1, 1)
    assert list(loaded.feature_names_in_) == list(model.feature_names_in_)
    with pytest.raises(kl.exceptions.DataLeakageError):
        loaded.evaluate(ds.train)


@pytest.mark.guard("G14")
def test_loading_never_unpickles(tmp_path, monkeypatch):
    model, _ = fitted_classifier()
    model.save(tmp_path / "model.kl")

    def refuse(*args, **kwargs):
        raise AssertionError("pickle was used")

    monkeypatch.setattr(pickle, "load", refuse)
    monkeypatch.setattr(pickle, "loads", refuse)
    kl.load(tmp_path / "model.kl")
    with zipfile.ZipFile(tmp_path / "model.kl") as archive:
        assert sorted(archive.namelist()) == ["arrays.npz", "meta.json"]
        with archive.open("arrays.npz") as arrays:
            np.load(arrays, allow_pickle=False)


@pytest.mark.guard("G14")
def test_unsupported_format_version_raises(tmp_path):
    model = MeanRegressor(shift=1.5).fit(np.ones((4, 2)), np.arange(4.0))
    model.save(tmp_path / "model.kl")
    with zipfile.ZipFile(tmp_path / "model.kl") as archive:
        meta = json.loads(archive.read("meta.json"))
        arrays = archive.read("arrays.npz")
    meta["format_version"] = 99
    with zipfile.ZipFile(tmp_path / "future.kl", "w") as archive:
        archive.writestr("meta.json", json.dumps(meta))
        archive.writestr("arrays.npz", arrays)
    with pytest.raises(FormatVersionError, match="format version 99"):
        kl.load(tmp_path / "future.kl")


def test_meta_records_class_parameters_and_library_version(tmp_path):
    MeanRegressor(shift=1.5).fit(np.ones((4, 2)), np.arange(4.0)).save(
        tmp_path / "model.kl"
    )
    with zipfile.ZipFile(tmp_path / "model.kl") as archive:
        meta = json.loads(archive.read("meta.json"))
    assert meta["library_version"] == kl.__version__
    assert meta["estimator"]["class"] == "doubles.MeanRegressor"
    assert meta["estimator"]["params"] == {"dict": {"shift": {"value": 1.5}}}


@pytest.mark.parametrize(
    "step",
    [
        StandardScaler(),
        MinMaxScaler(),
        SimpleImputer(strategy="median"),
        SimpleImputer(strategy="constant"),
        OneHotEncoder(),
    ],
)
def test_preprocessing_steps_round_trip(tmp_path, step):
    text_rows = SimpleImputer(strategy="most_frequent").fit_transform(FRAME)
    numeric_rows = OneHotEncoder().fit_transform(text_rows)
    numeric_rows[::6, 0] = np.nan
    rows = text_rows if isinstance(step, OneHotEncoder) else numeric_rows
    step.fit(rows)
    step.save(tmp_path / "step.kl")
    np.testing.assert_array_equal(
        kl.load(tmp_path / "step.kl").transform(rows), step.transform(rows)
    )


def test_saving_an_unfitted_model_raises():
    with pytest.raises(NotFittedError):
        MeanRegressor().save("never-written.kl")


def test_a_file_that_is_not_a_saved_object_is_refused(tmp_path):
    (tmp_path / "notes.kl").write_text("hello")
    with pytest.raises(DataError, match="not a saved kitten-learn object"):
        kl.load(tmp_path / "notes.kl")


def test_an_unknown_class_is_refused(tmp_path):
    MeanRegressor().fit(np.ones((4, 2)), np.arange(4.0)).save(tmp_path / "model.kl")
    with zipfile.ZipFile(tmp_path / "model.kl") as archive:
        meta = json.loads(archive.read("meta.json"))
        arrays = archive.read("arrays.npz")
    meta["estimator"]["class"] = "os.system"
    with zipfile.ZipFile(tmp_path / "evil.kl", "w") as archive:
        archive.writestr("meta.json", json.dumps(meta))
        archive.writestr("arrays.npz", arrays)
    with pytest.raises(DataError, match="os.system, which is not defined"):
        kl.load(tmp_path / "evil.kl")


def test_mixed_object_values_keep_their_types(tmp_path):
    imputer = SimpleImputer(strategy="most_frequent").fit(FRAME)
    imputer.save(tmp_path / "imputer.kl")
    loaded = kl.load(tmp_path / "imputer.kl").statistics_
    assert [type(value) for value in loaded] == [float, str, float]
    assert loaded.tolist() == imputer.statistics_.tolist()
