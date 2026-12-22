"""Saving fitted models and preprocessing steps without pickle.

A saved file is a zip holding ``meta.json`` (format version, classes,
parameters, small values) and ``arrays.npz`` (every NumPy array). Loading
reads arrays with ``allow_pickle=False`` and only rebuilds classes that derive
from ``BaseEstimator``, so a file can never run code.
"""

import importlib
import io
import json
import os
import zipfile
from typing import Any

import numpy as np

from kittenlearn import _core
from kittenlearn.base import BaseEstimator, registered_class
from kittenlearn.exceptions import DataError, FormatVersionError
from kittenlearn.utils.validation import check_is_fitted

FORMAT_VERSION = 1
CORE_MODEL = "_core_model"


def save(estimator: BaseEstimator, path: str | os.PathLike[str]) -> None:
    """Write a fitted model or preprocessing step to ``path``."""
    check_is_fitted(estimator)
    arrays: dict[str, np.ndarray] = {}
    meta = {
        "format_version": FORMAT_VERSION,
        "library_version": _core.__version__,
        "estimator": _encode_estimator(estimator, "", arrays),
    }
    buffer = io.BytesIO()
    np.savez(buffer, **arrays)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("meta.json", json.dumps(meta, indent=1))
        archive.writestr("arrays.npz", buffer.getvalue())


def load(path: str | os.PathLike[str], module: Any = None) -> Any:
    """Read a model or preprocessing step written by ``save``.

    Parameters
    ----------
    path : str or path-like
    module : nn.Module, default=None
        For a ``NeuralNet`` whose module is your own class: an instance built
        as the saved one was. The saved weights are loaded into a copy of it.

    Returns
    -------
    The fitted object, predicting exactly as the one that was saved.

    Raises
    ------
    FormatVersionError
        If the file was written in an unsupported format version.
    DataError
        If the file is not a kitten-learn file, or holds a custom module and
        ``module`` is not given.
    ShapeError
        If the names or shapes of ``module`` differ from the saved weights.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            meta = json.loads(archive.read("meta.json"))
            content = io.BytesIO(archive.read("arrays.npz"))
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
        raise DataError(
            f"{path} is not a saved kitten-learn object: {error}"
        ) from error
    version = meta.get("format_version")
    if version != FORMAT_VERSION:
        raise FormatVersionError(
            f"{path} has format version {version!r}, but this kitten-learn "
            f"({_core.__version__}) reads version {FORMAT_VERSION}"
        )
    with np.load(content, allow_pickle=False) as arrays:
        return _decode_estimator(meta["estimator"], arrays, module)


def _encode_estimator(
    estimator: BaseEstimator, prefix: str, arrays: dict[str, np.ndarray]
) -> dict[str, Any]:
    cls = type(estimator)
    params, attributes = estimator._saved_state()
    attributes.pop(CORE_MODEL, None)
    core = getattr(estimator, CORE_MODEL, None)
    return {
        "class": f"{cls.__module__}.{cls.__qualname__}",
        "params": _encode(params, f"{prefix}params/", arrays),
        "attributes": _encode(attributes, f"{prefix}attributes/", arrays),
        "core_state": None
        if core is None
        else _encode(core.get_state(), f"{prefix}core/", arrays),
    }


def _decode_estimator(
    spec: dict[str, Any], arrays: Any, module: Any = None
) -> BaseEstimator:
    cls = _find_class(spec["class"])
    estimator = cls._from_saved(
        _decode(spec["params"], arrays), _decode(spec["attributes"], arrays), module
    )
    if spec["core_state"] is not None:
        core = estimator._make_core()
        core.set_state(_decode(spec["core_state"], arrays))
        setattr(estimator, CORE_MODEL, core)
    return estimator


def _find_class(name: str) -> type:
    module, _, _ = name.rpartition(".")
    cls = registered_class(name)
    if cls is None and module.split(".")[0] == "kittenlearn":
        importlib.import_module(module)
        cls = registered_class(name)
    if cls is None:
        raise DataError(
            f"the file holds a {name}, which is not defined; import or define it "
            "before loading"
        )
    return cls


def _encode(value: Any, key: str, arrays: dict[str, np.ndarray]) -> Any:
    if isinstance(value, BaseEstimator):
        return {"estimator": _encode_estimator(value, f"{key}/", arrays)}
    if isinstance(value, np.ndarray):
        return _encode_array(value, key, arrays)
    if isinstance(value, np.generic):
        return {"value": value.item()}
    if isinstance(value, dict):
        return {
            "dict": {str(k): _encode(v, f"{key}{k}/", arrays) for k, v in value.items()}
        }
    if isinstance(value, (list, tuple)):
        items = [_encode(item, f"{key}{i}/", arrays) for i, item in enumerate(value)]
        return {"tuple" if isinstance(value, tuple) else "list": items}
    if value is None or isinstance(value, (bool, int, float, str)):
        return {"value": value}
    raise TypeError(f"cannot save a value of type {type(value).__name__} at {key}")


def _encode_array(array: np.ndarray, key: str, arrays: dict[str, np.ndarray]) -> Any:
    if array.dtype != object:
        arrays[key] = array
        return {"array": key}
    # NumPy would turn a mix such as [1.5, "a"] into strings, so only arrays
    # holding a single plain type are stored natively.
    types = {type(item) for item in array.flat}
    if len(types) == 1 and types <= {bool, int, float, str}:
        arrays[key] = np.asarray(array.tolist())
        return {"array": key, "object": True}
    if array.ndim != 1:
        raise TypeError(f"cannot save a {array.ndim}-D object array at {key}")
    return {"object_array": [_plain(item, key) for item in array]}


def _plain(item: Any, key: str) -> Any:
    if isinstance(item, np.generic):
        item = item.item()
    if item is None or isinstance(item, (bool, int, float, str)):
        return item
    raise TypeError(f"cannot save a value of type {type(item).__name__} at {key}")


def _decode(spec: dict[str, Any], arrays: Any) -> Any:
    if "value" in spec:
        return spec["value"]
    if "array" in spec:
        array = arrays[spec["array"]]
        return array.astype(object) if spec.get("object") else array
    if "object_array" in spec:
        values = spec["object_array"]
        array = np.empty(len(values), dtype=object)
        array[:] = values
        return array
    if "estimator" in spec:
        return _decode_estimator(spec["estimator"], arrays)
    if "dict" in spec:
        return {k: _decode(v, arrays) for k, v in spec["dict"].items()}
    if "tuple" in spec:
        return tuple(_decode(item, arrays) for item in spec["tuple"])
    return [_decode(item, arrays) for item in spec["list"]]
