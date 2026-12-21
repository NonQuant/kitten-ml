from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kittenlearn import _core
from kittenlearn.exceptions import DataError, NaNError, ShapeError
from kittenlearn.utils.validation import _as_numpy, _has_missing

AVERAGES = ("binary", "macro", None)


def accuracy_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """Fraction of predictions equal to the true labels.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
        Labels of any type that ``numpy.unique`` can sort.

    Returns
    -------
    float
    """
    truth, prediction, _ = _encode_pair(y_true, y_pred)
    return _core.accuracy(truth, prediction)


def confusion_matrix(
    y_true: ArrayLike, y_pred: ArrayLike, *, labels: ArrayLike | None = None
) -> np.ndarray:
    """Count each pair of true and predicted label.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
    labels : array-like, default=None
        Row and column order; defaults to the sorted labels of both inputs.

    Returns
    -------
    ndarray of shape (n_labels, n_labels)
        Entry ``[i, j]`` counts samples of label ``i`` predicted as ``j``.
    """
    truth, prediction, classes = _encode_pair(y_true, y_pred, labels)
    counts, present = _core.confusion_matrix(truth, prediction)
    matrix = np.zeros((len(classes), len(classes)), dtype=np.int64)
    matrix[np.ix_(present, present)] = counts
    return matrix


def precision_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = 1,
    average: str | None = "binary",
) -> float | np.ndarray:
    """Fraction of predictions of a class that are correct.

    A class that is never predicted scores 0.

    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_samples,)
    pos_label : label, default=1
        The positive class when ``average="binary"``.
    average : {"binary", "macro"} or None, default="binary"
        ``"binary"`` scores ``pos_label`` only, ``"macro"`` averages the
        classes with equal weight, ``None`` returns one score per class.

    Returns
    -------
    float, or ndarray of shape (n_classes,) when ``average=None``
    """
    return _class_score(0, y_true, y_pred, pos_label, average)


def recall_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = 1,
    average: str | None = "binary",
) -> float | np.ndarray:
    """Fraction of samples of a class that are predicted as that class.

    Parameters are as in ``precision_score``. A class with no samples scores 0.
    """
    return _class_score(1, y_true, y_pred, pos_label, average)


def f1_score(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    *,
    pos_label: Any = 1,
    average: str | None = "binary",
) -> float | np.ndarray:
    """Harmonic mean of precision and recall.

    Parameters are as in ``precision_score``.
    """
    return _class_score(2, y_true, y_pred, pos_label, average)


def roc_auc_score(
    y_true: ArrayLike,
    y_score: ArrayLike,
    *,
    multi_class: str = "raise",
    labels: ArrayLike | None = None,
) -> float:
    """Area under the ROC curve; tied scores count one half.

    Parameters
    ----------
    y_true : array-like of shape (n_samples,)
    y_score : array-like of shape (n_samples,) or (n_samples, n_classes)
        For two classes, the score of the greater label, or one column per
        class. For more classes, one column per class in sorted label order,
        such as the output of ``predict_proba``.
    multi_class : {"raise", "ovr"}, default="raise"
        ``"ovr"`` averages the one-vs-rest areas of every class; ``"raise"``
        refuses more than two classes, as scikit-learn does.
    labels : array-like, default=None
        The classes in column order; defaults to the sorted labels of
        ``y_true``.

    Returns
    -------
    float

    Raises
    ------
    ValueError
        If ``y_true`` holds a single class.
    """
    if multi_class not in ("raise", "ovr"):
        raise ValueError(f"multi_class must be 'raise' or 'ovr', got {multi_class!r}")
    truth, classes = _encode(_labels(y_true, "y_true"), labels, "y_true")
    scores = np.asarray(_as_numpy(y_score, "y_score"), dtype=np.float64)
    if len(scores) != len(truth):
        raise ShapeError(
            f"y_true and y_score must have the same length, got {len(truth)} "
            f"and {len(scores)}"
        )
    if len(classes) == 2:
        positive = scores if scores.ndim == 1 else _two_columns(scores)[:, 1]
        return _core.roc_auc(truth, positive)
    if multi_class == "raise":
        raise ValueError(
            f"y_true has {len(classes)} classes; pass multi_class='ovr' to average "
            "one-vs-rest areas"
        )
    if scores.ndim != 2 or scores.shape[1] != len(classes):
        raise ShapeError(
            f"y_score must have one column per class ({len(classes)}), got shape "
            f"{scores.shape}"
        )
    return _core.roc_auc_ovr(truth, scores)


def _two_columns(scores: np.ndarray) -> np.ndarray:
    if scores.ndim != 2 or scores.shape[1] != 2:
        raise ShapeError(
            "for two classes y_score must be 1-D or have two columns, got shape "
            f"{scores.shape}"
        )
    return scores


def _class_score(
    which: int, y_true: ArrayLike, y_pred: ArrayLike, pos_label: Any, average: Any
) -> float | np.ndarray:
    if average not in AVERAGES:
        raise ValueError(f"average must be one of {AVERAGES}, got {average!r}")
    truth, prediction, classes = _encode_pair(y_true, y_pred)
    per_class = _core.class_scores(truth, prediction, len(classes))[which]
    if average is None:
        return per_class
    if average == "macro":
        return _core.macro_average(per_class)
    return float(per_class[_positive_index(classes, pos_label)])


def _positive_index(classes: np.ndarray, pos_label: Any) -> int:
    if len(classes) > 2:
        raise ValueError(
            f"average='binary' needs at most 2 labels, got {len(classes)}; pass "
            "average='macro' or average=None"
        )
    matches = np.flatnonzero(classes == pos_label)
    if not len(matches):
        raise ValueError(
            f"pos_label={pos_label!r} is not a label; labels are {classes.tolist()}"
        )
    return int(matches[0])


def _encode_pair(
    y_true: ArrayLike, y_pred: ArrayLike, labels: ArrayLike | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    truth, prediction = _labels(y_true, "y_true"), _labels(y_pred, "y_pred")
    if len(truth) != len(prediction):
        raise ShapeError(
            f"y_true and y_pred must have the same length, got {len(truth)} and "
            f"{len(prediction)}"
        )
    if labels is None:
        labels = _sorted_union(truth, prediction)
    truth_codes, classes = _encode(truth, labels, "y_true")
    prediction_codes, _ = _encode(prediction, classes, "y_pred")
    return truth_codes, prediction_codes, classes


def _labels(values: ArrayLike, name: str) -> np.ndarray:
    array = _as_numpy(values, name)
    if array.ndim != 1:
        raise DataError(f"{name} must be 1-D, got shape {array.shape}")
    if array.size == 0:
        raise DataError(f"{name} must not be empty")
    if _has_missing(array):
        raise NaNError(f"{name} has missing values")
    return array


def _sorted_union(*arrays: np.ndarray) -> np.ndarray:
    try:
        return np.unique(np.concatenate(arrays))
    except TypeError as error:
        raise DataError(f"labels must be of one comparable type: {error}") from error


def _encode(
    values: np.ndarray, labels: ArrayLike | None, name: str
) -> tuple[np.ndarray, np.ndarray]:
    classes = _sorted_union(values) if labels is None else np.asarray(labels)
    order = np.argsort(classes, kind="stable")
    positions = np.searchsorted(classes[order], values)
    positions = np.minimum(positions, len(classes) - 1)
    found = classes[order][positions] == values
    if not np.all(found):
        unknown = np.unique(values[~found]).tolist()
        raise ValueError(f"{name} holds labels {unknown} that are not in labels")
    return order[positions].astype(np.int32), classes
