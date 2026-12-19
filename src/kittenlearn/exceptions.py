"""Errors and warnings raised by kitten-learn."""


class KittenLearnError(Exception):
    """Base class of every kitten-learn error."""


class DataError(KittenLearnError, ValueError):
    """Input is malformed: wrong rank, ragged, non-numeric, mismatched or empty."""


class ShapeError(DataError):
    """Counts of rows or columns disagree between objects."""


class NaNError(DataError):
    """Input holds missing values that have not been allowed."""


class NaNNotSupportedError(DataError):
    """A model cannot handle the missing values it was given."""


class FeatureMismatchError(DataError):
    """Column names or their order differ from fit time."""


class SplitError(KittenLearnError, ValueError):
    """A split is missing, repeated, empty or lacks a class."""


class DataLeakageError(KittenLearnError, ValueError):
    """Training data would leak into an evaluation or a fitted step."""


class TaskMismatchError(KittenLearnError, ValueError):
    """A model does not fit the task of a dataset, or the task is ambiguous."""


class NotFittedError(KittenLearnError, ValueError, AttributeError):
    """A model or preprocessing step is used before ``fit``."""


class DivergenceError(KittenLearnError, RuntimeError):
    """A loss or weight became NaN or infinite during training."""


class FormatVersionError(KittenLearnError, ValueError):
    """A saved file has an unsupported format version."""


class KittenLearnWarning(UserWarning):
    """Base class of every kitten-learn warning."""


class RepeatedTestEvaluationWarning(KittenLearnWarning):
    """A model has been evaluated on the same test split before."""


class DuplicateRowsWarning(KittenLearnWarning):
    """Identical rows appear on both sides of a split."""
