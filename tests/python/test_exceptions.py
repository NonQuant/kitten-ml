import numpy as np
import pytest

from kittenlearn import _core, exceptions

ERRORS = {
    "DataError": (ValueError,),
    "ShapeError": (exceptions.DataError,),
    "NaNError": (exceptions.DataError,),
    "NaNNotSupportedError": (exceptions.DataError,),
    "FeatureMismatchError": (exceptions.DataError,),
    "SplitError": (ValueError,),
    "DataLeakageError": (ValueError,),
    "TaskMismatchError": (ValueError,),
    "NotFittedError": (ValueError, AttributeError),
    "DivergenceError": (RuntimeError,),
    "FormatVersionError": (ValueError,),
}


@pytest.mark.parametrize("name, bases", ERRORS.items())
def test_errors_follow_the_inheritance_table(name, bases):
    error = getattr(exceptions, name)
    assert issubclass(error, exceptions.KittenLearnError)
    assert all(issubclass(error, base) for base in bases)
    with pytest.raises(error, match="message"):
        raise error("message")


@pytest.mark.parametrize(
    "name", ["RepeatedTestEvaluationWarning", "DuplicateRowsWarning"]
)
def test_warnings_share_a_base_class(name):
    warning = getattr(exceptions, name)
    assert issubclass(warning, exceptions.KittenLearnWarning)
    assert issubclass(warning, UserWarning)


def test_invalid_arguments_from_cpp_stay_value_errors():
    with pytest.raises(ValueError) as caught:
        _core.KNNClassifier(0)
    assert not isinstance(caught.value, exceptions.KittenLearnError)


def test_logic_errors_from_cpp_become_kittenlearn_errors():
    with pytest.raises(exceptions.KittenLearnError, match="must be fitted"):
        _core.KMeans(2).predict(np.zeros((1, 1), dtype=np.float32))
