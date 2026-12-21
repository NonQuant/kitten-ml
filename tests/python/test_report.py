import pytest

from kittenlearn.metrics import Report

SINGLE = Report({"LogisticRegression": {"accuracy": 0.91234, "f1": 0.8}})
TABLE = Report(
    {
        "LogisticRegression": {"accuracy": 0.9, "fit_seconds": 0.0123},
        "DecisionTreeClassifier": {"accuracy": 0.85, "fit_seconds": 0.5},
    }
)


def test_single_row_report_returns_a_metric_value():
    assert SINGLE["accuracy"] == pytest.approx(0.91234)


def test_table_report_returns_a_metric_per_row():
    assert TABLE["accuracy"] == {
        "LogisticRegression": 0.9,
        "DecisionTreeClassifier": 0.85,
    }


def test_row_and_metric_key_returns_one_value():
    assert TABLE["DecisionTreeClassifier", "fit_seconds"] == 0.5


def test_unknown_metric_names_the_available_ones():
    with pytest.raises(KeyError, match=r"no metric 'recall'.*'accuracy', 'f1'"):
        SINGLE["recall"]


def test_unknown_row_names_the_available_ones():
    with pytest.raises(KeyError, match="no row 'KMeans'"):
        TABLE["KMeans", "accuracy"]


def test_to_dict_is_flat_for_one_row_and_nested_otherwise():
    assert SINGLE.to_dict() == {"accuracy": 0.91234, "f1": 0.8}
    assert TABLE.to_dict()["LogisticRegression"] == {
        "accuracy": 0.9,
        "fit_seconds": 0.0123,
    }


def test_repr_is_an_aligned_table_with_four_decimals():
    assert repr(TABLE) == (
        "                        accuracy  fit_seconds\n"
        "LogisticRegression        0.9000       0.0123\n"
        "DecisionTreeClassifier    0.8500       0.5000"
    )


def test_rows_must_share_metrics():
    with pytest.raises(ValueError, match="row 'b' has metrics"):
        Report({"a": {"accuracy": 1.0}, "b": {"f1": 1.0}})


def test_empty_report_is_refused():
    with pytest.raises(ValueError, match="at least one row"):
        Report({})


def test_metrics_and_rows_are_listed_in_order():
    assert TABLE.metrics == ("accuracy", "fit_seconds")
    assert TABLE.rows == ("LogisticRegression", "DecisionTreeClassifier")
    assert len(TABLE) == 2
