from collections.abc import Mapping

import numpy as np


class Report:
    """Named metric values for one or more models, printed as a table.

    ``evaluate`` returns a report with one row; ``compare`` returns one row
    per model.

    Parameters
    ----------
    rows : mapping of str to mapping of str to float
        Row name, usually the model, to its metric values. Every row must
        have the same metrics.
    """

    def __init__(self, rows: Mapping[str, Mapping[str, float]]) -> None:
        if not rows:
            raise ValueError("a report needs at least one row")
        self._rows = {
            str(name): {str(key): float(value) for key, value in values.items()}
            for name, values in rows.items()
        }
        first = next(iter(self._rows.values()))
        self._metrics = tuple(first)
        for name, values in self._rows.items():
            if tuple(values) != self._metrics:
                raise ValueError(
                    f"row {name!r} has metrics {list(values)}, expected "
                    f"{list(self._metrics)}"
                )

    @property
    def metrics(self) -> tuple[str, ...]:
        return self._metrics

    @property
    def rows(self) -> tuple[str, ...]:
        return tuple(self._rows)

    def __getitem__(self, key: str | tuple[str, str]) -> float | dict[str, float]:
        """Look up a metric.

        ``report["f1"]`` gives the value for a one-row report and a dict of
        row name to value otherwise; ``report["LogisticRegression", "f1"]``
        gives one value.
        """
        if isinstance(key, tuple):
            row, metric = key
            return self._row(row)[self._check_metric(metric)]
        metric = self._check_metric(key)
        values = {name: row[metric] for name, row in self._rows.items()}
        return next(iter(values.values())) if len(values) == 1 else values

    def to_dict(self) -> dict[str, float] | dict[str, dict[str, float]]:
        """Return ``{metric: value}`` for one row, else ``{row: {metric: value}}``."""
        if len(self._rows) == 1:
            return dict(next(iter(self._rows.values())))
        return {name: dict(row) for name, row in self._rows.items()}

    def __len__(self) -> int:
        return len(self._rows)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Report) and self._rows == other._rows

    def __repr__(self) -> str:
        header = ["", *self._metrics]
        lines = [header] + [
            [name, *(_format(row[metric]) for metric in self._metrics)]
            for name, row in self._rows.items()
        ]
        widths = [max(len(line[i]) for line in lines) for i in range(len(header))]
        return "\n".join(
            "  ".join(
                cell.ljust(width) if i == 0 else cell.rjust(width)
                for i, (cell, width) in enumerate(zip(line, widths))
            ).rstrip()
            for line in lines
        )

    def _row(self, name: str) -> dict[str, float]:
        if name not in self._rows:
            raise KeyError(f"no row {name!r}; rows are {list(self._rows)}")
        return self._rows[name]

    def _check_metric(self, metric: str) -> str:
        if metric not in self._metrics:
            raise KeyError(f"no metric {metric!r}; metrics are {list(self._metrics)}")
        return metric


def _format(value: float) -> str:
    return "nan" if np.isnan(value) else f"{value:.4f}"
