from collections.abc import Iterator, Mapping, Sequence


class History(Mapping[str, list[float]]):
    """Per-epoch values of a training run, such as ``history["val_loss"]``.

    Parameters
    ----------
    values : mapping of str to sequence of float, default=None
        Values to start from.
    """

    def __init__(self, values: Mapping[str, Sequence[float]] | None = None) -> None:
        self._values = {name: list(series) for name, series in (values or {}).items()}

    def append(self, logs: Mapping[str, float]) -> None:
        """Record the values of one epoch."""
        if self._values and logs.keys() != self._values.keys():
            raise ValueError(
                f"an epoch must record {list(self._values)}, got {list(logs)}"
            )
        for name, value in logs.items():
            self._values.setdefault(name, []).append(float(value))

    @property
    def epochs(self) -> int:
        return len(next(iter(self._values.values()), []))

    def __getitem__(self, name: str) -> list[float]:
        return list(self._values[name])

    def __iter__(self) -> Iterator[str]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __repr__(self) -> str:
        return f"History(epochs={self.epochs}, values={list(self._values)})"
