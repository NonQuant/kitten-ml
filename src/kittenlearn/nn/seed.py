import itertools

from kittenlearn.utils.validation import check_number

_seeds = itertools.count()


def manual_seed(seed: int) -> None:
    """Restart the sequence that seeds layers created without a ``seed``.

    Parameters
    ----------
    seed : int
        Seed of the next such layer; each one after it gets the next integer.
    """
    global _seeds
    check_seed(seed)
    _seeds = itertools.count(int(seed))


def next_seed() -> int:
    return next(_seeds) % 2**32


def check_seed(seed: object) -> None:
    check_number("seed", seed, integer=True, minimum=0)
    if seed >= 2**32:
        raise ValueError(f"seed must be below 2**32, got {seed}")
