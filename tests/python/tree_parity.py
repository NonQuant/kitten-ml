"""Comparing our trees with scikit-learn's without depending on tie-breaking.

With several features, a node can often be split equally well in more than
one way, for instance when either of two features isolates the same row.
scikit-learn breaks such ties through its random feature order and we take
the lowest feature index, so held-out rows that fall between the two choices
can be predicted differently, and which rows do depends on the data, which
differs between standard libraries. With one feature there is no such tie
and held-out predictions agree exactly.

For regression, ties that group the training rows differently are
practically impossible with continuous targets, so the trees must group the
training rows into the same leaves. For classification, Gini scores come
from whole class counts and such ties are common, so most, not all,
held-out predictions must agree.
"""

import numpy as np

MIN_AGREEMENT = 0.9


def leaves(tree, X):
    """Leaf index reached by each row of ``X`` in one of our fitted trees."""
    nodes = tree.tree_
    out = np.empty(len(X), dtype=np.int64)
    for row, x in enumerate(np.asarray(X)):
        node = 0
        while nodes["feature"][node] >= 0:
            value = x[nodes["feature"][node]]
            left = (
                nodes["missing_left"][node]
                if np.isnan(value)
                else value <= nodes["threshold"][node]
            )
            node = nodes["left"][node] if left else nodes["right"][node]
        out[row] = node
    return out


def assert_same_training_leaves(ours, reference, X):
    """Both trees put the rows of ``X`` into the same groups of leaves."""
    pairs = set(zip(leaves(ours, X).tolist(), reference.apply(X).tolist()))
    n_ours = len({mine for mine, _ in pairs})
    n_reference = len({theirs for _, theirs in pairs})
    assert len(pairs) == n_ours == n_reference, (
        f"{n_ours} leaves here and {n_reference} in scikit-learn hold the "
        f"training rows in {len(pairs)} different groups"
    )


def assert_mostly_same_predictions(ours, reference, split):
    """At least ``MIN_AGREEMENT`` of the rows of ``split`` get the same label."""
    agreement = np.mean(ours.predict(split) == reference.predict(split.X))
    assert agreement >= MIN_AGREEMENT, (
        f"only {agreement:.1%} of predictions agree with scikit-learn"
    )
