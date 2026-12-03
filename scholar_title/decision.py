"""Shared conventions for binary development labels and title-level decisions."""
from collections.abc import Callable, Sequence

import numpy as np


def binary_labels(values):
    labels = np.asarray(values)
    if labels.ndim != 1 or not np.isin(labels, (0, 1)).all():
        raise ValueError("Expected binary labels with 0=correct and 1=wrong")
    return labels.astype(np.int64, copy=False)


def title_margins(titles: Sequence[str], score_nonempty: Callable):
    """Return nonempty model margins and the reserved positive rank for blank text.

    Only the public decision-score interface uses the finite sentinel. Prediction
    artifacts keep raw_margin null for rule decisions and use bounded score 1.
    """
    nonempty = [i for i, title in enumerate(titles) if title.strip()]
    margins = np.full(len(titles), np.finfo(np.float64).max)
    if nonempty:
        margins[nonempty] = score_nonempty([titles[i] for i in nonempty])
    return margins
