"""Catalog coverage and exposure-inequality (Gini) metrics, computed from top-K exposure tallies
produced by evaluation.evaluate_per_user_at_k.
"""

from __future__ import annotations

import numpy as np

from .evaluation import PAD_ITEM_IDX


def gini_coefficient(counts: np.ndarray) -> float:
    """0 = every item gets identical exposure, 1 = exposure fully concentrated on one item.
    Computed over the full vector (zero-exposure items included), since the point is to
    capture inequality across the whole catalog, not just the items that got any exposure."""
    x = np.sort(counts.astype(np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    cum = np.cumsum(x)
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * cum[-1])) - (n + 1) / n)


def coverage_and_gini(exposure_counts: np.ndarray, n_items: int) -> tuple[float, float]:
    """exposure_counts is indexed 0..n_items (pad at 0); coverage/gini are computed over the
    real catalog only (indices 1..n_items)."""
    item_counts = exposure_counts.copy()
    item_counts[PAD_ITEM_IDX] = 0
    real_counts = item_counts[1 : n_items + 1]
    coverage = float(np.count_nonzero(real_counts)) / n_items
    return coverage, gini_coefficient(real_counts)
