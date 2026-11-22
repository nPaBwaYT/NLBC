"""Comparison of fuzzy numbers."""

from __future__ import annotations

import numpy as np

from fuzzy_binomial.exceptions import InvalidFuzzyNumberError
from fuzzy_binomial.metrics.distance import Metric, distance
from fuzzy_binomial.models.discrete import ATOL, FuzzyNumberLike, as_discrete, quantize


def _sign(x: float, y: float) -> int:
    if abs(x - y) <= ATOL:
        return 0
    return -1 if x < y else 1


def compare_by_centroid(a: FuzzyNumberLike, b: FuzzyNumberLike) -> int:
    """-1 / 0 / 1 by comparing centroids."""
    return _sign(as_discrete(a).centroid(), as_discrete(b).centroid())


def _support_bounds(f: FuzzyNumberLike) -> tuple[float, float]:
    s = as_discrete(f).support()
    if s.size == 0:
        raise InvalidFuzzyNumberError("support is empty")
    return float(s.min()), float(s.max())


def compare_by_support(a: FuzzyNumberLike, b: FuzzyNumberLike) -> int:
    """-1 / 0 / 1 lexicographically by (min, max) of the support."""
    (amin, amax), (bmin, bmax) = _support_bounds(a), _support_bounds(b)
    return _sign(amin, bmin) or _sign(amax, bmax)


def membership_distance(a: FuzzyNumberLike, b: FuzzyNumberLike, metric: str | Metric = "euclidean") -> float:
    """Distance between membership functions."""
    return distance(a, b, metric)


def _positive(f: FuzzyNumberLike) -> tuple[np.ndarray, np.ndarray]:
    d = as_discrete(f)
    m = d.mus > 0.0
    if not m.any():
        raise InvalidFuzzyNumberError("support is empty")
    return d.xs[m], d.mus[m]


def possibility_leq(a: FuzzyNumberLike, b: FuzzyNumberLike) -> float:
    """Poss(A <= B) = max over x <= y of min(mu_A(x), mu_B(y))."""
    xa, ma = _positive(a)
    xb, mb = _positive(b)
    pref = np.maximum.accumulate(ma)
    idx = np.searchsorted(quantize(xa), quantize(xb), side="right") - 1
    ok = idx >= 0
    if not ok.any():
        return 0.0
    return float(np.max(np.minimum(pref[idx[ok]], mb[ok])))


def possibility_gt(a: FuzzyNumberLike, b: FuzzyNumberLike) -> float:
    """Poss(A > B) = max over x > y of min(mu_A(x), mu_B(y))."""
    xa, ma = _positive(a)
    xb, mb = _positive(b)
    pref = np.maximum.accumulate(mb)
    idx = np.searchsorted(quantize(xb), quantize(xa), side="left") - 1
    ok = idx >= 0
    if not ok.any():
        return 0.0
    return float(np.max(np.minimum(ma[ok], pref[idx[ok]])))


def necessity_leq(a: FuzzyNumberLike, b: FuzzyNumberLike) -> float:
    """Nec(A <= B) = 1 - Poss(A > B)."""
    return 1.0 - possibility_gt(a, b)


def compare(a: FuzzyNumberLike, b: FuzzyNumberLike) -> dict[str, float | int]:
    """All comparison measures at once (keys are self-explanatory)."""
    return {
        "centroid_a": as_discrete(a).centroid(),
        "centroid_b": as_discrete(b).centroid(),
        "compare_by_centroid": compare_by_centroid(a, b),
        "compare_by_support": compare_by_support(a, b),
        "distance": membership_distance(a, b),
        "possibility_leq_ab": possibility_leq(a, b),
        "possibility_leq_ba": possibility_leq(b, a),
        "necessity_leq_ab": necessity_leq(a, b),
        "necessity_leq_ba": necessity_leq(b, a),
    }
