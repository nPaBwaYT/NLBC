"""Membership normalization strategies and log-pmf of the binomial law."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np
from scipy.stats import binom


@runtime_checkable
class MembershipNormalizer(Protocol):
    """Turns a vector of log-pmf values into membership degrees."""

    def __call__(self, log_pmf: np.ndarray) -> np.ndarray: ...


class MaxNormalizer:
    """mu(k) = exp(logpmf(k) - max_j logpmf(j)); the height is always 1."""

    name = "max"

    def __call__(self, log_pmf: np.ndarray) -> np.ndarray:
        log_pmf = np.asarray(log_pmf, dtype=float)
        mu = np.exp(log_pmf - np.max(log_pmf))
        return np.clip(mu, 0.0, 1.0)

    def __repr__(self) -> str:
        return "MaxNormalizer()"


class SumNormalizer:
    """mu(k) = pmf(k), no stretching to height 1."""

    name = "sum"

    def __call__(self, log_pmf: np.ndarray) -> np.ndarray:
        return np.clip(np.exp(np.asarray(log_pmf, dtype=float)), 0.0, 1.0)

    def __repr__(self) -> str:
        return "SumNormalizer()"


def binomial_log_pmf(n: int, p: float) -> np.ndarray:
    """log Binomial(n, p) pmf on 0..n with explicit branches for p in {0, 1}."""
    if p == 0.0:
        out = np.full(n + 1, -np.inf)
        out[0] = 0.0
        return out
    if p == 1.0:
        out = np.full(n + 1, -np.inf)
        out[n] = 0.0
        return out
    return np.asarray(binom.logpmf(np.arange(n + 1), n, p), dtype=float)
