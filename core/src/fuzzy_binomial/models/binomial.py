"""Binomial fuzzy number."""

from __future__ import annotations

import math
import numbers
import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import binom

from fuzzy_binomial.exceptions import InvalidParameterError
from fuzzy_binomial.models._mixin import FuzzyArithmeticMixin
from fuzzy_binomial.models.discrete import DiscreteFuzzyNumber
from fuzzy_binomial.models.membership import (
    MaxNormalizer,
    MembershipNormalizer,
    SumNormalizer,
    binomial_log_pmf,
)


class BinomialFuzzyNumber(FuzzyArithmeticMixin):
    """Fuzzy number with membership proportional to the Binomial(n, p) pmf.

    By default mu(k) = pmf(k) / max_j pmf(j) (computed in log space) on {0..n}.
    """

    def __init__(self, n: int, p: float, normalizer: MembershipNormalizer | None = None):
        if isinstance(n, bool) or not isinstance(n, numbers.Integral):
            raise InvalidParameterError(f"n must be an integer, got {n!r}")
        if int(n) < 1:
            raise InvalidParameterError(f"n must be >= 1, got {n}")
        if isinstance(p, bool) or not isinstance(p, numbers.Real):
            raise InvalidParameterError(f"p must be a real number, got {p!r}")
        pf = float(p)
        if math.isnan(pf) or not (0.0 <= pf <= 1.0):
            raise InvalidParameterError(f"p must lie in [0, 1], got {p!r}")
        self._n = int(n)
        self._p = pf
        self._normalizer: MembershipNormalizer = normalizer or MaxNormalizer()
        mu = np.asarray(self._normalizer(binomial_log_pmf(self._n, pf)), dtype=float)
        mu.setflags(write=False)
        self._mu = mu
        self._k = np.arange(self._n + 1)
        self._k.setflags(write=False)
        self._discrete: DiscreteFuzzyNumber | None = None

    @property
    def n(self) -> int:
        """Number of trials."""
        return self._n

    @property
    def p(self) -> float:
        """Success probability."""
        return self._p

    def membership(self, k: int | ArrayLike) -> float | np.ndarray:
        """mu(k); 0 outside {0..n} (and for non-integer k)."""
        arr = np.asarray(k, dtype=float)
        ok = (arr >= 0) & (arr <= self._n) & (arr == np.rint(arr))
        idx = np.clip(np.rint(np.where(ok, arr, 0.0)).astype(int), 0, self._n)
        out = np.where(ok, self._mu[idx], 0.0)
        return float(out) if arr.ndim == 0 else out

    def distribution(self) -> tuple[np.ndarray, np.ndarray]:
        """(k, mu) over the whole domain."""
        return self._k, self._mu

    def domain(self) -> np.ndarray:
        """0..n."""
        return self._k

    def support(self) -> np.ndarray:
        """k with mu > 0."""
        return self._k[self._mu > 0.0]

    def height(self) -> float:
        """max mu."""
        return float(self._mu.max())

    def mode(self) -> int:
        """argmax mu (the smaller k on ties)."""
        return int(np.argmax(self._mu))

    def modes(self) -> np.ndarray:
        """All k with mu equal to the height."""
        return self._k[self._mu >= self.height() - 1e-12]

    def centroid(self) -> float:
        """sum(k * mu) / sum(mu)."""
        return float(np.dot(self._k, self._mu) / self._mu.sum())

    def statistics(self) -> dict[str, float]:
        """Binomial moments (scipy) plus fuzzy characteristics.

        Skewness/kurtosis are NaN for the degenerate p in {0, 1}.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mean, var, skew, kurt = binom.stats(self._n, self._p, moments="mvsk")
        sup = self.support()
        return {
            "mean": float(self._n * self._p),
            "variance": float(var),
            "std": float(math.sqrt(float(var))),
            "skewness": float(skew),
            "kurtosis": float(kurt),
            "mode": float(self.mode()),
            "centroid": self.centroid(),
            "support_min": float(sup.min()),
            "support_max": float(sup.max()),
            "height": self.height(),
            "cardinality": float(self._mu.sum()),
        }

    def to_discrete(self) -> DiscreteFuzzyNumber:
        """DiscreteFuzzyNumber over the full domain {0..n}."""
        if self._discrete is None:
            self._discrete = DiscreteFuzzyNumber.from_arrays(self._k.astype(float), self._mu)
        return self._discrete

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation (a SumNormalizer is recorded, custom ones are not)."""
        d: dict[str, Any] = {"type": "binomial", "n": self._n, "p": self._p}
        if isinstance(self._normalizer, SumNormalizer):
            d["normalizer"] = "sum"
        return d

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> BinomialFuzzyNumber:
        """Inverse of :meth:`to_dict`."""
        name = d.get("normalizer", "max")
        if name == "max":
            normalizer: MembershipNormalizer = MaxNormalizer()
        elif name == "sum":
            normalizer = SumNormalizer()
        else:
            raise InvalidParameterError(f"unknown normalizer {name!r}")
        return cls(d["n"], d["p"], normalizer)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, BinomialFuzzyNumber):
            return NotImplemented
        return self._n == other._n and self._p == other._p

    def __hash__(self) -> int:
        return hash((self._n, self._p))

    def __repr__(self) -> str:
        return f"BinomialFuzzyNumber(n={self._n}, p={self._p!r})"
