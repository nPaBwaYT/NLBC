"""Discrete fuzzy number and the shared point-merging helper."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Protocol, runtime_checkable

import numpy as np
from numpy.typing import ArrayLike

from fuzzy_binomial.exceptions import InvalidFuzzyNumberError
from fuzzy_binomial.models._mixin import FuzzyArithmeticMixin

ATOL: float = 1e-9
"""Points closer than ATOL are considered the same point."""


def quantize(xs: ArrayLike) -> np.ndarray:
    """Quantization key ``round(x / ATOL)`` (float64) used to compare points."""
    return np.rint(np.asarray(xs, dtype=float) / ATOL)


def merge_points(xs: np.ndarray, mus: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge coinciding points (same quantization key) taking the max membership.

    Returns points sorted by x. The representative x of a group is the one of its
    member with the largest membership (first in input order on ties).
    """
    xs = np.asarray(xs, dtype=float).ravel()
    mus = np.asarray(mus, dtype=float).ravel()
    q = quantize(xs)
    order = np.lexsort((-mus, q))  # by q, then by mu descending (stable)
    qs = q[order]
    starts = np.ones(qs.shape, dtype=bool)
    starts[1:] = qs[1:] != qs[:-1]
    pick = order[starts]
    return xs[pick] + 0.0, mus[pick]


class DiscreteFuzzyNumber(FuzzyArithmeticMixin):
    """Fuzzy number given by finitely many points (x, mu(x)).

    Points are sorted by x; points closer than ATOL are merged (max membership).
    """

    xs: np.ndarray
    mus: np.ndarray

    def __init__(self, points: Iterable[tuple[float, float]] | Mapping[float, float]):
        items = list(points.items()) if isinstance(points, Mapping) else list(points)
        if not items:
            raise InvalidFuzzyNumberError("fuzzy number must contain at least one point")
        try:
            arr = np.asarray(items, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InvalidFuzzyNumberError(f"cannot read points: {exc}") from exc
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise InvalidFuzzyNumberError("points must be pairs (x, mu)")
        self._build(arr[:, 0], arr[:, 1])

    @classmethod
    def from_arrays(cls, xs: ArrayLike, mus: ArrayLike) -> DiscreteFuzzyNumber:
        """Build from parallel arrays of x values and memberships."""
        try:
            x = np.asarray(xs, dtype=float)
            m = np.asarray(mus, dtype=float)
        except (TypeError, ValueError) as exc:
            raise InvalidFuzzyNumberError(f"cannot read arrays: {exc}") from exc
        if x.ndim != 1 or m.ndim != 1:
            raise InvalidFuzzyNumberError("xs and mus must be one-dimensional")
        if x.shape != m.shape:
            raise InvalidFuzzyNumberError("xs and mus must have the same length")
        obj = cls.__new__(cls)
        obj._build(x, m)
        return obj

    def _build(self, xs: np.ndarray, mus: np.ndarray) -> None:
        if xs.size == 0:
            raise InvalidFuzzyNumberError("fuzzy number must contain at least one point")
        if not (np.all(np.isfinite(xs)) and np.all(np.isfinite(mus))):
            raise InvalidFuzzyNumberError("x and mu must be finite (no NaN/inf)")
        if np.any(mus < 0.0) or np.any(mus > 1.0):
            raise InvalidFuzzyNumberError("membership degrees must lie in [0, 1]")
        x, m = merge_points(xs, mus)
        x.setflags(write=False)
        m.setflags(write=False)
        self.xs = x
        self.mus = m

    def membership(self, x: float | ArrayLike) -> float | np.ndarray:
        """mu(x); 0 for x that is not a point of the number (within ATOL)."""
        arr = np.asarray(x, dtype=float)
        flat = arr.ravel()
        out = np.zeros(flat.shape)
        idx = np.searchsorted(self.xs, flat)
        for shift in (0, -1):
            j = np.clip(idx + shift, 0, self.xs.size - 1)
            hit = np.abs(self.xs[j] - flat) <= ATOL
            out = np.where(hit, np.maximum(out, self.mus[j]), out)
        if arr.ndim == 0:
            return float(out[0])
        return out.reshape(arr.shape)

    def support(self) -> np.ndarray:
        """x values with mu > 0."""
        return self.xs[self.mus > 0.0]

    def height(self) -> float:
        """max mu."""
        return float(self.mus.max())

    def is_normal(self) -> bool:
        """True if the height equals 1."""
        return bool(abs(self.height() - 1.0) <= 1e-12)

    def modes(self) -> np.ndarray:
        """x values where mu equals the height."""
        h = self.height()
        return self.xs[self.mus >= h - 1e-12]

    def centroid(self) -> float:
        """sum(x * mu) / sum(mu)."""
        total = float(self.mus.sum())
        if total <= 0.0:
            raise InvalidFuzzyNumberError("centroid undefined: all memberships are zero")
        return float(np.dot(self.xs, self.mus) / total)

    def alpha_cut(self, alpha: float) -> np.ndarray:
        """x values with mu >= alpha (and mu > 0), alpha in [0, 1]."""
        if not (0.0 <= alpha <= 1.0):
            raise InvalidFuzzyNumberError("alpha must lie in [0, 1]")
        return self.xs[(self.mus >= alpha) & (self.mus > 0.0)]

    def to_discrete(self) -> DiscreteFuzzyNumber:
        """Return self."""
        return self

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation."""
        return {"type": "discrete", "xs": self.xs.tolist(), "mus": self.mus.tolist()}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> DiscreteFuzzyNumber:
        """Inverse of :meth:`to_dict`."""
        return cls.from_arrays(d["xs"], d["mus"])

    def __len__(self) -> int:
        return int(self.xs.size)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DiscreteFuzzyNumber):
            return NotImplemented
        return (
            self.xs.shape == other.xs.shape
            and bool(np.all(np.abs(self.xs - other.xs) <= ATOL))
            and bool(np.all(np.abs(self.mus - other.mus) <= ATOL))
        )

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        body = ", ".join(f"{x:g}/{m:.4g}" for x, m in zip(self.xs[:6], self.mus[:6]))
        more = ", ..." if len(self) > 6 else ""
        return f"DiscreteFuzzyNumber({len(self)} points: {body}{more})"


@runtime_checkable
class FuzzyNumberLike(Protocol):
    """Anything convertible to a :class:`DiscreteFuzzyNumber`."""

    def to_discrete(self) -> DiscreteFuzzyNumber: ...


def as_discrete(x: FuzzyNumberLike) -> DiscreteFuzzyNumber:
    """Convert a fuzzy-number-like object to a DiscreteFuzzyNumber."""
    if isinstance(x, DiscreteFuzzyNumber):
        return x
    to_discrete = getattr(x, "to_discrete", None)
    if to_discrete is None:
        raise InvalidFuzzyNumberError(f"object of type {type(x).__name__} is not a fuzzy number")
    return to_discrete()
