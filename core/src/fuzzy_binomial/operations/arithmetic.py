"""Zadeh extension principle on discrete fuzzy numbers."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from fuzzy_binomial.exceptions import FuzzyZeroDivisionError, InvalidFuzzyNumberError, InvalidParameterError
from fuzzy_binomial.models.discrete import DiscreteFuzzyNumber, FuzzyNumberLike, as_discrete, quantize


def _positive_points(d: DiscreteFuzzyNumber) -> tuple[np.ndarray, np.ndarray]:
    mask = d.mus > 0.0
    return d.xs[mask], d.mus[mask]


def apply_binary(
    a: FuzzyNumberLike,
    b: FuzzyNumberLike,
    op: Callable[[np.ndarray, np.ndarray], np.ndarray],
    *,
    exclude_zero_b: bool = False,
) -> DiscreteFuzzyNumber:
    """Zadeh extension: z = op(x, y), mu = min(mu_A(x), mu_B(y)), max over equal z.

    ``op`` receives broadcastable column (x) and row (y) arrays. Pairs with zero
    membership are ignored; with ``exclude_zero_b`` pairs with y == 0 are dropped.
    """
    xa, ma = _positive_points(as_discrete(a))
    xb, mb = _positive_points(as_discrete(b))
    if xa.size == 0 or xb.size == 0:
        raise InvalidFuzzyNumberError("operand has no points with positive membership")
    if exclude_zero_b:
        keep = quantize(xb) != 0.0
        xb, mb = xb[keep], mb[keep]
        if xb.size == 0:
            raise FuzzyZeroDivisionError("divisor support consists only of zero")
    z = np.asarray(op(xa[:, None], xb[None, :]), dtype=float)
    z = np.broadcast_to(z, (xa.size, xb.size))
    mu = np.minimum(ma[:, None], mb[None, :])
    return DiscreteFuzzyNumber.from_arrays(z.ravel(), mu.ravel())


def add(a: FuzzyNumberLike, b: FuzzyNumberLike) -> DiscreteFuzzyNumber:
    """A + B."""
    return apply_binary(a, b, np.add)


def subtract(a: FuzzyNumberLike, b: FuzzyNumberLike) -> DiscreteFuzzyNumber:
    """A - B."""
    return apply_binary(a, b, np.subtract)


def multiply(a: FuzzyNumberLike, b: FuzzyNumberLike) -> DiscreteFuzzyNumber:
    """A * B."""
    return apply_binary(a, b, np.multiply)


def divide(a: FuzzyNumberLike, b: FuzzyNumberLike) -> DiscreteFuzzyNumber:
    """A / B; points with y == 0 are excluded (FuzzyZeroDivisionError if none remain)."""
    return apply_binary(a, b, np.divide, exclude_zero_b=True)


def _check_scalar(c: float) -> float:
    c = float(c)
    if not np.isfinite(c):
        raise InvalidParameterError("scalar must be finite")
    return c


def scale(a: FuzzyNumberLike, c: float) -> DiscreteFuzzyNumber:
    """c * A (every x is multiplied by c, memberships kept)."""
    d = as_discrete(a)
    return DiscreteFuzzyNumber.from_arrays(d.xs * _check_scalar(c), d.mus)


def shift(a: FuzzyNumberLike, c: float) -> DiscreteFuzzyNumber:
    """A + c (every x is shifted by c, memberships kept)."""
    d = as_discrete(a)
    return DiscreteFuzzyNumber.from_arrays(d.xs + _check_scalar(c), d.mus)
