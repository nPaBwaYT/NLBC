"""Operator overloads (+ - * /) delegating to :mod:`fuzzy_binomial.operations`."""

from __future__ import annotations

import numbers
from typing import Any


def _is_number(x: Any) -> bool:
    return isinstance(x, numbers.Real) and not isinstance(x, bool)


def _is_fuzzy(x: Any) -> bool:
    return callable(getattr(x, "to_discrete", None))


class FuzzyArithmeticMixin:
    """Arithmetic operators for fuzzy numbers; scalars use ``shift``/``scale``."""

    __array_ufunc__ = None  # make numpy scalars defer to our reflected operators

    def __add__(self, other: Any) -> Any:
        from fuzzy_binomial import operations as ops

        if _is_number(other):
            return ops.shift(self, float(other))
        if _is_fuzzy(other):
            return ops.add(self, other)
        return NotImplemented

    __radd__ = __add__

    def __sub__(self, other: Any) -> Any:
        from fuzzy_binomial import operations as ops

        if _is_number(other):
            return ops.shift(self, -float(other))
        if _is_fuzzy(other):
            return ops.subtract(self, other)
        return NotImplemented

    def __rsub__(self, other: Any) -> Any:
        from fuzzy_binomial import operations as ops

        if _is_number(other):
            return ops.shift(ops.scale(self, -1.0), float(other))
        return NotImplemented

    def __mul__(self, other: Any) -> Any:
        from fuzzy_binomial import operations as ops

        if _is_number(other):
            return ops.scale(self, float(other))
        if _is_fuzzy(other):
            return ops.multiply(self, other)
        return NotImplemented

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> Any:
        from fuzzy_binomial import operations as ops
        from fuzzy_binomial.exceptions import FuzzyZeroDivisionError

        if _is_number(other):
            if float(other) == 0.0:
                raise FuzzyZeroDivisionError("division by the scalar 0")
            return ops.scale(self, 1.0 / float(other))
        if _is_fuzzy(other):
            return ops.divide(self, other)
        return NotImplemented

    def __rtruediv__(self, other: Any) -> Any:
        from fuzzy_binomial import operations as ops
        from fuzzy_binomial.models.discrete import DiscreteFuzzyNumber

        if _is_number(other):
            return ops.divide(DiscreteFuzzyNumber({float(other): 1.0}), self)
        return NotImplemented

    def __neg__(self) -> Any:
        from fuzzy_binomial import operations as ops

        return ops.scale(self, -1.0)
