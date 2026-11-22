"""Distances between fuzzy numbers on a common grid of points."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.spatial.distance import cdist

from fuzzy_binomial.exceptions import InvalidParameterError
from fuzzy_binomial.models.discrete import as_discrete, quantize


@runtime_checkable
class Metric(Protocol):
    """Distance between rows of membership matrices."""

    name: str

    def pairwise(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray: ...


class EuclideanMetric:
    """L2 distance between membership vectors."""

    name = "euclidean"

    def pairwise(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return cdist(X, Y, metric="euclidean")


class HammingMetric:
    """L1 (sum of absolute differences) distance between membership vectors."""

    name = "hamming"

    def pairwise(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return cdist(X, Y, metric="cityblock")


class ChebyshevMetric:
    """L-infinity distance between membership vectors."""

    name = "chebyshev"

    def pairwise(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        return cdist(X, Y, metric="chebyshev")


_REGISTRY: dict[str, Metric] = {}


def register_metric(metric: Metric) -> None:
    """Register (or replace) a metric under ``metric.name``."""
    name = getattr(metric, "name", None)
    if not isinstance(name, str) or not name or not callable(getattr(metric, "pairwise", None)):
        raise InvalidParameterError("metric must have a non-empty str `name` and a `pairwise` method")
    _REGISTRY[name] = metric


def get_metric(name: str) -> Metric:
    """Look up a registered metric by name."""
    try:
        return _REGISTRY[name]
    except KeyError:
        raise InvalidParameterError(
            f"unknown metric {name!r}; available: {available_metrics()}"
        ) from None


def available_metrics() -> list[str]:
    """Names of registered metrics."""
    return list(_REGISTRY)


def resolve_metric(metric: str | Metric) -> Metric:
    """Accept a metric name or a Metric instance."""
    return get_metric(metric) if isinstance(metric, str) else metric


for _m in (EuclideanMetric(), HammingMetric(), ChebyshevMetric()):
    register_metric(_m)


def membership_matrix(items: Iterable) -> tuple[np.ndarray, np.ndarray]:
    """Common grid (union of all points) and the N x len(grid) matrix of memberships."""
    ds = [as_discrete(i) for i in items]
    if not ds:
        raise InvalidParameterError("at least one fuzzy number is required")
    allx = np.concatenate([d.xs for d in ds])
    uq, first = np.unique(quantize(allx), return_index=True)
    grid = allx[first] + 0.0
    M = np.zeros((len(ds), grid.size))
    for i, d in enumerate(ds):
        M[i, np.searchsorted(uq, quantize(d.xs))] = d.mus
    return grid, M


def distance(a, b, metric: str | Metric = "euclidean") -> float:
    """Distance between two fuzzy numbers."""
    m = resolve_metric(metric)
    _, M = membership_matrix([a, b])
    return float(m.pairwise(M[:1], M[1:])[0, 0])


def distance_matrix(items: Iterable, metric: str | Metric = "euclidean") -> np.ndarray:
    """Symmetric N x N distance matrix with zero diagonal."""
    m = resolve_metric(metric)
    _, M = membership_matrix(items)
    D = np.asarray(m.pairwise(M, M), dtype=float)
    D = (D + D.T) / 2.0
    np.fill_diagonal(D, 0.0)
    return D
