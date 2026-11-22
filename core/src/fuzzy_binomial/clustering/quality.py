"""Clustering quality: objective and silhouette on a precomputed distance matrix."""

from __future__ import annotations

import numpy as np

from fuzzy_binomial.exceptions import ClusteringError


def _check(D: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    D = np.asarray(D, dtype=float)
    labels = np.asarray(labels)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ClusteringError("distance matrix must be square")
    if labels.shape != (D.shape[0],):
        raise ClusteringError("labels must have one entry per object")
    return D, labels


def silhouette_samples(D: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Silhouette value of every object.

    s = (b - a) / max(a, b); 0 for singleton clusters. For a single cluster the
    values are undefined and returned as NaN.
    """
    D, labels = _check(D, labels)
    uniq, inv = np.unique(labels, return_inverse=True)
    inv = inv.ravel()
    n, k = D.shape[0], uniq.size
    if k == 1:
        return np.full(n, np.nan)
    onehot = np.zeros((n, k))
    onehot[np.arange(n), inv] = 1.0
    sizes = onehot.sum(axis=0)
    sums = D @ onehot  # distance sums to each cluster
    own = sizes[inv]
    idx = np.arange(n)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = sums[idx, inv] / (own - 1.0)
        mean_other = sums / sizes
    mean_other[idx, inv] = np.inf
    b = mean_other.min(axis=1)
    denom = np.maximum(a, b)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(denom > 0.0, (b - a) / denom, 0.0)
    s[own == 1.0] = 0.0
    return s


def silhouette_score(D: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette; NaN if there is one cluster or every object is its own cluster."""
    D, labels = _check(D, labels)
    k = np.unique(labels).size
    if k == 1 or k == D.shape[0]:
        return float("nan")
    return float(np.mean(silhouette_samples(D, labels)))


def objective(D: np.ndarray, labels: np.ndarray, medoid_indices: np.ndarray) -> float:
    """J = sum_i D[i, medoid of label(i)]."""
    D, labels = _check(D, labels)
    med = np.asarray(medoid_indices, dtype=int)
    return float(D[np.arange(D.shape[0]), med[np.asarray(labels, dtype=int)]].sum())
