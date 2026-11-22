"""K-medoids (PAM and alternate) on a precomputed distance matrix."""

from __future__ import annotations

import numbers
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd

from fuzzy_binomial.clustering.quality import objective, silhouette_samples, silhouette_score
from fuzzy_binomial.exceptions import ClusteringError, InvalidParameterError
from fuzzy_binomial.generation.generator import FuzzyDataset
from fuzzy_binomial.metrics.distance import Metric, distance_matrix, resolve_metric

_EPS = 1e-12


def _nan_to_none(x: float) -> float | None:
    return None if np.isnan(x) else float(x)


def _default_ids(n: int) -> list[str]:
    width = max(3, len(str(n)))
    return [f"F{i:0{width}d}" for i in range(1, n + 1)]


@dataclass(eq=False)
class ClusteringResult:
    """Result of a K-medoids run. Cluster j has medoid ``medoid_indices[j]``."""

    labels: np.ndarray
    medoid_indices: np.ndarray
    objective: float
    n_iter: int
    converged: bool
    distance_matrix: np.ndarray
    ids: list[str]
    silhouette: float
    silhouette_samples: np.ndarray
    params: dict[str, Any]

    def clusters(self) -> dict[int, list[str]]:
        """Object ids per cluster."""
        return {j: [self.ids[i] for i in np.flatnonzero(self.labels == j)] for j in range(len(self.medoid_indices))}

    def cluster_sizes(self) -> dict[int, int]:
        """Number of objects per cluster."""
        return {j: int(np.sum(self.labels == j)) for j in range(len(self.medoid_indices))}

    def medoid_ids(self) -> list[str]:
        """Id of each cluster's medoid."""
        return [self.ids[int(i)] for i in self.medoid_indices]

    def summary(self, items: Sequence[Any] | FuzzyDataset | None = None) -> pd.DataFrame:
        """Per-cluster table. n/p columns need ``items`` (binomial numbers aligned with ids)
        and are NaN otherwise; mean_dist_to_medoid averages over all members."""
        seq: list[Any] | None = None
        if items is not None:
            seq = list(items.items) if isinstance(items, FuzzyDataset) else list(items)
            if len(seq) != len(self.ids):
                raise ClusteringError("items must have one entry per clustered object")
        nan = float("nan")

        def attr(i: int, name: str) -> float:
            return float(getattr(seq[i], name)) if seq is not None and hasattr(seq[i], name) else nan

        rows = []
        for j, m in enumerate(self.medoid_indices):
            m = int(m)
            members = np.flatnonzero(self.labels == j)
            ns = np.array([attr(i, "n") for i in members])
            ps = np.array([attr(i, "p") for i in members])
            rows.append(
                {
                    "cluster": j,
                    "size": int(members.size),
                    "medoid_id": self.ids[m],
                    "medoid_n": attr(m, "n"),
                    "medoid_p": attr(m, "p"),
                    "mean_n": float(ns.mean()),
                    "mean_p": float(ps.mean()),
                    "n_min": float(ns.min()),
                    "n_max": float(ns.max()),
                    "p_min": float(ps.min()),
                    "p_max": float(ps.max()),
                    "mean_dist_to_medoid": float(self.distance_matrix[members, m].mean()),
                }
            )
        return pd.DataFrame(rows)

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation (NaN is stored as null)."""
        return {
            "type": "clustering",
            "labels": self.labels.tolist(),
            "medoid_indices": self.medoid_indices.tolist(),
            "objective": float(self.objective),
            "n_iter": int(self.n_iter),
            "converged": bool(self.converged),
            "distance_matrix": self.distance_matrix.tolist(),
            "ids": list(self.ids),
            "silhouette": _nan_to_none(self.silhouette),
            "silhouette_samples": [_nan_to_none(v) for v in self.silhouette_samples],
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> ClusteringResult:
        """Inverse of :meth:`to_dict`."""

        def f(v: float | None) -> float:
            return float("nan") if v is None else float(v)

        return cls(
            labels=np.asarray(d["labels"], dtype=np.int64),
            medoid_indices=np.asarray(d["medoid_indices"], dtype=np.int64),
            objective=float(d["objective"]),
            n_iter=int(d["n_iter"]),
            converged=bool(d["converged"]),
            distance_matrix=np.asarray(d["distance_matrix"], dtype=float),
            ids=[str(i) for i in d["ids"]],
            silhouette=f(d["silhouette"]),
            silhouette_samples=np.array([f(v) for v in d["silhouette_samples"]], dtype=float),
            params=dict(d["params"]),
        )


def _assign(D: np.ndarray, medoids: np.ndarray):
    """Labels (ties -> lower medoid position, medoids in own cluster), nearest and second-nearest distances."""
    n, k = D.shape[0], medoids.size
    idx = np.arange(n)
    Dm = D[:, medoids]
    labels = np.argmin(Dm, axis=1)
    labels[medoids] = np.arange(k)
    dnear = Dm[idx, labels]
    Dm2 = Dm.copy()
    Dm2[idx, labels] = np.inf
    dsec = Dm2.min(axis=1)
    return labels, dnear, dsec


def _build_init(D: np.ndarray, k: int) -> np.ndarray:
    n = D.shape[0]
    medoids = [int(np.argmin(D.sum(axis=1)))]
    dnear = D[:, medoids[0]].copy()
    while len(medoids) < k:
        gain = np.maximum(dnear[:, None] - D, 0.0).sum(axis=0)
        gain[medoids] = -np.inf
        j = int(np.argmax(gain))
        medoids.append(j)
        dnear = np.minimum(dnear, D[:, j])
    return np.array(medoids, dtype=int)


def _plusplus_init(D: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    n = D.shape[0]
    medoids = [int(rng.integers(n))]
    dnear = D[:, medoids[0]].copy()
    while len(medoids) < k:
        w = dnear**2
        w[medoids] = 0.0
        total = w.sum()
        if total > 0:
            j = int(rng.choice(n, p=w / total))
        else:
            rest = np.setdiff1d(np.arange(n), medoids)
            j = int(rng.choice(rest))
        medoids.append(j)
        dnear = np.minimum(dnear, D[:, j])
    return np.array(medoids, dtype=int)


class KMedoids:
    """K-medoids clustering (PAM) on a distance matrix."""

    def __init__(
        self,
        n_clusters: int,
        *,
        metric: str | Metric = "euclidean",
        init: Literal["build", "random", "kmedoids++"] = "build",
        method: Literal["pam", "alternate"] = "pam",
        max_iter: int = 300,
        tol: float = 0.0,
        random_state: int | None = None,
    ):
        if isinstance(n_clusters, bool) or not isinstance(n_clusters, numbers.Integral) or n_clusters < 1:
            raise ClusteringError(f"n_clusters must be a positive integer, got {n_clusters!r}")
        if init not in ("build", "random", "kmedoids++"):
            raise InvalidParameterError(f"unknown init {init!r}")
        if method not in ("pam", "alternate"):
            raise InvalidParameterError(f"unknown method {method!r}")
        if isinstance(max_iter, bool) or not isinstance(max_iter, numbers.Integral) or max_iter < 1:
            raise InvalidParameterError("max_iter must be a positive integer")
        if not tol >= 0:
            raise InvalidParameterError("tol must be >= 0")
        if random_state is not None and (
            isinstance(random_state, bool) or not isinstance(random_state, numbers.Integral) or random_state < 0
        ):
            raise InvalidParameterError("random_state must be a non-negative integer or None")
        resolve_metric(metric)
        self.n_clusters = int(n_clusters)
        self.metric = metric
        self.init = init
        self.method = method
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.random_state = None if random_state is None else int(random_state)

    def fit(self, items: Sequence[Any] | FuzzyDataset, ids: Sequence[str] | None = None) -> ClusteringResult:
        """Compute distances between fuzzy numbers and cluster them."""
        if isinstance(items, FuzzyDataset):
            if ids is None:
                ids = items.ids
            seq: list[Any] = list(items.items)
        else:
            seq = list(items)
        if not seq:
            raise ClusteringError("nothing to cluster")
        D = distance_matrix(seq, self.metric)
        return self.fit_precomputed(D, ids)

    def fit_precomputed(self, D: np.ndarray, ids: Sequence[str] | None = None) -> ClusteringResult:
        """Cluster using a ready N x N distance matrix."""
        D = self._validate(D)
        n, k = D.shape[0], self.n_clusters
        if k > n:
            raise ClusteringError(f"n_clusters={k} exceeds the number of objects N={n}")
        id_list = _default_ids(n) if ids is None else [str(i) for i in ids]
        if len(id_list) != n:
            raise ClusteringError("ids must have one entry per object")

        rng = np.random.default_rng(self.random_state)
        if self.init == "build":
            medoids = _build_init(D, k)
        elif self.init == "random":
            medoids = rng.choice(n, size=k, replace=False).astype(int)
        else:
            medoids = _plusplus_init(D, k, rng)
        medoids = np.sort(medoids)

        if self.method == "pam":
            medoids, n_iter, converged = self._pam(D, medoids)
        else:
            medoids, n_iter, converged = self._alternate(D, medoids)

        labels, _, _ = _assign(D, medoids)
        j_val = objective(D, labels, medoids)
        return ClusteringResult(
            labels=labels.astype(np.int64),
            medoid_indices=medoids.astype(np.int64),
            objective=j_val,
            n_iter=n_iter,
            converged=converged,
            distance_matrix=D,
            ids=id_list,
            silhouette=silhouette_score(D, labels),
            silhouette_samples=silhouette_samples(D, labels),
            params={
                "n_clusters": k,
                "metric": self.metric if isinstance(self.metric, str) else self.metric.name,
                "init": self.init,
                "method": self.method,
                "max_iter": self.max_iter,
                "tol": self.tol,
                "random_state": self.random_state,
            },
        )

    @staticmethod
    def _validate(D: np.ndarray) -> np.ndarray:
        try:
            D = np.array(D, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ClusteringError(f"distance matrix is not numeric: {exc}") from exc
        if D.ndim != 2 or D.shape[0] != D.shape[1] or D.shape[0] == 0:
            raise ClusteringError("distance matrix must be a non-empty square matrix")
        if not np.all(np.isfinite(D)):
            raise ClusteringError("distance matrix contains NaN or inf")
        if np.any(D < 0):
            raise ClusteringError("distance matrix contains negative values")
        if not np.allclose(D, D.T, rtol=1e-9, atol=1e-12):
            raise ClusteringError("distance matrix is not symmetric")
        return D

    def _threshold(self, j_val: float) -> float:
        return max(self.tol, _EPS * max(1.0, abs(j_val)))

    def _pam(self, D: np.ndarray, medoids: np.ndarray) -> tuple[np.ndarray, int, bool]:
        n, k = D.shape[0], medoids.size
        labels, dnear, dsec = _assign(D, medoids)
        j_val = float(dnear.sum())
        for it in range(1, self.max_iter + 1):
            cand = np.setdiff1d(np.arange(n), medoids)
            if cand.size == 0:
                return medoids, 0, True
            Dc = D[:, cand]
            best_cost, best_j, best_c = np.inf, -1, -1
            for j in range(k):
                dex = np.where(labels == j, dsec, dnear)
                costs = np.minimum(Dc, dex[:, None]).sum(axis=0)
                c = int(np.argmin(costs))
                if costs[c] < best_cost:
                    best_cost, best_j, best_c = float(costs[c]), j, c
            if j_val - best_cost <= self._threshold(j_val):
                return medoids, it, True
            medoids = medoids.copy()
            medoids[best_j] = cand[best_c]
            medoids.sort()
            labels, dnear, dsec = _assign(D, medoids)
            j_val = float(dnear.sum())
        return medoids, self.max_iter, False

    def _alternate(self, D: np.ndarray, medoids: np.ndarray) -> tuple[np.ndarray, int, bool]:
        k = medoids.size
        labels, dnear, _ = _assign(D, medoids)
        j_val = float(dnear.sum())
        for it in range(1, self.max_iter + 1):
            new = np.empty(k, dtype=int)
            for j in range(k):
                members = np.flatnonzero(labels == j)
                sub = D[np.ix_(members, members)].sum(axis=1)
                new[j] = members[int(np.argmin(sub))]
            new.sort()
            if np.array_equal(new, medoids):
                return medoids, it, True
            new_labels, new_dnear, _ = _assign(D, new)
            new_j = float(new_dnear.sum())
            if j_val - new_j <= self._threshold(j_val):
                return medoids, it, True
            medoids, labels, j_val = new, new_labels, new_j
        return medoids, self.max_iter, False


def compare_k(items_or_D: Any, k_values: Iterable[int], **kmedoids_kwargs: Any) -> pd.DataFrame:
    """Run K-medoids for each k; columns k, objective, silhouette, n_iter.

    ``items_or_D`` is a 2-D numeric ndarray (distance matrix), a FuzzyDataset or a
    sequence of fuzzy numbers (distances are computed once).
    """
    if isinstance(items_or_D, np.ndarray) and items_or_D.ndim == 2 and items_or_D.dtype.kind in "fiu":
        D = items_or_D
    else:
        seq = list(items_or_D.items) if isinstance(items_or_D, FuzzyDataset) else list(items_or_D)
        if not seq:
            raise ClusteringError("nothing to cluster")
        D = distance_matrix(seq, kmedoids_kwargs.get("metric", "euclidean"))
    rows = []
    for k in k_values:
        r = KMedoids(k, **kmedoids_kwargs).fit_precomputed(D)
        rows.append({"k": int(k), "objective": r.objective, "silhouette": r.silhouette, "n_iter": r.n_iter})
    return pd.DataFrame(rows, columns=["k", "objective", "silhouette", "n_iter"])
