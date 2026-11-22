"""CSV export/import via pandas."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from fuzzy_binomial.clustering.kmedoids import ClusteringResult
from fuzzy_binomial.exceptions import SerializationError
from fuzzy_binomial.generation.generator import FuzzyDataset
from fuzzy_binomial.models.binomial import BinomialFuzzyNumber
from fuzzy_binomial.models.discrete import as_discrete


def dataset_to_csv(dataset: FuzzyDataset, path: str | Path) -> None:
    """Write columns id, n, p."""
    df = dataset.to_dataframe()[["id", "n", "p"]]
    df.to_csv(path, index=False)


def dataset_from_csv(path: str | Path, name: str | None = None) -> FuzzyDataset:
    """Read a dataset written by :func:`dataset_to_csv` (columns id, n, p)."""
    df = pd.read_csv(path, dtype={"id": str})
    missing = {"id", "n", "p"} - set(df.columns)
    if missing:
        raise SerializationError(f"CSV lacks columns: {sorted(missing)}")
    if df.empty:
        raise SerializationError("CSV contains no rows")
    ns = df["n"].to_numpy()
    if not np.all(ns == np.rint(ns)):
        raise SerializationError("column n must contain integers")
    items = [BinomialFuzzyNumber(int(n), float(p)) for n, p in zip(ns, df["p"])]
    params = {
        "count": len(items),
        "n_range": [min(f.n for f in items), max(f.n for f in items)],
        "p_range": [min(f.p for f in items), max(f.p for f in items)],
        "random_state": None,
        "seed": None,
        "sampler": "csv",
    }
    return FuzzyDataset(name if name is not None else Path(path).stem, [str(i) for i in df["id"]], items, params)


def clustering_to_csv(result: ClusteringResult, path: str | Path) -> None:
    """Write columns id, cluster, is_medoid, silhouette."""
    is_medoid = np.zeros(len(result.ids), dtype=bool)
    is_medoid[result.medoid_indices] = True
    pd.DataFrame(
        {
            "id": result.ids,
            "cluster": result.labels,
            "is_medoid": is_medoid,
            "silhouette": result.silhouette_samples,
        }
    ).to_csv(path, index=False)


def distribution_to_csv(fuzzy, path: str | Path) -> None:
    """Write columns x, mu of a fuzzy number."""
    d = as_discrete(fuzzy)
    pd.DataFrame({"x": d.xs, "mu": d.mus}).to_csv(path, index=False)
