"""Random generation of sets of binomial fuzzy numbers."""

from __future__ import annotations

import numbers
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from fuzzy_binomial.exceptions import InvalidParameterError
from fuzzy_binomial.models.binomial import BinomialFuzzyNumber


@runtime_checkable
class ParameterSampler(Protocol):
    """Draws (n, p) pairs."""

    def sample(self, count: int, rng: np.random.Generator) -> list[tuple[int, float]]: ...


class UniformSampler:
    """n ~ U{n_min..n_max}, p ~ U[p_min, p_max]."""

    def __init__(self, n_range: tuple[int, int], p_range: tuple[float, float]):
        try:
            n_lo, n_hi = n_range
            p_lo, p_hi = p_range
        except (TypeError, ValueError):
            raise InvalidParameterError("n_range and p_range must be pairs (min, max)") from None
        for v in (n_lo, n_hi):
            if isinstance(v, bool) or not isinstance(v, numbers.Integral):
                raise InvalidParameterError(f"n_range must contain integers, got {n_range!r}")
        if not 1 <= n_lo <= n_hi:
            raise InvalidParameterError(f"n_range must satisfy 1 <= min <= max, got {n_range!r}")
        for v in (p_lo, p_hi):
            if isinstance(v, bool) or not isinstance(v, numbers.Real):
                raise InvalidParameterError(f"p_range must contain numbers, got {p_range!r}")
        if not (0.0 <= p_lo <= p_hi <= 1.0):
            raise InvalidParameterError(f"p_range must satisfy 0 <= min <= max <= 1, got {p_range!r}")
        self.n_range = (int(n_lo), int(n_hi))
        self.p_range = (float(p_lo), float(p_hi))

    def sample(self, count: int, rng: np.random.Generator) -> list[tuple[int, float]]:
        ns = rng.integers(self.n_range[0], self.n_range[1] + 1, size=count)
        ps = rng.uniform(self.p_range[0], self.p_range[1], size=count)
        return [(int(n), float(p)) for n, p in zip(ns, ps)]


@dataclass
class FuzzyDataset:
    """A named set of binomial fuzzy numbers with ids and generation parameters."""

    name: str
    ids: list[str]
    items: list[BinomialFuzzyNumber]
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(self.ids) != len(self.items):
            raise InvalidParameterError("ids and items must have the same length")
        if len(set(self.ids)) != len(self.ids):
            raise InvalidParameterError("ids must be unique")

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[BinomialFuzzyNumber]:
        return iter(self.items)

    def get(self, id: str) -> BinomialFuzzyNumber:
        """Item by id."""
        try:
            return self.items[self.ids.index(id)]
        except ValueError:
            raise KeyError(id) from None

    def to_dataframe(self) -> pd.DataFrame:
        """Table with columns id, n, p, mode, centroid."""
        return pd.DataFrame(
            {
                "id": list(self.ids),
                "n": [f.n for f in self.items],
                "p": [f.p for f in self.items],
                "mode": [f.mode() for f in self.items],
                "centroid": [f.centroid() for f in self.items],
            }
        )

    def to_dict(self) -> dict[str, Any]:
        """JSON-compatible representation."""
        return {
            "type": "dataset",
            "name": self.name,
            "ids": list(self.ids),
            "items": [{"n": f.n, "p": f.p} for f in self.items],
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> FuzzyDataset:
        """Inverse of :meth:`to_dict`."""
        items = [BinomialFuzzyNumber(it["n"], it["p"]) for it in d["items"]]
        return cls(str(d["name"]), [str(i) for i in d["ids"]], items, dict(d.get("params", {})))


def _make_ids(count: int) -> list[str]:
    width = max(3, len(str(count)))
    return [f"F{i:0{width}d}" for i in range(1, count + 1)]


def _check_seed(random_state: Any) -> int | None:
    if random_state is None:
        return None
    if isinstance(random_state, bool) or not isinstance(random_state, numbers.Integral) or random_state < 0:
        raise InvalidParameterError(f"random_state must be a non-negative integer or None, got {random_state!r}")
    return int(random_state)


def generate_binomial_set(
    count: int,
    n_range: tuple[int, int] = (5, 20),
    p_range: tuple[float, float] = (0.1, 0.9),
    random_state: int | None = None,
    sampler: ParameterSampler | None = None,
    name: str = "dataset",
) -> FuzzyDataset:
    """Generate ``count`` binomial fuzzy numbers.

    params record everything needed to regenerate: count, n_range, p_range,
    random_state (as given), seed (effective seed, always an int), sampler.
    """
    if isinstance(count, bool) or not isinstance(count, numbers.Integral) or count < 1:
        raise InvalidParameterError(f"count must be a positive integer, got {count!r}")
    count = int(count)
    seed = _check_seed(random_state)
    if sampler is None:
        sampler = UniformSampler(n_range, p_range)
    if seed is None:
        seed = int(np.random.SeedSequence().entropy)  # type: ignore[arg-type]
    rng = np.random.default_rng(seed)
    pairs = sampler.sample(count, rng)
    items = [BinomialFuzzyNumber(n, p) for n, p in pairs]
    rng_n = getattr(sampler, "n_range", None)
    rng_p = getattr(sampler, "p_range", None)
    params = {
        "count": count,
        "n_range": list(rng_n) if rng_n is not None else None,
        "p_range": list(rng_p) if rng_p is not None else None,
        "random_state": _check_seed(random_state),
        "seed": seed,
        "sampler": type(sampler).__name__,
    }
    return FuzzyDataset(name, _make_ids(count), items, params)


def regenerate(
    dataset: FuzzyDataset,
    random_state: int | str | None = None,
    *,
    sampler: ParameterSampler | None = None,
) -> FuzzyDataset:
    """Generate a new set with the same parameters.

    random_state: ``"same"`` reuses the stored seed (identical set), ``None``
    draws a fresh seed, an int uses that seed. A custom sampler is required
    unless the original one was a UniformSampler (or loaded from CSV).
    """
    params = dataset.params
    if isinstance(random_state, str):
        if random_state != "same":
            raise InvalidParameterError("random_state must be an int, None or 'same'")
        if params.get("seed") is None:
            raise InvalidParameterError("dataset has no stored seed to reuse")
        seed: int | None = int(params["seed"])
    else:
        seed = random_state
    if sampler is None:
        if params.get("sampler", "UniformSampler") not in ("UniformSampler", "csv") or not (
            params.get("n_range") and params.get("p_range")
        ):
            raise InvalidParameterError("cannot regenerate: pass `sampler` explicitly")
        count = int(params.get("count", len(dataset)))
        n_range = tuple(params["n_range"])
        p_range = tuple(params["p_range"])
        return generate_binomial_set(count, n_range, p_range, seed, name=dataset.name)  # type: ignore[arg-type]
    return generate_binomial_set(int(params.get("count", len(dataset))), random_state=seed, sampler=sampler, name=dataset.name)
