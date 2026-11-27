"""FuzzyWorkspaceService: application state, validation, journal, projects."""

from __future__ import annotations

import functools
import math
import numbers
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import fuzzy_binomial as fb
from fuzzy_binomial.serialization import object_from_dict, object_to_dict

from fuzzy_app.service.journal import Journal
from fuzzy_app.service.project import read_project, write_project
from fuzzy_app.service.result import Result

COUNT_MIN, COUNT_MAX = 100, 300
OPERATIONS: dict[str, tuple[str, Callable[[Any, Any], Any]]] = {
    "add": ("+", fb.add),
    "subtract": ("−", fb.subtract),
    "multiply": ("×", fb.multiply),
    "divide": ("÷", fb.divide),
}
INITS = ("build", "random", "kmedoids++")
METHODS = ("pam", "alternate")
FILTER_FIELDS: dict[str, str] = {
    "width": "ширина α-среза (α = 0,5)",
    "power_norm": "площадь Σμ/(n+1)",
}
"""Numeric columns of :meth:`FuzzyWorkspaceService.object_parameters` usable in :class:`ObjectFilter`."""


class ServiceError(Exception):
    """Validation error carrying a Russian message for the user."""


@dataclass(frozen=True)
class ObjectInfo:
    """Entry of the object list: full id and display label."""

    id: str
    label: str


@dataclass
class OperationRecord:
    """Stored result of an operation."""

    id: str
    description: str
    a_id: str
    b_id: str
    op: str
    number: fb.DiscreteFuzzyNumber


@dataclass(frozen=True)
class ClusteringView:
    """A clustering result together with its dataset."""

    key: str
    dataset: fb.FuzzyDataset
    result: fb.ClusteringResult


@dataclass(frozen=True)
class ObjectFilter:
    """Selection of clustered objects; an empty filter passes everything.

    ``ranges`` maps a field of :data:`FILTER_FIELDS` to inclusive bounds (lo, hi); an object with
    NaN in a constrained field (e.g. silhouette of a singleton) does not pass.
    """

    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    clusters: Iterable[int] | None = None
    id_contains: str = ""


@dataclass
class _State:
    numbers: dict[str, fb.BinomialFuzzyNumber] = field(default_factory=dict)
    operations: dict[str, OperationRecord] = field(default_factory=dict)
    datasets: dict[str, fb.FuzzyDataset] = field(default_factory=dict)
    clusterings: dict[str, fb.ClusteringResult] = field(default_factory=dict)
    counters: dict[str, int] = field(default_factory=lambda: {"number": 0, "result": 0, "dataset": 0})


def _translate(exc: Exception) -> str:
    if isinstance(exc, ServiceError):
        return str(exc)
    if isinstance(exc, fb.FuzzyZeroDivisionError):
        return "Деление невозможно: носитель делителя состоит только из нуля."
    if isinstance(exc, fb.InvalidParameterError):
        return f"Недопустимый параметр: {exc}"
    if isinstance(exc, fb.InvalidFuzzyNumberError):
        return f"Некорректная нечёткая величина: {exc}"
    if isinstance(exc, fb.ClusteringError):
        return f"Ошибка кластеризации: {exc}"
    if isinstance(exc, fb.SerializationError):
        return f"Ошибка чтения или записи данных: {exc}"
    if isinstance(exc, fb.FuzzyError):
        return f"Ошибка вычисления: {exc}"
    if isinstance(exc, OSError):
        return f"Ошибка работы с файлом: {exc.strerror or exc} ({exc.filename or ''})"
    if isinstance(exc, ValueError):
        return f"Ошибка: {exc}"
    return f"Непредвиденная ошибка: {type(exc).__name__}: {exc}"


def _guarded(action: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapper(self: FuzzyWorkspaceService, *args: Any, **kwargs: Any) -> Result[Any]:
            try:
                return fn(self, *args, **kwargs)
            except Exception as exc:  # noqa: BLE001 - service must never raise into the GUI
                msg = _translate(exc)
                self.journal.error(action, msg)
                return Result.failure(msg)

        return wrapper

    return deco


def _is_int(v: Any) -> bool:
    return isinstance(v, numbers.Integral) and not isinstance(v, bool)


def _check_n(n: Any, what: str = "n") -> int:
    if not _is_int(n) or n < 1:
        raise ServiceError(f"{what} должно быть целым числом не меньше 1.")
    return int(n)


def _check_p(p: Any, what: str = "p") -> float:
    if isinstance(p, bool) or not isinstance(p, numbers.Real) or not 0.0 <= p <= 1.0:
        raise ServiceError(f"{what} должно быть числом от 0 до 1.")
    return float(p)


def _check_seed(seed: Any) -> int | None:
    if seed is None:
        return None
    if not _is_int(seed) or seed < 0:
        raise ServiceError("Seed должен быть неотрицательным целым числом.")
    return int(seed)


class FuzzyWorkspaceService:
    """Holds the workspace and exposes all actions of the application as Result-returning calls."""

    def __init__(self, log_path: Path | str | None = None) -> None:
        self.journal = Journal(log_path)
        self._s = _State()
        self._listeners: list[Callable[[], None]] = []

    # ---- observers ----
    def subscribe(self, callback: Callable[[], None]) -> None:
        """Call ``callback()`` whenever the workspace state changes."""
        self._listeners.append(callback)

    def _changed(self) -> None:
        for cb in list(self._listeners):
            cb()

    def _ok(self, action: str, value: Any, message: str, changed: bool = True) -> Result[Any]:
        self.journal.info(action, message)
        if changed:
            self._changed()
        return Result.success(value)

    # ---- manual numbers ----
    def _taken(self, id_: str) -> bool:
        return id_ in self._s.numbers or id_ in self._s.operations

    @_guarded("create_number")
    def create_number(self, n: int, p: float, id: str | None = None) -> Result[str]:
        """Create a manual binomial fuzzy number; returns its id."""
        n, p = _check_n(n), _check_p(p)
        fuzzy = fb.BinomialFuzzyNumber(n, p)
        if id:
            id = id.strip()
            if "/" in id or not id:
                raise ServiceError("Идентификатор не должен содержать «/».")
            if self._taken(id):
                raise ServiceError(f"Идентификатор {id} уже занят.")
        else:
            while True:
                self._s.counters["number"] += 1
                id = f"N{self._s.counters['number']}"
                if not self._taken(id):
                    break
        self._s.numbers[id] = fuzzy
        return self._ok("create_number", id, f"Создана величина {id}: n={n}, p={p:g}")

    @_guarded("update_number")
    def update_number(self, id: str, n: int, p: float) -> Result[str]:
        """Change parameters of a manual number."""
        if id not in self._s.numbers:
            raise ServiceError(f"Величина {id} не найдена.")
        n, p = _check_n(n), _check_p(p)
        self._s.numbers[id] = fb.BinomialFuzzyNumber(n, p)
        return self._ok("update_number", id, f"Изменена величина {id}: n={n}, p={p:g}")

    @_guarded("delete_number")
    def delete_number(self, id: str) -> Result[str]:
        """Delete a manual number."""
        if id not in self._s.numbers:
            raise ServiceError(f"Величина {id} не найдена.")
        del self._s.numbers[id]
        return self._ok("delete_number", id, f"Удалена величина {id}")

    def list_numbers(self) -> list[tuple[str, fb.BinomialFuzzyNumber]]:
        """Manual numbers in creation order."""
        return list(self._s.numbers.items())

    def _resolve(self, id: str) -> Any:
        if id in self._s.numbers:
            return self._s.numbers[id]
        if id in self._s.operations:
            return self._s.operations[id].number
        if "/" in id:
            ds_name, item_id = id.split("/", 1)
            ds = self._s.datasets.get(ds_name)
            if ds is not None and item_id in ds.ids:
                return ds.get(item_id)
        raise ServiceError(f"Объект {id} не найден.")

    @_guarded("get")
    def get(self, id: str) -> Result[Any]:
        """Fuzzy number by id: manual ("N1"), result ("R1") or dataset item ("D1/F001")."""
        return Result.success(self._resolve(id))

    def list_objects(self) -> list[ObjectInfo]:
        """All objects usable in operations: manual, results, then dataset items."""
        out = [ObjectInfo(i, f"{i}  (n={f.n}, p={f.p:g})") for i, f in self._s.numbers.items()]
        out += [ObjectInfo(i, f"{i}  ({r.description})") for i, r in self._s.operations.items()]
        for name, ds in self._s.datasets.items():
            out += [ObjectInfo(f"{name}/{i}", f"{name}/{i}  (n={f.n}, p={f.p:g})") for i, f in zip(ds.ids, ds.items)]
        return out

    # ---- operations ----
    @_guarded("apply_operation")
    def apply_operation(self, a_id: str, b_id: str, op: str) -> Result[str]:
        """Apply add/subtract/multiply/divide; stores the result as R1, R2, ..."""
        if op not in OPERATIONS:
            raise ServiceError(f"Неизвестная операция: {op}.")
        a, b = self._resolve(a_id), self._resolve(b_id)
        sym, fn = OPERATIONS[op]
        number = fn(a, b)
        while True:
            self._s.counters["result"] += 1
            rid = f"R{self._s.counters['result']}"
            if not self._taken(rid):
                break
        desc = f"{a_id} {sym} {b_id}"
        self._s.operations[rid] = OperationRecord(rid, desc, a_id, b_id, op, number)
        return self._ok("apply_operation", rid, f"Выполнена операция {desc}, результат {rid}")

    def list_results(self) -> list[OperationRecord]:
        """Stored operation results."""
        return list(self._s.operations.values())

    @_guarded("compare")
    def compare(self, a_id: str, b_id: str) -> Result[dict[str, float | int]]:
        """All comparison measures for A and B."""
        res = fb.compare(self._resolve(a_id), self._resolve(b_id))
        return self._ok("compare", res, f"Сравнение {a_id} и {b_id}", changed=False)

    # ---- datasets ----
    @_guarded("generate_dataset")
    def generate_dataset(
        self,
        count: int,
        n_range: tuple[int, int],
        p_range: tuple[float, float],
        seed: int | None = None,
        name: str | None = None,
        min_width: int = 1,
        min_power_norm: float = 0.0,
    ) -> Result[str]:
        """Generate a dataset of 100..300 items above the width and area thresholds; returns its name."""
        if not _is_int(count) or not COUNT_MIN <= count <= COUNT_MAX:
            raise ServiceError(f"Количество величин должно быть целым от {COUNT_MIN} до {COUNT_MAX}.")
        n_min, n_max = _check_n(n_range[0], "n min"), _check_n(n_range[1], "n max")
        if n_min > n_max:
            raise ServiceError("n min не должно превышать n max.")
        p_min, p_max = _check_p(p_range[0], "p min"), _check_p(p_range[1], "p max")
        if p_min > p_max:
            raise ServiceError("p min не должно превышать p max.")
        if not _is_int(min_width) or not 1 <= min_width <= n_max + 1:
            raise ServiceError(f"Порог ширины должен быть целым от 1 до {n_max + 1}.")
        if isinstance(min_power_norm, bool) or not isinstance(min_power_norm, numbers.Real) or not 0 <= min_power_norm <= 1:
            raise ServiceError("Порог площади должен лежать в диапазоне от 0 до 1.")
        seed = _check_seed(seed)
        name = (name or "").strip()
        if name:
            if "/" in name:
                raise ServiceError("Имя набора не должно содержать «/».")
            if name in self._s.datasets:
                raise ServiceError(f"Набор {name} уже существует.")
        else:
            while True:
                self._s.counters["dataset"] += 1
                name = f"D{self._s.counters['dataset']}"
                if name not in self._s.datasets:
                    break
        try:
            ds = fb.generate_binomial_set(
                int(count), (n_min, n_max), (p_min, p_max), seed, name=name,
                min_width=int(min_width), min_power_norm=float(min_power_norm),
            )
        except InvalidParameterError:
            raise ServiceError(
                "Не удалось подобрать величины с такими порогами: ослабьте пороги или расширьте диапазоны n и p."
            ) from None
        self._s.datasets[name] = ds
        return self._ok(
            "generate_dataset", name, f"Сгенерирован набор {name}: {count} величин, seed={ds.params['seed']}"
        )

    def _drop_clusterings(self, dataset: str) -> int:
        keys = [k for k in self._s.clusterings if k.rsplit("/k=", 1)[0] == dataset]
        for k in keys:
            del self._s.clusterings[k]
        return len(keys)

    @_guarded("regenerate_dataset")
    def regenerate_dataset(self, name: str, new_seed: bool) -> Result[str]:
        """Regenerate a dataset in place with a new or the same seed; its clusterings are dropped."""
        ds = self._dataset(name)
        new = fb.regenerate(ds, None if new_seed else "same")
        self._s.datasets[name] = new
        dropped = self._drop_clusterings(name)
        extra = f", удалено результатов кластеризации: {dropped}" if dropped else ""
        return self._ok(
            "regenerate_dataset", name, f"Набор {name} пересоздан, seed={new.params['seed']}{extra}"
        )

    def _dataset(self, name: str) -> fb.FuzzyDataset:
        try:
            return self._s.datasets[name]
        except KeyError:
            raise ServiceError(f"Набор {name} не найден.") from None

    def list_datasets(self) -> list[str]:
        """Dataset names."""
        return list(self._s.datasets)

    @_guarded("get_dataset")
    def get_dataset(self, name: str) -> Result[fb.FuzzyDataset]:
        """Dataset by name."""
        return Result.success(self._dataset(name))

    @_guarded("delete_dataset")
    def delete_dataset(self, name: str) -> Result[str]:
        """Delete a dataset and its clusterings."""
        self._dataset(name)
        del self._s.datasets[name]
        dropped = self._drop_clusterings(name)
        return self._ok("delete_dataset", name, f"Удалён набор {name} (результатов кластеризации: {dropped})")

    @_guarded("dataset_frame")
    def dataset_frame(self, name: str) -> Result[pd.DataFrame]:
        """Table id, n, p, mode, centroid."""
        return Result.success(self._dataset(name).to_dataframe())

    # ---- clustering ----
    def _validate_clustering(
        self, dataset: str, ks: Iterable[int], metric: str, init: str, method: str, max_iter: int, seed: int | None
    ) -> fb.FuzzyDataset:
        ds = self._dataset(dataset)
        for k in ks:
            if not _is_int(k) or not 1 <= k <= len(ds):
                raise ServiceError(f"k должно быть целым от 1 до N={len(ds)}.")
        if metric not in fb.available_metrics():
            raise ServiceError(f"Неизвестная метрика: {metric}.")
        if init not in INITS:
            raise ServiceError(f"Неизвестная инициализация: {init}.")
        if method not in METHODS:
            raise ServiceError(f"Неизвестный алгоритм: {method}.")
        if not _is_int(max_iter) or max_iter < 1:
            raise ServiceError("Максимум итераций должен быть целым не меньше 1.")
        _check_seed(seed)
        return ds

    @staticmethod
    def clustering_key(dataset: str, k: int, metric: str = "euclidean", method: str = "pam") -> str:
        """Key of a stored clustering result: "<dataset>/k=<k> <metric> <method>"."""
        return f"{dataset}/k={int(k)} {metric} {method}"

    @_guarded("run_clustering")
    def run_clustering(
        self,
        dataset: str,
        k: int,
        metric: str = "euclidean",
        init: str = "build",
        method: str = "pam",
        max_iter: int = 300,
        seed: int | None = None,
    ) -> Result[fb.ClusteringResult]:
        """K-medoids on a dataset; stored under ``clustering_key(dataset, k, metric, method)``."""
        ds = self._validate_clustering(dataset, [k], metric, init, method, max_iter, seed)
        result = fb.KMedoids(
            int(k), metric=metric, init=init, method=method, max_iter=int(max_iter), random_state=seed
        ).fit(ds)
        key = self.clustering_key(dataset, k, metric, method)
        self._s.clusterings[key] = result
        return self._ok(
            "run_clustering",
            result,
            f"Кластеризация {key}: {method}, {metric}, J={result.objective:.4g}, "
            f"силуэт={result.silhouette:.4f}, итераций={result.n_iter}",
        )

    @_guarded("compare_k")
    def compare_k(
        self,
        dataset: str,
        k_values: Iterable[int],
        metric: str = "euclidean",
        init: str = "build",
        method: str = "pam",
        max_iter: int = 300,
        seed: int | None = None,
    ) -> Result[pd.DataFrame]:
        """Table k, objective, silhouette, n_iter for several k."""
        ks = list(k_values)
        ds = self._validate_clustering(dataset, ks, metric, init, method, max_iter, seed)
        df = fb.compare_k(ds, ks, metric=metric, init=init, method=method, max_iter=int(max_iter), random_state=seed)
        return self._ok("compare_k", df, f"Сравнение k={ks[0]}..{ks[-1]} для набора {dataset}", changed=False)

    @staticmethod
    def available_metrics() -> list[str]:
        """Names of registered distance metrics."""
        return list(fb.available_metrics())

    def list_clusterings(self) -> list[str]:
        """Keys of stored clustering results."""
        return list(self._s.clusterings)

    def _view(self, key: str) -> ClusteringView:
        if key not in self._s.clusterings:
            raise ServiceError(f"Результат кластеризации {key} не найден.")
        return ClusteringView(key, self._dataset(key.rsplit("/k=", 1)[0]), self._s.clusterings[key])

    @_guarded("get_clustering")
    def get_clustering(self, key: str) -> Result[ClusteringView]:
        """Clustering result with its dataset."""
        return Result.success(self._view(key))

    @_guarded("clustering_summary")
    def clustering_summary(self, key: str) -> Result[pd.DataFrame]:
        """Per-cluster statistics (library ``summary``)."""
        v = self._view(key)
        return Result.success(v.result.summary(v.dataset))

    @_guarded("clustering_objects")
    def clustering_objects_frame(self, key: str) -> Result[pd.DataFrame]:
        """Table id, n, p, cluster, is_medoid, silhouette."""
        v = self._view(key)
        df = v.dataset.to_dataframe()[["id", "n", "p"]].copy()
        df["cluster"] = v.result.labels
        flags = [False] * len(df)
        for m in v.result.medoid_indices:
            flags[int(m)] = True
        df["is_medoid"] = flags
        df["silhouette"] = v.result.silhouette_samples
        return Result.success(df)

    @_guarded("object_parameters")
    def object_parameters(self, key: str) -> Result[pd.DataFrame]:
        """Table id, n, p, mode, centroid, sigma, cluster, is_medoid, silhouette of a clustering."""
        return Result.success(self._object_parameters(key))

    def _object_parameters(self, key: str) -> pd.DataFrame:
        v = self._view(key)
        df = v.dataset.to_dataframe()
        df["sigma"] = np.sqrt(df["n"] * df["p"] * (1.0 - df["p"]))
        df["cluster"] = v.result.labels
        df["is_medoid"] = False
        df.loc[np.asarray(v.result.medoid_indices, dtype=int), "is_medoid"] = True
        df["silhouette"] = v.result.silhouette_samples
        # μ-based characteristics, in the order of the dataset rows: width = number of points of the
        # 0.5-cut, power_norm = Σμ / (n+1) (Σμ itself is 1 / max P(X=k))
        mus = [f.distribution()[1] for f in v.dataset.items]
        df["width"] = [int((mu >= 0.5).sum()) for mu in mus]
        df["power_norm"] = [float(mu.sum()) / (n + 1) for mu, n in zip(mus, df["n"])]
        return df

    @_guarded("filter_objects")
    def filter_objects(self, key: str, flt: ObjectFilter) -> Result[np.ndarray]:
        """Boolean mask over the objects of a clustering that pass ``flt``."""
        df = self._object_parameters(key)
        mask = np.ones(len(df), dtype=bool)
        for name, bounds in flt.ranges.items():
            if name not in FILTER_FIELDS:
                raise ServiceError(f"Неизвестный параметр фильтра: {name}.")
            lo, hi = (float(b) for b in bounds)
            if math.isnan(lo) or math.isnan(hi) or lo > hi:
                raise ServiceError(f"Фильтр «{FILTER_FIELDS[name]}»: нижняя граница больше верхней.")
            col = df[name].to_numpy(dtype=float)
            mask &= (col >= lo) & (col <= hi)
        if flt.clusters is not None:
            mask &= df["cluster"].isin(list(flt.clusters)).to_numpy()
        needle = flt.id_contains.strip().casefold()
        if needle:
            mask &= df["id"].str.casefold().str.contains(needle, regex=False).to_numpy()
        return Result.success(mask)

    @_guarded("alpha_cuts")
    def alpha_cuts(self, key: str, alpha: float) -> Result[pd.DataFrame]:
        """α-cut of every object: id, cluster, lo, hi (bounds), size (number of points).

        A binomial μ is unimodal, so the cut is the whole integer range lo..hi.
        """
        if isinstance(alpha, bool) or not isinstance(alpha, numbers.Real) or not 0.0 < alpha <= 1.0:
            raise ServiceError("α должно быть числом из (0, 1].")
        v = self._view(key)
        cuts = [f.to_discrete().alpha_cut(float(alpha)) for f in v.dataset.items]
        return Result.success(
            pd.DataFrame(
                {
                    "id": list(v.result.ids),
                    "cluster": v.result.labels,
                    "lo": [float(c.min()) for c in cuts],
                    "hi": [float(c.max()) for c in cuts],
                    "size": [int(c.size) for c in cuts],
                }
            )
        )

    @_guarded("distance_frame")
    def distance_frame(self, key: str) -> Result[pd.DataFrame]:
        """Distance matrix with object ids as index and columns."""
        r = self._view(key).result
        return Result.success(pd.DataFrame(r.distance_matrix, index=r.ids, columns=r.ids))

    # ---- project ----
    @_guarded("new_project")
    def new_project(self) -> Result[None]:
        """Drop all state."""
        self._s = _State()
        return self._ok("new_project", None, "Создан новый проект")

    @_guarded("save_project")
    def save_project(self, path: Path | str) -> Result[str]:
        """Write the whole state to a JSON file."""
        s = self._s
        write_project(
            path,
            {
                "counters": dict(s.counters),
                "numbers": [{"id": i, "object": object_to_dict(f)} for i, f in s.numbers.items()],
                "operations": [
                    {
                        "id": r.id,
                        "description": r.description,
                        "a_id": r.a_id,
                        "b_id": r.b_id,
                        "op": r.op,
                        "object": object_to_dict(r.number),
                    }
                    for r in s.operations.values()
                ],
                "datasets": [object_to_dict(d) for d in s.datasets.values()],
                "clusterings": [{"key": k, "object": object_to_dict(c)} for k, c in s.clusterings.items()],
            },
        )
        return self._ok("save_project", str(path), f"Проект сохранён: {path}", changed=False)

    @_guarded("load_project")
    def load_project(self, path: Path | str) -> Result[str]:
        """Replace the state with the contents of a project file."""
        data = read_project(path)
        new = _State()
        try:
            for e in data["numbers"]:
                new.numbers[str(e["id"])] = object_from_dict(e["object"])
            for e in data["operations"]:
                new.operations[str(e["id"])] = OperationRecord(
                    str(e["id"]), e["description"], e["a_id"], e["b_id"], e["op"], object_from_dict(e["object"])
                )
            for d in data["datasets"]:
                ds = object_from_dict(d)
                new.datasets[ds.name] = ds
            for e in data["clusterings"]:
                new.clusterings[e["key"]] = object_from_dict(e["object"])
            new.counters.update({k: int(v) for k, v in data["counters"].items()})
        except (KeyError, TypeError, AttributeError) as exc:
            raise ServiceError(f"Файл проекта повреждён: {exc!r}") from exc
        self._s = new
        return self._ok("load_project", str(path), f"Проект загружен: {path}")

    # ---- export ----
    @_guarded("export_dataset_csv")
    def export_dataset_csv(self, name: str, path: Path | str) -> Result[str]:
        """Dataset to CSV (id, n, p)."""
        fb.dataset_to_csv(self._dataset(name), path)
        return self._ok("export_dataset_csv", str(path), f"Набор {name} экспортирован в {path}", changed=False)

    @_guarded("export_clustering_csv")
    def export_clustering_csv(self, key: str, path: Path | str) -> Result[str]:
        """Clustering to CSV (id, cluster, is_medoid, silhouette)."""
        fb.clustering_to_csv(self._view(key).result, path)
        return self._ok("export_clustering_csv", str(path), f"Кластеризация {key} экспортирована в {path}", changed=False)

    @_guarded("export_journal")
    def export_journal(self, path: Path | str) -> Result[str]:
        """Journal to CSV."""
        self.journal.export_csv(path)
        return self._ok("export_journal", str(path), f"Журнал экспортирован в {path}", changed=False)
