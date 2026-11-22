# Архитектура

Два независимо устанавливаемых пакета в одном репозитории:

```
NLBC/
├── core/                         # fuzzy_binomial — математическое ядро, без Qt
│   ├── pyproject.toml            # deps: numpy, scipy, pandas
│   ├── src/fuzzy_binomial/
│   │   ├── __init__.py           # реэкспорт публичного API
│   │   ├── exceptions.py
│   │   ├── models/      binomial.py, discrete.py, membership.py
│   │   ├── operations/  arithmetic.py, comparison.py
│   │   ├── generation/  generator.py
│   │   ├── metrics/     distance.py
│   │   ├── clustering/  kmedoids.py, quality.py
│   │   └── serialization/ json_serializer.py, csv_serializer.py
│   └── tests/
├── app/                          # fuzzy_app — сервисный слой + GUI
│   ├── pyproject.toml            # deps: fuzzy_binomial, PySide6, matplotlib, pandas
│   ├── src/fuzzy_app/
│   │   ├── __main__.py           # python -m fuzzy_app
│   │   ├── service/     workspace.py, result.py, journal.py, project.py
│   │   └── gui/         main_window.py, plot_widget.py, pages/*.py
│   └── tests/                    # тесты сервиса (без GUI) + smoke GUI (offscreen)
└── docs/ARCHITECTURE.md
```

```
 ┌──────────── fuzzy_app ─────────────┐
 │  gui (PySide6, matplotlib)         │  только отображение и ввод
 │      │ вызывает, получает Result   │
 │      ▼                             │
 │  service.FuzzyWorkspaceService     │  состояние, журнал, проекты, ошибки → Result
 └──────┼─────────────────────────────┘
        ▼ публичный API
 ┌──────────── fuzzy_binomial ────────┐
 │ models ─► operations, metrics ─► clustering
 │ generation ─► models               │
 │ serialization ─► всё выше          │
 └────────────────────────────────────┘
```

Зависимость строго однонаправленная: `fuzzy_binomial` не импортирует ничего из `fuzzy_app`
и не знает о Qt. Вся математика — в ядре; сервис и GUI только вызывают её.

## Принятые решения и допущения

1. **Общий протокол вместо иерархии.** Всё, что умеет `to_discrete() -> DiscreteFuzzyNumber`,
   является нечеткой величиной (`FuzzyNumberLike`, `typing.Protocol`). Операции, сравнения и
   метрики работают через `to_discrete()`, поэтому смешивать биномиальные и дискретные
   величины можно в любом сочетании, а код не дублируется.
2. **Численная устойчивость.** μ(k) считается в лог-пространстве:
   `μ(k) = exp(logpmf(k) − max_j logpmf(j))` (`scipy.stats.binom.logpmf`). Это не теряет
   точность при больших n, где pmf уходит в underflow. p = 0 → μ = [1, 0, …, 0];
   p = 1 → μ = [0, …, 0, 1] (явная ветка, без `log(0)`).
3. **Нормирование — стратегия.** `MembershipNormalizer` (Protocol) получает вектор
   log-pmf и возвращает μ. По умолчанию `MaxNormalizer` (формула из задания).
   Альтернатива для расширения — `SumNormalizer` (μ = pmf, без растяжения до 1).
4. **Область определения vs носитель.** Область определения биномиальной величины —
   {0..n}; носитель — точки, где μ > 0 (при p ∈ {0, 1} это одна точка).
   `DiscreteFuzzyNumber` хранит точки с μ = 0 только если их передали явно; `support()`
   их отфильтровывает.
5. **Совпадающие аргументы.** Значения x, отличающиеся меньше чем на `ATOL = 1e-9`,
   считаются одной точкой (квантование `round(x / ATOL)`); степень принадлежности —
   максимум (max-агрегация, согласованная с принципом обобщения).
6. **Арифметика.** Принцип обобщения Заде на декартовом произведении носителей:
   `z = op(x_i, y_j)`, `μ = min(μ_A(x_i), μ_B(y_j))`, затем max по совпадающим z.
   Векторизовано через `np.subtract.outer`/… и `np.maximum.at`. Пары с μ = 0 не участвуют.
   Деление: пары с y = 0 исключаются; если у B после исключения не осталось точек
   с μ > 0 — `FuzzyZeroDivisionError`. Результат всегда `DiscreteFuzzyNumber`.
   Скалярные операции: `scale(a, c)` (c·x), `shift(a, c)` (x + c) — точные отображения
   носителя. Операторы `+ - * /` у классов делегируют в те же функции.
7. **Сравнение — явные функции**, операторы `< <= > >=` не перегружаются:
   `compare_by_centroid`, `compare_by_support` (лексикографически по (min, max) носителя),
   `membership_distance` (расстояние метрики), `possibility_leq(a, b) =
   max_{x ≤ y} min(μ_A(x), μ_B(y))` и `necessity_leq(a, b) = 1 − possibility(A > B)`.
   `compare_by_*` возвращают −1 / 0 / 1.
8. **Метрика на общей сетке.** Для любого набора величин строится объединение их точек
   (сетка), каждая величина превращается в вектор μ на сетке (0 вне носителя). Для
   L_p-метрик расстояние на объединении всех точек совпадает с расстоянием на объединении
   точек пары, поэтому матрица N×N считается одним `scipy.spatial.distance.cdist`.
   Для биномиальных величин сетка = {0..max n}, что в точности формула задания.
   Метрики: `euclidean` (по заданию), `hamming` (L1), `chebyshev` (L∞);
   расширение — реализовать `Metric` и зарегистрировать `register_metric`.
9. **K-medoids = PAM.** Инициализация `build` (детерминированный BUILD Кауфмана–Руссеу),
   `random` или `kmedoids++` (зависят от `random_state`). Оптимизация: `pam` (SWAP —
   лучшая перестановка медоид↔не-медоид за итерацию, пока J уменьшается) или
   `alternate` (Voronoi-итерации). Остановка: J не уменьшилась больше чем на `tol`,
   либо медоиды не изменились, либо `max_iter`. Работает на готовой матрице расстояний,
   поэтому от метрики не зависит. Ничьи при назначении — к медоиду с меньшим индексом.
10. **Генератор** не ограничивает count сверху (библиотека общая); ограничение 100–300 из
    задания проверяет сервисный слой. Стратегия параметров — `ParameterSampler`
    (Protocol), по умолчанию `UniformSampler` (n ~ U{n_min..n_max}, p ~ U[p_min, p_max]).
    Генератор использует `numpy.random.default_rng(random_state)`.
11. **Идентификаторы объектов** — строки; у набора `FuzzyDataset` ids генерируются как
    `"F001"…`, их порядок совпадает с порядком в `items` и строками матрицы расстояний.
    В сервисе ручные величины — `N1…`, результаты операций — `R1…`, элементы наборов —
    `<набор>/<id>` (например `D1/F001`).

## Публичный API `fuzzy_binomial`

```python
# models
class FuzzyNumberLike(Protocol):
    def to_discrete(self) -> DiscreteFuzzyNumber: ...

class DiscreteFuzzyNumber:
    def __init__(self, points: Iterable[tuple[float, float]] | Mapping[float, float]): ...
    @classmethod
    def from_arrays(cls, xs: ArrayLike, mus: ArrayLike) -> DiscreteFuzzyNumber: ...
    xs: np.ndarray            # отсортированные, read-only
    mus: np.ndarray           # read-only, в [0, 1]
    def membership(self, x: float | ArrayLike) -> float | np.ndarray   # 0 вне точек
    def support(self) -> np.ndarray                  # xs где mu > 0
    def height(self) -> float                        # max mu
    def is_normal(self) -> bool
    def modes(self) -> np.ndarray                    # xs где mu == height
    def centroid(self) -> float                      # Σ x μ / Σ μ
    def alpha_cut(self, alpha: float) -> np.ndarray
    def to_discrete(self) -> DiscreteFuzzyNumber     # self
    def to_dict(self) -> dict;  @classmethod from_dict(d)
    __len__, __eq__ (поточечно с ATOL), __repr__, + - * / (делегируют в operations)
    # Ошибки: пустой набор, NaN/inf, μ вне [0,1], несовпадение длин → InvalidFuzzyNumberError

class BinomialFuzzyNumber:
    def __init__(self, n: int, p: float, normalizer: MembershipNormalizer | None = None): ...
    n: int; p: float          # read-only properties; n ≥ 1 (int, не bool), 0 ≤ p ≤ 1
    def membership(self, k: int | ArrayLike) -> float | np.ndarray     # 0 вне {0..n}
    def distribution(self) -> tuple[np.ndarray, np.ndarray]           # (k, mu)
    def domain(self) -> np.ndarray                   # 0..n
    def support(self) -> np.ndarray
    def height(self) -> float
    def mode(self) -> int                            # argmax mu (меньший при ничьей)
    def modes(self) -> np.ndarray
    def centroid(self) -> float
    def statistics(self) -> dict[str, float]         # mean=np, variance, std, skewness,
                                                     # kurtosis (scipy), mode, centroid,
                                                     # support_min/max, height, cardinality=Σμ
    def to_discrete(self) -> DiscreteFuzzyNumber
    def to_dict(self) -> dict;  @classmethod from_dict(d)
    __eq__/__hash__ по (n, p), __repr__, + - * / → DiscreteFuzzyNumber
    # Ошибки: InvalidParameterError

class MembershipNormalizer(Protocol):
    def __call__(self, log_pmf: np.ndarray) -> np.ndarray: ...
class MaxNormalizer; class SumNormalizer

# operations
add(a, b), subtract(a, b), multiply(a, b), divide(a, b) -> DiscreteFuzzyNumber
apply_binary(a, b, op: Callable[[ndarray, ndarray], ndarray], *, exclude_zero_b=False)
scale(a, c: float), shift(a, c: float) -> DiscreteFuzzyNumber
compare_by_centroid(a, b) -> int
compare_by_support(a, b) -> int
membership_distance(a, b, metric: str | Metric = "euclidean") -> float
possibility_leq(a, b) -> float          # Pos(A ≤ B)
possibility_gt(a, b) -> float           # Pos(A > B); necessity_leq = 1 − possibility_gt
necessity_leq(a, b) -> float
compare(a, b) -> dict[str, float | int]   # все способы сразу, для отображения; ключи: centroid_a,
    # centroid_b, compare_by_centroid, compare_by_support, distance, possibility_leq_ab/_ba,
    # necessity_leq_ab/_ba
# Скалярные операторы у BinomialFuzzyNumber/DiscreteFuzzyNumber: a ± c, c − a, c·a, a/c, c/a, −a
# (c — число: shift/scale; деление на скаляр 0 → FuzzyZeroDivisionError; c/a = divide({c: 1}, a))

# generation
class ParameterSampler(Protocol):
    def sample(self, count: int, rng: np.random.Generator) -> list[tuple[int, float]]: ...
class UniformSampler(n_range: tuple[int, int], p_range: tuple[float, float])  # атрибуты n_range, p_range
@dataclass class FuzzyDataset:
    name: str; ids: list[str]; items: list[BinomialFuzzyNumber]; params: dict
    # params: count, n_range, p_range, random_state (как задан), seed (эффективный, всегда int),
    #         sampler (имя класса; "csv" для наборов, прочитанных из CSV, где seed = None)
    def __len__; def __iter__; def get(id) -> BinomialFuzzyNumber            # KeyError, если нет
    def to_dataframe(self) -> pd.DataFrame   # id, n, p, mode, centroid
    def to_dict / from_dict
generate_binomial_set(count, n_range=(5, 20), p_range=(0.1, 0.9), random_state=None,
                      sampler: ParameterSampler | None = None, name="dataset") -> FuzzyDataset
regenerate(dataset, random_state: int | str | None = None, *, sampler=None) -> FuzzyDataset
    # "same" — прежний seed (идентичный набор), None — новый seed, int — заданный seed;
    # sampler обязателен, если исходный не UniformSampler/csv (иначе InvalidParameterError)

# metrics
class Metric(Protocol):
    name: str
    def pairwise(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray: ...  # строки = векторы μ
EuclideanMetric, HammingMetric, ChebyshevMetric
register_metric(metric: Metric); get_metric(name) -> Metric; available_metrics() -> list[str]
membership_matrix(items) -> tuple[np.ndarray grid, np.ndarray M]   # M: N × len(grid)
distance(a, b, metric="euclidean") -> float
distance_matrix(items, metric="euclidean") -> np.ndarray          # симметричная, диагональ 0

# clustering
class KMedoids:
    def __init__(self, n_clusters: int, *, metric: str | Metric = "euclidean",
                 init: Literal["build", "random", "kmedoids++"] = "build",
                 method: Literal["pam", "alternate"] = "pam",
                 max_iter: int = 300, tol: float = 0.0, random_state: int | None = None)
    def fit(self, items: Sequence[FuzzyNumberLike] | FuzzyDataset, ids=None) -> ClusteringResult
    def fit_precomputed(self, D: np.ndarray, ids: Sequence[str] | None = None) -> ClusteringResult
@dataclass class ClusteringResult:
    labels: np.ndarray            # (N,) 0..k-1
    medoid_indices: np.ndarray    # (k,)
    objective: float              # J = Σ d(A_i, M_label(i))
    n_iter: int; converged: bool
    distance_matrix: np.ndarray
    ids: list[str]
    silhouette: float             # средний; NaN при k == 1 или k == N
    silhouette_samples: np.ndarray
    params: dict                  # n_clusters, metric, init, method, max_iter, random_state
    def clusters(self) -> dict[int, list[str]]       # ids по кластерам
    def cluster_sizes(self) -> dict[int, int]
    def medoid_ids(self) -> list[str]
    def summary(self, items=None) -> pd.DataFrame     # cluster, size, medoid_id, medoid n,p,
                                                      # mean_n, mean_p, n_min..max, p_min..max,
                                                      # mean_dist_to_medoid
    def to_dict / from_dict
silhouette_samples(D, labels) -> np.ndarray;  silhouette_score(D, labels) -> float
objective(D, labels, medoid_indices) -> float
compare_k(items_or_D, k_values: Iterable[int], **kmedoids_kwargs) -> pd.DataFrame  # k, objective, silhouette, n_iter

# serialization
to_json(obj) -> str; from_json(s) -> obj   # объекты с полем "type": binomial|discrete|dataset|clustering
object_to_dict(obj) -> dict; object_from_dict(d) -> obj   # то же без строки; используются сервисом
                                                          # (в fuzzy_binomial.serialization)
save_json(obj, path); load_json(path)
dataset_to_csv(dataset, path); dataset_from_csv(path, name=None) -> FuzzyDataset
clustering_to_csv(result, path)    # id, cluster, is_medoid, silhouette
distribution_to_csv(fuzzy, path)   # x, mu

# exceptions
FuzzyError(Exception) ← InvalidParameterError(ValueError-совместимая), InvalidFuzzyNumberError,
FuzzyZeroDivisionError(ZeroDivisionError-совместимая), ClusteringError, SerializationError
```

## Сервисный слой `fuzzy_app.service`

Идентификаторы: `N1…` — ручные величины, `R1…` — результаты операций, `D1…` — наборы
(имя можно задать), элементы набора — `D1/F001` (через слэш; поэтому `/` запрещён в ручных id и
именах наборов). Ключ результата кластеризации задаёт
`FuzzyWorkspaceService.clustering_key(dataset, k, metric, method)` =
`"<dataset>/k=<k> <metric> <method>"`, например `D1/k=4 euclidean pam`.

Все методы-действия возвращают `Result` и никогда не бросают исключений в GUI; простые запросы
состояния (`list_*`, `available_metrics`, `clustering_key`, `subscribe`) возвращают обычные значения.

```python
@dataclass(frozen=True) class Result(Generic[T]):
    ok: bool; value: T | None = None; error: str | None = None   # error — текст для GUI
    @staticmethod success(value=None) / failure(message)

class Journal:                  # in-memory список записей + файл (logging.FileHandler)
    entries: list[JournalEntry(timestamp, level, action, message)]
    log_path                    # по умолчанию ~/.local/share/fuzzy_app/fuzzy_app.log
    def info/error(action, message); subscribe(callback(entry)) — для живого обновления GUI
    def export_csv(path); close()

class FuzzyWorkspaceService:
    def __init__(self, log_path: Path | str | None = None)
    journal: Journal
    def subscribe(callback: Callable[[], None])   # вызывается при каждом изменении состояния
    # величины (ручные): id → BinomialFuzzyNumber
    create_number(n, p, id=None) -> Result[str];  update_number(id, n, p) -> Result[str]
    delete_number(id) -> Result[str];  list_numbers() -> list[tuple[str, BinomialFuzzyNumber]]
    get(id) -> Result[FuzzyNumberLike]   # ищет в ручных ("N1"), результатах ("R1") и наборах ("D1/F001")
    list_objects() -> list[ObjectInfo(id, label)]   # всё, что можно взять операндом
    # операции: результат сохраняется под id "R1", "R2"… с описанием "A + B"
    apply_operation(a_id, b_id, op: "add|subtract|multiply|divide") -> Result[str]
    list_results() -> list[OperationRecord]
    compare(a_id, b_id) -> Result[dict]
    # наборы
    generate_dataset(count, n_range, p_range, seed=None, name=None) -> Result[str]  # 100 ≤ count ≤ 300
    regenerate_dataset(name, new_seed: bool) -> Result[str]   # заменяет набор (тот же name) и
                                                              # удаляет его устаревшие кластеризации
    list_datasets() -> list[str];  get_dataset(name) -> Result[FuzzyDataset]
    delete_dataset(name) -> Result[str]          # вместе с его кластеризациями
    dataset_frame(name) -> Result[DataFrame]     # id, n, p, mode, centroid
    # кластеризация: результаты по ключу clustering_key(...)
    run_clustering(dataset, k, metric="euclidean", init="build", method="pam",
                   max_iter=300, seed=None) -> Result[ClusteringResult]
    compare_k(dataset, k_values, metric, init, method, max_iter, seed) -> Result[DataFrame]
    available_metrics() -> list[str];  clustering_key(dataset, k, metric, method) -> str
    list_clusterings() -> list[str];  get_clustering(key) -> Result[ClusteringView(key, dataset, result)]
    clustering_summary(key) -> Result[DataFrame]          # ClusteringResult.summary
    clustering_objects_frame(key) -> Result[DataFrame]    # id, n, p, cluster, is_medoid, silhouette
    distance_frame(key) -> Result[DataFrame]              # матрица расстояний, индекс и столбцы = ids
    object_parameters(key) -> Result[DataFrame]           # id, n, p, mode, centroid, sigma, cluster, is_medoid, silhouette
    filter_objects(key, ObjectFilter(ranges, clusters, id_contains)) -> Result[ndarray[bool]]
                                                          # ranges: {поле FILTER_FIELDS: (lo, hi)}, границы включительно
    alpha_cuts(key, alpha) -> Result[DataFrame]           # id, cluster, lo, hi, size; α ∈ (0, 1]
    # проект и экспорт
    new_project() -> Result[None]                          # сбрасывает всё состояние
    save_project(path) / load_project(path) -> Result[str] # JSON {"format": "fuzzy_app_project",
                                                           #        "version": 1, …}: всё состояние
    export_dataset_csv(name, path) / export_clustering_csv(key, path) / export_journal(path)
```

Сервис не считает ничего сам: он валидирует ввод на уровне задания (диапазон count,
k ≤ N, n ≥ 1, 0 ≤ p ≤ 1, seed ≥ 0, известные metric/init/method), вызывает ядро, сохраняет
результат в состояние, пишет в журнал и превращает исключения ядра в `Result.failure` с понятным
текстом.

## GUI `fuzzy_app.gui`

`MainWindow`: меню (Файл: новый/открыть/сохранить проект, экспорт; Справка), панель
инструментов, слева навигация (`QListWidget`), справа `QStackedWidget` со страницами,
строка состояния. Страницы — отдельные модули, получают сервис в конструкторе:

| Страница | Содержимое |
|---|---|
| Величины | таблица id/n/p, форма n/p, создать/изменить/удалить, характеристики, график μ (stem + линия) |
| Операции | два комбобокса, операция, результат (таблица x/μ, характеристики), сравнения, график A, B, результат |
| Генерация | count/n/p/seed (+ «случайный»)/имя, «Сгенерировать», «Повторить с новым/тем же seed», «Удалить набор», таблица id/n/p, диаграмма n–p, экспорт CSV |
| Кластеризация | набор, алгоритм, k, метрика, init, seed, max_iter, «Запустить», «Сравнить k (2..10)»; вкладки: кластеры, объекты, матрица расстояний, сравнение k; J, силуэт |
| Визуализация | результат кластеризации, кластер, уровень α (поле + ползунок), сворачиваемый фильтр величин (диапазоны n, p, моды, центра тяжести, σ, силуэта; подстрока id); вкладки: μ всех/кластера с линией α и α-срезами медоидов, медоиды (точки α-среза закрашены), α-срезы всех отфильтрованных величин (клик → срез объекта), scatter n–p / np–σ (скрытые фильтром — серым), тепловая карта по отфильтрованным (клик → пара и d), статистика |
| Журнал | таблица записей, обновляется вживую |
