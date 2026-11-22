# NLBC — нечёткие биномиальные величины

Проект состоит из двух независимо устанавливаемых пакетов:

- **`fuzzy_binomial`** (`core/`) — математическое ядро без зависимости от Qt: биномиальные нечёткие
  величины, арифметика по принципу обобщения Заде, сравнение, метрики, генерация наборов,
  кластеризация K-medoids, сериализация.
- **`fuzzy_app`** (`app/`) — настольное приложение: сервисный слой (состояние, журнал, проекты,
  ошибки в виде `Result`) и GUI на PySide6/matplotlib.

Назначение: строить нечёткие величины с биномиальной функцией принадлежности, выполнять над ними
арифметические операции и сравнения, генерировать наборы по 100–300 величин и кластеризовать их
методом K-medoids с оценкой качества (целевая функция, силуэт).

Содержание: [модель](#математическая-модель) · [представление](#представление-величин) ·
[арифметика](#арифметика-принцип-обобщения-заде) · [сравнение](#способы-сравнения) ·
[метрики](#метрика-расстояния) · [K-medoids](#кластеризация-k-medoids) ·
[архитектура](#архитектура) · [API](#api-библиотеки) · [установка](#установка-и-запуск) ·
[GUI](#руководство-пользователя-gui) · [примеры](#примеры-использования-библиотеки) ·
[допущения](#принятые-допущения)

Теория с выводами и примерами — в [docs/THEORY.md](docs/THEORY.md).

## Математическая модель

Для величины с параметрами `n ≥ 1` (целое), `0 ≤ p ≤ 1`:

```
P(X=k) = C(n,k) · p^k · (1-p)^(n-k),     k = 0..n
μ(k)   = P(X=k) / max_j P(X=j)
```

- **Область определения** — `{0, 1, …, n}`; вне неё `μ = 0`.
- **Носитель** — точки с `μ > 0`. При `0 < p < 1` это вся область; при `p = 0` — одна точка `{0}`,
  при `p = 1` — одна точка `{n}`.
- **Граничные p** обрабатываются явной веткой (без `log(0)`): `p = 0 → μ = [1, 0, …, 0]`,
  `p = 1 → μ = [0, …, 0, 1]`.
- **Лог-пространство.** `μ(k) = exp(logpmf(k) − max_j logpmf(j))` (`scipy.stats.binom.logpmf`):
  при больших `n` обычная pmf уходит в underflow, а отношение через логарифмы сохраняет точность.
  Высота всегда равна 1 (хотя бы в одной точке `μ = 1`).
- **Нормировщики — стратегия.** `MembershipNormalizer` принимает вектор log-pmf и возвращает μ.
  По умолчанию `MaxNormalizer` (формула выше); `SumNormalizer` даёт μ = pmf без растяжения до 1.
  Свой нормировщик передаётся в `BinomialFuzzyNumber(n, p, normalizer=...)`.

## Представление величин

- **`BinomialFuzzyNumber(n, p)`** — неизменяемая биномиальная величина (`n`, `p` — read-only
  свойства). Методы: `membership`, `distribution`, `domain`, `support`, `height`, `mode`, `modes`,
  `centroid`, `statistics`, `to_discrete`, `to_dict`/`from_dict`.
- **`DiscreteFuzzyNumber(points)`** — произвольная конечная нечёткая величина: пары `(x, μ)` или
  `from_arrays(xs, mus)`. `xs` отсортированы, массивы доступны только для чтения, `μ ∈ [0, 1]`.
  Результат любой арифметической операции — всегда `DiscreteFuzzyNumber`.
- **Слияние совпадающих x.** Значения `x`, отличающиеся меньше чем на `ATOL = 1e-9`, считаются
  одной точкой (квантование `round(x / ATOL)`), степень принадлежности — максимум.
- **Протокол `to_discrete`.** Всё, что имеет метод `to_discrete() -> DiscreteFuzzyNumber`,
  является нечёткой величиной (`FuzzyNumberLike`, `typing.Protocol`). Операции, сравнения и метрики
  работают через него, поэтому биномиальные и дискретные величины сочетаются произвольно.

## Арифметика (принцип обобщения Заде)

Для `z = x ∘ y` на декартовом произведении носителей:

```
μ_{A+B}(z) = max_{x+y=z} min(μ_A(x), μ_B(y))
μ_{A−B}(z) = max_{x−y=z} min(μ_A(x), μ_B(y))
μ_{A·B}(z) = max_{x·y=z} min(μ_A(x), μ_B(y))
μ_{A/B}(z) = max_{x/y=z, y≠0} min(μ_A(x), μ_B(y))
```

- Реализация векторизована (`np.add.outer`-подобное broadcasting и агрегация max по совпадающим z);
  пары с `μ = 0` не участвуют.
- **Деление.** Точки делителя с `y = 0` исключаются. Если у `B` после исключения не осталось
  точек с `μ > 0` — `FuzzyZeroDivisionError` (наследник `ZeroDivisionError`).
- **Скалярные операции.** `scale(a, c)` (все `x` умножаются на `c`) и `shift(a, c)` (к `x` прибавляется
  `c`) — точные отображения носителя с сохранением μ. Операторы `+ − * /` у величин работают и с
  числами (`a + 2`, `2 * a`, `-a`, `1 / a`), и с другими величинами; деление на скаляр 0 даёт
  `FuzzyZeroDivisionError`.
- `apply_binary(a, b, op, exclude_zero_b=False)` — общий механизм для собственной бинарной операции.

## Способы сравнения

Явные функции, возвращающие число (`compare_by_*` — `−1 / 0 / 1`):

| Функция | Смысл |
|---|---|
| `compare_by_centroid(a, b)` | по центру тяжести `Σ x·μ / Σ μ` |
| `compare_by_support(a, b)` | лексикографически по `(min, max)` носителя |
| `membership_distance(a, b, metric="euclidean")` | расстояние между функциями принадлежности |
| `possibility_leq(a, b)` | `Pos(A ≤ B) = max_{x≤y} min(μ_A(x), μ_B(y))` |
| `possibility_gt(a, b)` | `Pos(A > B) = max_{x>y} min(μ_A(x), μ_B(y))` |
| `necessity_leq(a, b)` | `Nec(A ≤ B) = 1 − Pos(A > B)` |
| `compare(a, b)` | словарь со всеми показателями сразу |

**Операторы `< <= > >=` не перегружены намеренно:** нечёткие величины не упорядочены линейно, а
разные способы сравнения дают разные, иногда противоречащие ответы. Выбор способа должен быть явным
в коде; `a < b` вызывает `TypeError`.

## Метрика расстояния

На общей сетке (объединение точек всех сравниваемых величин) каждая величина превращается в вектор
μ (0 вне носителя):

```
d(A, B) = sqrt( Σ_x (μ_A(x) − μ_B(x))² )
```

Для биномиальных величин сетка — `{0..max n}`, что в точности формула задания. Для L_p-метрик
расстояние на объединении всех точек совпадает с расстоянием на объединении точек пары, поэтому
матрица N×N считается одним `scipy.spatial.distance.cdist`.

Метрики: `euclidean` (по умолчанию), `hamming` (L1), `chebyshev` (L∞).

**Своя метрика:** реализовать протокол `Metric` (атрибут `name` и метод
`pairwise(X, Y) -> ndarray`, строки — векторы μ) и вызвать `register_metric(metric)`; затем она
доступна по имени везде (`distance`, `KMedoids(metric=...)`, список метрик в GUI) — см. пример ниже.

## Кластеризация K-medoids

Реализован PAM (Partitioning Around Medoids) на готовой матрице расстояний `D`, поэтому алгоритм не
зависит от метрики.

- **Инициализация** (`init`): `build` (детерминированный BUILD Кауфмана–Руссеу), `random`,
  `kmedoids++` (последние два зависят от `random_state`).
- **Оптимизация** (`method`): `pam` — SWAP: на каждой итерации выбирается лучшая замена
  медоид↔не-медоид, пока J уменьшается; `alternate` — Voronoi-итерации (назначить объекты → в каждом
  кластере выбрать объект с минимальной суммой расстояний).
- **Критерий остановки:** J не уменьшилась больше чем на `tol` (и машинный эпсилон), либо медоиды
  не изменились, либо исчерпан `max_iter` (`converged=False`).
- **Целевая функция:** `J = Σ_i d(A_i, M_label(i))`.
- **Силуэт:** `s = (b − a) / max(a, b)`, где `a` — среднее расстояние до своего кластера, `b` — до
  ближайшего чужого; 0 для одноэлементных кластеров; средний силуэт — NaN при `k = 1` и `k = N`.
- **`compare_k`** запускает алгоритм для набора значений `k` (матрица расстояний считается один раз)
  и возвращает таблицу `k, objective, silhouette, n_iter`.
- Ничьи при назначении разрешаются в пользу медоида с меньшим индексом.

**Почему K-medoids, а не K-means.** Центр кластера нечётких величин, посчитанный как среднее,
в общем случае не является биномиальной величиной (и вообще осмысленным объектом набора), а
усреднение μ-векторов искажает форму. Медоид — реальный объект набора, его можно показать и
интерпретировать; кроме того, K-medoids работает с произвольной матрицей расстояний и устойчивее к
выбросам.

## Архитектура

```
 gui (PySide6, matplotlib)  — только отображение и ввод
      │ вызывает, получает Result
 service.FuzzyWorkspaceService — состояние, журнал, проекты, ошибки → Result
      │ публичный API
 fuzzy_binomial: models ─► operations, metrics ─► clustering; generation; serialization
```

Зависимость однонаправленная: ядро ничего не знает о `fuzzy_app` и Qt. Подробности, диаграмма
компонентов и сигнатуры — в [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## API библиотеки

Всё импортируется из `fuzzy_binomial` (`import fuzzy_binomial as fb`).

| Модуль | Основное |
|---|---|
| `models` | `BinomialFuzzyNumber`, `DiscreteFuzzyNumber`, `FuzzyNumberLike`, `MembershipNormalizer`, `MaxNormalizer`, `SumNormalizer`, `ATOL` |
| `operations` | `add`, `subtract`, `multiply`, `divide`, `apply_binary`, `scale`, `shift`, `compare`, `compare_by_centroid`, `compare_by_support`, `membership_distance`, `possibility_leq`, `possibility_gt`, `necessity_leq` |
| `generation` | `generate_binomial_set`, `regenerate`, `FuzzyDataset`, `ParameterSampler`, `UniformSampler` |
| `metrics` | `Metric`, `EuclideanMetric`, `HammingMetric`, `ChebyshevMetric`, `register_metric`, `get_metric`, `available_metrics`, `membership_matrix`, `distance`, `distance_matrix` |
| `clustering` | `KMedoids`, `ClusteringResult`, `compare_k`, `silhouette_samples`, `silhouette_score`, `objective` |
| `serialization` | `to_json`, `from_json`, `save_json`, `load_json`, `dataset_to_csv`, `dataset_from_csv`, `clustering_to_csv`, `distribution_to_csv`; в подмодуле также `object_to_dict`, `object_from_dict` |
| `exceptions` | `FuzzyError` ← `InvalidParameterError`, `InvalidFuzzyNumberError`, `FuzzyZeroDivisionError`, `ClusteringError`, `SerializationError` |

Заметки:

- `generate_binomial_set(count, n_range=(5, 20), p_range=(0.1, 0.9), random_state=None, sampler=None, name="dataset")`;
  в `dataset.params` сохраняется эффективный `seed`. Идентификаторы объектов — `F001`, `F002`, …
- `regenerate(dataset, random_state=None | "same" | int, *, sampler=None)`: `"same"` — тот же seed
  (идентичный набор), `None` — новый seed, число — заданный seed.
- `KMedoids(n_clusters, *, metric, init, method, max_iter=300, tol=0.0, random_state=None)`;
  методы `fit(items_or_dataset)` и `fit_precomputed(D)`.
- `ClusteringResult`: `labels`, `medoid_indices`, `objective`, `n_iter`, `converged`,
  `distance_matrix`, `ids`, `silhouette`, `silhouette_samples`, `params`; методы `clusters()`,
  `cluster_sizes()`, `medoid_ids()`, `summary(items)`.

## Установка и запуск

Нужен Python ≥ 3.11. Из корня репозитория.

**uv:**

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e core                 # только библиотека (numpy, scipy, pandas)
uv pip install -e "core[test]"         # + pytest
uv pip install -e "app[test]"          # приложение поверх core (+ PySide6, matplotlib)
```

**pip:**

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e core                    # только библиотека
pip install -e core -e "app[test]"     # приложение поверх core
```

`app` зависит от `fuzzy-binomial`; при установке `app` отдельно сначала поставьте `core`.

**Запуск GUI:**

```bash
python -m fuzzy_app      # или
fuzzy-app
```

**Тесты:**

```bash
python -m pytest core/tests            # библиотека
python -m pytest app/tests             # сервис + smoke GUI (QT_QPA_PLATFORM=offscreen при отсутствии дисплея)
```

**Запуск из терминала snap-приложения (например, VSCode из snap).** Такой терминал передаёт
дочерним процессам `GSETTINGS_SCHEMA_DIR`, `GTK_PATH`, `XDG_DATA_DIRS` и др., указывающие внутрь
snap; Qt-тема GTK читает несовместимую схему и GLib аварийно завершает процесс
(`Settings schema ... does not contain a key named 'antialiasing'`). Точка входа `fuzzy_app`
сама убирает эти переменные перед стартом Qt. Если Qt запускается иначе (свой скрипт поверх
`fuzzy_app.gui`), запускайте его из обычного терминала.

## Руководство пользователя (GUI)

Окно: слева список страниц, справа содержимое, снизу строка состояния (последнее сообщение журнала;
ошибки с префиксом «Ошибка:»). На панели инструментов — «Новый проект», «Открыть…», «Сохранить» и
быстрые переходы на страницы. Любое изменение состояния обновляет все страницы. Ошибки ввода
показываются сообщением, приложение при этом не падает.

### Величины
Таблица `id / n / p / Мода / Центроид` созданных вручную величин (id `N1`, `N2`, …).
Поля **n (число испытаний)** и **p (вероятность)**; кнопки **Создать**, **Изменить выбранную**
(нужна выбранная строка), **Удалить**. При выборе строки поля заполняются её параметрами, ниже
показываются характеристики (среднее, дисперсия, стд. отклонение, асимметрия, эксцесс, мода,
центроид, границы носителя, высота, мощность Σμ), справа — график μ(k).

### Операции
Выпадающие списки **A**, **Операция** (+, −, ×, ÷) и **B**: в списках величины `N…`, результаты
предыдущих операций `R…` и элементы наборов `D1/F001`. Кнопки **Вычислить** (результат сохраняется
как `R1`, `R2`, …, его можно использовать дальше как операнд) и **Сравнить A и B**. Показываются
таблица результата `x / μ(x)`, его характеристики (высота, центроид, границы носителя, число точек),
таблица сравнения (центроиды, сравнение по центроиду и по носителю, расстояние d(A, B),
Pos/Nec для `A ≤ B` и `B ≤ A`) и график A, B и результата. Деление на величину с носителем {0}
даёт сообщение об ошибке.

### Генерация
Форма: **Количество** (100–300), **n (min … max)**, **p (min … max)**, **Seed** с флажком
**случайный**, **Имя набора** (пусто — авто `D1`, `D2`, …). Кнопка **Сгенерировать**. Ниже
выбор набора, строка с числом величин и seed, кнопки **Повторить с новым seed**,
**Повторить с тем же seed** (набор заменяется, его результаты кластеризации удаляются),
**Удалить набор**, **Экспорт CSV…**; таблица `id / n / p` и диаграмма (n, p).

### Кластеризация
Параметры: **Набор**, **Алгоритм** (K-medoids PAM / alternate), **k** (2…min(20, N)), **Метрика**,
**Инициализация** (build / random / kmedoids++), **Seed** (+ «случайный»), **Макс. итераций**.
Кнопки **Запустить** и **Сравнить k (2..10)**. Результаты хранятся под ключом
`<набор>/k=<k> <метрика> <алгоритм>`; выбираются списком **Результат**. Показатели: J, силуэт,
число итераций, сошёлся ли алгоритм. Вкладки: **Кластеры** (размер, медоид, средние и диапазоны n/p,
среднее расстояние до медоида), **Объекты** (кластер, медоид ли, силуэт), **Матрица расстояний**,
**Сравнение k** (таблица и график J и силуэта от k).

### Визуализация
Выбор **Результата**, фильтр **Кластер** (все / номер) и уровень **α** (поле и ползунок, 0,01…1).
**Фильтр величин** (включается флажком, по умолчанию свёрнут): диапазоны n, p, моды, центра тяжести,
σ = √(np(1−p)) и силуэта, подстрока id, кнопка **Сбросить**; в заголовке — сколько величин показано.
Диапазоны при выборе результата подгоняются под данные. Фильтр и кластер действуют на все вкладки,
кроме **Медоидов** и **Статистики**.

Вкладки: **μ объектов** (функции отобранных объектов тонкими линиями, медоиды — жирными; пунктир
μ = α, под осью — полосы α-срезов медоидов), **Медоиды** (точки α-среза закрашены, срез — полосой под
осью и в легенде), **α-срезы** (срез {k : μ(k) ≥ α} каждой отобранной величины отрезком, по кластерам,
звёзды — медоиды; щелчок по строке показывает объект и его срез), **Диаграмма параметров** (звёзды —
медоиды, скрытые фильтром объекты — серым; оси n–p или центр np – ширина σ, в которых кластеры компактны),
**Матрица расстояний** (тепловая карта по отобранным объектам, упорядоченным по кластерам, внутри кластера — по расстоянию до медоида; щелчок по ячейке
показывает пару объектов, расстояние, их n, p и кластеры), **Статистика** (таблица по кластерам).

### Журнал
Таблица `Время / Уровень / Действие / Сообщение`, пополняется вживую. **Очистить вид** скрывает
текущие строки (сам журнал сохраняется), **Экспорт…** — в CSV.

### Меню «Файл»
- **Новый проект** (Ctrl+N; при наличии данных просит подтверждение), **Открыть…**, **Сохранить**,
  **Сохранить как…** — проект целиком (величины, результаты операций, наборы, кластеризации,
  счётчики id) в одном JSON-файле `*.json` (формат `fuzzy_app_project`, версия 1).
- **Экспорт**: **Набор (CSV)…** (`id, n, p`), **Кластеризация (CSV)…** (`id, cluster, is_medoid,
  silhouette`), **Журнал…** (`time, level, action, message`).
- **Выход**. Меню «Справка» → «О программе».

**Лог-файл** по умолчанию: `~/.local/share/fuzzy_app/fuzzy_app.log` (формат
`время уровень действие: сообщение`). Если каталог недоступен, журнал работает в памяти, а
причина фиксируется записью об ошибке.

## Примеры использования библиотеки

Все примеры проверены запуском (скрипт собран из этих фрагментов и выполняется без ошибок).

```python
import fuzzy_binomial as fb

# Биномиальная величина
a = fb.BinomialFuzzyNumber(10, 0.3)
k, mu = a.distribution()
print(a.mode(), a.centroid(), a.membership(3))      # 3  3.0  1.0
print(a.statistics()["mean"])                       # 3.0
print(fb.BinomialFuzzyNumber(5, 0.0).support())     # [0]  (граничный случай p = 0)

# Дискретная величина: близкие x сливаются (max), здесь 1 и 1+1e-12
d = fb.DiscreteFuzzyNumber([(1, 0.5), (1 + 1e-12, 0.8), (2, 1.0)])
print(d.xs, d.mus)                                  # [1. 2.] [0.8 1. ]
```

```python
# Арифметика Заде
b = fb.BinomialFuzzyNumber(6, 0.5)
s = fb.add(a, b)                      # то же, что a + b
print(s.support().min(), s.support().max(), s.height())   # 0.0 16.0 1.0
q = a / b                             # точки b с y = 0 исключены
print((a + 2).xs[:3], (2 * a).xs[:3], (-a).xs[:3])
try:
    fb.divide(a, fb.BinomialFuzzyNumber(3, 0.0))     # носитель делителя — {0}
except fb.FuzzyZeroDivisionError as e:
    print(e)

# Сравнение
print(fb.compare_by_centroid(a, b), fb.compare_by_support(a, b))   # 0 1
print(fb.possibility_leq(a, b), fb.necessity_leq(a, b))
print(fb.compare(a, b)["distance"])
try:
    a < b
except TypeError:
    print("операторы сравнения не перегружены")
```

```python
import numpy as np

# Метрики, в том числе собственная
print(fb.available_metrics())                       # ['euclidean', 'hamming', 'chebyshev']
print(fb.distance(a, b), fb.distance(a, b, "chebyshev"))
D = fb.distance_matrix([a, b, fb.BinomialFuzzyNumber(12, 0.8)])   # 3x3

class ManhattanSquared:
    name = "l1sq"
    def pairwise(self, X, Y):                       # строки X, Y — векторы μ
        return np.abs(X[:, None, :] - Y[None, :, :]).sum(axis=2) ** 2

fb.register_metric(ManhattanSquared())
print(fb.distance(a, b, "l1sq"))
```

```python
# Генерация и кластеризация
ds = fb.generate_binomial_set(150, (5, 20), (0.1, 0.9), random_state=1, name="demo")
same = fb.regenerate(ds, "same")      # идентичный набор
fresh = fb.regenerate(ds)             # новый seed

res = fb.KMedoids(4, init="build", method="pam", random_state=0).fit(ds)
print(res.objective, res.silhouette, res.n_iter, res.converged, res.medoid_ids())
print(res.summary(ds).head(2))
print(fb.compare_k(ds, range(2, 6), random_state=0))   # k, objective, silhouette, n_iter
```

```python
# Сериализация
fb.save_json(res, "result.json")
res2 = fb.load_json("result.json")
fb.dataset_to_csv(ds, "demo.csv")
ds3 = fb.dataset_from_csv("demo.csv")
fb.clustering_to_csv(res, "clusters.csv")
fb.distribution_to_csv(s, "sum.csv")
print(fb.from_json(fb.to_json(a)) == a)             # True
```

```python
# Сервисный слой (то, что использует GUI): методы-действия возвращают Result
from fuzzy_app.service import FuzzyWorkspaceService

svc = FuzzyWorkspaceService(log_path="/tmp/fuzzy_app.log")
n1 = svc.create_number(10, 0.3).value                      # "N1"
n2 = svc.create_number(6, 0.5).value                       # "N2"
r = svc.apply_operation(n1, n2, "add")                     # r.value == "R1"
dn = svc.generate_dataset(100, (5, 20), (0.1, 0.9), seed=7).value   # "D1"
svc.run_clustering(dn, 3)
key = svc.clustering_key(dn, 3)                            # "D1/k=3 euclidean pam"
print(svc.clustering_summary(key).ok)
bad = svc.generate_dataset(10, (5, 20), (0.1, 0.9))
print(bad.ok, bad.error)              # False  Количество величин должно быть целым от 100 до 300.
print(svc.get(f"{dn}/F001").value)    # элемент набора
```

## Принятые допущения

Полный список — в разделе «Принятые решения и допущения» [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
Кратко:

- общий протокол `to_discrete` вместо иерархии классов;
- μ считается в лог-пространстве, по умолчанию нормировка делением на максимум;
- область определения — `{0..n}`, носитель — точки с `μ > 0`;
- `x`, различающиеся меньше `ATOL = 1e-9`, сливаются (max);
- результат арифметики — всегда `DiscreteFuzzyNumber`; деление исключает `y = 0`;
- сравнение — явными функциями, операторы `< >` не перегружены;
- расстояние считается на общей сетке; метрики по умолчанию — `euclidean`, `hamming`, `chebyshev`;
- K-medoids = PAM на матрице расстояний; ничьи — к медоиду с меньшим индексом;
- ядро не ограничивает размер набора; ограничение 100–300 проверяет сервисный слой.
