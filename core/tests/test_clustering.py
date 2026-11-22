import time

import numpy as np
import pandas as pd
import pytest

from fuzzy_binomial import (
    BinomialFuzzyNumber,
    ClusteringError,
    InvalidParameterError,
    KMedoids,
    compare_k,
    distance_matrix,
    generate_binomial_set,
    objective,
    silhouette_samples,
    silhouette_score,
)


@pytest.fixture(scope="module")
def dataset():
    return generate_binomial_set(80, (5, 20), (0.1, 0.9), random_state=7)


@pytest.fixture(scope="module")
def groups():
    rng = np.random.default_rng(0)
    items, truth = [], []
    for g, p0 in enumerate((0.1, 0.5, 0.9)):
        for _ in range(15):
            items.append(BinomialFuzzyNumber(30, float(np.clip(p0 + rng.uniform(-0.02, 0.02), 0, 1))))
            truth.append(g)
    return items, np.array(truth)


COMBOS = [(i, m) for i in ("build", "random", "kmedoids++") for m in ("pam", "alternate")]


@pytest.mark.parametrize("init,method", COMBOS)
def test_partition_invariants(dataset, init, method):
    r = KMedoids(5, init=init, method=method, random_state=1).fit(dataset)
    n = len(dataset)
    assert r.labels.shape == (n,) and set(r.labels.tolist()) == set(range(5))
    allids = [i for ids in r.clusters().values() for i in ids]
    assert sorted(allids) == sorted(dataset.ids)  # exactly one cluster each
    assert sum(r.cluster_sizes().values()) == n
    assert len(set(r.medoid_indices.tolist())) == 5
    for j, m in enumerate(r.medoid_indices):
        assert r.labels[m] == j
    assert r.medoid_ids() == [dataset.ids[m] for m in r.medoid_indices]
    D = r.distance_matrix
    recomputed = sum(D[i, r.medoid_indices[r.labels[i]]] for i in range(n))
    assert r.objective == pytest.approx(recomputed)
    assert r.objective == pytest.approx(objective(D, r.labels, r.medoid_indices))
    # every object goes to its nearest medoid (ties to lower index)
    near = np.argmin(D[:, r.medoid_indices], axis=1)
    assert np.array_equal(near[np.setdiff1d(np.arange(n), r.medoid_indices)], r.labels[np.setdiff1d(np.arange(n), r.medoid_indices)])
    assert r.converged and r.n_iter >= 1


def test_params_and_result_fields(dataset):
    r = KMedoids(3, init="random", method="alternate", max_iter=50, random_state=9).fit(dataset)
    assert r.params["n_clusters"] == 3 and r.params["metric"] == "euclidean"
    assert r.params["init"] == "random" and r.params["method"] == "alternate"
    assert r.params["max_iter"] == 50 and r.params["random_state"] == 9
    assert r.ids == dataset.ids and r.silhouette_samples.shape == (len(dataset),)
    assert r.silhouette == pytest.approx(np.mean(r.silhouette_samples))


@pytest.mark.parametrize("init", ["random", "kmedoids++"])
def test_reproducible_with_seed(dataset, init):
    a = KMedoids(4, init=init, random_state=5).fit(dataset)
    b = KMedoids(4, init=init, random_state=5).fit(dataset)
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.medoid_indices, b.medoid_indices)
    assert a.objective == b.objective


def test_build_deterministic(dataset):
    a = KMedoids(4).fit(dataset)
    b = KMedoids(4, random_state=123).fit(dataset)
    assert np.array_equal(a.medoid_indices, b.medoid_indices)


@pytest.mark.parametrize("init,method", [c for c in COMBOS if c != ("random", "alternate")])
def test_recovers_separated_groups(groups, init, method):
    items, truth = groups
    r = KMedoids(3, init=init, method=method, random_state=0).fit(items)
    for g in range(3):
        assert len(set(r.labels[truth == g].tolist())) == 1
    assert len(set(r.labels.tolist())) == 3
    assert r.silhouette > 0.8


def test_pam_not_worse_than_alternate(dataset):
    pam = KMedoids(6, init="random", method="pam", random_state=2).fit(dataset)
    D = pam.distance_matrix
    # local optimality: no single swap improves J
    med = pam.medoid_indices
    for j in range(6):
        for h in set(range(len(D))) - set(med.tolist()):
            m2 = med.copy()
            m2[j] = h
            assert D[:, m2].min(axis=1).sum() >= pam.objective - 1e-9


def test_k_equals_one(dataset):
    r = KMedoids(1).fit(dataset)
    D = r.distance_matrix
    assert np.all(r.labels == 0) and r.medoid_indices[0] == np.argmin(D.sum(axis=1))
    assert np.isnan(r.silhouette)
    assert r.objective == pytest.approx(D.sum(axis=1).min())


@pytest.mark.parametrize("method", ["pam", "alternate"])
def test_k_equals_n(method):
    items = [BinomialFuzzyNumber(n, 0.5) for n in (3, 5, 8, 12)]
    r = KMedoids(4, method=method).fit(items)
    assert r.objective == 0.0 and sorted(r.labels.tolist()) == [0, 1, 2, 3]
    assert np.isnan(r.silhouette) and np.all(r.silhouette_samples == 0)
    assert r.medoid_indices.tolist() == [0, 1, 2, 3]


@pytest.mark.parametrize("k", [0, -1, 2.5, True, None])
def test_invalid_k_constructor(k):
    with pytest.raises(ClusteringError):
        KMedoids(k)  # type: ignore[arg-type]


def test_k_greater_than_n():
    with pytest.raises(ClusteringError):
        KMedoids(5).fit([BinomialFuzzyNumber(3, 0.5)] * 4)
    with pytest.raises(ClusteringError):
        KMedoids(1).fit([])


def test_invalid_options():
    with pytest.raises(InvalidParameterError):
        KMedoids(2, init="x")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        KMedoids(2, method="x")  # type: ignore[arg-type]
    with pytest.raises(InvalidParameterError):
        KMedoids(2, metric="nope")
    with pytest.raises(InvalidParameterError):
        KMedoids(2, max_iter=0)


@pytest.mark.parametrize(
    "D",
    [
        np.ones((3, 4)),
        np.ones(3),
        np.array([[0, 1, 2], [2, 0, 1], [1, 1, 0.0]]),  # asymmetric
        np.array([[0, -1], [-1, 0.0]]),
        np.array([[0, np.nan], [np.nan, 0.0]]),
        np.zeros((0, 0)),
    ],
)
def test_invalid_distance_matrix(D):
    with pytest.raises(ClusteringError):
        KMedoids(1).fit_precomputed(D)


def test_ids_length_mismatch():
    with pytest.raises(ClusteringError):
        KMedoids(1).fit_precomputed(np.zeros((3, 3)), ids=["a"])


def test_ties_to_lower_medoid_index():
    # object 2 is equidistant from medoids 0 and 1
    D = np.array([[0, 2, 1, 5], [2, 0, 1, 5], [1, 1, 0, 5], [5, 5, 5, 0.0]])
    r = KMedoids(2, init="random", random_state=0).fit_precomputed(D)
    med = r.medoid_indices
    for i in range(4):
        if i not in med:
            d = D[i, med]
            assert r.labels[i] == int(np.argmin(d))


def test_identical_objects_medoids_keep_own_label():
    D = np.zeros((4, 4))
    r = KMedoids(2).fit_precomputed(D)
    for j, m in enumerate(r.medoid_indices):
        assert r.labels[m] == j
    assert r.objective == 0.0


def test_fit_precomputed_matches_fit(dataset):
    D = distance_matrix(dataset.items)
    a = KMedoids(4).fit_precomputed(D, dataset.ids)
    b = KMedoids(4).fit(dataset)
    assert np.array_equal(a.labels, b.labels) and a.objective == b.objective


def test_other_metric(dataset):
    r = KMedoids(3, metric="chebyshev").fit(dataset)
    assert r.params["metric"] == "chebyshev"
    assert np.allclose(r.distance_matrix, distance_matrix(dataset.items, "chebyshev"))


def test_timing_n300_k10():
    ds = generate_binomial_set(300, (5, 20), (0.1, 0.9), random_state=0)
    D = distance_matrix(ds.items)
    t = time.perf_counter()
    r = KMedoids(10, init="random", random_state=0).fit_precomputed(D)
    assert time.perf_counter() - t < 5.0
    assert r.converged


def test_summary(dataset):
    r = KMedoids(3).fit(dataset)
    df = r.summary(dataset)
    assert list(df.columns) == [
        "cluster", "size", "medoid_id", "medoid_n", "medoid_p", "mean_n", "mean_p",
        "n_min", "n_max", "p_min", "p_max", "mean_dist_to_medoid",
    ]
    assert df["size"].sum() == len(dataset) and df["size"].tolist() == list(r.cluster_sizes().values())
    row = df.iloc[0]
    members = [dataset.items[i] for i in np.flatnonzero(r.labels == 0)]
    assert row["mean_n"] == pytest.approx(np.mean([f.n for f in members]))
    assert row["p_max"] == max(f.p for f in members)
    assert row["mean_dist_to_medoid"] == pytest.approx(
        r.distance_matrix[r.labels == 0, r.medoid_indices[0]].mean()
    )
    assert df["medoid_id"].tolist() == r.medoid_ids()
    assert r.summary()["mean_n"].isna().all()
    with pytest.raises(ClusteringError):
        r.summary(dataset.items[:3])


# ---- quality ----

def test_silhouette_hand_computed():
    x = np.array([0.0, 1.0, 10.0, 11.0])
    D = np.abs(x[:, None] - x[None, :])
    labels = np.array([0, 0, 1, 1])
    expected = [9.5 / 10.5, 8.5 / 9.5, 8.5 / 9.5, 9.5 / 10.5]
    np.testing.assert_allclose(silhouette_samples(D, labels), expected)
    assert silhouette_score(D, labels) == pytest.approx(np.mean(expected))


def test_silhouette_singleton_is_zero():
    x = np.array([0.0, 1.0, 10.0])
    D = np.abs(x[:, None] - x[None, :])
    s = silhouette_samples(D, np.array([0, 0, 1]))
    assert s[2] == 0.0
    # point 0: a=1, b=10 -> 0.9 ; point 1: a=1, b=9 -> 8/9
    np.testing.assert_allclose(s[:2], [0.9, 8 / 9])


def test_silhouette_nan_cases():
    D = np.abs(np.arange(4.0)[:, None] - np.arange(4.0)[None, :])
    assert np.isnan(silhouette_score(D, np.zeros(4, int)))
    assert np.isnan(silhouette_score(D, np.arange(4)))
    assert np.all(silhouette_samples(D, np.arange(4)) == 0)


def test_silhouette_vs_bruteforce(dataset):
    r = KMedoids(4).fit(dataset)
    D, lab = r.distance_matrix, r.labels
    for i in (0, 10, 33):
        own = [j for j in range(len(lab)) if lab[j] == lab[i] and j != i]
        a = np.mean([D[i, j] for j in own])
        b = min(np.mean(D[i, lab == c]) for c in set(lab) if c != lab[i])
        assert r.silhouette_samples[i] == pytest.approx((b - a) / max(a, b))


def test_quality_input_validation():
    with pytest.raises(ClusteringError):
        silhouette_samples(np.zeros((3, 3)), np.array([0, 1]))


def test_compare_k(dataset):
    df = compare_k(dataset, [2, 3, 4], random_state=0)
    assert isinstance(df, pd.DataFrame) and list(df.columns) == ["k", "objective", "silhouette", "n_iter"]
    assert df["k"].tolist() == [2, 3, 4]
    assert df["objective"].is_monotonic_decreasing
    D = distance_matrix(dataset.items)
    df2 = compare_k(D, range(2, 5), random_state=0)
    assert df2["objective"].tolist() == df["objective"].tolist()
    assert df.loc[0, "objective"] == KMedoids(2, random_state=0).fit(dataset).objective
    with pytest.raises(ClusteringError):
        compare_k(D, [len(D) + 1])
