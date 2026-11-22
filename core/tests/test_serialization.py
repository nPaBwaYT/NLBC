import json

import numpy as np
import pandas as pd
import pytest

from fuzzy_binomial import (
    BinomialFuzzyNumber,
    DiscreteFuzzyNumber,
    KMedoids,
    SerializationError,
    add,
    clustering_to_csv,
    dataset_from_csv,
    dataset_to_csv,
    distribution_to_csv,
    from_json,
    generate_binomial_set,
    load_json,
    regenerate,
    save_json,
    to_json,
)
from fuzzy_binomial.models import SumNormalizer


@pytest.fixture(scope="module")
def ds():
    return generate_binomial_set(30, (5, 20), (0.1, 0.9), random_state=11, name="demo")


def same_result(a, b):
    assert np.array_equal(a.labels, b.labels) and np.array_equal(a.medoid_indices, b.medoid_indices)
    assert a.objective == b.objective and a.n_iter == b.n_iter and a.converged == b.converged
    assert np.array_equal(a.distance_matrix, b.distance_matrix) and a.ids == b.ids
    assert a.params == b.params
    np.testing.assert_array_equal(a.silhouette_samples, b.silhouette_samples)
    np.testing.assert_array_equal(a.silhouette, b.silhouette)


def test_binomial_roundtrip_exact():
    f = BinomialFuzzyNumber(17, 0.1 + 0.2)
    s = to_json(f)
    g = from_json(s)
    assert g == f and g.p == f.p and json.loads(s)["type"] == "binomial"
    h = from_json(to_json(BinomialFuzzyNumber(4, 0.5, SumNormalizer())))
    assert h.height() < 1


def test_discrete_roundtrip_exact():
    f = add(BinomialFuzzyNumber(6, 0.37), BinomialFuzzyNumber(9, 0.81))
    g = from_json(to_json(f))
    assert np.array_equal(f.xs, g.xs) and np.array_equal(f.mus, g.mus)
    assert json.loads(to_json(f))["type"] == "discrete"


def test_dataset_roundtrip(ds):
    r = from_json(to_json(ds))
    assert r.name == ds.name and r.ids == ds.ids and r.params == ds.params
    assert [(f.n, f.p) for f in r] == [(f.n, f.p) for f in ds]
    assert [(f.n, f.p) for f in regenerate(r, "same")] == [(f.n, f.p) for f in ds]


@pytest.mark.parametrize("k", [1, 3, 30])
def test_clustering_roundtrip(ds, k):
    res = KMedoids(k, random_state=0).fit(ds)
    s = to_json(res)
    assert json.loads(s)["type"] == "clustering"
    same_result(res, from_json(s))


def test_save_load_json(tmp_path, ds):
    res = KMedoids(3, random_state=0).fit(ds)
    for obj in (BinomialFuzzyNumber(5, 0.25), DiscreteFuzzyNumber({1.5: 0.5, -2.0: 1.0}), ds):
        path = tmp_path / "obj.json"
        save_json(obj, path)
        back = load_json(path)
        assert type(back) is type(obj)
        if isinstance(obj, type(ds)):
            assert back.params == obj.params
        else:
            assert back == obj
    save_json(res, tmp_path / "r.json", indent=2)
    same_result(res, load_json(tmp_path / "r.json"))


@pytest.mark.parametrize("bad", ["not json", "[]", "{}", '{"type": "weird"}', '{"type": "binomial"}', '{"type": "dataset"}'])
def test_from_json_errors(bad):
    with pytest.raises(SerializationError):
        from_json(bad)


def test_to_json_unsupported():
    with pytest.raises(SerializationError):
        to_json(object())
    with pytest.raises(SerializationError):
        to_json(42)


def test_dataset_csv_roundtrip(tmp_path, ds):
    path = tmp_path / "ds.csv"
    dataset_to_csv(ds, path)
    df = pd.read_csv(path)
    assert list(df.columns) == ["id", "n", "p"] and len(df) == len(ds)
    back = dataset_from_csv(path)
    assert back.name == "ds" and back.ids == ds.ids
    assert [(f.n, f.p) for f in back] == [(f.n, f.p) for f in ds]
    assert dataset_from_csv(path, name="other").name == "other"
    assert len(regenerate(back, 1)) == len(ds)


def test_dataset_csv_errors(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("id,n\nA,3\n")
    with pytest.raises(SerializationError):
        dataset_from_csv(p)
    p.write_text("id,n,p\nA,3.5,0.5\n")
    with pytest.raises(SerializationError):
        dataset_from_csv(p)


def test_clustering_csv(tmp_path, ds):
    res = KMedoids(3, random_state=0).fit(ds)
    path = tmp_path / "c.csv"
    clustering_to_csv(res, path)
    df = pd.read_csv(path)
    assert list(df.columns) == ["id", "cluster", "is_medoid", "silhouette"]
    assert df["id"].tolist() == ds.ids and df["cluster"].tolist() == res.labels.tolist()
    assert df.index[df["is_medoid"]].tolist() == res.medoid_indices.tolist()
    np.testing.assert_allclose(df["silhouette"], res.silhouette_samples)


def test_distribution_csv(tmp_path):
    f = BinomialFuzzyNumber(4, 0.5)
    path = tmp_path / "d.csv"
    distribution_to_csv(f, path)
    df = pd.read_csv(path)
    assert list(df.columns) == ["x", "mu"] and df["x"].tolist() == [0, 1, 2, 3, 4]
    np.testing.assert_allclose(df["mu"], f.distribution()[1])
    distribution_to_csv(DiscreteFuzzyNumber({1.0: 0.5}), tmp_path / "e.csv")
    assert pd.read_csv(tmp_path / "e.csv")["mu"].tolist() == [0.5]
