import json

import numpy as np
import pandas as pd
import pytest

from fuzzy_app.service import FuzzyWorkspaceService, ObjectFilter, Result


def gen(svc, count=100, seed=1, name=None):
    r = svc.generate_dataset(count, (5, 20), (0.1, 0.9), seed, name)
    assert r.ok, r.error
    return r.value


def test_result_helpers():
    assert Result.success(3).ok and Result.failure("x").error == "x"


def test_create_update_delete_number(svc):
    r = svc.create_number(10, 0.4)
    assert r.ok and r.value == "N1"
    assert svc.create_number(5, 0.5, id="X").value == "X"
    assert svc.update_number("N1", 12, 0.5).ok
    n = dict(svc.list_numbers())["N1"]
    assert (n.n, n.p) == (12, 0.5)
    assert svc.delete_number("N1").ok
    assert [i for i, _ in svc.list_numbers()] == ["X"]
    assert not svc.delete_number("N1").ok
    assert not svc.update_number("zzz", 1, 0.1).ok


@pytest.mark.parametrize("n,p", [(0, 0.5), (-3, 0.5), (5, 1.5), (5, -0.1), (2.5, 0.5), (True, 0.5)])
def test_invalid_numbers(svc, n, p):
    r = svc.create_number(n, p)
    assert not r.ok and r.error
    assert svc.list_numbers() == []


def test_duplicate_id(svc):
    svc.create_number(5, 0.5, id="A")
    assert not svc.create_number(6, 0.5, id="A").ok


def test_operations_and_results(svc):
    a = svc.create_number(5, 0.3).value
    b = svc.create_number(6, 0.6).value
    for op in ("add", "subtract", "multiply", "divide"):
        r = svc.apply_operation(a, b, op)
        assert r.ok, r.error
    ids = [x.id for x in svc.list_results()]
    assert ids == ["R1", "R2", "R3", "R4"]
    assert svc.list_results()[0].description == "N1 + N2"
    assert svc.get("R1").ok and svc.get("N1").ok
    assert not svc.apply_operation(a, b, "pow").ok
    assert not svc.apply_operation(a, "nope", "add").ok
    objs = [o.id for o in svc.list_objects()]
    assert objs[:2] == ["N1", "N2"] and "R1" in objs[:6]


def test_division_by_zero_support(svc):
    a = svc.create_number(5, 0.3).value
    # n=1, p=0 -> mu=[1,0]: support only {0}
    z = svc.create_number(1, 0.0).value
    r = svc.apply_operation(a, z, "divide")
    assert not r.ok and "Деление" in r.error
    assert any(e.level == "ERROR" and e.action == "apply_operation" for e in svc.journal.entries)
    assert svc.list_results() == []


def test_compare(svc):
    a = svc.create_number(5, 0.3).value
    b = svc.create_number(6, 0.6).value
    r = svc.compare(a, b)
    assert r.ok and r.value["compare_by_centroid"] == -1 and "distance" in r.value
    assert not svc.compare(a, "ghost").ok


def test_dataset_item_lookup(svc):
    name = gen(svc)
    assert svc.get(f"{name}/F001").ok
    assert not svc.get(f"{name}/F999").ok
    assert svc.list_objects()[-1].id == f"{name}/F100"


@pytest.mark.parametrize("count", [99, 301, 0, 150.5])
def test_generation_count_limits(svc, count):
    r = svc.generate_dataset(count, (5, 20), (0.1, 0.9), 1)
    assert not r.ok and svc.list_datasets() == []


@pytest.mark.parametrize(
    "n,p",
    [((10, 5), (0.1, 0.9)), ((0, 5), (0.1, 0.9)), ((5, 10), (0.9, 0.1)), ((5, 10), (-0.1, 0.5)), ((5, 10), (0.1, 1.5))],
)
def test_generation_range_validation(svc, n, p):
    assert not svc.generate_dataset(100, n, p, 1).ok


def test_generation_boundaries_and_reproducibility(svc):
    assert svc.generate_dataset(100, (5, 5), (0.0, 1.0), 3, "a").ok
    assert svc.generate_dataset(300, (1, 50), (0.2, 0.2), 3, "b").ok
    assert not svc.generate_dataset(100, (5, 5), (0, 1), 3, "a").ok  # duplicate name
    n1 = gen(svc, 120, seed=9)
    n2 = gen(svc, 120, seed=9)
    f1, f2 = svc.dataset_frame(n1).value, svc.dataset_frame(n2).value
    assert f1.equals(f2) and len(f1) == 120


def test_regenerate(svc):
    name = gen(svc, 100, seed=5)
    before = svc.dataset_frame(name).value
    assert svc.regenerate_dataset(name, False).ok
    assert svc.dataset_frame(name).value.equals(before)
    assert svc.regenerate_dataset(name, True).ok
    after = svc.dataset_frame(name).value
    assert len(after) == 100 and not after[["n", "p"]].equals(before[["n", "p"]])
    assert not svc.regenerate_dataset("ghost", True).ok


def test_regenerate_drops_clusterings(svc):
    name = gen(svc)
    svc.run_clustering(name, 3)
    svc.regenerate_dataset(name, True)
    assert svc.list_clusterings() == []


def test_clustering(svc):
    name = gen(svc, 100)
    r = svc.run_clustering(name, 4, seed=1)
    assert r.ok, r.error
    res = r.value
    assert svc.list_clusterings() == [svc.clustering_key(name, 4)]
    assert len(res.labels) == 100 and set(res.labels) == {0, 1, 2, 3}
    members = [i for ids in res.clusters().values() for i in ids]
    assert sorted(members) == sorted(res.ids)  # each object exactly once
    frame = svc.clustering_objects_frame(svc.clustering_key(name, 4)).value
    assert frame["is_medoid"].sum() == 4 and len(frame) == 100
    assert len(svc.clustering_summary(svc.clustering_key(name, 4)).value) == 4
    assert svc.distance_frame(svc.clustering_key(name, 4)).value.shape == (100, 100)


def test_filter_objects(svc):
    name = gen(svc, 100)
    key = svc.run_clustering(name, 3, seed=1).value and svc.clustering_key(name, 3)
    params = svc.object_parameters(key).value
    assert {"mode", "centroid", "sigma", "silhouette", "cluster", "is_medoid"} <= set(params.columns)
    assert np.allclose(params["sigma"], np.sqrt(params["n"] * params["p"] * (1 - params["p"])))
    assert svc.filter_objects(key, ObjectFilter()).value.all()
    mask = svc.filter_objects(key, ObjectFilter(ranges={"width": (3, 6), "power_norm": (0.1, 1.0)})).value
    expected = params["width"].between(3, 6) & params["power_norm"].between(0.1, 1.0)
    assert mask.any() and (mask == expected.to_numpy()).all()
    mask = svc.filter_objects(key, ObjectFilter(clusters=[1])).value
    assert (mask == (params["cluster"] == 1).to_numpy()).all()
    first = params["id"].iloc[0]
    mask = svc.filter_objects(key, ObjectFilter(id_contains=first.lower())).value
    assert mask[0] and mask.sum() >= 1
    assert not svc.filter_objects(key, ObjectFilter(ranges={"width": (5, 1)})).ok
    assert not svc.filter_objects(key, ObjectFilter(ranges={"bogus": (0, 1)})).ok
    assert not svc.filter_objects("ghost", ObjectFilter()).ok


def test_alpha_cuts(svc):
    name = gen(svc, 100)
    svc.run_clustering(name, 3, seed=1)
    key = svc.clustering_key(name, 3)
    ds = svc.get_dataset(name).value
    cuts = svc.alpha_cuts(key, 0.5).value
    assert len(cuts) == 100
    for f, (_, row) in zip(ds.items, cuts.iterrows()):
        k, mu = f.distribution()
        inside = k[mu >= 0.5]
        assert (row["lo"], row["hi"], row["size"]) == (inside.min(), inside.max(), inside.size)
        assert row["hi"] - row["lo"] + 1 == row["size"]  # unimodal: no gaps
    core = svc.alpha_cuts(key, 1.0).value
    assert (core["lo"] <= core["hi"]).all() and (core["size"] <= 2).all()  # the modes
    wide = svc.alpha_cuts(key, 0.01).value
    assert (wide["size"] >= cuts["size"]).all()
    for bad in (0, 0.0, 1.5, -0.1, True, "0.5"):
        assert not svc.alpha_cuts(key, bad).ok


def test_clustering_validation(svc):
    name = gen(svc, 100)
    assert not svc.run_clustering(name, 0).ok
    assert not svc.run_clustering(name, 101).ok
    assert svc.run_clustering(name, 100).ok
    assert not svc.run_clustering(name, 3, metric="bogus").ok
    assert not svc.run_clustering(name, 3, init="x").ok
    assert not svc.run_clustering(name, 3, method="x").ok
    assert not svc.run_clustering(name, 3, max_iter=0).ok
    assert not svc.run_clustering("ghost", 3).ok
    for m in svc.available_metrics():
        assert svc.run_clustering(name, 3, metric=m, method="alternate", init="kmedoids++", seed=2).ok


def test_compare_k(svc):
    name = gen(svc, 100)
    r = svc.compare_k(name, range(2, 11))
    assert r.ok
    df = r.value
    assert list(df["k"]) == list(range(2, 11))
    assert {"objective", "silhouette"} <= set(df.columns)
    assert not svc.compare_k(name, [2, 500]).ok


def test_project_round_trip(svc, tmp_path):
    a = svc.create_number(8, 0.3).value
    b = svc.create_number(9, 0.7).value
    svc.apply_operation(a, b, "multiply")
    name = gen(svc, 120, seed=11)
    res = svc.run_clustering(name, 4, seed=3, init="random").value
    svc.run_clustering(name, 3)
    path = tmp_path / "p.json"
    assert svc.save_project(path).ok
    json.loads(path.read_text(encoding="utf-8"))

    other = FuzzyWorkspaceService(log_path=tmp_path / "other.log")
    other.create_number(1, 0.1)
    assert other.load_project(path).ok
    assert [(i, f.n, f.p) for i, f in other.list_numbers()] == [(i, f.n, f.p) for i, f in svc.list_numbers()]
    ro, rs = other.list_results()[0], svc.list_results()[0]
    assert (ro.id, ro.description, ro.op) == (rs.id, rs.description, rs.op) and ro.number == rs.number
    assert other.list_datasets() == [name]
    d1, d2 = svc.get_dataset(name).value, other.get_dataset(name).value
    assert d1.ids == d2.ids and d1.params == d2.params
    assert d1.to_dataframe().equals(d2.to_dataframe())
    assert other.list_clusterings() == svc.list_clusterings()
    got = other.get_clustering(svc.clustering_key(name, 4)).value.result
    assert np.array_equal(got.labels, res.labels)
    assert np.array_equal(got.medoid_indices, res.medoid_indices)
    assert got.objective == res.objective and got.params == res.params
    assert np.array_equal(got.distance_matrix, res.distance_matrix)
    # counters restored: new ids continue the sequence
    assert other.create_number(2, 0.2).value == "N3"
    assert other.apply_operation("N1", "N2", "add").value == "R2"
    assert gen(other, 100, name=None) == "D2"
    other.journal.close()


def test_load_replaces_and_rejects_garbage(svc, tmp_path):
    svc.create_number(3, 0.3)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert not svc.load_project(bad).ok
    bad.write_text('{"format": "other"}', encoding="utf-8")
    assert not svc.load_project(bad).ok
    assert not svc.load_project(tmp_path / "missing.json").ok
    assert len(svc.list_numbers()) == 1  # state untouched
    path = tmp_path / "empty.json"
    fresh = FuzzyWorkspaceService(log_path=tmp_path / "f.log")
    fresh.save_project(path)
    assert svc.load_project(path).ok and svc.list_numbers() == []
    fresh.journal.close()


def test_new_project(svc):
    svc.create_number(3, 0.3)
    gen(svc)
    assert svc.new_project().ok
    assert svc.list_numbers() == [] and svc.list_datasets() == []
    assert svc.create_number(3, 0.3).value == "N1"


def test_exports(svc, tmp_path):
    name = gen(svc, 100)
    svc.run_clustering(name, 3)
    p1, p2, p3 = tmp_path / "d.csv", tmp_path / "c.csv", tmp_path / "j.csv"
    assert svc.export_dataset_csv(name, p1).ok
    assert svc.export_clustering_csv(svc.clustering_key(name, 3), p2).ok
    assert svc.export_journal(p3).ok
    assert len(pd.read_csv(p1)) == 100 and list(pd.read_csv(p1).columns) == ["id", "n", "p"]
    assert list(pd.read_csv(p2).columns) == ["id", "cluster", "is_medoid", "silhouette"]
    assert "generate_dataset" in p3.read_text(encoding="utf-8")
    assert not svc.export_dataset_csv("ghost", p1).ok
    assert not svc.export_dataset_csv(name, tmp_path / "no" / "dir" / "x.csv").ok


def test_journal_and_log_file(svc, tmp_path):
    seen = []
    svc.journal.subscribe(seen.append)
    svc.create_number(5, 0.5)
    svc.create_number(0, 0.5)
    levels = [e.level for e in svc.journal.entries]
    assert levels == ["INFO", "ERROR"] and len(seen) == 2
    log = (tmp_path / "logs" / "app.log").read_text(encoding="utf-8")
    assert "create_number" in log and "ERROR" in log and "INFO" in log


def test_state_listener(svc):
    calls = []
    svc.subscribe(lambda: calls.append(1))
    svc.create_number(5, 0.5)
    svc.create_number(0, 0.5)
    assert len(calls) == 1



def test_width_and_power_norm(svc):
    from scipy.stats import binom

    name = gen(svc, 100)
    key = svc.run_clustering(name, 3, seed=1).value and svc.clustering_key(name, 3)
    params = svc.object_parameters(key).value
    mus = [binom.pmf(np.arange(n + 1), n, p) / binom.pmf(np.arange(n + 1), n, p).max() for n, p in zip(params["n"], params["p"])]
    # width: points of the 0.5-cut; power_norm: sum of membership over n+1
    assert (params["width"] == [int((mu >= 0.5).sum()) for mu in mus]).all()
    assert np.allclose(params["power_norm"], [mu.sum() / (n + 1) for mu, n in zip(mus, params["n"])])
    mask = svc.filter_objects(key, ObjectFilter(ranges={"power_norm": (0.3, np.inf)})).value
    assert mask.sum() == (params["power_norm"] >= 0.3).sum()


def test_generation_thresholds(svc):
    from fuzzy_binomial.generation.generator import shape_characteristics

    r = svc.generate_dataset(100, (5, 20), (0.1, 0.9), 1, "T1", min_width=4, min_power_norm=0.3)
    assert r.ok, r.error
    chars = [shape_characteristics(f.n, f.p) for f in svc.get_dataset("T1").value.items]
    assert all(w >= 4 and pn >= 0.3 for w, pn in chars)
    # regeneration keeps the thresholds
    assert svc.regenerate_dataset("T1", new_seed=False).ok
    chars = [shape_characteristics(f.n, f.p) for f in svc.get_dataset("T1").value.items]
    assert all(w >= 4 and pn >= 0.3 for w, pn in chars)
    # unreachable thresholds give a Russian message instead of a crash
    bad = svc.generate_dataset(100, (5, 6), (0.5, 0.5), 1, "T2", min_width=20)
    assert not bad.ok and "порог" in bad.error.lower()
    assert not svc.generate_dataset(100, (5, 20), (0.1, 0.9), 1, "T3", min_power_norm=1.5).ok
