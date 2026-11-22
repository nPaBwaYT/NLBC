import pytest

from fuzzy_binomial import (
    FuzzyDataset,
    InvalidParameterError,
    UniformSampler,
    generate_binomial_set,
    regenerate,
)


def pairs(ds):
    return [(f.n, f.p) for f in ds]


@pytest.mark.parametrize("count", [1, 100, 250, 300])
def test_count_and_ids(count):
    ds = generate_binomial_set(count, random_state=0)
    assert len(ds) == count == len(ds.ids) == len(list(ds))
    assert ds.ids[0] == "F001" and len(set(ds.ids)) == count


def test_ranges_respected():
    ds = generate_binomial_set(300, n_range=(7, 9), p_range=(0.4, 0.5), random_state=3)
    assert all(7 <= f.n <= 9 and 0.4 <= f.p <= 0.5 for f in ds)
    assert {f.n for f in ds} == {7, 8, 9}


def test_degenerate_ranges():
    ds = generate_binomial_set(5, n_range=(4, 4), p_range=(0.5, 0.5), random_state=0)
    assert set(pairs(ds)) == {(4, 0.5)}


def test_reproducible_and_different_seeds():
    a = generate_binomial_set(50, random_state=42)
    b = generate_binomial_set(50, random_state=42)
    c = generate_binomial_set(50, random_state=43)
    assert pairs(a) == pairs(b) and pairs(a) != pairs(c)


def test_unseeded_records_effective_seed():
    a = generate_binomial_set(20)
    assert a.params["random_state"] is None
    assert pairs(regenerate(a, "same")) == pairs(a)


def test_regenerate_modes():
    a = generate_binomial_set(40, (5, 30), (0.2, 0.8), random_state=1, name="x")
    same = regenerate(a, "same")
    assert pairs(same) == pairs(a) and same.name == "x"
    assert pairs(regenerate(a, 1)) == pairs(a)
    other = regenerate(a, 2)
    assert pairs(other) != pairs(a) and len(other) == 40
    assert all(5 <= f.n <= 30 and 0.2 <= f.p <= 0.8 for f in other)
    assert pairs(regenerate(a)) != pairs(a)
    with pytest.raises(InvalidParameterError):
        regenerate(a, "bogus")


def test_params_recorded_and_get():
    ds = generate_binomial_set(10, (5, 20), (0.1, 0.9), random_state=5, name="d")
    assert ds.params["count"] == 10 and ds.params["n_range"] == [5, 20]
    assert ds.params["p_range"] == [0.1, 0.9] and ds.params["random_state"] == 5
    assert ds.get("F003") is ds.items[2]
    with pytest.raises(KeyError):
        ds.get("zzz")


def test_dataframe():
    ds = generate_binomial_set(12, random_state=0)
    df = ds.to_dataframe()
    assert list(df.columns) == ["id", "n", "p", "mode", "centroid"] and len(df) == 12
    assert df["n"].tolist() == [f.n for f in ds] and df["mode"].tolist() == [f.mode() for f in ds]


def test_custom_sampler():
    class Fixed:
        def sample(self, count, rng):
            return [(3, 0.5)] * count

    ds = generate_binomial_set(4, sampler=Fixed(), random_state=0)
    assert pairs(ds) == [(3, 0.5)] * 4
    with pytest.raises(InvalidParameterError):
        regenerate(ds)
    assert len(regenerate(ds, sampler=Fixed())) == 4


@pytest.mark.parametrize("count", [0, -1, 2.5, True, "5"])
def test_invalid_count(count):
    with pytest.raises(InvalidParameterError):
        generate_binomial_set(count)


@pytest.mark.parametrize(
    "n_range,p_range",
    [((0, 5), (0.1, 0.9)), ((10, 5), (0.1, 0.9)), ((5, 10), (0.9, 0.1)), ((5, 10), (-0.1, 0.5)), ((5, 10), (0.1, 1.5)), ((5.5, 10), (0.1, 0.9)), (5, (0.1, 0.9))],
)
def test_invalid_ranges(n_range, p_range):
    with pytest.raises(InvalidParameterError):
        UniformSampler(n_range, p_range)


def test_invalid_seed_and_dataset_ids():
    with pytest.raises(InvalidParameterError):
        generate_binomial_set(5, random_state=-1)
    with pytest.raises(InvalidParameterError):
        FuzzyDataset("x", ["a"], [])
