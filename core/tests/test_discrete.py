import numpy as np
import pytest

from fuzzy_binomial import BinomialFuzzyNumber, DiscreteFuzzyNumber, InvalidFuzzyNumberError


def d(**kw):
    return DiscreteFuzzyNumber({float(k): v for k, v in kw.items()})


@pytest.mark.parametrize(
    "points",
    [
        {},
        [],
        {1.0: 1.5},
        {1.0: -0.1},
        {1.0: float("nan")},
        {float("nan"): 0.5},
        {float("inf"): 0.5},
        [(1.0, 0.5, 0.2)],
        [("a", 0.5)],
    ],
)
def test_invalid_points(points):
    with pytest.raises(InvalidFuzzyNumberError):
        DiscreteFuzzyNumber(points)


def test_from_arrays_errors():
    with pytest.raises(InvalidFuzzyNumberError):
        DiscreteFuzzyNumber.from_arrays([1, 2], [0.5])
    with pytest.raises(InvalidFuzzyNumberError):
        DiscreteFuzzyNumber.from_arrays([], [])
    with pytest.raises(InvalidFuzzyNumberError):
        DiscreteFuzzyNumber.from_arrays([[1, 2]], [[0.5, 1]])


def test_sorted_negative_float_and_readonly():
    f = DiscreteFuzzyNumber([(2.5, 0.5), (-1.5, 1.0), (0.0, 0.25)])
    assert f.xs.tolist() == [-1.5, 0.0, 2.5] and f.mus.tolist() == [1.0, 0.25, 0.5]
    with pytest.raises(ValueError):
        f.xs[0] = 1.0
    with pytest.raises(ValueError):
        f.mus[0] = 0.0


def test_duplicate_merge_max():
    f = DiscreteFuzzyNumber([(1.0, 0.3), (1.0, 0.8), (1.0 + 1e-12, 0.5), (2.0, 0.1)])
    assert len(f) == 2 and f.mus.tolist() == [0.8, 0.1]


def test_float_noise_merges():
    f = DiscreteFuzzyNumber([(0.1 + 0.2, 0.4), (0.3, 0.9)])
    assert len(f) == 1 and f.mus[0] == 0.9
    assert f.membership(0.3) == 0.9


def test_membership_scalar_array_and_missing():
    f = d(**{"1": 0.5, "3": 1.0})
    assert f.membership(1) == 0.5 and f.membership(3.0) == 1.0 and f.membership(2) == 0.0
    assert f.membership(100) == 0.0 and f.membership(-5) == 0.0
    out = f.membership([[1, 2], [3, 4]])
    assert out.tolist() == [[0.5, 0.0], [1.0, 0.0]]


def test_characteristics():
    f = DiscreteFuzzyNumber({0.0: 0.0, 1.0: 0.5, 2.0: 1.0, 3.0: 1.0})
    assert f.support().tolist() == [1.0, 2.0, 3.0]
    assert f.height() == 1.0 and f.is_normal()
    assert f.modes().tolist() == [2.0, 3.0]
    assert f.centroid() == pytest.approx((0.5 + 2 + 3) / 2.5)
    assert f.alpha_cut(0.5).tolist() == [1.0, 2.0, 3.0]
    assert f.alpha_cut(0.9).tolist() == [2.0, 3.0]
    assert f.alpha_cut(0.0).tolist() == [1.0, 2.0, 3.0]
    with pytest.raises(InvalidFuzzyNumberError):
        f.alpha_cut(1.5)
    assert not DiscreteFuzzyNumber({1.0: 0.5}).is_normal()


def test_centroid_all_zero_raises():
    with pytest.raises(InvalidFuzzyNumberError):
        DiscreteFuzzyNumber({1.0: 0.0}).centroid()


def test_equality_with_tolerance_and_dict_roundtrip():
    a = DiscreteFuzzyNumber({1.0: 0.5, 2.0: 1.0})
    b = DiscreteFuzzyNumber({1.0 + 1e-12: 0.5, 2.0: 1.0})
    assert a == b and a != DiscreteFuzzyNumber({1.0: 0.5}) and a != 3
    r = DiscreteFuzzyNumber.from_dict(a.to_dict())
    assert r == a and a.to_dict()["type"] == "discrete"
    assert a.to_discrete() is a and "DiscreteFuzzyNumber" in repr(a)


def test_mapping_and_iterable_equivalent():
    assert DiscreteFuzzyNumber({1: 0.5, 2: 1}) == DiscreteFuzzyNumber([(1, 0.5), (2, 1)])


def test_operators_delegate():
    a = DiscreteFuzzyNumber({1.0: 0.5, 2.0: 1.0})
    b = DiscreteFuzzyNumber({1.0: 1.0, 2.0: 0.5})
    assert (a + b) == DiscreteFuzzyNumber({2.0: 0.5, 3.0: 1.0, 4.0: 0.5})
    assert (a + 1) == DiscreteFuzzyNumber({2.0: 0.5, 3.0: 1.0})
    assert (1 + a) == (a + 1)
    assert (a - 1) == DiscreteFuzzyNumber({0.0: 0.5, 1.0: 1.0})
    assert (5 - a) == DiscreteFuzzyNumber({4.0: 0.5, 3.0: 1.0})
    assert (a * 2) == (2 * a) == DiscreteFuzzyNumber({2.0: 0.5, 4.0: 1.0})
    assert (a / 2) == DiscreteFuzzyNumber({0.5: 0.5, 1.0: 1.0})
    assert (a * b) == DiscreteFuzzyNumber({1.0: 0.5, 2.0: 1.0, 4.0: 0.5})
    assert (a / b) == DiscreteFuzzyNumber({0.5: 0.5, 1.0: 0.5, 2.0: 1.0})
    assert (-a) == DiscreteFuzzyNumber({-1.0: 0.5, -2.0: 1.0})
    assert (np.float64(2.0) * a) == (a * 2)
    with pytest.raises(TypeError):
        a + "x"


def test_binomial_operators_return_discrete():
    f, g = BinomialFuzzyNumber(2, 0.5), BinomialFuzzyNumber(3, 0.5)
    r = f + g
    assert isinstance(r, DiscreteFuzzyNumber) and r.xs.tolist() == [0, 1, 2, 3, 4, 5]
    assert isinstance(f - g, DiscreteFuzzyNumber) and isinstance(f * g, DiscreteFuzzyNumber)
    assert isinstance(f / BinomialFuzzyNumber(2, 1.0), DiscreteFuzzyNumber)
    assert isinstance(f + a_discrete(), DiscreteFuzzyNumber)


def a_discrete():
    return DiscreteFuzzyNumber({1.0: 1.0})
