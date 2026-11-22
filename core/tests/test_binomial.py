import math

import numpy as np
import pytest
from scipy.stats import binom

from fuzzy_binomial import BinomialFuzzyNumber, InvalidParameterError, SumNormalizer


@pytest.mark.parametrize("n", [2.0, "3", None, True, False, 0, -1, -10])
def test_invalid_n(n):
    with pytest.raises(InvalidParameterError):
        BinomialFuzzyNumber(n, 0.5)


@pytest.mark.parametrize("p", [-0.1, 1.0001, float("nan"), float("inf"), True, "0.5", None])
def test_invalid_p(p):
    with pytest.raises(InvalidParameterError):
        BinomialFuzzyNumber(5, p)


def test_valid_params_and_numpy_ints():
    f = BinomialFuzzyNumber(np.int64(7), np.float64(0.3))
    assert (f.n, f.p) == (7, 0.3) and isinstance(f.n, int) and isinstance(f.p, float)
    assert BinomialFuzzyNumber(1, 0).p == 0.0 and BinomialFuzzyNumber(1, 1).p == 1.0


def test_invalid_parameter_is_value_error():
    with pytest.raises(ValueError):
        BinomialFuzzyNumber(0, 0.5)


@pytest.mark.parametrize(
    "n,p,expected",
    [
        (2, 0.5, [0.5, 1.0, 0.5]),
        (3, 0.5, [1 / 3, 1.0, 1.0, 1 / 3]),
        (2, 0.25, [1.0, 2 / 3, 1 / 9]),
    ],
)
def test_membership_hand_computed(n, p, expected):
    f = BinomialFuzzyNumber(n, p)
    k, mu = f.distribution()
    assert k.tolist() == list(range(n + 1))
    np.testing.assert_allclose(mu, expected, rtol=1e-12)
    pmf = binom.pmf(np.arange(n + 1), n, p)
    np.testing.assert_allclose(mu, pmf / pmf.max(), rtol=1e-12)


def test_p_zero_and_one():
    f0, f1 = BinomialFuzzyNumber(5, 0.0), BinomialFuzzyNumber(5, 1.0)
    assert f0.distribution()[1].tolist() == [1, 0, 0, 0, 0, 0]
    assert f1.distribution()[1].tolist() == [0, 0, 0, 0, 0, 1]
    assert f0.support().tolist() == [0] and f1.support().tolist() == [5]
    assert (f0.mode(), f1.mode()) == (0, 5)
    assert f0.centroid() == 0.0 and f1.centroid() == 5.0


@pytest.mark.parametrize("n,p", [(500, 0.5), (2000, 0.5), (2000, 0.01), (2000, 0.999), (1500, 0.3)])
def test_large_n_stable(n, p):
    f = BinomialFuzzyNumber(n, p)
    mu = f.distribution()[1]
    assert np.all(np.isfinite(mu)) and mu.max() == 1.0 and np.all((mu >= 0) & (mu <= 1))
    assert f.mode() == int(np.argmax(binom.pmf(np.arange(n + 1), n, p))) or abs(f.mode() - n * p) <= 1
    assert abs(f.centroid() - n * p) < 1.0


def test_membership_out_of_domain_and_arrays():
    f = BinomialFuzzyNumber(3, 0.5)
    assert f.membership(-1) == 0.0 and f.membership(4) == 0.0 and f.membership(1.5) == 0.0
    assert f.membership(1) == 1.0 and isinstance(f.membership(1), float)
    out = f.membership([-1, 0, 1, 2, 3, 10])
    np.testing.assert_allclose(out, [0, 1 / 3, 1, 1, 1 / 3, 0])


def test_mode_modes_tie_and_support_height():
    f = BinomialFuzzyNumber(3, 0.5)
    assert f.mode() == 1 and f.modes().tolist() == [1, 2]
    assert f.height() == 1.0 and f.domain().tolist() == [0, 1, 2, 3]
    assert f.centroid() == pytest.approx(1.5)


def test_statistics():
    f = BinomialFuzzyNumber(10, 0.3)
    s = f.statistics()
    assert s["mean"] == pytest.approx(3.0)
    assert s["variance"] == pytest.approx(2.1)
    assert s["std"] == pytest.approx(math.sqrt(2.1))
    assert s["skewness"] == pytest.approx((1 - 0.6) / math.sqrt(2.1))
    assert s["kurtosis"] == pytest.approx((1 - 6 * 0.21) / 2.1)
    assert s["mode"] == 3 and s["height"] == 1.0
    assert s["support_min"] == 0 and s["support_max"] == 10
    assert s["cardinality"] == pytest.approx(f.distribution()[1].sum())
    assert s["centroid"] == pytest.approx(f.centroid())


def test_statistics_degenerate():
    s = BinomialFuzzyNumber(4, 1.0).statistics()
    assert s["variance"] == 0 and s["support_min"] == s["support_max"] == 4


def test_equality_hash_repr():
    a, b = BinomialFuzzyNumber(5, 0.5), BinomialFuzzyNumber(5, 0.5)
    assert a == b and hash(a) == hash(b) and a != BinomialFuzzyNumber(5, 0.6)
    assert "n=5" in repr(a)


def test_sum_normalizer_gives_pmf():
    f = BinomialFuzzyNumber(4, 0.5, SumNormalizer())
    np.testing.assert_allclose(f.distribution()[1], binom.pmf(np.arange(5), 4, 0.5))
    assert f.height() < 1


def test_to_discrete_matches():
    f = BinomialFuzzyNumber(4, 0.4)
    d = f.to_discrete()
    np.testing.assert_allclose(d.xs, np.arange(5))
    np.testing.assert_allclose(d.mus, f.distribution()[1])
    assert f.to_discrete() is d


def test_arrays_read_only():
    f = BinomialFuzzyNumber(4, 0.4)
    with pytest.raises(ValueError):
        f.distribution()[1][0] = 0.0
