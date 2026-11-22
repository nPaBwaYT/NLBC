import numpy as np
import pytest

from fuzzy_binomial import (
    BinomialFuzzyNumber,
    DiscreteFuzzyNumber,
    InvalidParameterError,
    available_metrics,
    distance,
    distance_matrix,
    membership_matrix,
    register_metric,
)
from fuzzy_binomial.metrics import EuclideanMetric, get_metric


def test_distance_formula_different_n():
    a, b = BinomialFuzzyNumber(5, 0.3), BinomialFuzzyNumber(12, 0.6)
    top = 12
    ma = np.array([a.membership(k) for k in range(top + 1)])
    mb = np.array([b.membership(k) for k in range(top + 1)])
    assert distance(a, b) == pytest.approx(np.sqrt(np.sum((ma - mb) ** 2)), rel=1e-12)
    assert distance(a, b) == pytest.approx(distance(b, a))


def test_distance_zero_on_self_and_symmetric():
    a, b = BinomialFuzzyNumber(7, 0.2), BinomialFuzzyNumber(7, 0.9)
    assert distance(a, a) == 0.0 and distance(a, b) == distance(b, a) > 0


def test_distance_other_metrics():
    a, b = BinomialFuzzyNumber(3, 0.2), BinomialFuzzyNumber(4, 0.7)
    ma = np.array([a.membership(k) for k in range(5)])
    mb = np.array([b.membership(k) for k in range(5)])
    assert distance(a, b, "hamming") == pytest.approx(np.abs(ma - mb).sum())
    assert distance(a, b, "chebyshev") == pytest.approx(np.abs(ma - mb).max())
    assert distance(a, b, EuclideanMetric()) == pytest.approx(distance(a, b))


def test_distance_matrix_properties():
    items = [BinomialFuzzyNumber(n, p) for n, p in [(5, 0.2), (9, 0.5), (14, 0.8), (3, 0.5)]]
    D = distance_matrix(items)
    assert D.shape == (4, 4) and np.array_equal(D, D.T) and np.all(np.diag(D) == 0)
    for i in range(4):
        for j in range(4):
            assert D[i, j] == pytest.approx(distance(items[i], items[j]))


def test_membership_matrix_grid_is_0_to_max_n():
    grid, M = membership_matrix([BinomialFuzzyNumber(3, 0.5), BinomialFuzzyNumber(6, 0.5)])
    assert grid.tolist() == list(range(7)) and M.shape == (2, 7)
    assert M[0, 4:].tolist() == [0, 0, 0]


def test_mixed_discrete_union_grid():
    a = DiscreteFuzzyNumber({0.5: 1.0, 2.0: 0.5})
    b = DiscreteFuzzyNumber({0.5 + 1e-12: 0.2, 3.0: 1.0})
    grid, M = membership_matrix([a, b])
    assert grid.size == 3
    assert distance(a, b) == pytest.approx(np.sqrt(0.8**2 + 0.5**2 + 1.0))


def test_single_item_matrix():
    assert distance_matrix([BinomialFuzzyNumber(3, 0.5)]).tolist() == [[0.0]]


def test_unknown_metric_and_empty():
    with pytest.raises(InvalidParameterError):
        distance_matrix([BinomialFuzzyNumber(3, 0.5)], "nope")
    with pytest.raises(InvalidParameterError):
        membership_matrix([])


def test_register_custom_metric():
    class Half:
        name = "half-test"

        def pairwise(self, X, Y):
            return EuclideanMetric().pairwise(X, Y) / 2

    register_metric(Half())
    assert "half-test" in available_metrics() and {"euclidean", "hamming", "chebyshev"} <= set(available_metrics())
    a, b = BinomialFuzzyNumber(3, 0.2), BinomialFuzzyNumber(3, 0.8)
    assert distance(a, b, "half-test") == pytest.approx(distance(a, b) / 2)
    assert get_metric("half-test").name == "half-test"
    with pytest.raises(InvalidParameterError):
        register_metric(object())  # type: ignore[arg-type]
