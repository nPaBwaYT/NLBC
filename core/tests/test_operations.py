import numpy as np
import pytest

from fuzzy_binomial import (
    BinomialFuzzyNumber,
    DiscreteFuzzyNumber,
    FuzzyZeroDivisionError,
    add,
    apply_binary,
    compare,
    compare_by_centroid,
    compare_by_support,
    divide,
    membership_distance,
    multiply,
    necessity_leq,
    possibility_leq,
    scale,
    shift,
    subtract,
)
from fuzzy_binomial.operations import possibility_gt

A = DiscreteFuzzyNumber({1.0: 0.5, 2.0: 1.0})
B = DiscreteFuzzyNumber({1.0: 1.0, 2.0: 0.5})


def as_dict(f):
    return {float(x): float(m) for x, m in zip(f.xs, f.mus)}


@pytest.mark.parametrize(
    "op,expected",
    [
        (add, {2.0: 0.5, 3.0: 1.0, 4.0: 0.5}),
        (subtract, {-1.0: 0.5, 0.0: 0.5, 1.0: 1.0}),
        (multiply, {1.0: 0.5, 2.0: 1.0, 4.0: 0.5}),
        (divide, {0.5: 0.5, 1.0: 0.5, 2.0: 1.0}),
    ],
)
def test_arithmetic_hand_checked(op, expected):
    r = op(A, B)
    assert isinstance(r, DiscreteFuzzyNumber)
    assert as_dict(r) == pytest.approx(expected)
    assert r.xs.tolist() == sorted(expected)


def test_binomial_sum_hand_checked():
    # n=1,p=0.5: mu = {0:1, 1:1}; sum: {0:1, 1:1, 2:1}
    f = BinomialFuzzyNumber(1, 0.5)
    assert as_dict(add(f, f)) == {0.0: 1.0, 1.0: 1.0, 2.0: 1.0}
    # n=2,p=0.5: {0:.5,1:1,2:.5}; f2 + f2: sum 0:.5, 1:.5, 2:max(.5,1,.5)=1, 3:.5, 4:.5
    g = BinomialFuzzyNumber(2, 0.5)
    assert as_dict(add(g, g)) == {0.0: 0.5, 1.0: 0.5, 2.0: 1.0, 3.0: 0.5, 4.0: 0.5}


def test_float_noise_merges_in_arithmetic():
    r = add(DiscreteFuzzyNumber({0.1: 0.4, 0.2: 0.9}), DiscreteFuzzyNumber({0.2: 1.0, 0.1: 0.3}))
    # sums: 0.2:min(.4,.3)=.3 ; 0.3:max(min(.4,1),min(.9,.3))=.4 ; 0.4:.9
    assert len(r) == 3
    assert r.membership(0.1 + 0.2) == pytest.approx(0.4)
    assert r.mus.tolist() == [0.3, 0.4, 0.9]


def test_zero_membership_points_ignored():
    a = DiscreteFuzzyNumber({1.0: 0.0, 2.0: 1.0})
    assert as_dict(add(a, B)) == {3.0: 1.0, 4.0: 0.5}


def test_division_excludes_zero_divisor_point():
    a = DiscreteFuzzyNumber({4.0: 1.0})
    b = DiscreteFuzzyNumber({0.0: 1.0, 2.0: 0.5, -4.0: 1.0})
    assert as_dict(divide(a, b)) == {-1.0: 1.0, 2.0: 0.5}


@pytest.mark.parametrize("b", [DiscreteFuzzyNumber({0.0: 1.0}), DiscreteFuzzyNumber({0.0: 1.0, 5.0: 0.0})])
def test_division_all_zero_divisor(b):
    with pytest.raises(FuzzyZeroDivisionError):
        divide(A, b)
    with pytest.raises(ZeroDivisionError):
        divide(A, b)


def test_division_by_binomial_with_zero_in_domain():
    r = divide(BinomialFuzzyNumber(3, 0.5), BinomialFuzzyNumber(3, 0.5))
    assert np.all(np.isfinite(r.xs))
    with pytest.raises(FuzzyZeroDivisionError):
        divide(A, BinomialFuzzyNumber(4, 0.0))


def test_scalar_ops():
    assert as_dict(scale(A, 3)) == {3.0: 0.5, 6.0: 1.0}
    assert as_dict(scale(A, -1)) == {-2.0: 1.0, -1.0: 0.5}
    assert as_dict(scale(A, 0)) == {0.0: 1.0}
    assert as_dict(shift(A, 0.5)) == {1.5: 0.5, 2.5: 1.0}
    with pytest.raises(ValueError):
        scale(A, float("nan"))
    with pytest.raises(ZeroDivisionError):
        A / 0


def test_apply_binary_custom_op():
    r = apply_binary(A, B, np.maximum)
    assert as_dict(r) == {1.0: 0.5, 2.0: 1.0}


def test_mixed_operand_types():
    r = add(BinomialFuzzyNumber(1, 0.5), DiscreteFuzzyNumber({10.0: 0.7}))
    assert as_dict(r) == {10.0: 0.7, 11.0: 0.7}


def test_compare_by_centroid_and_support():
    lo, hi = BinomialFuzzyNumber(5, 0.2), BinomialFuzzyNumber(5, 0.8)
    assert compare_by_centroid(lo, hi) == -1 and compare_by_centroid(hi, lo) == 1
    assert compare_by_centroid(lo, lo) == 0
    s1 = DiscreteFuzzyNumber({1.0: 1.0, 5.0: 1.0})
    s2 = DiscreteFuzzyNumber({1.0: 1.0, 6.0: 1.0})
    s3 = DiscreteFuzzyNumber({2.0: 1.0, 3.0: 1.0})
    assert compare_by_support(s1, s2) == -1 and compare_by_support(s2, s1) == 1
    assert compare_by_support(s1, s3) == -1 and compare_by_support(s3, s1) == 1
    assert compare_by_support(s1, s1) == 0
    # zero-mu points are not in the support
    assert compare_by_support(DiscreteFuzzyNumber({0.0: 0.0, 2.0: 1.0}), DiscreteFuzzyNumber({2.0: 1.0})) == 0


def test_possibility_necessity_hand_checked():
    assert possibility_leq(A, B) == pytest.approx(0.5)
    assert possibility_gt(A, B) == pytest.approx(1.0)
    assert necessity_leq(A, B) == pytest.approx(0.0)
    assert possibility_leq(B, A) == pytest.approx(1.0)
    assert necessity_leq(B, A) == pytest.approx(0.5)


def test_possibility_strict_and_disjoint():
    lo = DiscreteFuzzyNumber({1.0: 1.0})
    hi = DiscreteFuzzyNumber({5.0: 1.0})
    assert possibility_leq(lo, hi) == 1.0 and possibility_leq(hi, lo) == 0.0
    assert necessity_leq(lo, hi) == 1.0 and necessity_leq(hi, lo) == 0.0
    # equal crisp numbers: A <= A is fully possible, A > A impossible
    assert possibility_leq(lo, lo) == 1.0 and necessity_leq(lo, lo) == 1.0


def test_possibility_matches_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(25):
        a = DiscreteFuzzyNumber(dict(zip(rng.integers(0, 12, 6).astype(float), rng.random(6))))
        b = DiscreteFuzzyNumber(dict(zip(rng.integers(0, 12, 6).astype(float), rng.random(6))))
        leq = max(min(ma, mb) for x, ma in zip(a.xs, a.mus) for y, mb in zip(b.xs, b.mus) if x <= y)
        gt = max([min(ma, mb) for x, ma in zip(a.xs, a.mus) for y, mb in zip(b.xs, b.mus) if x > y] or [0.0])
        assert possibility_leq(a, b) == pytest.approx(leq if leq else 0.0)
        assert necessity_leq(a, b) == pytest.approx(1 - gt)


def test_membership_distance_and_compare_dict():
    f, g = BinomialFuzzyNumber(4, 0.3), BinomialFuzzyNumber(6, 0.6)
    assert membership_distance(f, g) > 0 and membership_distance(f, f) == 0
    assert membership_distance(f, g, "chebyshev") <= membership_distance(f, g, "hamming")
    c = compare(f, g)
    assert c["compare_by_centroid"] == -1 and c["distance"] == pytest.approx(membership_distance(f, g))
    for key in ("possibility_leq_ab", "possibility_leq_ba", "necessity_leq_ab", "necessity_leq_ba", "compare_by_support"):
        assert key in c
