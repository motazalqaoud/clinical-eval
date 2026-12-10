import math

import numpy as np
import pytest

from clinical_eval import stats


def test_bootstrap_ci_contains_mean_and_narrows_with_n():
    small = stats.bootstrap_ci([1, 0] * 20, n_boot=4000)
    large = stats.bootstrap_ci([1, 0] * 2000, n_boot=4000)
    assert small.low <= 0.5 <= small.high
    assert (large.high - large.low) < (small.high - small.low)


def test_bootstrap_ci_is_reproducible():
    a = stats.bootstrap_ci([1, 0, 1, 1, 0], seed=3)
    b = stats.bootstrap_ci([1, 0, 1, 1, 0], seed=3)
    assert a == b


def test_bootstrap_ci_close_to_normal_approximation():
    p, n = 0.7, 400
    scores = np.array([1] * int(p * n) + [0] * int((1 - p) * n))
    ci = stats.bootstrap_ci(scores, n_boot=20_000)
    half = 1.96 * math.sqrt(p * (1 - p) / n)
    assert ci.high - ci.low == pytest.approx(2 * half, rel=0.1)


def test_seed_summary():
    s = stats.seed_summary([0.6, 0.7, 0.8])
    assert s.mean == pytest.approx(0.7)
    assert s.std == pytest.approx(0.1)
    assert (s.min, s.max, s.n_seeds) == (0.6, 0.8, 3)
    assert stats.seed_summary([0.5]).std == 0.0


def test_paired_bootstrap_detects_clear_difference():
    a = [1] * 90 + [0] * 10
    b = [1] * 50 + [0] * 50
    r = stats.paired_bootstrap(a, b)
    assert r.diff.estimate == pytest.approx(0.4)
    assert r.diff.low > 0
    assert r.p_value < 0.01


def test_paired_bootstrap_identical_systems():
    a = [1, 0, 1, 1, 0, 1]
    r = stats.paired_bootstrap(a, a)
    assert r.diff.estimate == 0 and r.diff.low == 0 and r.diff.high == 0
    assert r.p_value == 1.0


def test_paired_requires_same_length():
    with pytest.raises(ValueError):
        stats.paired_bootstrap([1, 0], [1])


def test_mcnemar_exact_known_value():
    # 10 discordant pairs, split 9 vs 1: two-sided exact p = 2 * (1 + 10) / 1024
    a = [1] * 9 + [0] * 1 + [1] * 5
    b = [0] * 9 + [1] * 1 + [1] * 5
    a_only, b_only, p = stats.mcnemar_exact(a, b)
    assert (a_only, b_only) == (9, 1)
    assert p == pytest.approx(22 / 1024)


def test_mcnemar_rejects_partial_credit():
    with pytest.raises(ValueError):
        stats.mcnemar_exact([0.5], [1])


def test_mdd_small_suite_is_large():
    # The 39-case suite at ~80% accuracy cannot see differences under ~25 points.
    assert stats.mdd_unpaired(39, 0.8) == pytest.approx(0.254, abs=0.005)


def test_mdd_paired_smaller_when_systems_agree():
    assert stats.mdd_paired(500, 0.1) < stats.mdd_unpaired(500, 0.7)


def test_items_needed_round_trip():
    n = stats.items_needed(0.05, 0.7)
    assert stats.mdd_unpaired(n, 0.7) <= 0.05
    assert stats.mdd_unpaired(n - 10, 0.7) > 0.05
