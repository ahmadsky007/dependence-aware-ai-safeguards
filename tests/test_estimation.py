"""Unit tests for Extension A (`src/estimation.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from src.estimation import (
    _make_group_folds,
    counts_from_binary_matrix,
    dirichlet_pattern_pmf,
    empirical_pattern_pmf,
    independence_prior_pmf,
    score_pattern_pmf,
    select_smoothing_cv,
    shrinkage_pattern_pmf,
)
from src.patterns import generate_patterns


def test_counts_and_empirical_pmf_exact_recovery() -> None:
    d_mat = np.array(
        [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [1, 0, 1, 0],
            [1, 1, 1, 1],
        ],
        dtype=int,
    )
    c = counts_from_binary_matrix(d_mat)
    assert c.shape == (2, 2, 2, 2)
    assert int(c.sum()) == 4
    assert c[0, 0, 0, 0] == 2.0
    assert c[1, 0, 1, 0] == 1.0
    assert c[1, 1, 1, 1] == 1.0

    q = empirical_pattern_pmf(c)
    assert np.isclose(q[0, 0, 0, 0], 0.5)
    assert np.isclose(q[1, 0, 1, 0], 0.25)
    assert np.isclose(q[1, 1, 1, 1], 0.25)
    assert np.isclose(q.sum(), 1.0)


def test_dirichlet_closed_form_jeffreys_and_laplace() -> None:
    c = np.zeros((2, 2, 2, 2), dtype=float)
    c[0, 0, 0, 0] = 6.0
    c[1, 1, 1, 1] = 2.0  # N = 8, K = 16 cells

    q_emp = dirichlet_pattern_pmf(c, alpha=0.0)
    assert np.allclose(q_emp, empirical_pattern_pmf(c))

    q_jef = dirichlet_pattern_pmf(c, alpha=0.5)  # N + 16*0.5 = 16
    assert np.isclose(q_jef[0, 0, 0, 0], 6.5 / 16.0)
    assert np.isclose(q_jef[0, 0, 0, 1], 0.5 / 16.0)

    q_lap = dirichlet_pattern_pmf(c, alpha=1.0)  # N + 16 = 24
    assert np.isclose(q_lap[0, 0, 0, 0], 7.0 / 24.0)
    assert np.isclose(q_lap[1, 1, 1, 1], 3.0 / 24.0)


def test_shrinkage_prior_and_zero_marginal_safety() -> None:
    c = np.zeros((2, 2, 2, 2), dtype=float)
    # Coordinate 3 is always 1 (zero-count marginal miss on coordinate 3)
    c[1, 1, 1, 1] = 10.0
    c[0, 1, 1, 1] = 2.0

    prior = independence_prior_pmf(c, marginal_eps=0.5)
    assert float(prior.min()) > 0.0  # strictly positive everywhere despite p_{3}=1 empirically

    q_zero = shrinkage_pattern_pmf(c, prior, strength=0.0)
    assert np.allclose(q_zero, empirical_pattern_pmf(c))

    q_heavy = shrinkage_pattern_pmf(c, prior, strength=1e9)
    assert np.allclose(q_heavy, prior, atol=1e-6)


def test_scoring_rules_strictly_proper() -> None:
    rng = np.random.default_rng(123)
    raw = rng.dirichlet(np.ones(16))
    q_true = raw.reshape((2, 2, 2, 2))
    q_alt = np.full((2, 2, 2, 2), 1.0 / 16.0)

    s_true = score_pattern_pmf(q_true, q_true)
    s_alt = score_pattern_pmf(q_alt, q_true)

    assert np.isclose(s_true["tv_distance"], 0.0)
    assert np.isclose(s_true["kl_div"], 0.0, atol=1e-12)
    assert s_true["log_loss"] < s_alt["log_loss"]
    assert s_true["brier_score"] < s_alt["brier_score"]


def test_group_cv_never_leaks_users_and_returns_valid_param() -> None:
    rng = np.random.default_rng(7)
    n_users = 15
    rows_per_user = 6
    d_list = []
    u_list = []
    for u in range(n_users):
        uid = f"user_{u:02d}"
        for _ in range(rows_per_user):
            d_list.append(rng.integers(0, 2, size=4))
            u_list.append(uid)
    d_mat = np.array(d_list, dtype=int)

    folds = _make_group_folds(len(d_mat), u_list, n_folds=5, seed=99)
    fold_users = [set(np.asarray(u_list)[idx]) for idx in folds]
    for i in range(len(fold_users)):
        for j in range(i + 1, len(fold_users)):
            assert fold_users[i].isdisjoint(fold_users[j])

    grid = [0.05, 0.1, 0.5, 1.0]
    best_a, cv_df = select_smoothing_cv(d_mat, u_list, "dirichlet", grid, n_folds=5, seed=99)
    best_a2, _ = select_smoothing_cv(d_mat, u_list, "dirichlet", grid, n_folds=5, seed=99)
    assert best_a == best_a2
    assert best_a in grid
    assert len(cv_df) == len(grid)


def test_validation_errors() -> None:
    c = np.zeros((2, 2), dtype=float)
    c[0, 0] = 5.0
    with pytest.raises(ValueError):
        dirichlet_pattern_pmf(c, alpha=-0.1)
    with pytest.raises(ValueError):
        shrinkage_pattern_pmf(c, np.full((2, 2), 0.25), strength=-1.0)
    with pytest.raises(ValueError):
        counts_from_binary_matrix(np.array([[0, 2]]))
