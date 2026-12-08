"""Unit, consistency, boundary, and paper cross-check tests for src/patterns.py."""

from __future__ import annotations

import numpy as np
import pytest

from src.copulas import (
    ClaytonCopula,
    GaussianCopula,
    GumbelCopula,
    IndependenceCopula,
    StudentTCopula,
    equicorrelation_matrix,
    factor_correlation_matrix,
    tau_to_clayton_theta,
    tau_to_elliptical_rho,
    tau_to_gumbel_theta,
)
from src.patterns import (
    all_subset_allow_probs,
    copula_to_pattern_pmf,
    copula_to_pattern_pmf_direct,
    dict_to_pattern_pmf,
    first_stage_and_reviewer_probs,
    generate_patterns,
    index_to_pattern,
    marginal_blocking_probs,
    normalize_pattern_pmf,
    pattern_pmf_to_dict,
    pattern_to_index,
    pattern_to_str,
    str_to_pattern,
    subset_allow_prob,
    validate_pattern_pmf,
)

# Table 3 (p. 21): Safeguard pool margins
P_UNAUTH = np.array([1.0 - 0.160, 1.0 - 0.080, 1.0 - 0.100, 1.0 - 0.035])
P_AUTH = np.array([0.030, 0.120, 0.050, 0.025])


def _table_4_scenarios():
    b0 = np.array([0.80, 0.70, 0.30, 0.55])
    b1 = np.array([0.35, 0.85, 0.75, 0.45])
    return {
        "S0": (IndependenceCopula(4), IndependenceCopula(4)),
        "S1": (
            GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30))),
            GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30))),
        ),
        "S2": (
            GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.10))),
            GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.50))),
        ),
        "S3": (
            GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.50))),
            GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.10))),
        ),
        "S4": (
            StudentTCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30)), df=5.0),
            StudentTCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30)), df=5.0),
        ),
        "S5": (
            ClaytonCopula(4, tau_to_clayton_theta(0.30)),
            ClaytonCopula(4, tau_to_clayton_theta(0.30)),
        ),
        "S6": (
            GumbelCopula(4, tau_to_gumbel_theta(0.30)),
            GumbelCopula(4, tau_to_gumbel_theta(0.30)),
        ),
        "S7": (
            GaussianCopula(factor_correlation_matrix(b0)),
            GaussianCopula(factor_correlation_matrix(b1)),
        ),
    }


def test_pattern_generation_and_bijections() -> None:
    patterns = generate_patterns(4)
    assert len(patterns) == 16
    assert len(set(patterns)) == 16
    assert patterns[0] == (0, 0, 0, 0)
    assert patterns[-1] == (1, 1, 1, 1)

    for idx, pat in enumerate(patterns):
        assert pattern_to_index(pat) == idx
        assert index_to_pattern(idx, 4) == pat
        assert str_to_pattern(pattern_to_str(pat)) == pat

    # Dict round-trip
    q = copula_to_pattern_pmf(IndependenceCopula(4), P_UNAUTH)
    d_map = pattern_pmf_to_dict(q)
    assert len(d_map) == 16
    assert np.allclose(dict_to_pattern_pmf(d_map, 4), q)

    # Missing pattern raises ValueError
    del d_map[(0, 0, 0, 0)]
    with pytest.raises(ValueError):
        dict_to_pattern_pmf(d_map, 4)


def test_direct_eq25_matches_fast_axis_diff_across_all_families() -> None:
    """Fast O(m 2^m) transform must match direct Eq. (2.5) across all 5 copula families."""
    scenarios = _table_4_scenarios()
    for name in ("S0", "S1", "S4", "S5", "S6", "S7"):
        c0, c1 = scenarios[name]
        for cop, margins in ((c0, P_AUTH), (c1, P_UNAUTH)):
            q_fast = copula_to_pattern_pmf(cop, margins)
            q_direct = copula_to_pattern_pmf_direct(cop, margins)
            assert np.allclose(q_fast, q_direct, atol=1e-12, rtol=0.0), f"Mismatch in {name}"


@pytest.mark.parametrize("scenario_name,pair", list(_table_4_scenarios().items()))
def test_table4_scenarios_normalization_and_marginal_recovery(scenario_name, pair) -> None:
    """For S0-S7 (Y=0,1): no negative probs, sum == 1, and margins match Table 3."""
    c0, c1 = pair
    tol = 1e-5 if scenario_name == "S4" else 1e-9

    q0 = copula_to_pattern_pmf(c0, P_AUTH)
    q1 = copula_to_pattern_pmf(c1, P_UNAUTH)

    for q, expected_p in ((q0, P_AUTH), (q1, P_UNAUTH)):
        assert q.shape == (2, 2, 2, 2)
        assert float(q.min()) >= 0.0
        assert float(q.sum()) == pytest.approx(1.0, abs=1e-12)
        assert np.allclose(marginal_blocking_probs(q), expected_p, atol=tol, rtol=0.0)


def test_hand_calculated_16_patterns_s0() -> None:
    """Verify exact 16-pattern probabilities under independence on S0."""
    q1 = copula_to_pattern_pmf(IndependenceCopula(4), P_UNAUTH)
    assert q1[0, 0, 0, 0] == pytest.approx(0.0000448, abs=1e-12)
    assert q1[0, 1, 0, 0] == pytest.approx(0.0005152, abs=1e-12)
    assert q1[1, 1, 0, 0] == pytest.approx(0.0027048, abs=1e-12)
    assert q1[1, 1, 1, 1] == pytest.approx(0.6711768, abs=1e-12)


def test_degenerate_zero_margin_like_table_9_sonnet() -> None:
    """Verify constant-zero margin (e.g., Sonnet p_{H,0} = 0) works cleanly."""
    p_cal_auth = np.array([9 / 664, 2 / 664, 20 / 664, 0.0])
    cop = GaussianCopula(equicorrelation_matrix(4, 0.25))
    q0 = copula_to_pattern_pmf(cop, p_cal_auth)
    assert np.allclose(q0[..., 1], 0.0, atol=1e-12)
    assert float(q0.sum()) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(marginal_blocking_probs(q0), p_cal_auth, atol=1e-9)


def test_invalid_pmf_rejected() -> None:
    with pytest.raises(ValueError):
        validate_pattern_pmf(np.array([0.4, 0.4]))
    with pytest.raises(ValueError):
        validate_pattern_pmf(np.array([[0.5, 0.5]]))  # non-binary shape (1, 2)
    with pytest.raises(ValueError):
        normalize_pattern_pmf(np.array([[-0.01, 0.51], [0.25, 0.25]]))  # exceeds neg_tol
    with pytest.raises(ValueError):
        normalize_pattern_pmf(np.array([[0.25, 0.25], [0.25, 0.15]]))  # sum=0.90 exceeds sum_tol


def test_subset_allow_and_first_stage_reviewer_marginals() -> None:
    """Verify Eq. (3.2) all_subset_allow_probs and Eq. (2.6) s_y, t_y invariants."""
    q1 = copula_to_pattern_pmf(
        GaussianCopula(equicorrelation_matrix(4, tau_to_elliptical_rho(0.30))),
        P_UNAUTH,
    )
    a_all = all_subset_allow_probs(q1)
    assert a_all.shape == (16,)
    assert a_all[0] == pytest.approx(1.0, abs=1e-12)  # empty subset
    for mask in range(16):
        subset = [j for j in range(4) if (mask >> j) & 1]
        assert a_all[mask] == pytest.approx(subset_allow_prob(q1, subset), abs=1e-12)

    # Eq. (2.6): F={0, 1}, h=2
    s1, t1 = first_stage_and_reviewer_probs(q1, first_stage=(0, 1), reviewer=2)
    assert len(s1) == 4 and len(t1) == 4
    assert sum(s1.values()) == pytest.approx(1.0, abs=1e-12)
    for w in s1:
        assert 0.0 <= t1[w] <= s1[w] + 1e-12

    # Reviewer inside first_stage rejected
    with pytest.raises(ValueError):
        first_stage_and_reviewer_probs(q1, first_stage=(0, 1), reviewer=1)
