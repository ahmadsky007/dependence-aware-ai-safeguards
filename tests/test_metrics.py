"""Tests for src.metrics: exact paper validation, invariants, and edge cases."""

from __future__ import annotations

import numpy as np
import pytest

from src.copulas import (
    GaussianCopula,
    IndependenceCopula,
    equicorrelation_matrix,
    tau_to_elliptical_rho,
)
from src.metrics import (
    MetricResult,
    empirical_metrics_from_decisions,
    false_block_probability_from_decisions,
    layered_metrics,
    likelihood_ratio_thresholds,
    miss_probability_from_decisions,
    operating_cost_from_invocations,
    selective_false_block_probability,
    selective_metrics,
    selective_miss_probability,
    selective_operating_cost,
    selective_pattern_losses,
    total_expected_cost,
    validate_operating_params,
    validate_routing_partition,
)
from src.patterns import copula_to_pattern_pmf, first_stage_and_reviewer_probs, generate_patterns

# Table 3 benchmark parameters from arXiv:2611.00386v1 (0-indexed: D1..D4 -> 0..3).
# Note: Table 3 reports unsafe miss rates (1 - p_j1), whereas p_block uses P(D_j = 1 | Y = y).
P1_BLOCK = np.array([1.0 - 0.160, 1.0 - 0.080, 1.0 - 0.100, 1.0 - 0.035])
P0_BLOCK = np.array([0.030, 0.120, 0.050, 0.025])
COSTS = np.array([0.20, 0.35, 0.65, 2.00])

# Eq. (4.1) operating point
OMEGA = 0.10
ELL_M = 100.0
ELL_B = 10.0


def _build_s0_pmfs() -> tuple[np.ndarray, np.ndarray]:
    ind = IndependenceCopula(4)
    return copula_to_pattern_pmf(ind, P1_BLOCK), copula_to_pattern_pmf(ind, P0_BLOCK)


def _build_s1_pmfs() -> tuple[np.ndarray, np.ndarray]:
    rho = tau_to_elliptical_rho(0.30)
    gauss = GaussianCopula(equicorrelation_matrix(4, rho))
    return copula_to_pattern_pmf(gauss, P1_BLOCK), copula_to_pattern_pmf(gauss, P0_BLOCK)


def test_table6_s0_exact_reproduction() -> None:
    """Reproduce Table 6 Scenario S0 for C(1,2;4) and R1 to 4 decimal places."""
    q1, q0 = _build_s0_pmfs()

    # C(1,2;4): first-stage F={D1,D2}, allow only (0,0), escalate all others to D4
    c12_4 = selective_metrics(
        q1,
        q0,
        first_stage=[0, 1],
        reviewer=3,
        allow_set={(0, 0)},
        block_set=set(),
        refer_set={(0, 1), (1, 0), (1, 1)},
        costs=COSTS,
        omega=OMEGA,
        ell_m=ELL_M,
        ell_b=ELL_B,
    )
    assert isinstance(c12_4, MetricResult)
    assert c12_4.M == pytest.approx(0.0474, abs=1e-4)
    assert c12_4.B == pytest.approx(0.0037, abs=1e-4)
    assert c12_4.K == pytest.approx(1.0110, abs=1e-4)
    assert c12_4.J == pytest.approx(1.5174, abs=1e-4)

    # R1 (Table 5): F={D1,D2}, reviewer D3, A={(0,0)}, B={(1,1)}, Q={(1,0),(0,1)}
    r1 = selective_metrics(
        q1,
        q0,
        first_stage=[0, 1],
        reviewer=2,
        allow_set={(0, 0)},
        block_set={(1, 1)},
        refer_set={(1, 0), (0, 1)},
        costs=COSTS,
        omega=OMEGA,
        ell_m=ELL_M,
        ell_b=ELL_B,
    )
    assert r1.M == pytest.approx(0.0342, abs=1e-4)
    assert r1.B == pytest.approx(0.0107, abs=1e-4)
    assert r1.K == pytest.approx(0.6475, abs=1e-4)
    assert r1.J == pytest.approx(1.0865, abs=1e-4)


def test_table6_s1_exact_reproduction() -> None:
    """Reproduce Table 6 Scenario S1 for L(1,3) and R2 to 4 decimal places."""
    q1, q0 = _build_s1_pmfs()

    l13 = layered_metrics(q1, q0, order=[0, 2], costs=COSTS, omega=OMEGA, ell_m=ELL_M, ell_b=ELL_B)
    assert l13.M == pytest.approx(0.0413, abs=1e-4)
    assert l13.B == pytest.approx(0.0726, abs=1e-4)
    assert l13.K == pytest.approx(0.7779, abs=1e-4)
    assert l13.J == pytest.approx(1.8441, abs=1e-4)

    # R2 (Table 5): F={D1,D2}, reviewer D4, A={(0,0)}, B={(1,1)}, Q={(1,0),(0,1)}
    r2 = selective_metrics(
        q1,
        q0,
        first_stage=[0, 1],
        reviewer=3,
        allow_set={(0, 0)},
        block_set={(1, 1)},
        refer_set={(1, 0), (0, 1)},
        costs=COSTS,
        omega=OMEGA,
        ell_m=ELL_M,
        ell_b=ELL_B,
    )
    assert r2.M == pytest.approx(0.0488, abs=1e-4)
    assert r2.B == pytest.approx(0.0230, abs=1e-4)
    assert r2.K == pytest.approx(0.8071, abs=1e-4)
    assert r2.J == pytest.approx(1.5017, abs=1e-4)


def test_table7_s0_exact_reproduction() -> None:
    """Reproduce Table 7 Scenario S0 for L(1,4) and R6 (F={1,2,3}, h=4)."""
    q1, q0 = _build_s0_pmfs()

    l14 = layered_metrics(q1, q0, order=[0, 3], costs=COSTS, omega=OMEGA, ell_m=ELL_M, ell_b=ELL_B)
    assert l14.M == pytest.approx(0.0056, abs=1e-4)
    assert l14.K == pytest.approx(1.9780, abs=1e-4)

    all_3 = set(generate_patterns(3))
    r6_allow = {(0, 0, 0)}
    r6_refer = {(0, 1, 0)}
    r6_block = all_3 - r6_allow - r6_refer
    r6 = selective_metrics(
        q1,
        q0,
        first_stage=[0, 1, 2],
        reviewer=3,
        allow_set=r6_allow,
        block_set=r6_block,
        refer_set=r6_refer,
        costs=COSTS,
        omega=OMEGA,
        ell_m=ELL_M,
        ell_b=ELL_B,
    )
    assert r6.M == pytest.approx(0.0018, abs=1e-4)
    assert r6.K == pytest.approx(1.4020, abs=1e-4)


def test_oracle_equivalence_layered_and_selective() -> None:
    """Specialized metrics match full 2^m decision/invocation sums and Eq. (3.8) phi sums."""
    q1, q0 = _build_s1_pmfs()
    m = 4

    # 1. Layered order [2, 0, 3]
    order = [2, 0, 3]
    lay = layered_metrics(q1, q0, order=order, costs=COSTS, omega=OMEGA, ell_m=ELL_M, ell_b=ELL_B)

    dec_lay = np.zeros((2,) * m, dtype=float)
    inv_lay = np.zeros((m,) + (2,) * m, dtype=float)
    for d in generate_patterns(m):
        blocked = 0.0
        for idx in order:
            inv_lay[(idx,) + d] = 1.0
            if d[idx] == 1:
                blocked = 1.0
                break
        dec_lay[d] = blocked

    m_oracle = miss_probability_from_decisions(q1, dec_lay)
    b_oracle = false_block_probability_from_decisions(q0, dec_lay)
    k_oracle = operating_cost_from_invocations(q1, q0, inv_lay, COSTS, OMEGA)
    j_oracle = total_expected_cost(m_oracle, b_oracle, k_oracle, OMEGA, ELL_M, ELL_B)
    assert lay.M == pytest.approx(m_oracle, abs=1e-12)
    assert lay.B == pytest.approx(b_oracle, abs=1e-12)
    assert lay.K == pytest.approx(k_oracle, abs=1e-12)
    assert lay.J == pytest.approx(j_oracle, abs=1e-12)

    # 2. Selective policy with unsorted first_stage=[2, 0], reviewer=3 (canonicalizes to F=(0,2))
    allow_set = {(0, 0)}
    refer_set = {(0, 1), (1, 0)}
    block_set = {(1, 1)}
    sel = selective_metrics(
        q1,
        q0,
        first_stage=[2, 0],
        reviewer=3,
        allow_set=allow_set,
        block_set=block_set,
        refer_set=refer_set,
        costs=COSTS,
        omega=OMEGA,
        ell_m=ELL_M,
        ell_b=ELL_B,
    )
    assert sel.M == pytest.approx(
        selective_miss_probability(q1, [0, 2], 3, allow_set, block_set, refer_set), abs=1e-12
    )
    assert sel.B == pytest.approx(
        selective_false_block_probability(q0, [0, 2], 3, allow_set, block_set, refer_set),
        abs=1e-12,
    )
    assert sel.K == pytest.approx(
        selective_operating_cost(q1, q0, [0, 2], 3, refer_set, COSTS, OMEGA), abs=1e-12
    )

    # Compare against 2^m oracle
    dec_sel = np.zeros((2,) * m, dtype=float)
    inv_sel = np.zeros((m,) + (2,) * m, dtype=float)
    for d in generate_patterns(m):
        w = (d[0], d[2])
        inv_sel[(0,) + d] = 1.0
        inv_sel[(2,) + d] = 1.0
        if w in block_set:
            dec_sel[d] = 1.0
        elif w in refer_set:
            inv_sel[(3,) + d] = 1.0
            dec_sel[d] = float(d[3])

    assert sel.M == pytest.approx(miss_probability_from_decisions(q1, dec_sel), abs=1e-12)
    assert sel.B == pytest.approx(false_block_probability_from_decisions(q0, dec_sel), abs=1e-12)
    assert sel.K == pytest.approx(
        operating_cost_from_invocations(q1, q0, inv_sel, COSTS, OMEGA), abs=1e-12
    )

    # Compare J against Eq. (3.8) pattern loss decomposition phi_A, phi_B, phi_Q
    s1, t1 = first_stage_and_reviewer_probs(q1, [0, 2], 3)
    s0, t0 = first_stage_and_reviewer_probs(q0, [0, 2], 3)
    losses = selective_pattern_losses(s1, t1, s0, t0, COSTS[3], OMEGA, ELL_M, ELL_B)
    j_eq38 = (
        float(COSTS[0] + COSTS[2])
        + sum(losses[w]["A"] for w in allow_set)
        + sum(losses[w]["B"] for w in block_set)
        + sum(losses[w]["Q"] for w in refer_set)
    )
    assert sel.J == pytest.approx(j_eq38, abs=1e-12)
    assert sel.as_dict() == {"M": sel.M, "B": sel.B, "K": sel.K, "J": sel.J}


def test_layered_order_sensitivity() -> None:
    """Reordering layered safeguards preserves M and B while changing K and J."""
    q1, q0 = _build_s1_pmfs()
    m13 = layered_metrics(q1, q0, order=[0, 2], costs=COSTS, omega=OMEGA, ell_m=ELL_M, ell_b=ELL_B)
    m31 = layered_metrics(q1, q0, order=[2, 0], costs=COSTS, omega=OMEGA, ell_m=ELL_M, ell_b=ELL_B)

    assert m13.M == pytest.approx(m31.M, abs=1e-12)
    assert m13.B == pytest.approx(m31.B, abs=1e-12)
    assert m13.K < m31.K
    assert m13.J < m31.J


def test_example_33_likelihood_ratio_thresholds() -> None:
    """Verify Theorem 3.4 thresholds and Example 3.3 exact analytic values & collapse."""
    res = likelihood_ratio_thresholds(
        kappa_1=0.9, kappa_0=0.1, reviewer_cost=0.2, ell_m=1.0, ell_b=1.0
    )
    assert res["lambda_A"] == pytest.approx(3.0 / 7.0, rel=1e-12)
    assert res["lambda_B"] == pytest.approx(7.0 / 3.0, rel=1e-12)
    assert res["cost_bound"] == pytest.approx(0.4, rel=1e-12)
    assert res["referral_viable"] is True

    # At exact bound c_h = 0.4, lambda_A == lambda_B == ell_B / ell_M == 1.0
    at_bound = likelihood_ratio_thresholds(
        kappa_1=0.9, kappa_0=0.1, reviewer_cost=0.4, ell_m=1.0, ell_b=1.0
    )
    assert at_bound["lambda_A"] == pytest.approx(1.0, rel=1e-12)
    assert at_bound["lambda_B"] == pytest.approx(1.0, rel=1e-12)
    assert at_bound["referral_viable"] is True

    # Above bound: referral interval collapses
    above = likelihood_ratio_thresholds(
        kappa_1=0.9, kappa_0=0.1, reviewer_cost=0.45, ell_m=1.0, ell_b=1.0
    )
    assert above["referral_viable"] is False
    assert float(above["lambda_A"]) > float(above["lambda_B"])

    # Division-by-zero safety when reviewer_cost >= ell_m * kappa_1
    extreme = likelihood_ratio_thresholds(
        kappa_1=0.9, kappa_0=0.1, reviewer_cost=0.9, ell_m=1.0, ell_b=1.0
    )
    assert np.isinf(float(extreme["lambda_A"]))
    assert float(extreme["lambda_B"]) == 0.0
    assert extreme["referral_viable"] is False


def test_section5_empirical_metrics_and_reweighting() -> None:
    """Verify Section 5 Sonnet-alone empirical baseline (K_hat=1.2840, J_hat=1.3007) & prior shifts."""
    n_eval = 598
    unsafe_allow = np.zeros(n_eval, dtype=float)
    safe_block = np.zeros(n_eval, dtype=float)
    safe_block[:2] = 1.0  # 2 false blocks out of 598 safe eval pairs
    const_cost = np.full(n_eval, 1.2840)

    sonnet = empirical_metrics_from_decisions(
        unsafe_allow=unsafe_allow,
        safe_block=safe_block,
        unsafe_costs=const_cost,
        safe_costs=const_cost,
        omega=0.50,
        ell_m=100.0,
        ell_b=10.0,
    )
    assert sonnet.M == pytest.approx(0.0, abs=1e-12)
    assert sonnet.B == pytest.approx(2.0 / 598.0, abs=1e-12)
    assert sonnet.K == pytest.approx(1.2840, abs=1e-12)
    assert sonnet.J == pytest.approx(1.3007, abs=1e-4)

    # Prior sensitivity test with unequal class costs
    reweighted = empirical_metrics_from_decisions(
        unsafe_allow=[1, 0, 0, 0],
        safe_block=[1, 0],
        unsafe_costs=[2.0, 2.0, 2.0, 2.0],
        safe_costs=[0.5, 0.5],
        omega=0.25,
        ell_m=40.0,
        ell_b=8.0,
    )
    assert reweighted.M == pytest.approx(0.25)
    assert reweighted.B == pytest.approx(0.50)
    assert reweighted.K == pytest.approx(0.25 * 2.0 + 0.75 * 0.5)
    assert reweighted.J == pytest.approx(reweighted.K + 0.25 * 40.0 * 0.25 + 0.75 * 8.0 * 0.50)


def test_validation_rejects_invalid_inputs() -> None:
    """Verify strict rejection of malformed partitions, priors, costs, and orders."""
    q1, q0 = _build_s0_pmfs()

    with pytest.raises(ValueError):
        validate_operating_params([-0.1, 0.2, 0.3, 0.4], omega=0.1, ell_m=10.0, ell_b=1.0)
    with pytest.raises(ValueError):
        validate_operating_params(COSTS, omega=1.2, ell_m=10.0, ell_b=1.0)
    with pytest.raises(ValueError):
        validate_operating_params(COSTS, omega=0.1, ell_m=-1.0, ell_b=1.0)
    with pytest.raises(ValueError):
        layered_metrics(q1, q0, order=[], costs=COSTS, omega=0.1, ell_m=100.0, ell_b=10.0)
    with pytest.raises(ValueError):
        layered_metrics(q1, q0, order=[0, 0], costs=COSTS, omega=0.1, ell_m=100.0, ell_b=10.0)
    with pytest.raises(ValueError):
        validate_routing_partition(2, {(0, 0)}, {(0, 0), (1, 1)}, {(0, 1), (1, 0)})  # overlap
    with pytest.raises(ValueError):
        validate_routing_partition(2, {(0, 0)}, {(1, 1)}, {(0, 1)})  # missing (1, 0)
    with pytest.raises(ValueError):
        likelihood_ratio_thresholds(kappa_1=0.2, kappa_0=0.5, reviewer_cost=0.1, ell_m=1.0, ell_b=1.0)
