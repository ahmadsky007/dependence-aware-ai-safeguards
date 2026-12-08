"""Tests for src.simulation: Table 3 pool, Table 4 scenarios S0-S7, and Table 5 R1-R6."""

from __future__ import annotations

import numpy as np
import pytest

from src.copulas import GaussianCopula
from src.patterns import marginal_blocking_probs
from src.simulation import (
    build_table_4_scenarios,
    compute_scenario_pmfs,
    paper_operating_point,
    paper_table_5_policies,
    scenario_pmfs_to_dataframe,
    scenario_table_dataframe,
    table_3_pool,
)


def test_table_3_pool_and_operating_point() -> None:
    """Verify exact Table 3 marginals/costs and Eqs. (4.1)-(4.2) operating parameters."""
    pool = table_3_pool()
    assert pool.dim == 4
    assert pool.names == ("D1", "D2", "D3", "D4")
    np.testing.assert_allclose(pool.miss_probs, [0.160, 0.080, 0.100, 0.035])
    np.testing.assert_allclose(pool.p1_block, [0.840, 0.920, 0.900, 0.965])
    np.testing.assert_allclose(pool.p0_block, [0.030, 0.120, 0.050, 0.025])
    np.testing.assert_allclose(pool.costs, [0.20, 0.35, 0.65, 2.00])

    df = pool.to_dataframe()
    assert len(df) == 4
    assert list(df["safeguard"]) == ["D1", "D2", "D3", "D4"]

    op = paper_operating_point()
    assert op.omega == 0.10
    assert op.ell_m == 100.0
    assert op.ell_b == 10.0
    assert op.alpha == 0.05
    assert op.beta == 0.10
    assert op.budget == 2.0


def test_table_4_scenarios_and_factor_matrices() -> None:
    """Verify all 8 Table 4 scenarios and exact parameterizations."""
    scenarios = build_table_4_scenarios()
    assert list(scenarios.keys()) == [f"S{i}" for i in range(8)]

    scen_df = scenario_table_dataframe(scenarios)
    assert len(scen_df) == 8
    assert scen_df["copula"].tolist()[0] == "Independence"

    s7 = scenarios["S7"]
    assert isinstance(s7.copula_0, GaussianCopula)
    assert isinstance(s7.copula_1, GaussianCopula)
    assert s7.copula_0.corr[0, 1] == pytest.approx(0.80 * 0.70)
    assert s7.copula_1.corr[1, 2] == pytest.approx(0.85 * 0.75)


def test_compute_scenario_pmfs_and_dataframe_export() -> None:
    """Verify Eq. (2.5) PMF generation and 256-row export across S0-S7."""
    pool = table_3_pool()
    scenarios = build_table_4_scenarios()
    pmfs = compute_scenario_pmfs(scenarios, pool)
    assert len(pmfs) == 8

    for scen_id, (q1, q0) in pmfs.items():
        assert q1.shape == (2, 2, 2, 2)
        assert q0.shape == (2, 2, 2, 2)
        assert np.sum(q1) == pytest.approx(1.0, abs=1e-7)
        assert np.sum(q0) == pytest.approx(1.0, abs=1e-7)
        tol = 1e-4 if scen_id == "S4" else 1e-9
        np.testing.assert_allclose(marginal_blocking_probs(q1), pool.p1_block, atol=tol)
        np.testing.assert_allclose(marginal_blocking_probs(q0), pool.p0_block, atol=tol)

    df = scenario_pmfs_to_dataframe(pmfs)
    assert len(df) == 8 * 2 * 16
    group_sums = df.groupby(["scenario", "class_y"])["prob"].sum()
    assert np.allclose(group_sums.to_numpy(), 1.0, atol=1e-7)


def test_paper_table_5_policies_canonical() -> None:
    """Verify R1-R6 selective verification policy definitions match Tables 5 and 7."""
    pols = paper_table_5_policies()
    assert list(pols.keys()) == ["R1", "R2", "R3", "R4", "R5", "R6"]
    assert pols["R1"].first_stage == (0, 1) and pols["R1"].reviewer == 2
    assert pols["R4"].first_stage == (0, 1, 2) and pols["R4"].reviewer == 3
    assert pols["R6"].allow_set == frozenset({(0, 0, 0)})
    assert pols["R6"].refer_set == frozenset({(0, 1, 0)})
    assert len(pols["R6"].block_set) == 6
