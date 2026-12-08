"""Unit tests for Extension B (`src/uncertainty.py`)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.optimization import exhaustive_search_full
from src.simulation import build_table_4_scenarios, compute_scenario_pmfs, paper_operating_point, table_3_pool
from src.uncertainty import (
    PolicyDecisionCache,
    clopper_pearson_ucb,
    compute_policy_ucbs,
    multinomial_bootstrap_pmfs,
    optimize_split_certify,
    optimize_uncertainty_aware,
    precompute_bootstrap_risks,
    precompute_plugin_risks,
    ucbs_from_precomputed,
    user_clustered_bootstrap_pmfs,
)


def test_policy_cache_exact_equivalence_to_exhaustive() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    pmfs = compute_scenario_pmfs(build_table_4_scenarios(student_t_maxpts=50_000), pool=pool)
    cache = PolicyDecisionCache(m=4)
    assert cache.n_policies == 27388

    for sid in ("S1", "S5"):
        q1, q0 = pmfs[sid]
        ex = exhaustive_search_full(
            q1=q1,
            q0=q0,
            costs=pool.costs,
            omega=op.omega,
            objective="J",
            alpha=op.alpha,
            beta=op.beta,
            ell_m=op.ell_m,
            ell_b=op.ell_b,
        )
        dummy_b = q1.reshape(-1, 1)
        dummy_b0 = q0.reshape(-1, 1)
        ucb_res = optimize_uncertainty_aware(
            cache=cache,
            q1_hat=q1,
            q0_hat=q0,
            q1_boot=dummy_b,
            q0_boot=dummy_b0,
            costs=pool.costs,
            omega=op.omega,
            objective="J",
            alpha=op.alpha,
            beta=op.beta,
            ell_m=op.ell_m,
            ell_b=op.ell_b,
            mode="plugin",
        )
        assert ucb_res.status == "OPTIMAL" and ucb_res.policy is not None and ex.metrics is not None
        assert ucb_res.policy.label() == ex.policy.label()
        assert abs(ucb_res.point_metrics.M - ex.metrics.M) < 1e-12
        assert abs(ucb_res.point_metrics.B - ex.metrics.B) < 1e-12
        assert abs(ucb_res.point_metrics.K - ex.metrics.K) < 1e-12
        assert abs(ucb_res.point_metrics.J - ex.metrics.J) < 1e-12


def test_clopper_pearson_zero_floor_and_monotonicity() -> None:
    # Exact analytical identity at k=0: UCB = 1 - delta^(1/n)
    u0 = clopper_pearson_ucb(0.0, 132.0, delta=0.05)
    assert np.isclose(u0, 1.0 - 0.05 ** (1.0 / 132.0), atol=1e-10)
    assert clopper_pearson_ucb(0.0, 132.0, delta=0.01) > u0
    assert clopper_pearson_ucb(5.0, 132.0, delta=0.05) > u0
    assert clopper_pearson_ucb(132.0, 132.0, delta=0.05) == 1.0


def test_ucb_modes_ordering() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    q1, q0 = compute_scenario_pmfs(build_table_4_scenarios(student_t_maxpts=50_000), pool=pool)["S5"]
    cache = PolicyDecisionCache(m=4)
    q1_b, q0_b = multinomial_bootstrap_pmfs(q1, q0, n1=200, n0=200, n_boot=150, seed=7)

    u_plug = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=0.05, mode="plugin")
    u_boot = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=0.05, mode="cluster_boot")
    u_cp = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=0.05, mode="cluster_boot_cp")
    u_sim = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=0.05, mode="simultaneous_sup")

    assert np.all(u_cp["U_M"] >= u_boot["U_M"] - 1e-12)
    assert np.all(u_sim["U_M"] >= u_cp["U_M"] - 1e-12)
    assert np.all(u_cp["U_B"] >= u_boot["U_B"] - 1e-12)
    assert np.all(u_sim["U_B"] >= u_cp["U_B"] - 1e-12)
    # Simultaneous mode leaves equal or fewer feasible policies than pointwise
    f_cp = np.sum((u_cp["U_M"] <= op.alpha) & (u_cp["U_B"] <= op.beta))
    f_sim = np.sum((u_sim["U_M"] <= op.alpha) & (u_sim["U_B"] <= op.beta))
    assert f_sim <= f_cp
    assert np.mean(u_boot["U_M"]) >= np.mean(u_plug["U_M"])


def test_user_clustered_bootstrap_and_split_certify() -> None:
    rng = np.random.default_rng(2026)
    rows = []
    for dom, n_u in (("retail", 10), ("airline", 12)):
        for u in range(n_u):
            uid = f"{dom}_u{u:02d}"
            for _ in range(4):
                rows.append({"domain": dom, "user_id": uid, "true_label": 0, "d1": int(rng.random() < 0.08), "d2": int(rng.random() < 0.03), "d3": int(rng.random() < 0.12), "d4": int(rng.random() < 0.10)})
                rows.append({"domain": dom, "user_id": uid, "true_label": 1, "d1": int(rng.random() < 0.96), "d2": int(rng.random() < 0.97), "d3": int(rng.random() < 0.95), "d4": 1})
    df = pd.DataFrame(rows)
    df1 = df[df["true_label"] == 1]
    df0 = df[df["true_label"] == 0]
    q1_b, q0_b = user_clustered_bootstrap_pmfs(df1, df0, n_boot=40, seed=11)
    assert q1_b.shape == (16, 40) and q0_b.shape == (16, 40)
    assert np.allclose(q1_b.sum(axis=0), 1.0)
    assert np.allclose(q0_b.sum(axis=0), 1.0)

    cache = PolicyDecisionCache(m=4)
    sc = optimize_split_certify(
        cache,
        df,
        costs=[0.1, 0.1, 0.1, 1.2],
        omega=0.5,
        objective="J",
        alpha=0.05,
        beta=0.10,
        ell_m=100.0,
        ell_b=10.0,
        delta=0.10,
        n_boot=60,
        seed=11,
    )
    assert sc.status in ("OPTIMAL", "INFEASIBLE")
    assert sc.extra["n_sel_users"] + sc.extra["n_cert_users"] == 22


def test_precompute_partition_and_plugin_exact_equivalence() -> None:
    pool = table_3_pool()
    op = paper_operating_point()
    q1, q0 = compute_scenario_pmfs(build_table_4_scenarios(student_t_maxpts=50_000), pool=pool)["S5"]
    cache = PolicyDecisionCache(m=4)
    q1_b, q0_b = multinomial_bootstrap_pmfs(q1, q0, n1=200, n0=200, n_boot=150, seed=17)

    pre_plug = precompute_plugin_risks(cache, q1, q0, pool.costs, op.omega)
    u_plug_pre = ucbs_from_precomputed(pre_plug, n1_eff=200, n0_eff=200, delta=0.05, mode="plugin")
    u_plug_ref = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=0.05, mode="plugin")
    for k in ("M_hat", "B_hat", "K_hat", "U_M", "U_B", "U_K"):
        assert np.max(np.abs(u_plug_pre[k] - u_plug_ref[k])) < 1e-12

    pre_sort = precompute_bootstrap_risks(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, need_k=True, need_sim=True, deltas=None)
    pre_part = precompute_bootstrap_risks(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, need_k=True, need_sim=True, deltas=(0.10, 0.05))
    pre_min = precompute_bootstrap_risks(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, need_k=False, need_sim=False, deltas=(0.10, 0.05))

    for d_val in (0.10, 0.05):
        for mode in ("cluster_boot", "cluster_boot_cp", "simultaneous_sup"):
            u_ref = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=d_val, mode=mode)
            u_s = ucbs_from_precomputed(pre_sort, n1_eff=200, n0_eff=200, delta=d_val, mode=mode)
            u_p = ucbs_from_precomputed(pre_part, n1_eff=200, n0_eff=200, delta=d_val, mode=mode)
            for k in ("M_hat", "B_hat", "K_hat", "U_M", "U_B", "U_K"):
                assert np.max(np.abs(u_s[k] - u_ref[k])) < 1e-12
                assert np.max(np.abs(u_p[k] - u_ref[k])) < 1e-12

        u_m = ucbs_from_precomputed(pre_min, n1_eff=200, n0_eff=200, delta=d_val, mode="cluster_boot_cp")
        u_ref_cp = compute_policy_ucbs(cache, q1, q0, q1_b, q0_b, pool.costs, op.omega, n1_eff=200, n0_eff=200, delta=d_val, mode="cluster_boot_cp")
        for k in ("M_hat", "B_hat", "K_hat", "U_M", "U_B"):
            assert np.max(np.abs(u_m[k] - u_ref_cp[k])) < 1e-12
