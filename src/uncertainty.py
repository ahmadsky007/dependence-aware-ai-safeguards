"""Uncertainty-aware policy optimization via user-clustered bootstrap & Clopper-Pearson UCBs.

Implements Extension B (Research Question RQ5) for Li, Xu, & Zhao (2026):
  - Vectorized 27,388-policy decision/cost cache (PolicyDecisionCache)
  - Domain-stratified user-clustered bootstrap & multinomial bootstrap resamplers
  - Pointwise bootstrap UCB, zero-count-safe Clopper-Pearson-floored bootstrap UCB,
    simultaneous max-t (Westfall-Young) UCB across all 27,388 policies, and
    two-stage user-split selection + alpha-spending certification.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import floor, ceil, inf
from typing import Sequence

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist

from src.estimation import counts_from_binary_matrix, empirical_pattern_pmf, shrinkage_pattern_pmf, independence_prior_pmf
from src.metrics import MetricResult
from src.optimization import _routing_code_matrices
from src.patterns import generate_patterns, validate_pattern_pmf
from src.policies import (
    LayeredPolicy,
    PolicyType,
    SelectiveVerificationPolicy,
    enumerate_layered_policies,
    enumerate_selective_pairs,
)


@dataclass(frozen=True)
class UCBOptimizationResult:
    """Result container for uncertainty-aware optimization across all 27,388 policies."""

    status: str  # "OPTIMAL" or "INFEASIBLE"
    mode: str
    delta: float
    policy: PolicyType | None
    point_metrics: MetricResult | None
    ucb_M: float | None
    ucb_B: float | None
    ucb_K: float | None
    feasible_count: int
    total_evaluated: int
    extra: dict[str, float | int | str]


class PolicyDecisionCache:
    """Precomputed vectorized decision and invocation matrices over P = P_L union P_R.

    For m = 4 safeguards, precomputes exact binary tensors:
      - G: shape (27388, 16), G[p, d] = 1 iff policy p blocks pattern d
      - A: shape (27388, 16), A = 1 - G (allow indicator)
      - invoked: shape (27388, 16, 4), invoked[p, d, j] = 1 iff safeguard j runs on (p, d)
    """

    def __init__(self, m: int = 4) -> None:
        if m < 2:
            raise ValueError(f"Expected m >= 2 safeguards, got {m}.")
        self.dim = int(m)
        n_pat = 1 << m
        pats = np.array(generate_patterns(m), dtype=int)  # (2^m, m)

        g_blocks: list[np.ndarray] = []
        inv_blocks: list[np.ndarray] = []
        specs: list[tuple] = []

        # 1. Layered policies P_L (64 for m=4)
        layered = enumerate_layered_policies(m)
        g_lay = np.zeros((len(layered), n_pat), dtype=float)
        inv_lay = np.zeros((len(layered), n_pat, m), dtype=float)
        for p_idx, pol in enumerate(layered):
            dec_t, inv_t = pol.decision_and_invocation_tensors(m)
            g_lay[p_idx, :] = dec_t.reshape(-1)
            inv_lay[p_idx, :, :] = np.moveaxis(inv_t, 0, -1).reshape(n_pat, m)
            specs.append(("L", pol))
        g_blocks.append(g_lay)
        inv_blocks.append(inv_lay)

        # 2. Selective verification policies P_R (27,324 for m=4)
        for raw_f, reviewer in enumerate_selective_pairs(m):
            f_sorted = tuple(sorted(int(j) for j in raw_f))
            f_len = len(f_sorted)
            w_bits = pats[:, list(f_sorted)]  # (2^m, f_len)
            weights = 1 << np.arange(f_len - 1, -1, -1, dtype=int)
            idx_w = w_bits @ weights  # (2^m,)

            x_a, x_b, x_q = _routing_code_matrices(f_len)
            n_rules = x_a.shape[0]
            is_b = x_b[:, idx_w]
            is_q = x_q[:, idx_w]
            d_h = pats[:, reviewer].astype(float)[None, :]

            g_pair = is_b + is_q * d_h
            inv_pair = np.zeros((n_rules, n_pat, m), dtype=float)
            for j in f_sorted:
                inv_pair[:, :, j] = 1.0
            inv_pair[:, :, reviewer] = is_q

            g_blocks.append(g_pair)
            inv_blocks.append(inv_pair)
            for rule_idx in range(n_rules):
                specs.append(("S", f_sorted, int(reviewer), rule_idx))

        self.G = np.vstack(g_blocks)
        self.A = 1.0 - self.G
        self.invoked = np.concatenate(inv_blocks, axis=0)
        self._specs = specs
        self.n_policies = self.G.shape[0]

    def build_policy(self, index: int) -> PolicyType:
        """Instantiate the concrete LayeredPolicy or SelectiveVerificationPolicy for row `index`."""
        spec = self._specs[int(index)]
        if spec[0] == "L":
            return spec[1]
        _, f_sorted, reviewer, rule_idx = spec
        f_len = len(f_sorted)
        x_a, x_b, x_q = _routing_code_matrices(f_len)
        pats_f = generate_patterns(f_len)
        block_set = [pats_f[i] for i in range(len(pats_f)) if x_b[rule_idx, i] > 0.5]
        refer_set = [pats_f[i] for i in range(len(pats_f)) if x_q[rule_idx, i] > 0.5]
        return SelectiveVerificationPolicy.from_block_and_refer(
            first_stage=f_sorted,
            reviewer=reviewer,
            block_set=block_set,
            refer_set=refer_set,
        )

    def cost_matrix(self, costs: Sequence[float] | np.ndarray) -> np.ndarray:
        """Return exact per-(policy, pattern) screening cost matrix of shape (N_policies, 2^m)."""
        c_arr = np.asarray(costs, dtype=float)
        if c_arr.shape != (self.dim,):
            raise ValueError(f"Expected costs shape ({self.dim},), got {c_arr.shape}.")
        return self.invoked @ c_arr


@lru_cache(maxsize=64)
def _cp_lookup_table(n_eff: float, delta: float, n_grid: int = 2001) -> tuple[np.ndarray, np.ndarray]:
    """Precompute exact one-sided (1 - delta) Beta quantile lookup table over k in [0, n_eff]."""
    grid = np.linspace(0.0, float(n_eff), int(n_grid))
    cp_vals = beta_dist.ppf(1.0 - float(delta), grid + 1.0, np.maximum(float(n_eff) - grid, 1e-12))
    cp_vals[-1] = 1.0
    return grid, np.clip(cp_vals, 0.0, 1.0)


def clopper_pearson_ucb(
    k_errors: np.ndarray | float,
    n_eff: float,
    delta: float,
) -> np.ndarray | float:
    """Exact one-sided (1 - delta) Clopper-Pearson Beta quantile upper confidence bound."""
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must lie strictly in (0, 1), got {delta}.")
    if n_eff <= 0.0:
        raise ValueError(f"n_eff must be > 0, got {n_eff}.")

    scalar = np.ndim(k_errors) == 0
    k_arr = np.atleast_1d(np.asarray(k_errors, dtype=float))
    k_clip = np.clip(k_arr, 0.0, float(n_eff))
    at_top = k_clip >= (float(n_eff) - 1e-12)
    if k_clip.size <= 256:
        b_vals = beta_dist.ppf(1.0 - float(delta), k_clip + 1.0, np.maximum(float(n_eff) - k_clip, 1e-12))
    else:
        grid, cp_vals = _cp_lookup_table(round(float(n_eff), 6), round(float(delta), 8))
        b_vals = np.interp(k_clip, grid, cp_vals)
    out = np.where(at_top, 1.0, np.clip(b_vals, 0.0, 1.0))
    return float(out[0]) if scalar else out


def _bootstrap_pmf_from_counts(
    counts: np.ndarray,
    estimator: str = "empirical",
    alpha_dir: float = 0.0,
    eb_strength: float = 0.0,
) -> np.ndarray:
    if estimator == "empirical":
        return empirical_pattern_pmf(counts).reshape(-1)
    if estimator == "dirichlet":
        return dirichlet_pattern_pmf(counts, alpha=alpha_dir).reshape(-1)
    if estimator == "eb_indep":
        return shrinkage_pattern_pmf(
            counts,
            independence_prior_pmf(counts, marginal_eps=0.5),
            strength=eb_strength,
        ).reshape(-1)
    raise ValueError(f"Unknown bootstrap PMF estimator: {estimator!r}.")


def user_clustered_bootstrap_pmfs(
    df_y1: pd.DataFrame,
    df_y0: pd.DataFrame,
    *,
    n_boot: int = 500,
    estimator: str = "empirical",
    alpha_dir: float = 0.0,
    eb_strength: float = 0.0,
    stratify_domain: bool = True,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (Q1_boot, Q0_boot) of shape (16, n_boot) via domain-stratified user resampling.

    Because paired (Y=0, Y=1) actions belong to the same user_id cluster, resamples
    each replicate by drawing users with replacement within domain strata and taking
    both Y=1 and Y=0 realizations for those sampled users simultaneously.
    """
    m = 4
    cols = ["d1", "d2", "d3", "d4"]
    n_pat = 1 << m
    rng = np.random.default_rng(seed)

    def _cluster_index(df: pd.DataFrame) -> dict[str, tuple[list[str], list[np.ndarray]]]:
        by_stratum: dict[str, tuple[list[str], list[np.ndarray]]] = {}
        weights = 1 << np.arange(m - 1, -1, -1, dtype=int)
        if stratify_domain and "domain" in df.columns:
            groups = df.groupby("domain", sort=True)
        else:
            groups = [("all", df)]
        for str_name, sub_df in groups:
            u_names: list[str] = []
            u_hists: list[np.ndarray] = []
            for uid, u_df in sub_df.groupby("user_id", sort=True):
                mat = u_df[cols].to_numpy(dtype=int)
                flat = mat @ weights
                u_names.append(str(uid))
                u_hists.append(np.bincount(flat, minlength=n_pat).astype(float))
            by_stratum[str(str_name)] = (u_names, u_hists)
        return by_stratum

    # Build aligned user clusters across Y=1 and Y=0 when user IDs match
    map_1 = _cluster_index(df_y1)
    map_0 = _cluster_index(df_y0)

    q1_boot = np.zeros((n_pat, n_boot), dtype=float)
    q0_boot = np.zeros((n_pat, n_boot), dtype=float)

    for b in range(n_boot):
        c1_flat = np.zeros(n_pat, dtype=float)
        c0_flat = np.zeros(n_pat, dtype=float)
        for str_name in map_1:
            u1_names, u1_hists = map_1[str_name]
            u0_names, u0_hists = map_0[str_name]
            n_u = len(u1_names)
            draw_idx = rng.integers(0, n_u, size=n_u)
            if u1_names == u0_names:
                h1_mat = np.asarray(u1_hists, dtype=float)
                h0_mat = np.asarray(u0_hists, dtype=float)
                c1_flat += h1_mat[draw_idx].sum(axis=0)
                c0_flat += h0_mat[draw_idx].sum(axis=0)
            else:
                draw0 = rng.integers(0, len(u0_names), size=len(u0_names))
                c1_flat += np.asarray(u1_hists, dtype=float)[draw_idx].sum(axis=0)
                c0_flat += np.asarray(u0_hists, dtype=float)[draw0].sum(axis=0)

        q1_boot[:, b] = _bootstrap_pmf_from_counts(c1_flat.reshape((2,) * m), estimator, alpha_dir, eb_strength)
        q0_boot[:, b] = _bootstrap_pmf_from_counts(c0_flat.reshape((2,) * m), estimator, alpha_dir, eb_strength)

    return q1_boot, q0_boot


def multinomial_bootstrap_pmfs(
    q1_hat: np.ndarray,
    q0_hat: np.ndarray,
    n1: int,
    n0: int,
    *,
    n_boot: int = 500,
    estimator: str = "empirical",
    alpha_dir: float = 0.0,
    eb_strength: float = 0.0,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate (Q1_boot, Q0_boot) of shape (16, n_boot) via i.i.d. multinomial draws."""
    p1 = validate_pattern_pmf(q1_hat).reshape(-1)
    p0 = validate_pattern_pmf(q0_hat).reshape(-1)
    n_pat = p1.size
    shape_m = (2,) * int(round(np.log2(n_pat)))
    rng = np.random.default_rng(seed)

    c1_draws = rng.multinomial(int(n1), p1, size=n_boot)
    c0_draws = rng.multinomial(int(n0), p0, size=n_boot)
    q1_boot = np.zeros((n_pat, n_boot), dtype=float)
    q0_boot = np.zeros((n_pat, n_boot), dtype=float)
    for b in range(n_boot):
        q1_boot[:, b] = _bootstrap_pmf_from_counts(c1_draws[b].reshape(shape_m), estimator, alpha_dir, eb_strength)
        q0_boot[:, b] = _bootstrap_pmf_from_counts(c0_draws[b].reshape(shape_m), estimator, alpha_dir, eb_strength)
    return q1_boot, q0_boot


def compute_policy_ucbs(
    cache: PolicyDecisionCache,
    q1_hat: np.ndarray,
    q0_hat: np.ndarray,
    q1_boot: np.ndarray,
    q0_boot: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    *,
    n1_eff: float,
    n0_eff: float,
    delta: float = 0.05,
    mode: str = "cluster_boot_cp",
) -> dict[str, np.ndarray]:
    """Vectorized evaluation of point metrics and upper confidence bounds for all policies."""
    q1_vec = validate_pattern_pmf(q1_hat).reshape(-1)
    q0_vec = validate_pattern_pmf(q0_hat).reshape(-1)
    c_mat = cache.cost_matrix(costs)  # (N_pol, 16)

    m_hat = cache.A @ q1_vec
    b_hat = cache.G @ q0_vec
    k_hat = c_mat @ (omega * q1_vec + (1.0 - omega) * q0_vec)

    if mode == "plugin":
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": m_hat, "U_B": b_hat, "U_K": k_hat}

    m_boot = cache.A @ q1_boot  # (N_pol, B)
    b_boot = cache.G @ q0_boot
    k_boot = c_mat @ (omega * q1_boot + (1.0 - omega) * q0_boot)

    q_level = 1.0 - float(delta)
    u_m_boot = np.quantile(m_boot, q_level, axis=1)
    u_b_boot = np.quantile(b_boot, q_level, axis=1)
    u_k_boot = np.quantile(k_boot, q_level, axis=1)

    if mode == "cluster_boot":
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": u_m_boot, "U_B": u_b_boot, "U_K": u_k_boot}

    cp_m = clopper_pearson_ucb(m_hat * float(n1_eff), float(n1_eff), delta)
    cp_b = clopper_pearson_ucb(b_hat * float(n0_eff), float(n0_eff), delta)

    if mode == "cluster_boot_cp":
        u_m = np.maximum(u_m_boot, cp_m)
        u_b = np.maximum(u_b_boot, cp_b)
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": u_m, "U_B": u_b, "U_K": u_k_boot}

    if mode == "simultaneous_sup":
        # Max-t standardized simultaneous confidence band across all N_pol policies
        eps_sd = 0.005
        sd_m = np.std(m_boot, axis=1) + eps_sd
        sd_b = np.std(b_boot, axis=1) + eps_sd
        sup_t_m = np.max((m_boot - m_hat[:, None]) / sd_m[:, None], axis=0)
        sup_t_b = np.max((b_boot - b_hat[:, None]) / sd_b[:, None], axis=0)
        c_sim_m = float(np.quantile(sup_t_m, q_level))
        c_sim_b = float(np.quantile(sup_t_b, q_level))
        u_m_sim = np.clip(np.maximum(np.maximum(u_m_boot, m_hat + c_sim_m * sd_m), cp_m), 0.0, 1.0)
        u_b_sim = np.clip(np.maximum(np.maximum(u_b_boot, b_hat + c_sim_b * sd_b), cp_b), 0.0, 1.0)
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": u_m_sim, "U_B": u_b_sim, "U_K": u_k_boot}

    raise ValueError(f"Unsupported UCB mode: {mode!r}.")


def _select_from_ucb_arrays(
    cache: PolicyDecisionCache,
    ucbs: dict[str, np.ndarray],
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str,
    alpha: float | None,
    beta: float,
    budget: float | None,
    ell_m: float,
    ell_b: float,
    delta: float,
    mode: str,
    tol: float = 1e-9,
    candidate_mask: np.ndarray | None = None,
    extra: dict[str, float | int | str] | None = None,
) -> UCBOptimizationResult:
    """Minimize point J (O=J) or U_M (O=M) over policies passing UCB feasibility."""
    m_hat, b_hat, k_hat = ucbs["M_hat"], ucbs["B_hat"], ucbs["K_hat"]
    u_m, u_b, u_k = ucbs["U_M"], ucbs["U_B"], ucbs["U_K"]

    obj = objective.strip().upper()
    if obj == "J":
        assert alpha is not None
        feas = (u_m <= alpha + tol) & (u_b <= beta + tol)
        obj_vec = k_hat + omega * ell_m * m_hat + (1.0 - omega) * ell_b * b_hat
    else:
        assert budget is not None
        feas = (u_k <= budget + tol) & (u_b <= beta + tol)
        obj_vec = u_m

    if candidate_mask is not None:
        feas = feas & candidate_mask

    feas_idx = np.flatnonzero(feas)
    if feas_idx.size == 0:
        return UCBOptimizationResult(
            status="INFEASIBLE",
            mode=mode,
            delta=float(delta),
            policy=None,
            point_metrics=None,
            ucb_M=None,
            ucb_B=None,
            ucb_K=None,
            feasible_count=0,
            total_evaluated=cache.n_policies,
            extra=extra or {},
        )

    best_val = float(np.min(obj_vec[feas_idx]))
    tied = feas_idx[obj_vec[feas_idx] <= best_val + 1e-12]
    win_idx = int(tied[np.argmin(k_hat[tied])])
    pol = cache.build_policy(win_idx)
    j_val = float(k_hat[win_idx] + omega * ell_m * m_hat[win_idx] + (1.0 - omega) * ell_b * b_hat[win_idx])
    pt_met = MetricResult(M=float(m_hat[win_idx]), B=float(b_hat[win_idx]), K=float(k_hat[win_idx]), J=j_val)
    return UCBOptimizationResult(
        status="OPTIMAL",
        mode=mode,
        delta=float(delta),
        policy=pol,
        point_metrics=pt_met,
        ucb_M=float(u_m[win_idx]),
        ucb_B=float(u_b[win_idx]),
        ucb_K=float(u_k[win_idx]),
        feasible_count=int(feas_idx.size),
        total_evaluated=cache.n_policies,
        extra=extra or {},
    )


def optimize_uncertainty_aware(
    cache: PolicyDecisionCache,
    q1_hat: np.ndarray,
    q0_hat: np.ndarray,
    q1_boot: np.ndarray,
    q0_boot: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    *,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    n1_eff: float = 132.0,
    n0_eff: float = 132.0,
    delta: float = 0.05,
    mode: str = "cluster_boot_cp",
    tol: float = 1e-9,
) -> UCBOptimizationResult:
    """Global optimization across all 27,388 policies under uncertainty-aware UCB constraints."""
    ucbs = compute_policy_ucbs(
        cache=cache,
        q1_hat=q1_hat,
        q0_hat=q0_hat,
        q1_boot=q1_boot,
        q0_boot=q0_boot,
        costs=costs,
        omega=omega,
        n1_eff=n1_eff,
        n0_eff=n0_eff,
        delta=delta,
        mode=mode,
    )
    return _select_from_ucb_arrays(
        cache=cache,
        ucbs=ucbs,
        costs=costs,
        omega=omega,
        objective=objective,
        alpha=alpha,
        beta=beta,
        budget=budget,
        ell_m=ell_m,
        ell_b=ell_b,
        delta=delta,
        mode=mode,
        tol=tol,
    )


def precompute_plugin_risks(
    cache: PolicyDecisionCache,
    q1_hat: np.ndarray,
    q0_hat: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
) -> dict[str, np.ndarray]:
    """Compute only point risk arrays for plug-in optimization (zero bootstrap overhead)."""
    q1_vec = validate_pattern_pmf(q1_hat).reshape(-1)
    q0_vec = validate_pattern_pmf(q0_hat).reshape(-1)
    c_mat = cache.cost_matrix(costs)
    return {
        "M_hat": cache.A @ q1_vec,
        "B_hat": cache.G @ q0_vec,
        "K_hat": c_mat @ (omega * q1_vec + (1.0 - omega) * q0_vec),
    }


def _partition_quantiles_by_delta(
    arr: np.ndarray,
    deltas: Sequence[float],
) -> dict[float, np.ndarray]:
    """Compute exact linear-interpolated (1 - delta) row quantiles via a single np.partition."""
    n = arr.shape[-1]
    specs: list[tuple[float, int, int, float]] = []
    kth_set: set[int] = set()
    for d in deltas:
        d_key = round(float(d), 8)
        q_level = 1.0 - float(d)
        pos = q_level * (n - 1)
        lo = int(floor(pos))
        hi = min(int(ceil(pos)), n - 1)
        w = pos - lo
        specs.append((d_key, lo, hi, w))
        kth_set.add(lo)
        kth_set.add(hi)

    if not kth_set:
        return {}
    part = np.partition(arr, kth=sorted(kth_set), axis=1)
    out: dict[float, np.ndarray] = {}
    for d_key, lo, hi, w in specs:
        if lo == hi:
            out[d_key] = part[:, lo].copy()
        else:
            out[d_key] = (1.0 - w) * part[:, lo] + w * part[:, hi]
    return out


def precompute_bootstrap_risks(
    cache: PolicyDecisionCache,
    q1_hat: np.ndarray,
    q0_hat: np.ndarray,
    q1_boot: np.ndarray,
    q0_boot: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    eps_sd: float = 0.005,
    *,
    need_k: bool = True,
    need_sim: bool = True,
    deltas: Sequence[float] | None = None,
) -> dict[str, np.ndarray | dict[float, np.ndarray]]:
    """Compute point & bootstrap risk matrices ONCE per (q_boot) so any (mode, delta) is cheap."""
    q1_vec = validate_pattern_pmf(q1_hat).reshape(-1)
    q0_vec = validate_pattern_pmf(q0_hat).reshape(-1)
    c_mat = cache.cost_matrix(costs)
    m_hat = cache.A @ q1_vec
    b_hat = cache.G @ q0_vec
    k_hat = c_mat @ (omega * q1_vec + (1.0 - omega) * q0_vec)
    m_boot = cache.A @ q1_boot
    b_boot = cache.G @ q0_boot

    out: dict[str, np.ndarray | dict[float, np.ndarray]] = {
        "M_hat": m_hat,
        "B_hat": b_hat,
        "K_hat": k_hat,
    }

    if need_sim:
        sd_m = np.std(m_boot, axis=1) + eps_sd
        sd_b = np.std(b_boot, axis=1) + eps_sd
        sup_t_m = np.max((m_boot - m_hat[:, None]) / sd_m[:, None], axis=0)
        sup_t_b = np.max((b_boot - b_hat[:, None]) / sd_b[:, None], axis=0)
        out["sd_M"] = sd_m
        out["sd_B"] = sd_b
        out["sup_t_M_sorted"] = np.sort(sup_t_m)
        out["sup_t_B_sorted"] = np.sort(sup_t_b)

    if deltas is not None:
        out["U_M_boot_by_delta"] = _partition_quantiles_by_delta(m_boot, deltas)
        out["U_B_boot_by_delta"] = _partition_quantiles_by_delta(b_boot, deltas)
        if need_k:
            k_boot = c_mat @ (omega * q1_boot + (1.0 - omega) * q0_boot)
            out["U_K_boot_by_delta"] = _partition_quantiles_by_delta(k_boot, deltas)
    else:
        out["M_boot_sorted"] = np.sort(m_boot, axis=1)
        out["B_boot_sorted"] = np.sort(b_boot, axis=1)
        if need_k:
            k_boot = c_mat @ (omega * q1_boot + (1.0 - omega) * q0_boot)
            out["K_boot_sorted"] = np.sort(k_boot, axis=1)

    return out


def _sorted_quantile(sorted_arr: np.ndarray, q_level: float) -> np.ndarray | float:
    """Exact O(1) linear-interpolated quantile along last axis of a pre-sorted array."""
    n = sorted_arr.shape[-1]
    pos = float(q_level) * (n - 1)
    lo = int(floor(pos))
    hi = min(int(ceil(pos)), n - 1)
    w = pos - lo
    if lo == hi:
        return sorted_arr[..., lo]
    return (1.0 - w) * sorted_arr[..., lo] + w * sorted_arr[..., hi]


def ucbs_from_precomputed(
    precomp: dict[str, np.ndarray | dict[float, np.ndarray]],
    *,
    n1_eff: float,
    n0_eff: float,
    delta: float,
    mode: str,
) -> dict[str, np.ndarray]:
    """Derive UCB arrays for a given (mode, delta) from precomputed bootstrap risks."""
    m_hat = precomp["M_hat"]  # type: ignore[assignment]
    b_hat = precomp["B_hat"]  # type: ignore[assignment]
    k_hat = precomp["K_hat"]  # type: ignore[assignment]
    if mode == "plugin":
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": m_hat, "U_B": b_hat, "U_K": k_hat}

    q_level = 1.0 - float(delta)
    d_key = round(float(delta), 8)

    u_m_dict = precomp.get("U_M_boot_by_delta")
    if isinstance(u_m_dict, dict) and d_key in u_m_dict:
        u_m_boot = u_m_dict[d_key]
    elif "M_boot_sorted" in precomp:
        u_m_boot = _sorted_quantile(precomp["M_boot_sorted"], q_level)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Precomputed risks missing M bootstrap quantiles for delta={delta}.")

    u_b_dict = precomp.get("U_B_boot_by_delta")
    if isinstance(u_b_dict, dict) and d_key in u_b_dict:
        u_b_boot = u_b_dict[d_key]
    elif "B_boot_sorted" in precomp:
        u_b_boot = _sorted_quantile(precomp["B_boot_sorted"], q_level)  # type: ignore[arg-type]
    else:
        raise ValueError(f"Precomputed risks missing B bootstrap quantiles for delta={delta}.")

    u_k_dict = precomp.get("U_K_boot_by_delta")
    if isinstance(u_k_dict, dict) and d_key in u_k_dict:
        u_k_boot = u_k_dict[d_key]
    elif "K_boot_sorted" in precomp:
        u_k_boot = _sorted_quantile(precomp["K_boot_sorted"], q_level)  # type: ignore[arg-type]
    else:
        u_k_boot = k_hat

    if mode == "cluster_boot":
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": u_m_boot, "U_B": u_b_boot, "U_K": u_k_boot}

    cp_m = clopper_pearson_ucb(m_hat * float(n1_eff), float(n1_eff), delta)
    cp_b = clopper_pearson_ucb(b_hat * float(n0_eff), float(n0_eff), delta)
    if mode == "cluster_boot_cp":
        return {
            "M_hat": m_hat,
            "B_hat": b_hat,
            "K_hat": k_hat,
            "U_M": np.maximum(u_m_boot, cp_m),
            "U_B": np.maximum(u_b_boot, cp_b),
            "U_K": u_k_boot,
        }
    if mode == "simultaneous_sup":
        if "sup_t_M_sorted" not in precomp or "sup_t_B_sorted" not in precomp:
            raise ValueError("simultaneous_sup requires precompute_bootstrap_risks(..., need_sim=True).")
        c_m = float(_sorted_quantile(precomp["sup_t_M_sorted"], q_level))  # type: ignore[arg-type]
        c_b = float(_sorted_quantile(precomp["sup_t_B_sorted"], q_level))  # type: ignore[arg-type]
        u_m = np.clip(np.maximum(np.maximum(u_m_boot, m_hat + c_m * precomp["sd_M"]), cp_m), 0.0, 1.0)  # type: ignore[operator]
        u_b = np.clip(np.maximum(np.maximum(u_b_boot, b_hat + c_b * precomp["sd_B"]), cp_b), 0.0, 1.0)  # type: ignore[operator]
        return {"M_hat": m_hat, "B_hat": b_hat, "K_hat": k_hat, "U_M": u_m, "U_B": u_b, "U_K": u_k_boot}
    raise ValueError(f"Unsupported UCB mode: {mode!r}.")


def optimize_from_precomputed_risks(
    cache: PolicyDecisionCache,
    precomp: dict[str, np.ndarray],
    costs: Sequence[float] | np.ndarray,
    omega: float,
    *,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    n1_eff: float = 132.0,
    n0_eff: float = 132.0,
    delta: float = 0.05,
    mode: str = "cluster_boot_cp",
    tol: float = 1e-9,
) -> UCBOptimizationResult:
    """Same as optimize_uncertainty_aware but reuses precomputed bootstrap risk matrices."""
    ucbs = ucbs_from_precomputed(precomp, n1_eff=n1_eff, n0_eff=n0_eff, delta=delta, mode=mode)
    return _select_from_ucb_arrays(
        cache=cache, ucbs=ucbs, costs=costs, omega=omega, objective=objective,
        alpha=alpha, beta=beta, budget=budget, ell_m=ell_m, ell_b=ell_b,
        delta=delta, mode=mode, tol=tol,
    )


def optimize_split_certify(
    cache: PolicyDecisionCache,
    cal_df: pd.DataFrame,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    *,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    delta: float = 0.10,
    top_k: int = 12,
    n_boot: int = 400,
    seed: int = 42,
) -> UCBOptimizationResult:
    """Two-stage user-level sample-splitting & alpha-spending certification.

    1. Splits calibration users 50/50 within domain into Selection (S) and Certification (C).
    2. Ranks top-K candidates on Selection half (by point J on S, favoring M_S <= alpha, B_S <= beta).
    3. Tests candidates sequentially on Certification half using user-clustered bootstrap + CP
       UCBs with geometrically allocated alpha-spending delta_r = delta * 2^(-r) so overall
       post-selection FWER is <= delta without Bonferroni collapse at K=27,388.
    """
    rng = np.random.default_rng(seed)
    sel_users: set[str] = set()
    cert_users: set[str] = set()
    for _, sub in cal_df[["domain", "user_id"]].drop_duplicates().groupby("domain", sort=True):
        uids = rng.permutation(sub["user_id"].to_numpy(dtype=object))
        mid = len(uids) // 2
        sel_users.update(str(u) for u in uids[:mid])
        cert_users.update(str(u) for u in uids[mid:])

    df_sel = cal_df[cal_df["user_id"].isin(sel_users)]
    df_cert = cal_df[cal_df["user_id"].isin(cert_users)]
    assert sel_users.isdisjoint(cert_users)

    cols = ["d1", "d2", "d3", "d4"]
    c1_sel = counts_from_binary_matrix(df_sel[df_sel["true_label"] == 1][cols].to_numpy(dtype=int))
    c0_sel = counts_from_binary_matrix(df_sel[df_sel["true_label"] == 0][cols].to_numpy(dtype=int))
    q1_sel = shrinkage_pattern_pmf(c1_sel, independence_prior_pmf(c1_sel), strength=5.0).reshape(-1)
    q0_sel = shrinkage_pattern_pmf(c0_sel, independence_prior_pmf(c0_sel), strength=5.0).reshape(-1)

    c_mat = cache.cost_matrix(costs)
    m_sel = cache.A @ q1_sel
    b_sel = cache.G @ q0_sel
    k_sel = c_mat @ (omega * q1_sel + (1.0 - omega) * q0_sel)
    obj = objective.strip().upper()
    if obj == "J":
        assert alpha is not None
        j_sel = k_sel + omega * ell_m * m_sel + (1.0 - omega) * ell_b * b_sel
        # Rank Selection-feasible candidates first, then lowest penalized score
        pen = np.where((m_sel <= alpha) & (b_sel <= beta), 0.0, 100.0)
        order_idx = np.argsort(j_sel + pen)[: int(top_k)]
    else:
        assert budget is not None
        pen = np.where((k_sel <= budget) & (b_sel <= beta), 0.0, 100.0)
        order_idx = np.argsort(m_sel + pen)[: int(top_k)]

    df_c1 = df_cert[df_cert["true_label"] == 1]
    df_c0 = df_cert[df_cert["true_label"] == 0]
    n1_c = float(len(df_c1))
    n0_c = float(len(df_c0))
    c1_cert = counts_from_binary_matrix(df_c1[cols].to_numpy(dtype=int))
    c0_cert = counts_from_binary_matrix(df_c0[cols].to_numpy(dtype=int))
    q1_cert = empirical_pattern_pmf(c1_cert).reshape(-1)
    q0_cert = empirical_pattern_pmf(c0_cert).reshape(-1)
    q1_b, q0_b = user_clustered_bootstrap_pmfs(df_c1, df_c0, n_boot=n_boot, estimator="empirical", seed=seed + 1)

    for rank_i, cand_idx in enumerate(order_idx, start=1):
        delta_r = float(delta) * (0.5**rank_i)
        m_c = float(cache.A[cand_idx] @ q1_cert)
        b_c = float(cache.G[cand_idx] @ q0_cert)
        k_c = float(c_mat[cand_idx] @ (omega * q1_cert + (1.0 - omega) * q0_cert))

        m_b_vec = cache.A[cand_idx] @ q1_b
        b_b_vec = cache.G[cand_idx] @ q0_b
        k_b_vec = c_mat[cand_idx] @ (omega * q1_b + (1.0 - omega) * q0_b)

        u_m = max(float(np.quantile(m_b_vec, 1.0 - delta_r)), float(clopper_pearson_ucb(m_c * n1_c, n1_c, delta_r)))
        u_b = max(float(np.quantile(b_b_vec, 1.0 - delta_r)), float(clopper_pearson_ucb(b_c * n0_c, n0_c, delta_r)))
        u_k = float(np.quantile(k_b_vec, 1.0 - delta_r))

        ok = (u_b <= beta + 1e-9) and ((u_m <= float(alpha) + 1e-9) if obj == "J" else (u_k <= float(budget) + 1e-9))
        if ok:
            pol = cache.build_policy(int(cand_idx))
            j_c = k_c + omega * ell_m * m_c + (1.0 - omega) * ell_b * b_c
            return UCBOptimizationResult(
                status="OPTIMAL",
                mode="split_certify",
                delta=float(delta),
                policy=pol,
                point_metrics=MetricResult(M=m_c, B=b_c, K=k_c, J=j_c),
                ucb_M=u_m,
                ucb_B=u_b,
                ucb_K=u_k,
                feasible_count=1,
                total_evaluated=int(top_k),
                extra={"certified_rank": rank_i, "n_sel_users": len(sel_users), "n_cert_users": len(cert_users)},
            )

    return UCBOptimizationResult(
        status="INFEASIBLE",
        mode="split_certify",
        delta=float(delta),
        policy=None,
        point_metrics=None,
        ucb_M=None,
        ucb_B=None,
        ucb_K=None,
        feasible_count=0,
        total_evaluated=int(top_k),
        extra={"n_sel_users": len(sel_users), "n_cert_users": len(cert_users)},
    )
