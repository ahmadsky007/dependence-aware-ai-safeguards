"""Exact exhaustive policy search over layered, baseline, selective, and full spaces.

Provides brute-force enumeration and exact evaluation baselines to cross-check
Algorithm 1 (dynamic programming) and Algorithm 2 (DAPOA BLPs) from
Li, Xu, & Zhao (2026), *Dependence-Aware Risk Assessment and Optimal Design
of AI-Agent Safeguard Systems* (`arXiv:2611.00386v1`, Section 4.1, p. 22):

- `exhaustive_search_layered`: evaluates all 64 ordered layered policies (m = 4)
- `exhaustive_search_baseline`: evaluates all 92 baseline policies (64 layered +
  28 flag-to-review cascades C(F; h))
- `exhaustive_search_selective`: vectorized matrix evaluation over all 27,324
  selective verification routing maps across all 28 (F, h) pairs
- `exhaustive_search_full`: global brute-force search over all 27,388 policies in
  P = P_L union P_R
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import inf
import time
from typing import Sequence

import numpy as np
import pandas as pd

from src.metrics import MetricResult
from src.patterns import all_subset_allow_probs, first_stage_and_reviewer_probs, generate_patterns
from src.policies import (
    LayeredPolicy,
    OptimizationResult,
    PolicyType,
    SelectiveVerificationPolicy,
    _is_better_result,
    _validate_optimization_request,
    enumerate_flag_to_review_policies,
    enumerate_layered_policies,
    enumerate_selective_pairs,
    solve_optimal_selective_for_pair,
)


@lru_cache(maxsize=4)
def _routing_code_matrices(f_len: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build cached 0/1 indicator matrices (X_A, X_B, X_Q) of shape (3^(2^f), 2^f).

    Row r encodes one complete routing partition of {0, 1}^{f_len}, where code 0
    maps to ALLOW (A), 1 to BLOCK (B), and 2 to REVIEW (Q).
    """
    n_pat = 2**f_len
    codes = np.array(list(product((0, 1, 2), repeat=n_pat)), dtype=np.int8)
    x_a = (codes == 0).astype(float)
    x_b = (codes == 1).astype(float)
    x_q = (codes == 2).astype(float)
    return x_a, x_b, x_q


def _select_best_from_candidates(
    candidates: Sequence[PolicyType],
    q1: np.ndarray,
    q0: np.ndarray,
    costs: np.ndarray,
    omega: float,
    obj: str,
    alpha: float | None,
    beta: float,
    budget: float | None,
    ell_m: float,
    ell_b: float,
    tol: float,
) -> tuple[PolicyType | None, MetricResult | None, float, int]:
    """Evaluate a sequence of policy objects and return best feasible candidate."""
    best_pol: PolicyType | None = None
    best_met: MetricResult | None = None
    best_obj = inf
    best_k = inf
    feasible_count = 0

    for pol in candidates:
        met = pol.evaluate_metrics(q1, q0, costs, omega, ell_m, ell_b)
        if met.B > beta + tol:
            continue
        if obj == "J":
            assert alpha is not None
            if met.M > alpha + tol:
                continue
            cand_obj = met.J
        else:
            assert budget is not None
            if met.K > budget + tol:
                continue
            cand_obj = met.M

        feasible_count += 1
        if _is_better_result(cand_obj, met.K, best_obj, best_k):
            best_pol = pol
            best_met = met
            best_obj = cand_obj
            best_k = met.K

    return best_pol, best_met, best_obj, feasible_count


def exhaustive_search_layered(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    admissible_subsets: Sequence[Sequence[int]] | None = None,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Exhaustively evaluate every ordered layered screening policy in P_L [Eqs. (2.9)-(2.10)].

    Evaluates all 64 ordered policies for unrestricted m = 4.
    """
    t0 = time.perf_counter()
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim
    policies = enumerate_layered_policies(m, admissible_subsets=admissible_subsets)
    best_pol, best_met, best_obj, feasible = _select_best_from_candidates(
        policies, q1_arr, q0_arr, cost_arr, omega, obj, alpha, beta, budget, ell_m, ell_b, tol
    )
    elapsed = time.perf_counter() - t0
    details = {
        "evaluated_layered": len(policies),
        "feasible_layered": feasible,
        "elapsed_seconds": elapsed,
    }
    if best_pol is None or best_met is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="layered",
            details=details,
        )
    return OptimizationResult(
        status="OPTIMAL",
        policy=best_pol,
        metrics=best_met,
        objective_value=float(best_obj),
        objective_name=obj,
        policy_class="layered",
        details=details,
    )


def exhaustive_search_baseline(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Exhaustively evaluate all layered rules and flag-to-review cascades C(F; h).

    Evaluates 64 layered + 28 cascades = 92 baseline candidates for m = 4.
    """
    t0 = time.perf_counter()
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim
    candidates: list[PolicyType] = list(enumerate_layered_policies(m))
    if m >= 2:
        candidates.extend(enumerate_flag_to_review_policies(m))

    best_pol, best_met, best_obj, feasible = _select_best_from_candidates(
        candidates, q1_arr, q0_arr, cost_arr, omega, obj, alpha, beta, budget, ell_m, ell_b, tol
    )
    elapsed = time.perf_counter() - t0
    details = {
        "evaluated_total": len(candidates),
        "feasible_total": feasible,
        "elapsed_seconds": elapsed,
    }
    if best_pol is None or best_met is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="baseline",
            details=details,
        )
    return OptimizationResult(
        status="OPTIMAL",
        policy=best_pol,
        metrics=best_met,
        objective_value=float(best_obj),
        objective_name=obj,
        policy_class="baseline",
        details=details,
    )


def exhaustive_search_selective(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    admissible_pairs: Sequence[tuple[Sequence[int], int]] | None = None,
    tol: float = 1e-9,
    max_first_stage_size: int = 3,
) -> OptimizationResult:
    """Vectorized exhaustive search over all 3^{2^{|F|}} selective routing rules per (F, h).

    For m = 4 with unrestricted pairs, evaluates all 27,324 selective policies
    across all 28 (F, h) pairs in milliseconds using precomputed base-3 matrices.
    """
    t0 = time.perf_counter()
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim
    if admissible_pairs is not None:
        pairs = list(admissible_pairs)
    elif m >= 2:
        pairs = enumerate_selective_pairs(m)
    else:
        pairs = []

    evaluated = 0
    feasible_total = 0
    best_pair: tuple[tuple[int, ...], int] | None = None
    best_row_idx = -1
    best_obj = inf
    best_k = inf

    for raw_f, reviewer in pairs:
        f_sorted = tuple(sorted(set(int(j) for j in raw_f)))
        if not f_sorted or len(f_sorted) != len(raw_f):
            raise ValueError(f"First-stage subset must be non-empty distinct indices: {raw_f}.")
        f_len = len(f_sorted)
        if f_len > max_first_stage_size:
            raise ValueError(
                f"|F| = {f_len} exceeds max_first_stage_size = {max_first_stage_size} "
                f"(3^(2^{f_len}) routing maps are intractable for exhaustive search)."
            )

        s1, t1 = first_stage_and_reviewer_probs(q1_arr, f_sorted, reviewer)
        s0, t0_prob = first_stage_and_reviewer_probs(q0_arr, f_sorted, reviewer)
        patterns = generate_patterns(f_len)

        s1_vec = np.array([s1[w] for w in patterns], dtype=float)
        t1_vec = np.array([t1[w] for w in patterns], dtype=float)
        s0_vec = np.array([s0[w] for w in patterns], dtype=float)
        t0_vec = np.array([t0_prob[w] for w in patterns], dtype=float)
        sbar_vec = omega * s1_vec + (1.0 - omega) * s0_vec

        c_f = float(np.sum(cost_arr[list(f_sorted)]))
        c_h = float(cost_arr[reviewer])
        x_a, x_b, x_q = _routing_code_matrices(f_len)
        n_rules = x_a.shape[0]
        evaluated += n_rules

        m_all = x_a @ s1_vec + x_q @ (s1_vec - t1_vec)
        b_all = x_b @ s0_vec + x_q @ t0_vec
        k_all = c_f + c_h * (x_q @ sbar_vec)

        if obj == "J":
            assert alpha is not None
            feas_mask = (m_all <= alpha + tol) & (b_all <= beta + tol)
            obj_all = k_all + omega * ell_m * m_all + (1.0 - omega) * ell_b * b_all
        else:
            assert budget is not None
            feas_mask = (k_all <= budget + tol) & (b_all <= beta + tol)
            obj_all = m_all

        feas_indices = np.flatnonzero(feas_mask)
        feasible_total += int(feas_indices.size)
        if feas_indices.size == 0:
            continue

        min_pair_obj = float(np.min(obj_all[feas_indices]))
        tied = feas_indices[obj_all[feas_indices] <= min_pair_obj + 1e-12]
        local_idx = int(tied[np.argmin(k_all[tied])])
        cand_obj = float(obj_all[local_idx])
        cand_k = float(k_all[local_idx])

        if _is_better_result(cand_obj, cand_k, best_obj, best_k):
            best_obj = cand_obj
            best_k = cand_k
            best_pair = (f_sorted, int(reviewer))
            best_row_idx = local_idx

    elapsed = time.perf_counter() - t0
    details: dict[str, object] = {
        "evaluated_selective": evaluated,
        "feasible_selective": feasible_total,
        "pairs_evaluated": len(pairs),
        "elapsed_seconds": elapsed,
    }

    if best_pair is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="selective",
            details=details,
        )

    f_best, h_best = best_pair
    patterns = generate_patterns(len(f_best))
    x_a, x_b, _ = _routing_code_matrices(len(f_best))
    row_a = x_a[best_row_idx]
    row_b = x_b[best_row_idx]

    allow_set = frozenset(pat for idx, pat in enumerate(patterns) if row_a[idx] > 0.5)
    block_set = frozenset(pat for idx, pat in enumerate(patterns) if row_b[idx] > 0.5)
    refer_set = frozenset(patterns) - allow_set - block_set

    policy = SelectiveVerificationPolicy(
        first_stage=f_best,
        reviewer=h_best,
        allow_set=allow_set,
        block_set=block_set,
        refer_set=refer_set,
    )
    metrics = policy.evaluate_metrics(q1_arr, q0_arr, cost_arr, omega, ell_m, ell_b)
    obj_val = metrics.J if obj == "J" else metrics.M
    return OptimizationResult(
        status="OPTIMAL",
        policy=policy,
        metrics=metrics,
        objective_value=float(obj_val),
        objective_name=obj,
        policy_class="selective",
        details=details,
    )


def exhaustive_search_full(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    admissible_subsets: Sequence[Sequence[int]] | None = None,
    admissible_pairs: Sequence[tuple[Sequence[int], int]] | None = None,
    tol: float = 1e-9,
    max_first_stage_size: int = 3,
) -> OptimizationResult:
    """Global exact exhaustive search across the full space P = P_L union P_R.

    Evaluates all 64 layered + 27,324 selective = 27,388 policies for m = 4.
    """
    t0 = time.perf_counter()
    lay_res = exhaustive_search_layered(
        q1,
        q0,
        costs,
        omega,
        objective=objective,
        alpha=alpha,
        beta=beta,
        budget=budget,
        ell_m=ell_m,
        ell_b=ell_b,
        admissible_subsets=admissible_subsets,
        tol=tol,
    )
    sel_res = exhaustive_search_selective(
        q1,
        q0,
        costs,
        omega,
        objective=objective,
        alpha=alpha,
        beta=beta,
        budget=budget,
        ell_m=ell_m,
        ell_b=ell_b,
        admissible_pairs=admissible_pairs,
        tol=tol,
        max_first_stage_size=max_first_stage_size,
    )
    elapsed = time.perf_counter() - t0

    n_lay = int(lay_res.details["evaluated_layered"])  # type: ignore[arg-type]
    n_sel = int(sel_res.details["evaluated_selective"])  # type: ignore[arg-type]
    f_lay = int(lay_res.details["feasible_layered"])  # type: ignore[arg-type]
    f_sel = int(sel_res.details["feasible_selective"])  # type: ignore[arg-type]
    details: dict[str, object] = {
        "evaluated_layered": n_lay,
        "evaluated_selective": n_sel,
        "evaluated_total": n_lay + n_sel,
        "feasible_layered": f_lay,
        "feasible_selective": f_sel,
        "feasible_total": f_lay + f_sel,
        "elapsed_seconds": elapsed,
    }

    best_pol: PolicyType | None = None
    best_met: MetricResult | None = None
    best_obj = inf
    best_k = inf

    for cand in (lay_res, sel_res):
        if cand.status == "OPTIMAL" and cand.metrics is not None:
            assert cand.objective_value is not None
            if _is_better_result(cand.objective_value, cand.metrics.K, best_obj, best_k):
                best_pol = cand.policy
                best_met = cand.metrics
                best_obj = cand.objective_value
                best_k = cand.metrics.K

    obj_name = objective.strip().upper()
    if best_pol is None or best_met is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj_name,
            policy_class="full",
            details=details,
        )
    return OptimizationResult(
        status="OPTIMAL",
        policy=best_pol,
        metrics=best_met,
        objective_value=float(best_obj),
        objective_name=obj_name,
        policy_class="full",
        details=details,
    )


@dataclass(frozen=True)
class LayeredDPTable:
    """Instrumented Bellman dynamic-programming table from Algorithm 1 [p. 16].

    Stores Eq. (3.2) subset allow probabilities a_1(S), a_0(S), a_bar(S) and
    Eq. (3.3) optimal layered costs K*(S) + backpointers ``last_guard[S]`` over
    all 2^m bitmasks (where bit j is 1 iff 0-based safeguard j belongs to S).
    """

    dim: int
    a1: np.ndarray
    a0: np.ndarray
    a_bar: np.ndarray
    k_star: np.ndarray
    last_guard: np.ndarray
    transitions_evaluated: int
    elapsed_seconds: float

    def optimal_order_for_mask(self, mask: int) -> tuple[int, ...]:
        """Backtrack ``last_guard`` from ``mask`` to recover optimal order sigma*(S)."""
        if mask <= 0 or mask >= (1 << self.dim):
            raise ValueError(f"Subset bitmask must lie in [1, {(1 << self.dim) - 1}], got {mask}.")
        rev_order: list[int] = []
        cur = int(mask)
        while cur > 0:
            guard = int(self.last_guard[cur])
            if guard < 0:
                raise RuntimeError(f"Broken backpointer at mask={cur}.")
            rev_order.append(guard)
            cur ^= 1 << guard
        return tuple(reversed(rev_order))

    def optimal_order_for_subset(self, subset: Sequence[int]) -> tuple[int, ...]:
        """Convert 0-based safeguard indices to bitmask and return sigma*(S)."""
        indices = sorted(set(int(j) for j in subset))
        if not indices or len(indices) != len(subset):
            raise ValueError(f"Subset must be non-empty distinct indices, got {subset}.")
        if any(j < 0 or j >= self.dim for j in indices):
            raise ValueError(f"Subset indices must lie in [0, {self.dim - 1}], got {indices}.")
        mask = 0
        for j in indices:
            mask |= 1 << j
        return self.optimal_order_for_mask(mask)

    def to_dataframe(
        self,
        names: Sequence[str] | None = None,
        omega: float | None = None,
        ell_m: float = 0.0,
        ell_b: float = 0.0,
    ) -> pd.DataFrame:
        """Export all 2^m - 1 non-empty subsets with M, B, K*(S) and optimal order."""
        labels = list(names) if names is not None else [f"D{j + 1}" for j in range(self.dim)]
        rows: list[dict[str, object]] = []
        for mask in range(1, 1 << self.dim):
            order = self.optimal_order_for_mask(mask)
            m_val = float(self.a1[mask])
            b_val = float(1.0 - self.a0[mask])
            k_val = float(self.k_star[mask])
            row: dict[str, object] = {
                "mask": mask,
                "size": len(order),
                "subset": ",".join(labels[j] for j in range(self.dim) if (mask >> j) & 1),
                "optimal_order": ",".join(labels[j] for j in order),
                "M": m_val,
                "B": b_val,
                "K_star": k_val,
            }
            if omega is not None:
                row["J_star"] = float(
                    k_val + float(omega) * float(ell_m) * m_val + (1.0 - float(omega)) * float(ell_b) * b_val
                )
            rows.append(row)
        return pd.DataFrame(rows)


def dp_layered_bellman_table(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
) -> LayeredDPTable:
    """Compute exact Algorithm 1 Bellman DP table for all 2^m subsets [Eqs. (3.2)-(3.3)]."""
    t0 = time.perf_counter()
    q1_arr, q0_arr, cost_arr, _ = _validate_optimization_request(
        q1, q0, costs, omega, objective="J", alpha=1.0, beta=1.0, budget=None, ell_m=0.0, ell_b=0.0, tol=1e-9
    )
    m = q1_arr.ndim
    a1 = all_subset_allow_probs(q1_arr)
    a0 = all_subset_allow_probs(q0_arr)
    a_bar = omega * a1 + (1.0 - omega) * a0

    n_masks = 1 << m
    k_star = np.full(n_masks, inf, dtype=float)
    last_guard = np.full(n_masks, -1, dtype=int)
    k_star[0] = 0.0

    transitions = 0
    for mask in range(1, n_masks):
        best_cost = inf
        best_j = -1
        for j in range(m):
            if (mask >> j) & 1:
                transitions += 1
                prev = mask ^ (1 << j)
                cand = float(k_star[prev] + cost_arr[j] * a_bar[prev])
                if cand < best_cost - 1e-15:
                    best_cost = cand
                    best_j = j
        k_star[mask] = best_cost
        last_guard[mask] = best_j

    elapsed = time.perf_counter() - t0
    return LayeredDPTable(
        dim=m,
        a1=a1,
        a0=a0,
        a_bar=a_bar,
        k_star=k_star,
        last_guard=last_guard,
        transitions_evaluated=transitions,
        elapsed_seconds=elapsed,
    )


def dp_optimal_layered(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    admissible_subsets: Sequence[Sequence[int]] | None = None,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Solve optimal layered screening in O(m 2^m) time via Algorithm 1 [Eqs. (3.2)-(3.4)]."""
    t0 = time.perf_counter()
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim
    dp_table = dp_layered_bellman_table(q1_arr, q0_arr, cost_arr, omega)

    if admissible_subsets is None:
        adm_masks = list(range(1, 1 << m))
    else:
        mask_set: set[int] = set()
        for sub in admissible_subsets:
            indices = [int(j) for j in sub]
            if not indices or len(set(indices)) != len(indices):
                raise ValueError(f"Admissible subset must be non-empty distinct indices: {sub}.")
            if any(j < 0 or j >= m for j in indices):
                raise ValueError(f"Subset indices must lie in [0, {m - 1}], got {indices}.")
            mask = 0
            for j in indices:
                mask |= 1 << j
            mask_set.add(mask)
        adm_masks = sorted(mask_set)

    best_mask = -1
    best_obj = inf
    best_k = inf
    feasible_subsets = 0

    for mask in adm_masks:
        miss_val = float(dp_table.a1[mask])
        fb_val = float(1.0 - dp_table.a0[mask])
        k_val = float(dp_table.k_star[mask])
        if fb_val > beta + tol:
            continue
        if obj == "J":
            assert alpha is not None
            if miss_val > alpha + tol:
                continue
            cand_obj = k_val + omega * ell_m * miss_val + (1.0 - omega) * ell_b * fb_val
        else:
            assert budget is not None
            if k_val > budget + tol:
                continue
            cand_obj = miss_val

        feasible_subsets += 1
        if _is_better_result(cand_obj, k_val, best_obj, best_k):
            best_obj = cand_obj
            best_k = k_val
            best_mask = mask

    elapsed = time.perf_counter() - t0
    details: dict[str, object] = {
        "method": "dp_algorithm_1",
        "subsets_evaluated": len(adm_masks),
        "transitions_evaluated": dp_table.transitions_evaluated,
        "feasible_subsets": feasible_subsets,
        "elapsed_seconds": elapsed,
        "dp_table": dp_table,
    }

    if best_mask == -1:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="layered",
            details=details,
        )

    order = dp_table.optimal_order_for_mask(best_mask)
    policy = LayeredPolicy(order)
    metrics = policy.evaluate_metrics(q1_arr, q0_arr, cost_arr, omega, ell_m, ell_b)
    obj_val = metrics.J if obj == "J" else metrics.M
    return OptimizationResult(
        status="OPTIMAL",
        policy=policy,
        metrics=metrics,
        objective_value=float(obj_val),
        objective_name=obj,
        policy_class="layered",
        details=details,
    )


def dapoa_solve_full(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str = "J",
    alpha: float | None = None,
    beta: float = 1.0,
    budget: float | None = None,
    ell_m: float = 0.0,
    ell_b: float = 0.0,
    admissible_subsets: Sequence[Sequence[int]] | None = None,
    admissible_pairs: Sequence[tuple[Sequence[int], int]] | None = None,
    tol: float = 1e-9,
) -> OptimizationResult:
    """Instrumented Algorithm 2 (DAPOA, p. 20) global solver over P_L union P_R."""
    t0 = time.perf_counter()
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim

    lay_res = dp_optimal_layered(
        q1_arr,
        q0_arr,
        cost_arr,
        omega,
        objective=obj,
        alpha=alpha,
        beta=beta,
        budget=budget,
        ell_m=ell_m,
        ell_b=ell_b,
        admissible_subsets=admissible_subsets,
        tol=tol,
    )

    best_pol: PolicyType | None = None
    best_met: MetricResult | None = None
    best_obj = inf
    best_k = inf

    if lay_res.status == "OPTIMAL" and lay_res.metrics is not None:
        assert lay_res.objective_value is not None
        best_pol = lay_res.policy
        best_met = lay_res.metrics
        best_obj = lay_res.objective_value
        best_k = lay_res.metrics.K

    if admissible_pairs is not None:
        pairs = list(admissible_pairs)
    elif m >= 2:
        pairs = enumerate_selective_pairs(m)
    else:
        pairs = []

    blps_solved = 0
    feasible_pairs = 0
    for f_seq, h in pairs:
        blps_solved += 1
        sub_res = solve_optimal_selective_for_pair(
            q1_arr,
            q0_arr,
            f_seq,
            h,
            cost_arr,
            omega,
            objective=obj,
            alpha=alpha,
            beta=beta,
            budget=budget,
            ell_m=ell_m,
            ell_b=ell_b,
            tol=tol,
        )
        if sub_res.status == "UNRESOLVED":
            return OptimizationResult(
                status="UNRESOLVED",
                policy=None,
                metrics=None,
                objective_value=None,
                objective_name=obj,
                policy_class="full",
                details={
                    "method": "dapoa",
                    "dp_transitions": lay_res.details["transitions_evaluated"],
                    "blps_solved": blps_solved,
                    "unresolved_pair": (tuple(f_seq), h),
                    "elapsed_seconds": time.perf_counter() - t0,
                },
            )
        if sub_res.status == "OPTIMAL" and sub_res.metrics is not None:
            assert sub_res.objective_value is not None
            feasible_pairs += 1
            if _is_better_result(sub_res.objective_value, sub_res.metrics.K, best_obj, best_k):
                best_pol = sub_res.policy
                best_met = sub_res.metrics
                best_obj = sub_res.objective_value
                best_k = sub_res.metrics.K

    elapsed = time.perf_counter() - t0
    details: dict[str, object] = {
        "method": "dapoa",
        "dp_transitions": lay_res.details["transitions_evaluated"],
        "feasible_subsets": lay_res.details["feasible_subsets"],
        "blps_solved": blps_solved,
        "feasible_pairs": feasible_pairs,
        "elapsed_seconds": elapsed,
    }
    if best_pol is None or best_met is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="full",
            details=details,
        )
    return OptimizationResult(
        status="OPTIMAL",
        policy=best_pol,
        metrics=best_met,
        objective_value=float(best_obj),
        objective_name=obj,
        policy_class="full",
        details=details,
    )
