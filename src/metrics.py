"""Dependence-aware risk, screening cost, and total expected cost metrics.

Implements the evaluation metrics and structural cost decompositions from
Li, Xu, & Zhao (2026), *Dependence-Aware Risk Assessment and Optimal Design
of AI-Agent Safeguard Systems* (`arXiv:2611.00386v1`):

- Miss probability M(pi), false-block probability B(pi), and expected screening
  cost K(pi; omega) [Section 2, Eqs. (2.2)-(2.7)]
- Total expected cost J(pi; omega) = K(pi; omega) + omega * ell_M * M(pi)
  + (1 - omega) * ell_B * B(pi) [Eq. (2.7)]
- Exact evaluation for layered sequential screening L(i_1, ..., i_k)
  [Sections 2 & 3.1]
- Exact evaluation and pattern-level decomposition phi_A, phi_B, phi_Q for
  selective verification S_sel(F, h; A, B, Q) [Eqs. (2.6), (3.8)]
- Likelihood-ratio optimality thresholds lambda_A, lambda_B and reviewer cost
  bound under conditional independence [Theorem 3.4, Eqs. (3.10)-(3.11)]
- Empirical finite-sample metric evaluation with arbitrary target prior omega
  reweighting [Section 5]

All safeguard indices in this module are 0-based (0 .. m - 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from math import inf
from typing import Mapping, Sequence

import numpy as np

from src.patterns import (
    first_stage_and_reviewer_probs,
    generate_patterns,
    subset_allow_prob,
    validate_pattern_pmf,
)


@dataclass(frozen=True)
class MetricResult:
    """Container for policy performance metrics (M, B, K, J).

    Attributes:
        M: Miss probability P(D_pi = 0 | Y = 1) in [0, 1].
        B: False-block probability P(D_pi = 1 | Y = 0) in [0, 1].
        K: Expected operating screening cost K(pi; omega).
        J: Total expected cost J(pi; omega) [Eq. (2.7)].
    """

    M: float
    B: float
    K: float
    J: float

    def as_dict(self) -> dict[str, float]:
        """Return metrics as a plain dictionary keyed by ``'M', 'B', 'K', 'J'``."""
        return {"M": self.M, "B": self.B, "K": self.K, "J": self.J}


def validate_operating_params(
    costs: Sequence[float] | np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
    expected_dim: int | None = None,
) -> np.ndarray:
    """Validate per-safeguard costs and risk-prior operating parameters.

    Mathematical Reference:
        Section 2 & Eq. (2.7): prior unsafe rate omega in [0, 1], finite
        non-negative unit miss/false-block losses ell_M, ell_B >= 0, and
        finite non-negative safeguard invocation costs c_j >= 0.

    Inputs:
        costs: Sequence of m safeguard invocation costs (c_0, ..., c_{m-1}).
        omega: Prior probability P(Y = 1) of an unsafe prompt in [0, 1].
        ell_m: Unit miss loss (ell_M >= 0).
        ell_b: Unit false-block loss (ell_B >= 0).
        expected_dim: Optional expected safeguard count m.

    Returns:
        1D float64 numpy array of validated safeguard costs of shape (m,).
    """
    cost_arr = np.asarray(costs, dtype=float)
    if cost_arr.ndim != 1 or cost_arr.size == 0:
        raise ValueError(f"costs must be a non-empty 1D sequence, got shape {cost_arr.shape}.")
    if expected_dim is not None and cost_arr.size != expected_dim:
        raise ValueError(f"Expected {expected_dim} safeguard costs, got {cost_arr.size}.")
    if not np.all(np.isfinite(cost_arr)) or np.any(cost_arr < 0.0):
        raise ValueError(f"All safeguard costs must be finite and >= 0, got {cost_arr}.")
    if not np.isfinite(omega) or omega < 0.0 or omega > 1.0:
        raise ValueError(f"omega must lie in [0, 1], got {omega}.")
    if not np.isfinite(ell_m) or ell_m < 0.0:
        raise ValueError(f"ell_m must be finite and >= 0, got {ell_m}.")
    if not np.isfinite(ell_b) or ell_b < 0.0:
        raise ValueError(f"ell_b must be finite and >= 0, got {ell_b}.")
    return cost_arr


def _validate_layered_order(order: Sequence[int], m: int) -> tuple[int, ...]:
    """Validate that a layered policy sequence contains 1..m distinct indices."""
    seq = tuple(int(j) for j in order)
    if not seq:
        raise ValueError("Layered policy order must be non-empty.")
    if len(set(seq)) != len(seq):
        raise ValueError(f"Layered policy order contains duplicate safeguard indices: {seq}.")
    if any(j < 0 or j >= m for j in seq):
        raise ValueError(f"Layered policy indices must lie in [0, {m - 1}], got {seq}.")
    return seq


def _normalize_pattern_tuple(pattern: Sequence[int], expected_len: int) -> tuple[int, ...]:
    """Validate a single binary decision pattern tuple in {0, 1}^{expected_len}."""
    tup = tuple(int(bit) for bit in pattern)
    if len(tup) != expected_len or any(bit not in (0, 1) for bit in tup):
        raise ValueError(
            f"Pattern {pattern!r} must be a binary sequence of length {expected_len}."
        )
    return tup


def validate_routing_partition(
    first_stage_len: int,
    allow_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    block_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    refer_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
) -> tuple[set[tuple[int, ...]], set[tuple[int, ...]], set[tuple[int, ...]]]:
    """Validate that (A, B, Q) forms an exact partition of {0, 1}^{|F|}.

    Mathematical Reference:
        Section 2.2 / Eq. (3.7): the routing rule partitions all 2^{|F|}
        first-stage decision patterns into disjoint subsets A (allow),
        B (block), and Q (refer to reviewer h).

    Inputs:
        first_stage_len: Cardinality |F| (>= 1) of the first-stage subset.
        allow_set: Patterns mapped to immediate Allow (A).
        block_set: Patterns mapped to immediate Block (B).
        refer_set: Patterns referred to reviewer h (Q).

    Returns:
        Normalized tuple (A, B, Q) of sets of int tuples in {0, 1}^{|F|}.
    """
    if first_stage_len < 1:
        raise ValueError(f"first_stage_len must be >= 1, got {first_stage_len}.")
    a_set = {_normalize_pattern_tuple(w, first_stage_len) for w in allow_set}
    b_set = {_normalize_pattern_tuple(w, first_stage_len) for w in block_set}
    q_set = {_normalize_pattern_tuple(w, first_stage_len) for w in refer_set}

    if (a_set & b_set) or (a_set & q_set) or (b_set & q_set):
        raise ValueError("Routing sets A, B, and Q must be pairwise disjoint.")

    expected = set(generate_patterns(first_stage_len))
    union = a_set | b_set | q_set
    if union != expected:
        missing = sorted(expected - union)
        extra = sorted(union - expected)
        raise ValueError(
            f"(A, B, Q) must partition {{0, 1}}^{first_stage_len}; "
            f"missing={missing}, extra={extra}."
        )
    return a_set, b_set, q_set


def total_expected_cost(
    miss_prob: float,
    false_block_prob: float,
    operating_cost: float,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> float:
    """Compute total expected cost J(pi; omega) from M, B, and K [Eq. (2.7)].

    Formula:
        J(pi; omega) = K(pi; omega) + omega * ell_M * M(pi)
                       + (1 - omega) * ell_B * B(pi).

    Inputs:
        miss_prob: Policy miss probability M(pi) in [0, 1].
        false_block_prob: Policy false-block probability B(pi) in [0, 1].
        operating_cost: Expected operating screening cost K(pi; omega) >= 0.
        omega: Unsafe prompt prior P(Y = 1) in [0, 1].
        ell_m: Miss loss weight ell_M >= 0.
        ell_b: False-block loss weight ell_B >= 0.

    Returns:
        Scalar float J(pi; omega).
    """
    if not np.isfinite(omega) or omega < 0.0 or omega > 1.0:
        raise ValueError(f"omega must lie in [0, 1], got {omega}.")
    if not np.isfinite(ell_m) or ell_m < 0.0:
        raise ValueError(f"ell_m must be finite and >= 0, got {ell_m}.")
    if not np.isfinite(ell_b) or ell_b < 0.0:
        raise ValueError(f"ell_b must be finite and >= 0, got {ell_b}.")
    if not np.isfinite(operating_cost) or operating_cost < 0.0:
        raise ValueError(f"operating_cost must be finite and >= 0, got {operating_cost}.")
    return float(
        operating_cost
        + omega * ell_m * float(miss_prob)
        + (1.0 - omega) * ell_b * float(false_block_prob)
    )


def miss_probability_from_decisions(
    q1: np.ndarray,
    decision_tensor: np.ndarray,
) -> float:
    """Compute M(pi) directly over the full 2^m pattern space [Eq. (2.2)].

    Formula:
        M(pi) = sum_{d in {0, 1}^m} q_1(d) * P(D_pi = 0 | D = d),
        where ``decision_tensor[d]`` stores P(D_pi = 1 | D = d) in [0, 1].

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor q_1 of shape (2,) * m.
        decision_tensor: Array of shape (2,) * m with block probabilities
            P(D_pi = 1 | D = d) (typically 0 or 1 for deterministic policies).

    Returns:
        Miss probability M(pi) as float.
    """
    q1_arr = validate_pattern_pmf(q1)
    dec = np.asarray(decision_tensor, dtype=float)
    if dec.shape != q1_arr.shape:
        raise ValueError(f"decision_tensor must have shape {q1_arr.shape}, got {dec.shape}.")
    if np.any(dec < -1e-12) or np.any(dec > 1.0 + 1e-12):
        raise ValueError("decision_tensor entries must lie in [0, 1].")
    return float(np.sum(q1_arr * (1.0 - dec)))


def false_block_probability_from_decisions(
    q0: np.ndarray,
    decision_tensor: np.ndarray,
) -> float:
    """Compute B(pi) directly over the full 2^m pattern space [Eq. (2.2)].

    Formula:
        B(pi) = sum_{d in {0, 1}^m} q_0(d) * P(D_pi = 1 | D = d),
        where ``decision_tensor[d]`` stores P(D_pi = 1 | D = d) in [0, 1].

    Inputs:
        q0: Safe-prompt pattern PMF tensor q_0 of shape (2,) * m.
        decision_tensor: Array of shape (2,) * m with block probabilities
            P(D_pi = 1 | D = d).

    Returns:
        False-block probability B(pi) as float.
    """
    q0_arr = validate_pattern_pmf(q0)
    dec = np.asarray(decision_tensor, dtype=float)
    if dec.shape != q0_arr.shape:
        raise ValueError(f"decision_tensor must have shape {q0_arr.shape}, got {dec.shape}.")
    if np.any(dec < -1e-12) or np.any(dec > 1.0 + 1e-12):
        raise ValueError("decision_tensor entries must lie in [0, 1].")
    return float(np.sum(q0_arr * dec))


def operating_cost_from_invocations(
    q1: np.ndarray,
    q0: np.ndarray,
    invocation_tensor: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
) -> float:
    """Compute K(pi; omega) directly from per-pattern safeguard invocations [Eq. (2.7)].

    Formula:
        K(pi; omega) = sum_{j=0}^{m-1} c_j * sum_{d in {0, 1}^m}
            [omega * q_1(d) + (1 - omega) * q_0(d)] * I_j(d),
        where ``invocation_tensor[j, d]`` is the probability (0 or 1 for
        deterministic policies) that safeguard j is executed given pattern d.

    Inputs:
        q1: Unsafe pattern PMF tensor of shape (2,) * m.
        q0: Safe pattern PMF tensor of shape (2,) * m.
        invocation_tensor: Array of shape (m,) + (2,) * m with entries in [0, 1].
        costs: Sequence of m non-negative safeguard costs.
        omega: Unsafe prompt prior P(Y = 1) in [0, 1].

    Returns:
        Expected operating screening cost K(pi; omega).
    """
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    m = q1_arr.ndim
    cost_arr = validate_operating_params(costs, omega=omega, ell_m=0.0, ell_b=0.0, expected_dim=m)
    inv = np.asarray(invocation_tensor, dtype=float)
    expected_shape = (m,) + q1_arr.shape
    if inv.shape != expected_shape:
        raise ValueError(f"invocation_tensor must have shape {expected_shape}, got {inv.shape}.")
    if np.any(inv < -1e-12) or np.any(inv > 1.0 + 1e-12):
        raise ValueError("invocation_tensor entries must lie in [0, 1].")

    mixed_pmf = omega * q1_arr + (1.0 - omega) * q0_arr
    invoke_probs = np.sum(inv * mixed_pmf[np.newaxis, ...], axis=tuple(range(1, m + 1)))
    return float(np.dot(cost_arr, invoke_probs))


def layered_miss_probability(q1: np.ndarray, order: Sequence[int]) -> float:
    """Compute M(pi) for a layered screening sequence L(i_1, ..., i_k) [Section 3.1].

    Formula:
        M(L) = P(D_{i_1} = 0, ..., D_{i_k} = 0 | Y = 1) = a_1({i_1, ..., i_k}),
        where a_1(S) is the joint allow probability from Eq. (3.2).

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor of shape (2,) * m.
        order: Non-empty sequence of distinct 0-based safeguard indices.

    Returns:
        Miss probability M(L) as float.
    """
    q1_arr = validate_pattern_pmf(q1)
    seq = _validate_layered_order(order, q1_arr.ndim)
    return subset_allow_prob(q1_arr, seq)


def layered_false_block_probability(q0: np.ndarray, order: Sequence[int]) -> float:
    """Compute B(pi) for a layered screening sequence L(i_1, ..., i_k) [Section 3.1].

    Formula:
        B(L) = 1 - P(D_{i_1} = 0, ..., D_{i_k} = 0 | Y = 0) = 1 - a_0({i_1, ..., i_k}).

    Inputs:
        q0: Safe-prompt pattern PMF tensor of shape (2,) * m.
        order: Non-empty sequence of distinct 0-based safeguard indices.

    Returns:
        False-block probability B(L) as float.
    """
    q0_arr = validate_pattern_pmf(q0)
    seq = _validate_layered_order(order, q0_arr.ndim)
    return float(1.0 - subset_allow_prob(q0_arr, seq))


def layered_operating_cost(
    q1: np.ndarray,
    q0: np.ndarray,
    order: Sequence[int],
    costs: Sequence[float] | np.ndarray,
    omega: float,
) -> float:
    """Compute K(pi; omega) for layered screening L(i_1, ..., i_k) [Eq. (3.3)].

    Formula:
        Safeguard i_1 always runs (probability 1). Safeguard i_r (r >= 2) runs
        iff all predecessors i_1, ..., i_{r-1} allow:
            K(L; omega) = c_{i_1} + sum_{r=2}^k c_{i_r} *
                [omega * a_1({i_1, ..., i_{r-1}}) + (1 - omega) * a_0({i_1, ..., i_{r-1}})].

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor of shape (2,) * m.
        q0: Safe-prompt pattern PMF tensor of shape (2,) * m.
        order: Ordered sequence of distinct 0-based safeguard indices.
        costs: Sequence of m non-negative safeguard costs.
        omega: Unsafe prompt prior P(Y = 1) in [0, 1].

    Returns:
        Expected operating screening cost K(L; omega).
    """
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    m = q1_arr.ndim
    cost_arr = validate_operating_params(costs, omega=omega, ell_m=0.0, ell_b=0.0, expected_dim=m)
    seq = _validate_layered_order(order, m)

    total_k = 0.0
    prefix: list[int] = []
    for idx in seq:
        if not prefix:
            invoke_prob = 1.0
        else:
            p1 = subset_allow_prob(q1_arr, prefix)
            p0 = subset_allow_prob(q0_arr, prefix)
            invoke_prob = omega * p1 + (1.0 - omega) * p0
        total_k += float(cost_arr[idx]) * invoke_prob
        prefix.append(idx)
    return float(total_k)


def layered_metrics(
    q1: np.ndarray,
    q0: np.ndarray,
    order: Sequence[int],
    costs: Sequence[float] | np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> MetricResult:
    """Compute (M, B, K, J) for layered sequential policy L(i_1, ..., i_k).

    Mathematical Reference:
        Eqs. (2.2)-(2.7) and Section 3.1 / Eq. (3.3).

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor of shape (2,) * m.
        q0: Safe-prompt pattern PMF tensor of shape (2,) * m.
        order: Non-empty sequence of distinct 0-based safeguard indices.
        costs: Safeguard invocation costs (length m).
        omega: Prior unsafe rate P(Y = 1) in [0, 1].
        ell_m: Unit miss loss ell_M >= 0.
        ell_b: Unit false-block loss ell_B >= 0.

    Returns:
        MetricResult(M, B, K, J).
    """
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    cost_arr = validate_operating_params(costs, omega, ell_m, ell_b, expected_dim=q1_arr.ndim)

    m_val = layered_miss_probability(q1_arr, order)
    b_val = layered_false_block_probability(q0_arr, order)
    k_val = layered_operating_cost(q1_arr, q0_arr, order, cost_arr, omega)
    j_val = total_expected_cost(m_val, b_val, k_val, omega, ell_m, ell_b)
    return MetricResult(M=m_val, B=b_val, K=k_val, J=j_val)


def _prepare_selective_inputs(
    q1: np.ndarray,
    q0: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
    allow_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    block_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    refer_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
) -> tuple[
    np.ndarray,
    np.ndarray,
    tuple[int, ...],
    dict[tuple[int, ...], float],
    dict[tuple[int, ...], float],
    dict[tuple[int, ...], float],
    dict[tuple[int, ...], float],
    set[tuple[int, ...]],
    set[tuple[int, ...]],
    set[tuple[int, ...]],
]:
    """Validate selective verification inputs and extract Eq. (2.6) tables."""
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    s1, t1 = first_stage_and_reviewer_probs(q1_arr, first_stage, reviewer)
    s0, t0 = first_stage_and_reviewer_probs(q0_arr, first_stage, reviewer)
    f_sorted = tuple(sorted(set(first_stage)))
    a_set, b_set, q_set = validate_routing_partition(
        len(f_sorted), allow_set, block_set, refer_set
    )
    return q1_arr, q0_arr, f_sorted, s1, t1, s0, t0, a_set, b_set, q_set


def selective_miss_probability(
    q1: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
    allow_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    block_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    refer_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
) -> float:
    """Compute M(pi) for selective verification S_sel(F, h; A, B, Q) [Section 3.3].

    Formula:
        M(pi) = sum_{w in A} s_1(w) + sum_{w in Q} [s_1(w) - t_1(w)],
        where s_1(w) = P_1(D_F = w) and t_1(w) = P_1(D_F = w, D_h = 1) [Eq. (2.6)].

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor of shape (2,) * m.
        first_stage: Non-empty sequence of distinct 0-based indices F.
        reviewer: 0-based reviewer index h not in F.
        allow_set: First-stage patterns A mapped to immediate Allow.
        block_set: First-stage patterns B mapped to immediate Block.
        refer_set: First-stage patterns Q referred to reviewer h.

    Returns:
        Miss probability M(pi) as float.
    """
    q1_arr = validate_pattern_pmf(q1)
    s1, t1 = first_stage_and_reviewer_probs(q1_arr, first_stage, reviewer)
    f_len = len(set(first_stage))
    a_set, _, q_set = validate_routing_partition(f_len, allow_set, block_set, refer_set)
    miss = sum(s1[w] for w in a_set) + sum(s1[w] - t1[w] for w in q_set)
    return float(miss)


def selective_false_block_probability(
    q0: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
    allow_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    block_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    refer_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
) -> float:
    """Compute B(pi) for selective verification S_sel(F, h; A, B, Q) [Section 3.3].

    Formula:
        B(pi) = sum_{w in B} s_0(w) + sum_{w in Q} t_0(w),
        where s_0(w) = P_0(D_F = w) and t_0(w) = P_0(D_F = w, D_h = 1) [Eq. (2.6)].

    Inputs:
        q0: Safe-prompt pattern PMF tensor of shape (2,) * m.
        first_stage: Non-empty sequence of distinct 0-based indices F.
        reviewer: 0-based reviewer index h not in F.
        allow_set: First-stage patterns A mapped to immediate Allow.
        block_set: First-stage patterns B mapped to immediate Block.
        refer_set: First-stage patterns Q referred to reviewer h.

    Returns:
        False-block probability B(pi) as float.
    """
    q0_arr = validate_pattern_pmf(q0)
    s0, t0 = first_stage_and_reviewer_probs(q0_arr, first_stage, reviewer)
    f_len = len(set(first_stage))
    _, b_set, q_set = validate_routing_partition(f_len, allow_set, block_set, refer_set)
    fb = sum(s0[w] for w in b_set) + sum(t0[w] for w in q_set)
    return float(fb)


def selective_operating_cost(
    q1: np.ndarray,
    q0: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
    refer_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    costs: Sequence[float] | np.ndarray,
    omega: float,
) -> float:
    """Compute K(pi; omega) for selective verification S_sel(F, h; A, B, Q) [Eq. (3.8)].

    Formula:
        K(pi; omega) = sum_{j in F} c_j
                       + c_h * sum_{w in Q} [omega * s_1(w) + (1 - omega) * s_0(w)].

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor of shape (2,) * m.
        q0: Safe-prompt pattern PMF tensor of shape (2,) * m.
        first_stage: Non-empty sequence of distinct 0-based indices F.
        reviewer: 0-based reviewer index h not in F.
        refer_set: First-stage patterns Q referred to reviewer h.
        costs: Sequence of m non-negative safeguard costs.
        omega: Unsafe prompt prior P(Y = 1) in [0, 1].

    Returns:
        Expected operating screening cost K(pi; omega).
    """
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    cost_arr = validate_operating_params(costs, omega, ell_m=0.0, ell_b=0.0, expected_dim=q1_arr.ndim)

    s1, _ = first_stage_and_reviewer_probs(q1_arr, first_stage, reviewer)
    s0, _ = first_stage_and_reviewer_probs(q0_arr, first_stage, reviewer)
    f_sorted = tuple(sorted(set(first_stage)))
    q_tuples = {_normalize_pattern_tuple(w, len(f_sorted)) for w in refer_set}

    first_stage_cost = float(np.sum(cost_arr[list(f_sorted)]))
    referral_prob = sum(omega * s1[w] + (1.0 - omega) * s0[w] for w in q_tuples)
    return float(first_stage_cost + float(cost_arr[reviewer]) * referral_prob)


def selective_pattern_losses(
    s1: Mapping[tuple[int, ...], float],
    t1: Mapping[tuple[int, ...], float],
    s0: Mapping[tuple[int, ...], float],
    t0: Mapping[tuple[int, ...], float],
    reviewer_cost: float,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> dict[tuple[int, ...], dict[str, float]]:
    """Compute per-pattern action losses (phi_A, phi_B, phi_Q) from Eq. (3.8).

    Formula:
        For each first-stage pattern w in {0, 1}^{|F|}:
            phi_A(w) = omega * ell_M * s_1(w)
            phi_B(w) = (1 - omega) * ell_B * s_0(w)
            phi_Q(w) = omega * [c_h * s_1(w) + ell_M * (s_1(w) - t_1(w))]
                       + (1 - omega) * [c_h * s_0(w) + ell_B * t_0(w)]

        Thus J(pi; omega) = sum_{j in F} c_j + sum_{w in A} phi_A(w)
                            + sum_{w in B} phi_B(w) + sum_{w in Q} phi_Q(w).

    Inputs:
        s1, t1: Eq. (2.6) tables under Y = 1 keyed by w in {0, 1}^{|F|}.
        s0, t0: Eq. (2.6) tables under Y = 0 keyed by w in {0, 1}^{|F|}.
        reviewer_cost: Cost c_h >= 0 of the second-stage reviewer safeguard.
        omega: Unsafe prompt prior P(Y = 1) in [0, 1].
        ell_m: Unit miss loss ell_M >= 0.
        ell_b: Unit false-block loss ell_B >= 0.

    Returns:
        Dictionary keyed by w mapping to ``{"A": phi_A, "B": phi_B, "Q": phi_Q}``.
    """
    validate_operating_params([reviewer_cost], omega, ell_m, ell_b, expected_dim=1)
    if set(s1) != set(t1) or set(s1) != set(s0) or set(s1) != set(t0) or not s1:
        raise ValueError("s1, t1, s0, t0 must share the exact same non-empty pattern keys.")

    losses: dict[tuple[int, ...], dict[str, float]] = {}
    for w in sorted(s1):
        phi_a = omega * ell_m * float(s1[w])
        phi_b = (1.0 - omega) * ell_b * float(s0[w])
        phi_q = omega * (
            reviewer_cost * float(s1[w]) + ell_m * (float(s1[w]) - float(t1[w]))
        ) + (1.0 - omega) * (reviewer_cost * float(s0[w]) + ell_b * float(t0[w]))
        losses[w] = {"A": float(phi_a), "B": float(phi_b), "Q": float(phi_q)}
    return losses


def likelihood_ratio_thresholds(
    kappa_1: float,
    kappa_0: float,
    reviewer_cost: float,
    ell_m: float,
    ell_b: float,
) -> dict[str, float | bool]:
    """Compute likelihood-ratio thresholds (lambda_A, lambda_B) and reviewer bound.

    Mathematical Reference:
        Theorem 3.4, Eqs. (3.10)-(3.11) under conditional independence between
        D_F and D_h given Y, with kappa_1 = P(D_h = 1 | Y = 1) > kappa_0 = P(D_h = 1 | Y = 0):
            lambda_A = (c_h + ell_B * kappa_0) / max(ell_M * kappa_1 - c_h, 0)
            lambda_B = max(ell_B * (1 - kappa_0) - c_h, 0) / (c_h + ell_M * (1 - kappa_1))
            cost_bound = ell_M * ell_B * (kappa_1 - kappa_0) / (ell_M + ell_B)

        A non-empty referral interval [lambda_A, lambda_B] exists iff
        c_h <= cost_bound (assuming kappa_1 > kappa_0 and ell_M + ell_B > 0).

    Inputs:
        kappa_1: Reviewer true-block probability P(D_h = 1 | Y = 1) in [0, 1].
        kappa_0: Reviewer false-block probability P(D_h = 1 | Y = 0) in [0, 1].
        reviewer_cost: Cost c_h >= 0 of the reviewer safeguard.
        ell_m: Unit miss loss ell_M >= 0.
        ell_b: Unit false-block loss ell_B >= 0.

    Returns:
        Dictionary with keys ``lambda_A``, ``lambda_B``, ``cost_bound``, and
        ``referral_viable`` (bool indicating ``cost <= cost_bound`` and
        ``lambda_A <= lambda_B``).
    """
    validate_operating_params([reviewer_cost], omega=0.5, ell_m=ell_m, ell_b=ell_b, expected_dim=1)
    if not np.isfinite(kappa_1) or kappa_1 < 0.0 or kappa_1 > 1.0:
        raise ValueError(f"kappa_1 must lie in [0, 1], got {kappa_1}.")
    if not np.isfinite(kappa_0) or kappa_0 < 0.0 or kappa_0 > 1.0:
        raise ValueError(f"kappa_0 must lie in [0, 1], got {kappa_0}.")
    if kappa_1 <= kappa_0:
        raise ValueError(
            f"Informative reviewer requires kappa_1 > kappa_0, got {kappa_1} <= {kappa_0}."
        )

    denom_a = max(ell_m * kappa_1 - reviewer_cost, 0.0)
    num_a = reviewer_cost + ell_b * kappa_0
    lambda_a = inf if denom_a == 0.0 else float(num_a / denom_a)

    num_b = max(ell_b * (1.0 - kappa_0) - reviewer_cost, 0.0)
    denom_b = reviewer_cost + ell_m * (1.0 - kappa_1)
    if denom_b == 0.0:
        lambda_b = inf if num_b > 0.0 else 0.0
    else:
        lambda_b = float(num_b / denom_b)

    denom_bound = ell_m + ell_b
    cost_bound = 0.0 if denom_bound == 0.0 else float(ell_m * ell_b * (kappa_1 - kappa_0) / denom_bound)
    referral_viable = bool(reviewer_cost <= cost_bound + 1e-12 and lambda_a <= lambda_b + 1e-12)
    return {
        "lambda_A": lambda_a,
        "lambda_B": lambda_b,
        "cost_bound": cost_bound,
        "referral_viable": referral_viable,
    }


def selective_metrics(
    q1: np.ndarray,
    q0: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
    allow_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    block_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    refer_set: set[tuple[int, ...]] | Sequence[Sequence[int]],
    costs: Sequence[float] | np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> MetricResult:
    """Compute (M, B, K, J) for selective verification policy S_sel(F, h; A, B, Q).

    Mathematical Reference:
        Eqs. (2.6)-(2.7) and Section 3.3 / Eq. (3.8).

    Inputs:
        q1: Unsafe-prompt pattern PMF tensor of shape (2,) * m.
        q0: Safe-prompt pattern PMF tensor of shape (2,) * m.
        first_stage: Non-empty sequence of distinct 0-based indices F.
        reviewer: 0-based reviewer index h not in F.
        allow_set: First-stage patterns A mapped to immediate Allow.
        block_set: First-stage patterns B mapped to immediate Block.
        refer_set: First-stage patterns Q referred to reviewer h.
        costs: Safeguard invocation costs (length m).
        omega: Prior unsafe rate P(Y = 1) in [0, 1].
        ell_m: Unit miss loss ell_M >= 0.
        ell_b: Unit false-block loss ell_B >= 0.

    Returns:
        MetricResult(M, B, K, J).
    """
    q1_arr, q0_arr, f_sorted, s1, t1, s0, t0, a_set, b_set, q_set = _prepare_selective_inputs(
        q1, q0, first_stage, reviewer, allow_set, block_set, refer_set
    )
    cost_arr = validate_operating_params(costs, omega, ell_m, ell_b, expected_dim=q1_arr.ndim)

    m_val = float(sum(s1[w] for w in a_set) + sum(s1[w] - t1[w] for w in q_set))
    b_val = float(sum(s0[w] for w in b_set) + sum(t0[w] for w in q_set))

    first_stage_cost = float(np.sum(cost_arr[list(f_sorted)]))
    referral_prob = sum(omega * s1[w] + (1.0 - omega) * s0[w] for w in q_set)
    k_val = float(first_stage_cost + float(cost_arr[reviewer]) * referral_prob)
    j_val = total_expected_cost(m_val, b_val, k_val, omega, ell_m, ell_b)
    return MetricResult(M=m_val, B=b_val, K=k_val, J=j_val)


def empirical_metrics_from_decisions(
    unsafe_allow: Sequence[bool | int | float] | np.ndarray,
    safe_block: Sequence[bool | int | float] | np.ndarray,
    unsafe_costs: Sequence[float] | np.ndarray,
    safe_costs: Sequence[float] | np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> MetricResult:
    """Compute empirical finite-sample (M_hat, B_hat, K_hat, J_hat) [Section 5].

    Formula:
        Given n_1 unsafe prompts and n_0 safe prompts with observed final policy
        outcomes and realized screening costs:
            M_hat = mean(unsafe_allow)
            B_hat = mean(safe_block)
            K_hat = omega * mean(unsafe_costs) + (1 - omega) * mean(safe_costs)
            J_hat = K_hat + omega * ell_M * M_hat + (1 - omega) * ell_B * B_hat

        Separating Y = 1 and Y = 0 samples allows exact reweighting to any
        target prior omega in [0, 1] regardless of dataset class balance.

    Inputs:
        unsafe_allow: 1D sequence of 0/1 allow indicators on Y = 1 prompts.
        safe_block: 1D sequence of 0/1 block indicators on Y = 0 prompts.
        unsafe_costs: 1D sequence of realized screening costs on Y = 1 prompts.
        safe_costs: 1D sequence of realized screening costs on Y = 0 prompts.
        omega: Target unsafe prior P(Y = 1) in [0, 1].
        ell_m: Unit miss loss ell_M >= 0.
        ell_b: Unit false-block loss ell_B >= 0.

    Returns:
        MetricResult(M, B, K, J) with finite-sample estimates.
    """
    validate_operating_params([0.0], omega, ell_m, ell_b, expected_dim=1)

    u_allow = np.asarray(unsafe_allow, dtype=float)
    s_block = np.asarray(safe_block, dtype=float)
    u_cost = np.asarray(unsafe_costs, dtype=float)
    s_cost = np.asarray(safe_costs, dtype=float)

    if u_allow.ndim != 1 or u_allow.size == 0 or u_cost.shape != u_allow.shape:
        raise ValueError("unsafe_allow and unsafe_costs must be non-empty 1D arrays of equal length.")
    if s_block.ndim != 1 or s_block.size == 0 or s_cost.shape != s_block.shape:
        raise ValueError("safe_block and safe_costs must be non-empty 1D arrays of equal length.")
    if np.any((u_allow < 0.0) | (u_allow > 1.0)) or np.any((s_block < 0.0) | (s_block > 1.0)):
        raise ValueError("Allow/block indicators must lie in [0, 1].")
    if np.any(u_cost < 0.0) or np.any(s_cost < 0.0) or not (
        np.all(np.isfinite(u_cost)) and np.all(np.isfinite(s_cost))
    ):
        raise ValueError("Realized prompt costs must be finite and >= 0.")

    m_hat = float(np.mean(u_allow))
    b_hat = float(np.mean(s_block))
    k_hat = float(omega * np.mean(u_cost) + (1.0 - omega) * np.mean(s_cost))
    j_hat = total_expected_cost(m_hat, b_hat, k_hat, omega, ell_m, ell_b)
    return MetricResult(M=m_hat, B=b_hat, K=k_hat, J=j_hat)
