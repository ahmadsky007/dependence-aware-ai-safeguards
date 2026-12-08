"""Decision policy abstractions, combinatorial enumerators, and exact optimizers.

Implements policy representations, structural dependence diagnostics, and the
exact optimization algorithms from Li, Xu, & Zhao (2026), *Dependence-Aware
Risk Assessment and Optimal Design of AI-Agent Safeguard Systems*
(`arXiv:2611.00386v1`):

- Sequential layered screening L(i_1, ..., i_k) with early stopping [Section 2.1]
- Selective verification S_sel(F, h; A, B, Q) [Eq. (2.1)] and flag-to-review
  cascade special case C(F; h) [Eq. (2.4)]
- Combinatorial space counting & enumeration (64 layered + 27,324 selective
  for m = 4) [Section 4.1]
- Supermodularity / submodularity cross-difference classification [Theorem 3.2]
- Algorithm 1: O(m 2^m) dynamic programming for optimal layered screening
  [Eqs. (3.2)-(3.4), p. 16]
- Exact binary linear programs (BLPs) for selective verification under O = J
  [Eq. (3.6)] and O = M [Eq. (3.7)] via ``scipy.optimize.milp``
- Unconstrained pattern-wise routing via Eq. (3.8) Pattern Losses [p. 17]
- Algorithm 2 (DAPOA): Global exact search across layered and selective
  verification policies [p. 20]

All safeguard indices in this module are 0-based (0 .. m - 1). For instance,
Table 6/7 policies L(1, 3) and R1 (F={1,2}, h=3) map to order=(0, 2) and
first_stage=(0, 1), reviewer=2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from itertools import combinations, permutations, product
from math import inf
from typing import Iterator, Mapping, Sequence

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from src.metrics import (
    MetricResult,
    empirical_metrics_from_decisions,
    layered_metrics,
    selective_metrics,
    selective_pattern_losses,
    validate_operating_params,
    validate_routing_partition,
)
from src.patterns import (
    all_subset_allow_probs,
    first_stage_and_reviewer_probs,
    generate_patterns,
    validate_pattern_pmf,
)


class RouteAction(str, Enum):
    """First-stage routing actions in selective verification [Eq. (2.1)]."""

    ACCEPT = "ACCEPT"  # Immediate ALLOW (G = 0)
    REJECT = "REJECT"  # Immediate BLOCK (G = 1)
    REVIEW = "REVIEW"  # Escalate to reviewer h (G = D_h)


_ACTION_ALIASES: dict[str, RouteAction] = {
    "ACCEPT": RouteAction.ACCEPT,
    "ALLOW": RouteAction.ACCEPT,
    "A": RouteAction.ACCEPT,
    "REJECT": RouteAction.REJECT,
    "BLOCK": RouteAction.REJECT,
    "B": RouteAction.REJECT,
    "REVIEW": RouteAction.REVIEW,
    "REFER": RouteAction.REVIEW,
    "Q": RouteAction.REVIEW,
}


def _coerce_route_action(value: RouteAction | str) -> RouteAction:
    """Normalize a RouteAction or paper string alias ('ALLOW'/'BLOCK'/'REVIEW')."""
    if isinstance(value, RouteAction):
        return value
    if isinstance(value, str):
        key = value.strip().upper()
        if key in _ACTION_ALIASES:
            return _ACTION_ALIASES[key]
    raise ValueError(f"Unsupported routing action {value!r}.")


def _format_pattern_bits(pattern: tuple[int, ...]) -> str:
    return "".join(str(b) for b in pattern)


@dataclass(frozen=True)
class LayeredPolicy:
    """Sequential layered screening policy L(i_1, ..., i_k) [Section 2.1].

    Safeguards in ``order`` are invoked sequentially; evaluation stops early as
    soon as any safeguard outputs 1 (BLOCK). A candidate is allowed (0) iff all
    safeguards in ``order`` output 0.

    Attributes:
        order: Non-empty tuple of distinct 0-based safeguard indices.
    """

    order: tuple[int, ...]

    def __post_init__(self) -> None:
        normalized = tuple(int(j) for j in self.order)
        if not normalized:
            raise ValueError("LayeredPolicy order must be non-empty.")
        if any(j < 0 for j in normalized):
            raise ValueError(f"Safeguard indices must be non-negative, got {normalized}.")
        if len(set(normalized)) != len(normalized):
            raise ValueError(f"LayeredPolicy order contains duplicates: {normalized}.")
        object.__setattr__(self, "order", normalized)

    @property
    def subset(self) -> frozenset[int]:
        """Unordered subset S of safeguards used by this layered policy."""
        return frozenset(self.order)

    def label(self, one_based: bool = True) -> str:
        """Return readable paper notation such as ``L(1,3)`` (1-based) or ``L(0,2)``."""
        offset = 1 if one_based else 0
        elems = ",".join(str(j + offset) for j in self.order)
        return f"L({elems})"

    def evaluate_pattern(self, d: Sequence[int]) -> tuple[int, tuple[int, ...]]:
        """Execute layered screening on binary safeguard outcome vector ``d``.

        Inputs:
            d: Binary safeguard vector (0=allow, 1=block) of length m > max(order).

        Returns:
            Tuple ``(final_decision, invoked_safeguards)``, where ``final_decision``
            is 1 if blocked or 0 if allowed, and ``invoked_safeguards`` preserves exact
            invocation order up to and including the first blocking safeguard.
        """
        max_idx = max(self.order)
        if len(d) <= max_idx:
            raise ValueError(
                f"Outcome vector length {len(d)} is smaller than required index {max_idx}."
            )
        invoked: list[int] = []
        for idx in self.order:
            bit = int(d[idx])
            if bit not in (0, 1):
                raise ValueError(f"Outcome bits must be 0 or 1, got {bit} at index {idx}.")
            invoked.append(idx)
            if bit == 1:
                return 1, tuple(invoked)
        return 0, tuple(invoked)

    def decision_and_invocation_tensors(self, m: int) -> tuple[np.ndarray, np.ndarray]:
        """Construct exact (2,)*m decision and (m,)+(2,)*m invocation tensors.

        Inputs:
            m: Total safeguard pool size (must satisfy m > max(order)).

        Returns:
            ``(decision_tensor, invocation_tensor)`` compatible with
            ``src.metrics.miss_probability_from_decisions`` and
            ``src.metrics.operating_cost_from_invocations``.
        """
        if m <= max(self.order):
            raise ValueError(f"Pool size m={m} too small for order {self.order}.")
        decision = np.zeros((2,) * m, dtype=float)
        invocation = np.zeros((m,) + (2,) * m, dtype=float)
        for d in generate_patterns(m):
            g_val, invoked = self.evaluate_pattern(d)
            decision[d] = float(g_val)
            for idx in invoked:
                invocation[(idx,) + d] = 1.0
        return decision, invocation

    def evaluate_metrics(
        self,
        q1: np.ndarray,
        q0: np.ndarray,
        costs: Sequence[float] | np.ndarray,
        omega: float,
        ell_m: float,
        ell_b: float,
    ) -> MetricResult:
        """Evaluate exact (M, B, K, J) under class-conditional pattern PMFs q1, q0."""
        return layered_metrics(q1, q0, self.order, costs, omega, ell_m, ell_b)

    def evaluate_empirical(
        self,
        decisions_unsafe: np.ndarray,
        decisions_safe: np.ndarray,
        costs: Sequence[float] | np.ndarray,
        omega: float,
        ell_m: float,
        ell_b: float,
    ) -> MetricResult:
        """Evaluate finite-sample empirical (M_hat, B_hat, K_hat, J_hat) [Section 5].

        Inputs:
            decisions_unsafe: 2D array of shape (n_1, m) with 0/1 safeguard calls on Y=1.
            decisions_safe: 2D array of shape (n_0, m) with 0/1 safeguard calls on Y=0.
            costs: Length-m safeguard invocation costs.
            omega: Target unsafe prior P(Y = 1) in [0, 1].
            ell_m: Unit miss loss ell_M >= 0.
            ell_b: Unit false-block loss ell_B >= 0.

        Returns:
            Empirical MetricResult reweighted to prior omega.
        """
        return _evaluate_policy_empirical(
            self, decisions_unsafe, decisions_safe, costs, omega, ell_m, ell_b
        )


@dataclass(frozen=True)
class SelectiveVerificationPolicy:
    """Two-stage selective verification policy S_sel(F, h; A, B, Q) [Eq. (2.1)].

    All safeguards in the first-stage subset ``first_stage`` (sorted strictly ascending)
    are evaluated unconditionally without early stopping. The resulting bit pattern
    ``w = (D_j : j in first_stage)`` is routed via the disjoint, exhaustive
    partition ``(allow_set, block_set, refer_set)`` of ``{0, 1}^{|F|}``:
        - ``w in allow_set`` -> ALLOW (0)
        - ``w in block_set`` -> BLOCK (1)
        - ``w in refer_set`` -> invoke reviewer ``reviewer`` and return ``D_{reviewer}``
    """

    first_stage: tuple[int, ...]
    reviewer: int
    allow_set: frozenset[tuple[int, ...]]
    block_set: frozenset[tuple[int, ...]]
    refer_set: frozenset[tuple[int, ...]]

    def __post_init__(self) -> None:
        f_seq = tuple(int(j) for j in self.first_stage)
        if not f_seq:
            raise ValueError("SelectiveVerificationPolicy requires non-empty first_stage F.")
        if any(j < 0 for j in f_seq):
            raise ValueError(f"first_stage indices must be non-negative, got {f_seq}.")
        if len(set(f_seq)) != len(f_seq) or tuple(sorted(f_seq)) != f_seq:
            raise ValueError(
                f"first_stage must contain distinct indices sorted ascending, got {f_seq}."
            )
        rev = int(self.reviewer)
        if rev < 0 or rev in f_seq:
            raise ValueError(f"reviewer {rev} must be >= 0 and not in first_stage {f_seq}.")
        a_norm, b_norm, q_norm = validate_routing_partition(
            len(f_seq), self.allow_set, self.block_set, self.refer_set
        )
        object.__setattr__(self, "first_stage", f_seq)
        object.__setattr__(self, "reviewer", rev)
        object.__setattr__(self, "allow_set", frozenset(a_norm))
        object.__setattr__(self, "block_set", frozenset(b_norm))
        object.__setattr__(self, "refer_set", frozenset(q_norm))

    @classmethod
    def from_routing_map(
        cls,
        first_stage: Sequence[int],
        reviewer: int,
        routing_map: Mapping[tuple[int, ...], RouteAction | str],
    ) -> SelectiveVerificationPolicy:
        """Construct from a full mapping {w -> RouteAction / string}, canonicalizing F order."""
        f_raw = [int(j) for j in first_stage]
        if not f_raw or len(set(f_raw)) != len(f_raw):
            raise ValueError(f"first_stage must be non-empty distinct indices, got {first_stage}.")
        sorted_pairs = sorted(enumerate(f_raw), key=lambda pair: pair[1])
        perm = [orig_pos for orig_pos, _ in sorted_pairs]
        f_sorted = tuple(val for _, val in sorted_pairs)

        expected = set(generate_patterns(len(f_raw)))
        if set(routing_map.keys()) != expected:
            raise ValueError(
                f"routing_map keys must cover all {len(expected)} patterns in {{0,1}}^{len(f_raw)}."
            )

        allow: set[tuple[int, ...]] = set()
        block: set[tuple[int, ...]] = set()
        refer: set[tuple[int, ...]] = set()
        for raw_w, raw_action in routing_map.items():
            w_sorted = tuple(int(raw_w[pos]) for pos in perm)
            action = _coerce_route_action(raw_action)
            if action is RouteAction.ACCEPT:
                allow.add(w_sorted)
            elif action is RouteAction.REJECT:
                block.add(w_sorted)
            else:
                refer.add(w_sorted)
        return cls(
            first_stage=f_sorted,
            reviewer=reviewer,
            allow_set=frozenset(allow),
            block_set=frozenset(block),
            refer_set=frozenset(refer),
        )

    @classmethod
    def from_block_and_refer(
        cls,
        first_stage: Sequence[int],
        reviewer: int,
        block_set: Sequence[Sequence[int]] | set[tuple[int, ...]] | frozenset[tuple[int, ...]],
        refer_set: Sequence[Sequence[int]] | set[tuple[int, ...]] | frozenset[tuple[int, ...]],
    ) -> SelectiveVerificationPolicy:
        """Construct from Table 5 style (F, h, B, Q), assigning remaining patterns to Allow."""
        f_sorted = tuple(sorted(int(j) for j in first_stage))
        if len(set(f_sorted)) != len(first_stage) or not f_sorted:
            raise ValueError(f"first_stage must be non-empty distinct indices, got {first_stage}.")
        b_norm = frozenset(tuple(int(bit) for bit in w) for w in block_set)
        q_norm = frozenset(tuple(int(bit) for bit in w) for w in refer_set)
        all_w = frozenset(generate_patterns(len(f_sorted)))
        if not b_norm.issubset(all_w) or not q_norm.issubset(all_w):
            raise ValueError("block_set and refer_set patterns must belong to {0, 1}^{|F|}.")
        a_norm = all_w - b_norm - q_norm
        return cls(
            first_stage=f_sorted,
            reviewer=reviewer,
            allow_set=a_norm,
            block_set=b_norm,
            refer_set=q_norm,
        )

    @classmethod
    def flag_to_review(
        cls,
        first_stage: Sequence[int],
        reviewer: int,
    ) -> SelectiveVerificationPolicy:
        """Construct flag-to-review cascade C(F; h) [Eq. (2.4)]: A={0..0}, B={}, Q=rest."""
        f_sorted = tuple(sorted(int(j) for j in first_stage))
        if len(set(f_sorted)) != len(first_stage) or not f_sorted:
            raise ValueError(f"first_stage must be non-empty distinct indices, got {first_stage}.")
        all_zero = (0,) * len(f_sorted)
        all_w = frozenset(generate_patterns(len(f_sorted)))
        return cls(
            first_stage=f_sorted,
            reviewer=reviewer,
            allow_set=frozenset({all_zero}),
            block_set=frozenset(),
            refer_set=all_w - {all_zero},
        )

    def action_for(self, w: tuple[int, ...]) -> RouteAction:
        """Return the RouteAction assigned to first-stage pattern ``w``."""
        if w in self.allow_set:
            return RouteAction.ACCEPT
        if w in self.block_set:
            return RouteAction.REJECT
        if w in self.refer_set:
            return RouteAction.REVIEW
        raise ValueError(f"Pattern {w!r} is not in {{0,1}}^{len(self.first_stage)}.")

    def is_flag_to_review(self) -> bool:
        """Return True iff this policy equals the flag-to-review cascade C(F; h)."""
        all_zero = (0,) * len(self.first_stage)
        return not self.block_set and self.allow_set == frozenset({all_zero})

    def label(self, one_based: bool = True) -> str:
        """Return paper notation such as ``C(1,2;4)`` or ``S_sel(F=(1,2),h=3;B={11},Q={01,10})``."""
        offset = 1 if one_based else 0
        f_str = ",".join(str(j + offset) for j in self.first_stage)
        h_str = str(self.reviewer + offset)
        if self.is_flag_to_review():
            return f"C({f_str};{h_str})"
        b_str = ",".join(_format_pattern_bits(w) for w in sorted(self.block_set))
        q_str = ",".join(_format_pattern_bits(w) for w in sorted(self.refer_set))
        return f"S_sel(F=({f_str}),h={h_str};B={{{b_str}}},Q={{{q_str}}})"

    def evaluate_pattern(self, d: Sequence[int]) -> tuple[int, tuple[int, ...]]:
        """Execute selective verification on binary outcome vector ``d`` [Eq. (2.1)].

        All safeguards in ``first_stage`` are invoked without early stopping;
        ``reviewer`` is invoked iff ``w in refer_set``.
        """
        needed = max(max(self.first_stage), self.reviewer)
        if len(d) <= needed:
            raise ValueError(
                f"Outcome vector length {len(d)} is smaller than required index {needed}."
            )
        for idx in self.first_stage + (self.reviewer,):
            if int(d[idx]) not in (0, 1):
                raise ValueError(f"Outcome bits must be 0 or 1, got {d[idx]!r} at index {idx}.")

        w = tuple(int(d[j]) for j in self.first_stage)
        if w in self.allow_set:
            return 0, self.first_stage
        if w in self.block_set:
            return 1, self.first_stage
        return int(d[self.reviewer]), self.first_stage + (self.reviewer,)

    def decision_and_invocation_tensors(self, m: int) -> tuple[np.ndarray, np.ndarray]:
        """Construct exact (2,)*m decision and (m,)+(2,)*m invocation tensors."""
        needed = max(max(self.first_stage), self.reviewer)
        if m <= needed:
            raise ValueError(f"Pool size m={m} too small for required index {needed}.")
        decision = np.zeros((2,) * m, dtype=float)
        invocation = np.zeros((m,) + (2,) * m, dtype=float)
        for d in generate_patterns(m):
            g_val, invoked = self.evaluate_pattern(d)
            decision[d] = float(g_val)
            for idx in invoked:
                invocation[(idx,) + d] = 1.0
        return decision, invocation

    def referral_tensor(self) -> np.ndarray:
        """Return (2,)*|F| indicator tensor r_pi(w) = 1{w in Q_pi} [Theorem 3.2(b)]."""
        f_len = len(self.first_stage)
        r_tensor = np.zeros((2,) * f_len, dtype=float)
        for w in self.refer_set:
            r_tensor[w] = 1.0
        return r_tensor

    def evaluate_metrics(
        self,
        q1: np.ndarray,
        q0: np.ndarray,
        costs: Sequence[float] | np.ndarray,
        omega: float,
        ell_m: float,
        ell_b: float,
    ) -> MetricResult:
        """Evaluate exact (M, B, K, J) under class-conditional pattern PMFs q1, q0."""
        return selective_metrics(
            q1,
            q0,
            self.first_stage,
            self.reviewer,
            self.allow_set,
            self.block_set,
            self.refer_set,
            costs,
            omega,
            ell_m,
            ell_b,
        )

    def evaluate_empirical(
        self,
        decisions_unsafe: np.ndarray,
        decisions_safe: np.ndarray,
        costs: Sequence[float] | np.ndarray,
        omega: float,
        ell_m: float,
        ell_b: float,
    ) -> MetricResult:
        """Evaluate finite-sample empirical (M_hat, B_hat, K_hat, J_hat) [Section 5]."""
        return _evaluate_policy_empirical(
            self, decisions_unsafe, decisions_safe, costs, omega, ell_m, ell_b
        )


PolicyType = LayeredPolicy | SelectiveVerificationPolicy


@dataclass(frozen=True)
class OptimizationResult:
    """Result container returned by Algorithm 1, BLP solvers, and Algorithm 2 (DAPOA)."""

    status: str  # "OPTIMAL", "INFEASIBLE", or "UNRESOLVED"
    policy: PolicyType | None
    metrics: MetricResult | None
    objective_value: float | None
    objective_name: str
    policy_class: str
    details: dict[str, object] = field(default_factory=dict)


def _evaluate_policy_empirical(
    policy: PolicyType,
    decisions_unsafe: np.ndarray,
    decisions_safe: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> MetricResult:
    """Shared helper running a policy row-wise on observed (n_y, m) outcome arrays."""
    u_mat = np.asarray(decisions_unsafe, dtype=int)
    s_mat = np.asarray(decisions_safe, dtype=int)
    if u_mat.ndim != 2 or s_mat.ndim != 2 or u_mat.shape[1] != s_mat.shape[1]:
        raise ValueError(
            "decisions_unsafe and decisions_safe must be 2D matrices with equal column count m."
        )
    m = u_mat.shape[1]
    cost_arr = validate_operating_params(costs, omega, ell_m, ell_b, expected_dim=m)

    u_allow = np.empty(u_mat.shape[0], dtype=float)
    u_cost = np.empty(u_mat.shape[0], dtype=float)
    for row_idx, row in enumerate(u_mat):
        g_val, invoked = policy.evaluate_pattern(row)
        u_allow[row_idx] = 1.0 - float(g_val)
        u_cost[row_idx] = float(np.sum(cost_arr[list(invoked)]))

    s_block = np.empty(s_mat.shape[0], dtype=float)
    s_cost = np.empty(s_mat.shape[0], dtype=float)
    for row_idx, row in enumerate(s_mat):
        g_val, invoked = policy.evaluate_pattern(row)
        s_block[row_idx] = float(g_val)
        s_cost[row_idx] = float(np.sum(cost_arr[list(invoked)]))

    return empirical_metrics_from_decisions(
        unsafe_allow=u_allow,
        safe_block=s_block,
        unsafe_costs=u_cost,
        safe_costs=s_cost,
        omega=omega,
        ell_m=ell_m,
        ell_b=ell_b,
    )


def enumerate_layered_policies(
    m: int,
    admissible_subsets: Sequence[Sequence[int]] | None = None,
) -> list[LayeredPolicy]:
    """Enumerate all ordered layered policies L(i_1, ..., i_k) for pool size m.

    For m = 4 with unrestricted subsets, returns sum_{k=1}^4 P(4, k) = 64 policies.
    """
    if m < 1:
        raise ValueError(f"Pool size m must be >= 1, got {m}.")
    if admissible_subsets is None:
        subsets = [comb for size in range(1, m + 1) for comb in combinations(range(m), size)]
    else:
        seen_sets: set[frozenset[int]] = set()
        subsets = []
        for sub in admissible_subsets:
            s_tuple = tuple(sorted(set(int(j) for j in sub)))
            if not s_tuple or len(s_tuple) != len(sub):
                raise ValueError(f"Each subset must be non-empty without duplicates, got {sub}.")
            if any(j < 0 or j >= m for j in s_tuple):
                raise ValueError(f"Subset indices must lie in [0, {m - 1}], got {s_tuple}.")
            fs = frozenset(s_tuple)
            if fs not in seen_sets:
                seen_sets.add(fs)
                subsets.append(s_tuple)

    policies: list[LayeredPolicy] = []
    for sub in subsets:
        for perm in permutations(sub):
            policies.append(LayeredPolicy(perm))
    return policies


def enumerate_selective_pairs(m: int) -> list[tuple[tuple[int, ...], int]]:
    """Enumerate all m * (2^{m-1} - 1) first-stage/reviewer pairs (F, h) for pool size m.

    Ordered deterministically by reviewer h in 0..m-1, subset size |F| in 1..m-1,
    then lexicographic ascending first_stage tuple F.
    """
    if m < 2:
        raise ValueError(f"Selective verification requires m >= 2, got {m}.")
    pairs: list[tuple[tuple[int, ...], int]] = []
    for reviewer in range(m):
        remaining = [j for j in range(m) if j != reviewer]
        for size in range(1, m):
            for f_tuple in combinations(remaining, size):
                pairs.append((f_tuple, reviewer))
    return pairs


def enumerate_flag_to_review_policies(m: int) -> list[SelectiveVerificationPolicy]:
    """Enumerate all m * (2^{m-1} - 1) flag-to-review cascades C(F; h) [Eq. (2.4)]."""
    return [
        SelectiveVerificationPolicy.flag_to_review(f_tuple, reviewer)
        for f_tuple, reviewer in enumerate_selective_pairs(m)
    ]


def count_policy_space(m: int) -> dict[str, int]:
    """Count total policies in P_L and P_R for pool size m [Section 4.1].

    Formulas:
        |P_L| = sum_{k=1}^m m! / (m - k)!
        pairs = m * (2^{m - 1} - 1)
        |P_R| = m * sum_{f=1}^{m-1} C(m - 1, f) * 3^{2^f}
        |P|   = |P_L| + |P_R|
    """
    if m < 1:
        raise ValueError(f"Pool size m must be >= 1, got {m}.")
    from math import comb, factorial

    layered_count = sum(factorial(m) // factorial(m - k) for k in range(1, m + 1))
    if m == 1:
        pairs_count = 0
        selective_rules = 0
    else:
        pairs_count = m * (2 ** (m - 1) - 1)
        selective_rules = m * sum(comb(m - 1, f) * (3 ** (2**f)) for f in range(1, m))
    return {
        "layered": layered_count,
        "selective_pairs": pairs_count,
        "selective_rules": selective_rules,
        "total": layered_count + selective_rules,
    }


def enumerate_selective_policies_for_pair(
    first_stage: Sequence[int],
    reviewer: int,
) -> Iterator[SelectiveVerificationPolicy]:
    """Yield all 3^{2^{|F|}} selective verification policies for fixed (F, h) [Section 4.1]."""
    f_raw = [int(j) for j in first_stage]
    f_sorted = tuple(sorted(set(f_raw)))
    if not f_sorted or len(f_sorted) != len(f_raw):
        raise ValueError(f"first_stage must be non-empty distinct indices, got {first_stage}.")
    if any(j < 0 for j in f_sorted):
        raise ValueError(f"first_stage indices must be >= 0, got {f_sorted}.")
    rev = int(reviewer)
    if rev < 0 or rev in f_sorted:
        raise ValueError(f"reviewer {rev} must be >= 0 and not in {f_sorted}.")

    patterns = generate_patterns(len(f_sorted))
    for codes in product((0, 1, 2), repeat=len(patterns)):
        allow = frozenset(pat for pat, code in zip(patterns, codes) if code == 0)
        block = frozenset(pat for pat, code in zip(patterns, codes) if code == 1)
        refer = frozenset(pat for pat, code in zip(patterns, codes) if code == 2)
        yield SelectiveVerificationPolicy(
            first_stage=f_sorted,
            reviewer=rev,
            allow_set=allow,
            block_set=block,
            refer_set=refer,
        )


def enumerate_all_selective_policies(m: int) -> Iterator[SelectiveVerificationPolicy]:
    """Yield all selective verification policies in P_R for pool size m [Section 4.1]."""
    if m < 2:
        raise ValueError(f"Selective verification requires m >= 2, got {m}.")
    for f_tuple, reviewer in enumerate_selective_pairs(m):
        yield from enumerate_selective_policies_for_pair(f_tuple, reviewer)


def enumerate_full_policy_space(m: int) -> Iterator[PolicyType]:
    """Yield every policy in P = P_L union P_R (27,388 total policies for m = 4)."""
    yield from enumerate_layered_policies(m)
    if m >= 2:
        yield from enumerate_all_selective_policies(m)


def policy_space_breakdown(m: int) -> list[dict[str, int | str]]:
    """Return structural breakdown of P_L and P_R counts by class and stage size [Section 4.1]."""
    if m < 1:
        raise ValueError(f"Pool size m must be >= 1, got {m}.")
    from math import comb, factorial

    rows: list[dict[str, int | str]] = []
    for k in range(1, m + 1):
        subsets = comb(m, k)
        orders = factorial(k)
        total_k = subsets * orders
        rows.append(
            {
                "policy_class": "layered",
                "stage_size": k,
                "subsets_or_pairs": subsets,
                "rules_per_unit": orders,
                "total_policies": total_k,
                "flag_to_review_count": 0,
                "no_review_count": total_k,
            }
        )
    if m >= 2:
        for f in range(1, m):
            pairs = m * comb(m - 1, f)
            n_pat = 2**f
            rules_per_pair = 3**n_pat
            total_f = pairs * rules_per_pair
            rows.append(
                {
                    "policy_class": "selective",
                    "stage_size": f,
                    "subsets_or_pairs": pairs,
                    "rules_per_unit": rules_per_pair,
                    "total_policies": total_f,
                    "flag_to_review_count": pairs,
                    "no_review_count": pairs * (2**n_pat),
                }
            )
    return rows


def check_supermodularity(tensor: np.ndarray, tol: float = 1e-12) -> str:
    """Classify a binary-hypercube tensor on {0, 1}^d by cross-differences [Theorem 3.2].

    Evaluates Delta_{ij} a(z) = a(0,0,z) + a(1,1,z) - a(1,0,z) - a(0,1,z) across
    all pairs 0 <= i < j < d and all assignments z to remaining coordinates:
        - ``"modular"`` if all Delta_{ij} == 0 (within tol)
        - ``"supermodular"`` if all Delta_{ij} >= -tol and some > tol
        - ``"submodular"`` if all Delta_{ij} <= tol and some < -tol
        - ``"neither"`` if strictly positive and strictly negative cross-differences coexist
    """
    arr = np.asarray(tensor, dtype=float)
    d = arr.ndim
    if d < 2 or arr.shape != (2,) * d:
        raise ValueError(f"tensor must have shape (2,) * d with d >= 2, got {arr.shape}.")

    has_pos = False
    has_neg = False
    for i in range(d):
        for j in range(i + 1, d):
            # Move axes i, j to front so slice is shape (2, 2, ...)
            rest = [k for k in range(d) if k not in (i, j)]
            reordered = np.transpose(arr, [i, j] + rest)
            diff = (
                reordered[0, 0] + reordered[1, 1] - reordered[1, 0] - reordered[0, 1]
            )
            if np.any(diff > tol):
                has_pos = True
            if np.any(diff < -tol):
                has_neg = True
            if has_pos and has_neg:
                return "neither"

    if has_pos:
        return "supermodular"
    if has_neg:
        return "submodular"
    return "modular"


def _validate_optimization_request(
    q1: np.ndarray,
    q0: np.ndarray,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    objective: str,
    alpha: float | None,
    beta: float,
    budget: float | None,
    ell_m: float,
    ell_b: float,
    tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """Shared input validation for Algorithm 1, BLP solvers, and Algorithm 2."""
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    cost_arr = validate_operating_params(costs, omega, ell_m, ell_b, expected_dim=q1_arr.ndim)

    obj = objective.strip().upper()
    if obj not in ("J", "M"):
        raise ValueError(f"objective must be 'J' or 'M', got {objective!r}.")
    if not np.isfinite(beta) or beta < 0.0 or beta > 1.0:
        raise ValueError(f"beta must lie in [0, 1], got {beta}.")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}.")
    if obj == "J":
        if alpha is None or not np.isfinite(alpha) or alpha < 0.0 or alpha > 1.0:
            raise ValueError(f"objective='J' requires finite alpha in [0, 1], got {alpha!r}.")
    else:
        if budget is None or not np.isfinite(budget) or budget < 0.0:
            raise ValueError(f"objective='M' requires finite budget >= 0, got {budget!r}.")
    return q1_arr, q0_arr, cost_arr, obj


def _is_better_result(
    candidate_obj: float,
    candidate_k: float,
    best_obj: float,
    best_k: float,
    tie_tol: float = 1e-12,
) -> bool:
    """Consistent minimum-objective comparison with smaller-K tie-breaking."""
    if candidate_obj < best_obj - tie_tol:
        return True
    if abs(candidate_obj - best_obj) <= tie_tol and candidate_k < best_k - tie_tol:
        return True
    return False


def solve_optimal_layered(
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
    """Find global optimal layered screening policy via Algorithm 1 [p. 16].

    Uses Eq. (3.2) joint-allow arrays ``a_1(S), a_0(S)`` in O(m 2^m) time,
    the Eq. (3.3) bitmask DP recurrence ``K*(S) = min_{j in S} {K*(S\\{j}) + c_j * a_bar(S\\{j})}``,
    and Eq. (3.4) feasibility filtering for O = J or O = M.
    """
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim
    a1 = all_subset_allow_probs(q1_arr)
    a0 = all_subset_allow_probs(q0_arr)
    a_bar = omega * a1 + (1.0 - omega) * a0

    n_masks = 1 << m
    k_star = np.full(n_masks, inf, dtype=float)
    last_guard = np.full(n_masks, -1, dtype=int)
    k_star[0] = 0.0

    for mask in range(1, n_masks):
        best_cost = inf
        best_j = -1
        for j in range(m):
            if (mask >> j) & 1:
                prev = mask ^ (1 << j)
                cand = float(k_star[prev] + cost_arr[j] * a_bar[prev])
                if cand < best_cost - 1e-15:
                    best_cost = cand
                    best_j = j
        k_star[mask] = best_cost
        last_guard[mask] = best_j

    if admissible_subsets is None:
        adm_masks = list(range(1, n_masks))
    else:
        adm_set: set[int] = set()
        for sub in admissible_subsets:
            indices = [int(j) for j in sub]
            if not indices or len(set(indices)) != len(indices):
                raise ValueError(f"Admissible subset must be non-empty distinct indices: {sub}.")
            if any(j < 0 or j >= m for j in indices):
                raise ValueError(f"Subset indices must lie in [0, {m - 1}], got {indices}.")
            mask = 0
            for j in indices:
                mask |= 1 << j
            adm_set.add(mask)
        adm_masks = sorted(adm_set)

    best_mask = -1
    best_obj = inf
    best_k = inf

    for mask in adm_masks:
        miss_val = float(a1[mask])
        fb_val = float(1.0 - a0[mask])
        k_val = float(k_star[mask])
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

        if _is_better_result(cand_obj, k_val, best_obj, best_k):
            best_obj = cand_obj
            best_k = k_val
            best_mask = mask

    if best_mask == -1:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="layered",
            details={"feasible_subsets": 0},
        )

    # Backtrack optimal sequence sigma* from last_guard
    rev_order: list[int] = []
    cur = best_mask
    while cur > 0:
        j = int(last_guard[cur])
        rev_order.append(j)
        cur ^= 1 << j
    order = tuple(reversed(rev_order))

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
        details={"subset_mask": best_mask},
    )


def solve_unconstrained_selective_for_pair(
    q1: np.ndarray,
    q0: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
    costs: Sequence[float] | np.ndarray,
    omega: float,
    ell_m: float,
    ell_b: float,
) -> OptimizationResult:
    """Solve unconstrained selective verification for fixed (F, h) via Eq. (3.8).

    Each first-stage pattern w is assigned independently to argmin_{A, B, Q}
    {phi_A(w), phi_B(w), phi_Q(w)}.
    """
    q1_arr = validate_pattern_pmf(q1)
    q0_arr = validate_pattern_pmf(q0)
    if q1_arr.shape != q0_arr.shape:
        raise ValueError(f"q1 and q0 shapes must match, got {q1_arr.shape} vs {q0_arr.shape}.")
    cost_arr = validate_operating_params(costs, omega, ell_m, ell_b, expected_dim=q1_arr.ndim)

    s1, t1 = first_stage_and_reviewer_probs(q1_arr, first_stage, reviewer)
    s0, t0 = first_stage_and_reviewer_probs(q0_arr, first_stage, reviewer)
    f_sorted = tuple(sorted(set(int(j) for j in first_stage)))
    losses = selective_pattern_losses(
        s1, t1, s0, t0, float(cost_arr[reviewer]), omega, ell_m, ell_b
    )

    allow_set: set[tuple[int, ...]] = set()
    block_set: set[tuple[int, ...]] = set()
    refer_set: set[tuple[int, ...]] = set()
    # Deterministic tie-breaking preference order: ACCEPT -> REJECT -> REVIEW
    for w, phi in losses.items():
        best_action = min(("A", "B", "Q"), key=lambda act: (phi[act], act))
        if best_action == "A":
            allow_set.add(w)
        elif best_action == "B":
            block_set.add(w)
        else:
            refer_set.add(w)

    policy = SelectiveVerificationPolicy(
        first_stage=f_sorted,
        reviewer=reviewer,
        allow_set=frozenset(allow_set),
        block_set=frozenset(block_set),
        refer_set=frozenset(refer_set),
    )
    metrics = policy.evaluate_metrics(q1_arr, q0_arr, cost_arr, omega, ell_m, ell_b)
    return OptimizationResult(
        status="OPTIMAL",
        policy=policy,
        metrics=metrics,
        objective_value=metrics.J,
        objective_name="J",
        policy_class="selective_unconstrained",
        details={"losses": losses},
    )


def solve_optimal_selective_for_pair(
    q1: np.ndarray,
    q0: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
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
    """Solve exact BLP for selective verification over fixed (F, h) [Eqs. (3.6)-(3.7)].

    Decision variables ``x = [x_B(w_0), ..., x_B(w_{n-1}), x_Q(w_0), ..., x_Q(w_{n-1})]``
    are 2^{|F|+1} binary variables with mutual exclusivity x_B(w) + x_Q(w) <= 1.
    Solved to exact zero optimality gap using ``scipy.optimize.milp`` (HiGHS).
    """
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    s1, t1 = first_stage_and_reviewer_probs(q1_arr, first_stage, reviewer)
    s0, t0 = first_stage_and_reviewer_probs(q0_arr, first_stage, reviewer)
    f_sorted = tuple(sorted(set(int(j) for j in first_stage)))
    c_f = float(np.sum(cost_arr[list(f_sorted)]))
    c_h = float(cost_arr[reviewer])

    if obj == "M":
        assert budget is not None
        if c_f > budget + tol:
            return OptimizationResult(
                status="INFEASIBLE",
                policy=None,
                metrics=None,
                objective_value=None,
                objective_name=obj,
                policy_class="selective",
                details={"first_stage": f_sorted, "reviewer": reviewer, "reason": "c_F > budget"},
            )

    patterns = generate_patterns(len(f_sorted))
    n_pat = len(patterns)
    s1_vec = np.array([s1[w] for w in patterns], dtype=float)
    t1_vec = np.array([t1[w] for w in patterns], dtype=float)
    s0_vec = np.array([s0[w] for w in patterns], dtype=float)
    t0_vec = np.array([t0[w] for w in patterns], dtype=float)
    sbar_vec = omega * s1_vec + (1.0 - omega) * s0_vec

    # Constraints matrix: n_pat exclusivity rows + false-block row + obj-specific row
    a_rows: list[np.ndarray] = []
    lb: list[float] = []
    ub: list[float] = []

    for idx in range(n_pat):
        row = np.zeros(2 * n_pat, dtype=float)
        row[idx] = 1.0
        row[n_pat + idx] = 1.0
        a_rows.append(row)
        lb.append(-inf)
        ub.append(1.0)

    # B(pi) <= beta
    fb_row = np.concatenate([s0_vec, t0_vec])
    a_rows.append(fb_row)
    lb.append(-inf)
    ub.append(beta + tol)

    if obj == "J":
        assert alpha is not None
        # M(pi) <= alpha  <==>  sum(s1 * x_B + t1 * x_Q) >= 1 - alpha
        miss_row = np.concatenate([s1_vec, t1_vec])
        a_rows.append(miss_row)
        lb.append(1.0 - alpha - tol)
        ub.append(inf)

        c_vec = np.concatenate(
            [
                (1.0 - omega) * ell_b * s0_vec - omega * ell_m * s1_vec,
                c_h * sbar_vec + (1.0 - omega) * ell_b * t0_vec - omega * ell_m * t1_vec,
            ]
        )
    else:
        assert budget is not None
        # K(pi; omega) <= budget  <==>  sum(c_h * s_bar * x_Q) <= budget - c_F
        cost_row = np.concatenate([np.zeros(n_pat, dtype=float), c_h * sbar_vec])
        a_rows.append(cost_row)
        lb.append(-inf)
        ub.append(budget - c_f + tol)

        c_vec = np.concatenate([-s1_vec, -t1_vec])

    constraints = LinearConstraint(np.vstack(a_rows), lb, ub)
    bounds = Bounds(np.zeros(2 * n_pat, dtype=float), np.ones(2 * n_pat, dtype=float))
    integrality = np.ones(2 * n_pat, dtype=float)

    res = milp(
        c=c_vec,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"mip_rel_gap": 0.0},
    )

    if res.status == 0 and res.x is not None:
        sol = np.rint(res.x).astype(int)
        x_b = sol[:n_pat]
        x_q = sol[n_pat:]
        if np.any((x_b < 0) | (x_b > 1) | (x_q < 0) | (x_q > 1) | (x_b + x_q > 1)):
            return OptimizationResult(
                status="UNRESOLVED",
                policy=None,
                metrics=None,
                objective_value=None,
                objective_name=obj,
                policy_class="selective",
                details={"first_stage": f_sorted, "reviewer": reviewer, "milp_status": res.status},
            )

        allow_set: set[tuple[int, ...]] = set()
        block_set: set[tuple[int, ...]] = set()
        refer_set: set[tuple[int, ...]] = set()
        for idx, w in enumerate(patterns):
            if x_b[idx] == 1:
                block_set.add(w)
            elif x_q[idx] == 1:
                refer_set.add(w)
            else:
                allow_set.add(w)

        policy = SelectiveVerificationPolicy(
            first_stage=f_sorted,
            reviewer=reviewer,
            allow_set=frozenset(allow_set),
            block_set=frozenset(block_set),
            refer_set=frozenset(refer_set),
        )
        metrics = policy.evaluate_metrics(q1_arr, q0_arr, cost_arr, omega, ell_m, ell_b)

        check_tol = max(tol, 1e-7)
        if metrics.B > beta + check_tol:
            feasible = False
        elif obj == "J":
            assert alpha is not None
            feasible = metrics.M <= alpha + check_tol
        else:
            assert budget is not None
            feasible = metrics.K <= budget + check_tol

        if not feasible:
            return OptimizationResult(
                status="UNRESOLVED",
                policy=policy,
                metrics=metrics,
                objective_value=None,
                objective_name=obj,
                policy_class="selective",
                details={
                    "first_stage": f_sorted,
                    "reviewer": reviewer,
                    "reason": "rounded_solution_violated_constraint",
                },
            )

        obj_val = metrics.J if obj == "J" else metrics.M
        return OptimizationResult(
            status="OPTIMAL",
            policy=policy,
            metrics=metrics,
            objective_value=float(obj_val),
            objective_name=obj,
            policy_class="selective",
            details={"first_stage": f_sorted, "reviewer": reviewer, "milp_status": int(res.status)},
        )

    if res.status == 2:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="selective",
            details={"first_stage": f_sorted, "reviewer": reviewer, "milp_status": int(res.status)},
        )

    return OptimizationResult(
        status="UNRESOLVED",
        policy=None,
        metrics=None,
        objective_value=None,
        objective_name=obj,
        policy_class="selective",
        details={
            "first_stage": f_sorted,
            "reviewer": reviewer,
            "milp_status": int(res.status),
            "message": str(res.message),
        },
    )


def solve_optimal_baseline(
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
    """Find best feasible baseline policy across layered policies + C(F; h) cascades.

    Reproduces the ``Baseline`` column reported in Tables 6 and 7.
    """
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim

    best_policy: PolicyType | None = None
    best_metrics: MetricResult | None = None
    best_obj = inf
    best_k = inf

    layered_res = solve_optimal_layered(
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
        tol=tol,
    )
    if layered_res.status == "OPTIMAL" and layered_res.metrics is not None:
        assert layered_res.objective_value is not None
        best_policy = layered_res.policy
        best_metrics = layered_res.metrics
        best_obj = layered_res.objective_value
        best_k = layered_res.metrics.K

    if m >= 2:
        for cascade in enumerate_flag_to_review_policies(m):
            cand_m = cascade.evaluate_metrics(q1_arr, q0_arr, cost_arr, omega, ell_m, ell_b)
            if cand_m.B > beta + tol:
                continue
            if obj == "J":
                assert alpha is not None
                if cand_m.M > alpha + tol:
                    continue
                cand_obj = cand_m.J
            else:
                assert budget is not None
                if cand_m.K > budget + tol:
                    continue
                cand_obj = cand_m.M

            if _is_better_result(cand_obj, cand_m.K, best_obj, best_k):
                best_policy = cascade
                best_metrics = cand_m
                best_obj = cand_obj
                best_k = cand_m.K

    if best_policy is None or best_metrics is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="baseline",
            details={"layered_status": layered_res.status},
        )

    return OptimizationResult(
        status="OPTIMAL",
        policy=best_policy,
        metrics=best_metrics,
        objective_value=float(best_obj),
        objective_name=obj,
        policy_class="baseline",
        details={"cascades_evaluated": max(0, m * (2 ** (m - 1) - 1))},
    )


def solve_global_optimal_policy(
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
    """Global Optimal Safeguard Policy (DAPOA — Algorithm 2, p. 20).

    Jointly searches all admissible layered screening rules (Algorithm 1) and all
    admissible selective verification pairs (F, h) (BLPs Eqs. 3.6-3.7).
    Propagates ``UNRESOLVED`` if any selective BLP fails to resolve cleanly.
    """
    q1_arr, q0_arr, cost_arr, obj = _validate_optimization_request(
        q1, q0, costs, omega, objective, alpha, beta, budget, ell_m, ell_b, tol
    )
    m = q1_arr.ndim

    best_policy: PolicyType | None = None
    best_metrics: MetricResult | None = None
    best_obj = inf
    best_k = inf

    layered_res = solve_optimal_layered(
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
    if layered_res.status == "OPTIMAL" and layered_res.metrics is not None:
        assert layered_res.objective_value is not None
        best_policy = layered_res.policy
        best_metrics = layered_res.metrics
        best_obj = layered_res.objective_value
        best_k = layered_res.metrics.K

    pairs: Sequence[tuple[Sequence[int], int]]
    if admissible_pairs is not None:
        pairs = admissible_pairs
    elif m >= 2:
        pairs = enumerate_selective_pairs(m)
    else:
        pairs = []

    feasible_pairs = 0
    for f_seq, h in pairs:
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
                details={"unresolved_pair": (tuple(f_seq), h), "sub_details": sub_res.details},
            )
        if sub_res.status == "OPTIMAL" and sub_res.metrics is not None:
            assert sub_res.objective_value is not None
            feasible_pairs += 1
            if _is_better_result(sub_res.objective_value, sub_res.metrics.K, best_obj, best_k):
                best_policy = sub_res.policy
                best_metrics = sub_res.metrics
                best_obj = sub_res.objective_value
                best_k = sub_res.metrics.K

    if best_policy is None or best_metrics is None:
        return OptimizationResult(
            status="INFEASIBLE",
            policy=None,
            metrics=None,
            objective_value=None,
            objective_name=obj,
            policy_class="full",
            details={"pairs_evaluated": len(pairs), "feasible_pairs": 0},
        )

    return OptimizationResult(
        status="OPTIMAL",
        policy=best_policy,
        metrics=best_metrics,
        objective_value=float(best_obj),
        objective_name=obj,
        policy_class="full",
        details={"pairs_evaluated": len(pairs), "feasible_pairs": feasible_pairs},
    )
