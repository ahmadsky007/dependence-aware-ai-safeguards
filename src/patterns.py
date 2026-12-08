"""Binary decision-pattern generation, Eq. (2.5) transformation, and marginalization.

Implements Section 2.2 (Eqs. 2.5-2.6) and Section 3.3.1 (Eq. 3.2) of
Li, Xu, & Zhao (2026), arXiv:2611.00386v1.

Convention:
    For m safeguards indexed 0, ..., m-1, a binary decision pattern is a tuple
    d = (d_0, ..., d_{m-1}) in {0, 1}^m in increasing safeguard index order
    (matching Table 5, p. 22), where 0 = ALLOW and 1 = BLOCK.
    The corresponding pattern PMF q_y is stored as an ndarray of shape (2,) * m
    so that q_y[d] == P_y(D = d).
"""

from __future__ import annotations

import itertools
from typing import Mapping, Sequence

import numpy as np

from src.copulas import Copula, validate_u


def generate_patterns(m: int) -> list[tuple[int, ...]]:
    """Generate all 2^m binary decision patterns in lexicographic order."""
    if m < 1:
        raise ValueError(f"Number of safeguards m must be >= 1, got {m}.")
    return list(itertools.product((0, 1), repeat=m))


def pattern_to_str(pattern: Sequence[int]) -> str:
    """Convert a binary tuple/sequence (e.g., (1, 0, 1, 0)) to bitstring '1010'."""
    bits = []
    for bit in pattern:
        if bit not in (0, 1):
            raise ValueError(f"Pattern entries must be 0 or 1, got {bit}.")
        bits.append(str(int(bit)))
    if not bits:
        raise ValueError("Pattern cannot be empty.")
    return "".join(bits)


def str_to_pattern(bitstring: str) -> tuple[int, ...]:
    """Convert a bitstring (e.g., '1010') to binary tuple (1, 0, 1, 0)."""
    if not bitstring or any(ch not in ("0", "1") for ch in bitstring):
        raise ValueError(f"Invalid binary pattern string: {bitstring!r}.")
    return tuple(int(ch) for ch in bitstring)


def pattern_to_index(pattern: Sequence[int]) -> int:
    """Map big-endian pattern (d_0, ..., d_{m-1}) to integer index in [0, 2^m - 1]."""
    if len(pattern) == 0:
        raise ValueError("Pattern cannot be empty.")
    idx = 0
    for bit in pattern:
        if bit not in (0, 1):
            raise ValueError(f"Pattern entries must be 0 or 1, got {bit}.")
        idx = (idx << 1) | int(bit)
    return idx


def index_to_pattern(index: int, m: int) -> tuple[int, ...]:
    """Map integer index in [0, 2^m - 1] to big-endian pattern tuple of length m."""
    if m < 1:
        raise ValueError(f"Number of safeguards m must be >= 1, got {m}.")
    if index < 0 or index >= (1 << m):
        raise ValueError(f"Pattern index {index} out of range [0, {(1 << m) - 1}].")
    return tuple((index >> (m - 1 - j)) & 1 for j in range(m))


def validate_pattern_pmf(q: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Validate a (2,) * m array represents a valid probability distribution."""
    arr = np.asarray(q, dtype=float)
    if arr.ndim < 1 or any(dim_len != 2 for dim_len in arr.shape):
        raise ValueError(f"Expected binary tensor shape (2,)*m, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Pattern PMF contains NaN or Inf.")
    if float(arr.min()) < -tol:
        raise ValueError(f"Pattern PMF has negative entry {float(arr.min())} below -tol ({-tol}).")
    total = float(arr.sum())
    if abs(total - 1.0) > tol:
        raise ValueError(f"Pattern PMF sums to {total}, expected 1.0 +/- {tol}.")
    return arr


def normalize_pattern_pmf(
    q: np.ndarray,
    neg_tol: float = 1e-7,
    sum_tol: float = 1e-5,
) -> np.ndarray:
    """Validate numerical tolerances and normalize a (2,) * m pattern PMF.

    Raises ValueError if any entry is below -neg_tol or if sum deviates from 1.0
    by more than sum_tol, preventing silent masking of broken copulas.
    """
    arr = np.asarray(q, dtype=float).copy()
    if arr.ndim < 1 or any(dim_len != 2 for dim_len in arr.shape):
        raise ValueError(f"Expected binary tensor shape (2,)*m, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Pattern PMF contains NaN or Inf.")
    min_val = float(arr.min())
    if min_val < -neg_tol:
        raise ValueError(f"Pattern probability {min_val} < -neg_tol ({-neg_tol}).")
    total_raw = float(arr.sum())
    if abs(total_raw - 1.0) > sum_tol:
        raise ValueError(f"Raw pattern sum {total_raw} deviates from 1.0 by more than {sum_tol}.")
    arr[arr < 0.0] = 0.0
    total = float(arr.sum())
    if total <= 0.0:
        raise ValueError("Pattern PMF sum must be strictly positive.")
    return arr / total


def pattern_pmf_to_dict(q: np.ndarray) -> dict[tuple[int, ...], float]:
    """Convert a (2,) * m PMF tensor to a dict keyed by all 2^m pattern tuples."""
    arr = validate_pattern_pmf(q)
    return {d: float(arr[d]) for d in generate_patterns(arr.ndim)}


def dict_to_pattern_pmf(mapping: Mapping[tuple[int, ...], float], m: int) -> np.ndarray:
    """Convert a complete 2^m pattern mapping into a validated (2,) * m tensor."""
    expected = generate_patterns(m)
    if set(mapping.keys()) != set(expected):
        missing = set(expected) - set(mapping.keys())
        extra = set(mapping.keys()) - set(expected)
        raise ValueError(f"Pattern mapping keys mismatch: missing={len(missing)}, extra={len(extra)}.")
    arr = np.zeros((2,) * m, dtype=float)
    for d in expected:
        arr[d] = float(mapping[d])
    return validate_pattern_pmf(arr)


def copula_to_pattern_pmf_direct(
    copula: Copula,
    p_block: Sequence[float] | np.ndarray,
    neg_tol: float = 1e-7,
    sum_tol: float = 1e-5,
) -> np.ndarray:
    """Compute all 2^m pattern probabilities directly via Eq. (2.5) inclusion-exclusion.

    Reference implementation:
        q_y(d) = sum_{eps in {0,1}^m} (-1)^|eps| C_y(u_{1y}(d_1 - eps_1), ..., u_{my}(d_m - eps_m))
    where u_{jy}(-1) = 0 (vanishing by groundedness), u_{jy}(0) = 1 - p_{jy}, u_{jy}(1) = 1.
    """
    p = validate_u(p_block, dim=copula.dim)
    u0 = 1.0 - p
    m = copula.dim
    q = np.zeros((2,) * m, dtype=float)
    for d in generate_patterns(m):
        total = 0.0
        for eps in generate_patterns(m):
            if any(dj - ej < 0 for dj, ej in zip(d, eps)):
                continue  # u_{jy}(-1) = 0 => copula is 0 by groundedness
            u = np.array([u0[j] if (dj - ej) == 0 else 1.0 for j, (dj, ej) in enumerate(zip(d, eps))])
            sign = -1.0 if (sum(eps) % 2 == 1) else 1.0
            total += sign * copula.cdf(u)
        q[d] = total
    return normalize_pattern_pmf(q, neg_tol=neg_tol, sum_tol=sum_tol)


def copula_to_pattern_pmf(
    copula: Copula,
    p_block: Sequence[float] | np.ndarray,
    neg_tol: float = 1e-7,
    sum_tol: float = 1e-5,
) -> np.ndarray:
    """Compute all 2^m pattern probabilities via O(m 2^m) axis-wise finite differences.

    Evaluates C_y only once at each of the 2^m corners {1 - p_{jy}, 1}^m, then applies
    backward differences along each axis j = 0, ..., m-1. Mathematically identical to
    Eq. (2.5) while using 2^m CDF calls instead of 3^m / 4^m calls.
    """
    p = validate_u(p_block, dim=copula.dim)
    u0 = 1.0 - p
    m = copula.dim
    cdf_grid = np.zeros((2,) * m, dtype=float)
    for x in generate_patterns(m):
        u = np.array([u0[j] if xj == 0 else 1.0 for j, xj in enumerate(x)])
        cdf_grid[x] = copula.cdf(u)

    q = cdf_grid.copy()
    for axis in range(m):
        view = np.moveaxis(q, axis, -1)
        view[..., 1] = view[..., 1] - view[..., 0]
    return normalize_pattern_pmf(q, neg_tol=neg_tol, sum_tol=sum_tol)


def marginal_blocking_probs(q: np.ndarray) -> np.ndarray:
    """Recover marginal blocking probabilities p_{jy} = P_y(D_j = 1) from q_y."""
    arr = validate_pattern_pmf(q)
    m = arr.ndim
    return np.array(
        [float(arr.sum(axis=tuple(k for k in range(m) if k != j))[1]) for j in range(m)],
        dtype=float,
    )


def subset_allow_prob(q: np.ndarray, subset: Sequence[int] | set[int]) -> float:
    """Compute a_y(S) = P_y(D_j = 0 for all j in S), with a_y(empty) = 1.0 (Eq. 3.2)."""
    arr = validate_pattern_pmf(q)
    m = arr.ndim
    unique_idx = sorted(set(subset))
    if any(j < 0 or j >= m for j in unique_idx):
        raise ValueError(f"Subset indices must lie in [0, {m - 1}], got {unique_idx}.")
    if not unique_idx:
        return 1.0
    slicer: list[int | slice] = [slice(None)] * m
    for j in unique_idx:
        slicer[j] = 0
    return float(np.sum(arr[tuple(slicer)]))


def all_subset_allow_probs(q: np.ndarray) -> np.ndarray:
    """Compute a_y(S) for all 2^m subsets S in O(m 2^m) time.

    Returns an array of length 2^m indexed by bitmask s_mask where bit j is 1 iff j in S.
    """
    arr = validate_pattern_pmf(q).copy()
    m = arr.ndim
    for axis in range(m):
        view = np.moveaxis(arr, axis, -1)
        allow_zero = view[..., 0].copy()
        marginal_sum = allow_zero + view[..., 1]
        view[..., 0] = marginal_sum  # j not in S: sum over d_j in {0, 1}
        view[..., 1] = allow_zero    # j in S: fix d_j == 0
    # Transpose so axis 0 becomes LSB (bit 0) and axis m-1 becomes MSB (bit m-1)
    return np.transpose(arr, tuple(reversed(range(m)))).reshape(-1)


def first_stage_and_reviewer_probs(
    q: np.ndarray,
    first_stage: Sequence[int],
    reviewer: int,
) -> tuple[dict[tuple[int, ...], float], dict[tuple[int, ...], float]]:
    """Compute Eq. (2.6) first-stage probabilities s_y(w) and joint block probs t_y(w).

    Args:
        q: Pattern PMF tensor of shape (2,) * m.
        first_stage: Nonempty sequence of 0-based safeguard indices F (canonically sorted).
        reviewer: 0-based reviewer index h not in F.

    Returns:
        (s_y, t_y) dictionaries keyed by w in {0, 1}^{|F|} in increasing index order of F.
    """
    arr = validate_pattern_pmf(q)
    m = arr.ndim
    f_sorted = tuple(sorted(set(first_stage)))
    if not f_sorted or len(f_sorted) != len(first_stage):
        raise ValueError(f"first_stage must be a nonempty set of distinct indices, got {first_stage}.")
    if any(j < 0 or j >= m for j in f_sorted):
        raise ValueError(f"first_stage indices must lie in [0, {m - 1}], got {f_sorted}.")
    if reviewer < 0 or reviewer >= m or reviewer in f_sorted:
        raise ValueError(f"reviewer {reviewer} must lie in [0, {m - 1}] and not be in {f_sorted}.")

    # Marginalize out safeguards not in F union {reviewer}
    keep_axes = sorted(f_sorted + (reviewer,))
    sum_axes = tuple(j for j in range(m) if j not in keep_axes)
    marg = arr.sum(axis=sum_axes) if sum_axes else arr

    # Reorder kept axes as (*f_sorted, reviewer)
    perm = [keep_axes.index(j) for j in f_sorted] + [keep_axes.index(reviewer)]
    aligned = np.transpose(marg, perm)

    s_y: dict[tuple[int, ...], float] = {}
    t_y: dict[tuple[int, ...], float] = {}
    for w in generate_patterns(len(f_sorted)):
        s_y[w] = float(aligned[w].sum())
        t_y[w] = float(aligned[w + (1,)])
    return s_y, t_y
