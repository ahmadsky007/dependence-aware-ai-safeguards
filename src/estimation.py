"""Direct 2^m pattern PMF estimators, Dirichlet/Empirical-Bayes smoothing, and CV selection.

Implements Extension A (Research Question RQ4) for Li, Xu, & Zhao (2026):
direct nonparametric estimation of all 2^m binary safeguard outcome patterns,
uniform Dirichlet posterior mean smoothing, marginal-preserving Empirical-Bayes
shrinkage toward an independence (or parametric copula) prior, proper scoring
rules, and user-clustered K-fold cross-validation.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd

from src.copulas import IndependenceCopula
from src.patterns import copula_to_pattern_pmf, validate_pattern_pmf


def counts_from_binary_matrix(d_matrix: Sequence[Sequence[int]] | np.ndarray) -> np.ndarray:
    """Convert an (N, m) matrix of binary decisions in {0, 1} into a (2,)*m count tensor."""
    arr = np.asarray(d_matrix, dtype=int)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D binary matrix, got shape {arr.shape}.")
    if np.any((arr != 0) & (arr != 1)):
        raise ValueError("Decision matrix entries must all lie in {0, 1}.")
    m = arr.shape[1]
    counts = np.zeros((2,) * m, dtype=float)
    # Vectorized flat indexing mirrors big-endian tuple coordinates (d_0, ..., d_{m-1})
    weights = 1 << np.arange(m - 1, -1, -1, dtype=int)
    flat_idx = arr @ weights
    hist = np.bincount(flat_idx, minlength=1 << m).astype(float)
    return hist.reshape((2,) * m)


def _validate_counts_tensor(counts: np.ndarray) -> np.ndarray:
    """Validate shape (2,)*m, non-negativity, and strictly positive total count N."""
    arr = np.asarray(counts, dtype=float)
    if arr.ndim < 1 or any(dim != 2 for dim in arr.shape):
        raise ValueError(f"Expected binary tensor shape (2,)*m, got {arr.shape}.")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("Count tensor must be finite and non-negative.")
    if float(arr.sum()) <= 0.0:
        raise ValueError("Count tensor must have positive total count N > 0.")
    return arr


def empirical_pattern_pmf(counts: np.ndarray) -> np.ndarray:
    """Compute direct plug-in MLE pattern PMF q_hat(d) = n(d) / N."""
    c = _validate_counts_tensor(counts)
    return validate_pattern_pmf(c / float(c.sum()))


def dirichlet_pattern_pmf(
    counts: np.ndarray,
    alpha: float | np.ndarray = 0.5,
) -> np.ndarray:
    """Compute Dirichlet posterior mean q_hat(d) = (n(d) + alpha(d)) / (N + sum(alpha)).

    Common symmetric priors for 2^m patterns:
      - alpha = 0.0: unsmoothed empirical MLE
      - alpha = 0.5: Jeffreys reference prior
      - alpha = 1.0: uniform Laplace add-one prior
    """
    c = _validate_counts_tensor(counts)
    n_total = float(c.sum())
    if np.ndim(alpha) == 0:
        a_scalar = float(alpha)
        if not np.isfinite(a_scalar) or a_scalar < 0.0:
            raise ValueError(f"Scalar Dirichlet concentration alpha must be >= 0, got {a_scalar}.")
        a_arr = np.full(c.shape, a_scalar, dtype=float)
    else:
        a_arr = np.asarray(alpha, dtype=float)
        if a_arr.shape != c.shape:
            raise ValueError(f"Dirichlet prior shape {a_arr.shape} != counts shape {c.shape}.")
        if not np.all(np.isfinite(a_arr)) or np.any(a_arr < 0.0):
            raise ValueError("Dirichlet concentration tensor must be finite and >= 0.")
    denom = n_total + float(a_arr.sum())
    if denom <= 0.0:
        raise ValueError("Total posterior mass N + sum(alpha) must be strictly positive.")
    return validate_pattern_pmf((c + a_arr) / denom)


def independence_prior_pmf(counts: np.ndarray, marginal_eps: float = 0.5) -> np.ndarray:
    """Build strictly positive product-of-marginals prior q^Indep from smoothed counts."""
    c = _validate_counts_tensor(counts)
    if not np.isfinite(marginal_eps) or marginal_eps <= 0.0:
        raise ValueError(f"marginal_eps must be > 0 to avoid zero marginals, got {marginal_eps}.")
    n_total = float(c.sum())
    m = c.ndim
    p_marg = np.array(
        [
            (float(c.sum(axis=tuple(k for k in range(m) if k != j))[1]) + float(marginal_eps))
            / (n_total + 2.0 * float(marginal_eps))
            for j in range(m)
        ],
        dtype=float,
    )
    return copula_to_pattern_pmf(IndependenceCopula(m), p_marg)


def shrinkage_pattern_pmf(
    counts: np.ndarray,
    prior_pmf: np.ndarray,
    strength: float,
) -> np.ndarray:
    """Empirical-Bayes Dirichlet shrinkage toward an informative prior PMF:

        q_EB(d) = (n(d) + strength * prior_pmf(d)) / (N + strength)
    """
    c = _validate_counts_tensor(counts)
    q_prior = validate_pattern_pmf(prior_pmf)
    if q_prior.shape != c.shape:
        raise ValueError(f"Prior shape {q_prior.shape} != counts shape {c.shape}.")
    lam = float(strength)
    if not np.isfinite(lam) or lam < 0.0:
        raise ValueError(f"Shrinkage strength must be finite and >= 0, got {lam}.")
    n_total = float(c.sum())
    return validate_pattern_pmf((c + lam * q_prior) / (n_total + lam))


def score_pattern_pmf(
    q_pred: np.ndarray,
    eval_counts_or_probs: np.ndarray,
    eps: float = 1e-12,
) -> dict[str, float]:
    """Compute held-out log_loss, brier_score, tv_distance, l1_distance, kl_div, and unseen zeros.

    Note:
        `eval_counts_or_probs` can be an empirical count tensor (N >= 1) or a reference PMF
        tensor summing to 1.0. For proper scoring rules:
          - log_loss = -sum_d p_eval(d) * log(max(q_pred(d), eps))
          - brier_score = 1 - 2 * sum_d p_eval(d) * q_pred(d) + sum_d q_pred(d)^2
          - kl_div = sum_{d: p_eval(d) > 0} p_eval(d) * log(p_eval(d) / max(q_pred(d), eps))
    """
    q = validate_pattern_pmf(q_pred)
    target = np.asarray(eval_counts_or_probs, dtype=float)
    if target.shape != q.shape:
        raise ValueError(f"Evaluation tensor shape {target.shape} != predicted shape {q.shape}.")
    if np.any(target < 0.0) or not np.all(np.isfinite(target)):
        raise ValueError("Evaluation tensor must be finite and non-negative.")
    tot = float(target.sum())
    if tot <= 0.0:
        raise ValueError("Evaluation tensor must have positive sum.")

    p_eval = target / tot
    q_clipped = np.maximum(q, float(eps))
    log_loss = float(-np.sum(p_eval * np.log(q_clipped)))
    brier_score = float(1.0 - 2.0 * np.sum(p_eval * q) + np.sum(q**2))
    l1_dist = float(np.sum(np.abs(q - p_eval)))
    tv_dist = 0.5 * l1_dist

    pos = p_eval > 0.0
    kl_div = float(np.sum(p_eval[pos] * np.log(p_eval[pos] / q_clipped[pos])))
    unseen_mass = float(np.sum(target[(target > 0.0) & (q <= eps)]))

    return {
        "log_loss": log_loss,
        "brier_score": brier_score,
        "tv_distance": tv_dist,
        "l1_distance": l1_dist,
        "kl_div": kl_div,
        "unseen_zero_events": unseen_mass,
    }


def _make_group_folds(
    n_rows: int,
    user_ids: Sequence[str] | None,
    n_folds: int,
    seed: int,
) -> list[np.ndarray]:
    """Partition row indices into K user-disjoint folds (or random row folds if user_ids is None)."""
    rng = np.random.default_rng(seed)
    if user_ids is None:
        perm = rng.permutation(n_rows)
        k = min(n_folds, n_rows)
        if k < 2:
            raise ValueError("Need at least 2 observations for cross-validation.")
        return [np.asarray(chunk, dtype=int) for chunk in np.array_split(perm, k)]

    if len(user_ids) != n_rows:
        raise ValueError(f"Length of user_ids ({len(user_ids)}) != n_rows ({n_rows}).")
    uid_arr = np.asarray(user_ids, dtype=object)
    unique_users = np.unique(uid_arr)
    k = min(n_folds, len(unique_users))
    if k < 2:
        raise ValueError("Need at least 2 distinct users for user-clustered cross-validation.")
    shuffled_users = rng.permutation(unique_users)
    user_folds = np.array_split(shuffled_users, k)
    return [np.where(np.isin(uid_arr, uf))[0] for uf in user_folds]


def select_smoothing_cv(
    d_matrix: Sequence[Sequence[int]] | np.ndarray,
    user_ids: Sequence[str] | None,
    estimator_kind: str,
    grid: Sequence[float],
    *,
    n_folds: int = 5,
    metric: str = "log_loss",
    prior_pmf_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    marginal_eps: float = 0.5,
    seed: int = 42,
) -> tuple[float, pd.DataFrame]:
    """Select smoothing hyperparameter via K-fold CV (user-clustered when user_ids provided).

    Args:
        d_matrix: Calibration binary matrix of shape (N, m).
        user_ids: Optional length-N sequence of cluster IDs so identical users stay together.
        estimator_kind: ``'dirichlet'``, ``'eb_indep'``, or ``'eb_custom'``.
        grid: Non-empty candidate hyperparameter values (alpha_0 for Dirichlet; lambda for EB).
        n_folds: Number of CV folds (capped at sample/user count).
        metric: Validation score key to minimize (``'log_loss'``, ``'brier_score'``, or ``'tv_distance'``).
        prior_pmf_fn: Callable ``(train_counts) -> prior_pmf`` used when ``estimator_kind == 'eb_custom'``.
        marginal_eps: Laplace smoothing on marginals when building ``independence_prior_pmf``.
        seed: Random seed controlling fold assignment.

    Returns:
        ``(best_param, cv_summary_df)``.
    """
    arr = np.asarray(d_matrix, dtype=int)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ValueError(f"Expected non-empty 2D d_matrix, got shape {arr.shape}.")
    if not grid:
        raise ValueError("Hyperparameter grid cannot be empty.")
    if estimator_kind not in ("dirichlet", "eb_indep", "eb_custom"):
        raise ValueError(f"Unknown estimator_kind {estimator_kind!r}.")
    if estimator_kind == "eb_custom" and prior_pmf_fn is None:
        raise ValueError("prior_pmf_fn must be provided when estimator_kind='eb_custom'.")
    if metric not in ("log_loss", "brier_score", "tv_distance"):
        raise ValueError(f"Unsupported CV metric {metric!r}.")

    folds = _make_group_folds(arr.shape[0], user_ids, n_folds=n_folds, seed=seed)
    all_idx = np.arange(arr.shape[0], dtype=int)

    # Precompute fold train/val count tensors (and custom prior once per fold) cleanly
    fold_cache: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
    for val_idx in folds:
        tr_mask = np.ones(arr.shape[0], dtype=bool)
        tr_mask[val_idx] = False
        tr_counts = counts_from_binary_matrix(arr[tr_mask])
        val_counts = counts_from_binary_matrix(arr[all_idx[val_idx]])
        if estimator_kind == "eb_indep":
            pr = independence_prior_pmf(tr_counts, marginal_eps=marginal_eps)
        elif estimator_kind == "eb_custom":
            assert prior_pmf_fn is not None
            pr = validate_pattern_pmf(prior_pmf_fn(tr_counts))
        else:
            pr = None
        fold_cache.append((tr_counts, val_counts, pr))

    cv_rows: list[dict[str, float]] = []
    for param in grid:
        p_val = float(param)
        weighted_num = 0.0
        weighted_den = 0.0
        for tr_counts, val_counts, pr in fold_cache:
            if estimator_kind == "dirichlet":
                q_hat = dirichlet_pattern_pmf(tr_counts, alpha=p_val)
            else:
                assert pr is not None
                q_hat = shrinkage_pattern_pmf(tr_counts, pr, strength=p_val)
            scores = score_pattern_pmf(q_hat, val_counts)
            w_n = float(val_counts.sum())
            weighted_num += w_n * scores[metric]
            weighted_den += w_n
        mean_score = weighted_num / weighted_den
        cv_rows.append({"param": p_val, "cv_score": mean_score})

    cv_df = pd.DataFrame(cv_rows)
    best_idx = int(cv_df["cv_score"].idxmin())
    best_param = float(cv_df.loc[best_idx, "param"])
    return best_param, cv_df
