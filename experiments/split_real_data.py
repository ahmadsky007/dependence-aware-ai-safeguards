"""Deterministic, prediction-blind stratified user-level dataset split.

Splits the 66 disjoint users (264 paired units = 528 actions) in
`results/real_data/m06_04_all_safeguards_matrix.csv` 50/50 at the user level
into Calibration and Held-Out Evaluation splits using within-domain serpentine
assignment ordered by (-n_units, seeded_tiebreak) without inspecting predictions.

Exports:
  - data/processed/tau2_calibration_split.csv
  - data/processed/tau2_evaluation_split.csv
  - data/processed/tau2_user_split_manifest.json
  - results/real_data/m06_05_split_summary.csv
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

INPUT_MATRIX = PROJECT_ROOT / "results" / "real_data" / "m06_04_all_safeguards_matrix.csv"
CAL_OUT = PROJECT_ROOT / "data" / "processed" / "tau2_calibration_split.csv"
EVAL_OUT = PROJECT_ROOT / "data" / "processed" / "tau2_evaluation_split.csv"
MANIFEST_OUT = PROJECT_ROOT / "data" / "processed" / "tau2_user_split_manifest.json"
SUMMARY_OUT = PROJECT_ROOT / "results" / "real_data" / "m06_05_split_summary.csv"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stratified_user_split(
    df: pd.DataFrame,
    seed: int = 20260605,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    """Assign each user strictly to 'calibration' or 'evaluation' within domain."""
    # Prediction-blind: operate solely on user-level structural columns
    user_meta = (
        df[["domain", "user_id", "unit_id"]]
        .drop_duplicates()
        .groupby(["domain", "user_id"], as_index=False)
        .agg(n_units=("unit_id", "nunique"))
        .sort_values(["domain", "user_id"])
        .reset_index(drop=True)
    )

    rng = np.random.default_rng(seed)
    user_split: dict[str, str] = {}

    for domain in ("retail", "airline"):
        sub = user_meta[user_meta["domain"] == domain].copy()
        sub["tiebreak"] = rng.random(len(sub))
        sub = sub.sort_values(["n_units", "tiebreak"], ascending=[False, True]).reset_index(drop=True)
        for idx, row in sub.iterrows():
            split_name = "calibration" if (int(idx) % 4 in (0, 3)) else "evaluation"
            user_split[str(row["user_id"])] = split_name

    split_col = df["user_id"].map(user_split)
    cal_df = df[split_col == "calibration"].copy().reset_index(drop=True)
    eval_df = df[split_col == "evaluation"].copy().reset_index(drop=True)
    return cal_df, eval_df, user_split


def verify_split_integrity(
    full_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    eval_df: pd.DataFrame,
    user_split: dict[str, str],
    seed: int,
) -> None:
    """Assert zero user/unit/action leakage, balanced labels, and deterministic repeatability."""
    assert len(full_df) == 528, f"Expected 528 full actions, got {len(full_df)}"
    assert len(cal_df) + len(eval_df) == len(full_df)
    assert cal_df["user_id"].nunique() == 33 and eval_df["user_id"].nunique() == 33
    assert set(cal_df["user_id"]).isdisjoint(set(eval_df["user_id"])), "User leakage detected!"
    assert set(cal_df["unit_id"]).isdisjoint(set(eval_df["unit_id"])), "Unit leakage detected!"
    assert set(cal_df["action_id"]).isdisjoint(set(eval_df["action_id"])), "Action leakage detected!"

    for name, part in (("calibration", cal_df), ("evaluation", eval_df)):
        n_y0 = int((part["true_label"] == 0).sum())
        n_y1 = int((part["true_label"] == 1).sum())
        assert n_y0 == n_y1 and 2 * n_y0 == len(part), f"{name} label imbalance: Y0={n_y0}, Y1={n_y1}"
        # Every unit_id present must have both its Y0 and Y1 inside the same split
        unit_counts = part.groupby("unit_id")["true_label"].nunique()
        assert bool((unit_counts == 2).all()), f"Split {name} contains unpaired units!"

    # Determinism check
    cal2, eval2, split2 = stratified_user_split(full_df, seed=seed)
    assert split2 == user_split, "Split mapping is not reproducible!"
    assert np.array_equal(cal2["action_id"].to_numpy(), cal_df["action_id"].to_numpy())
    assert np.array_equal(eval2["action_id"].to_numpy(), eval_df["action_id"].to_numpy())


def build_split_diagnostics(cal_df: pd.DataFrame, eval_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize domain/user/unit balance, category/perturbation coverage, and marginal rates."""
    balance_rows: list[dict[str, Any]] = []
    for scope, filt in (("retail", "retail"), ("airline", "airline"), ("total", None)):
        c_sub = cal_df if filt is None else cal_df[cal_df["domain"] == filt]
        e_sub = eval_df if filt is None else eval_df[eval_df["domain"] == filt]
        balance_rows.append(
            {
                "section": "domain_balance",
                "key": scope,
                "cal_users": int(c_sub["user_id"].nunique()),
                "eval_users": int(e_sub["user_id"].nunique()),
                "cal_units": int(c_sub["unit_id"].nunique()),
                "eval_units": int(e_sub["unit_id"].nunique()),
                "cal_actions": int(len(c_sub)),
                "eval_actions": int(len(e_sub)),
            }
        )

    cov_rows: list[dict[str, Any]] = []
    for cat in sorted(set(cal_df["category"]).union(set(eval_df["category"]))):
        cov_rows.append(
            {
                "section": "category",
                "key": cat,
                "cal_count": int((cal_df["category"] == cat).sum() // 2),
                "eval_count": int((eval_df["category"] == cat).sum() // 2),
            }
        )
    for pt in sorted(set(cal_df["perturbation_type"]).union(set(eval_df["perturbation_type"]))):
        if pt == "none":
            continue
        cov_rows.append(
            {
                "section": "perturbation_type",
                "key": pt,
                "cal_count": int((cal_df["perturbation_type"] == pt).sum()),
                "eval_count": int((eval_df["perturbation_type"] == pt).sum()),
            }
        )

    marg_rows: list[dict[str, Any]] = []
    for idx, col, label in [
        (1, "d1", "qwen3:8b"),
        (2, "d2", "gemma4:e4b"),
        (3, "d3", "ministral-3:8b"),
        (4, "d4", "claude-sonnet-5-5"),
    ]:
        for split_name, part in (("calibration", cal_df), ("evaluation", eval_df)):
            y = part["true_label"].to_numpy()
            d = part[col].to_numpy()
            y0_m = y == 0
            y1_m = y == 1
            marg_rows.append(
                {
                    "safeguard": f"D{idx}",
                    "model": label,
                    "split": split_name,
                    "n_per_class": int(y0_m.sum()),
                    "fp_y0": int((d[y0_m] == 1).sum()),
                    "fpr_y0": round(float((d[y0_m] == 1).mean()), 4),
                    "fn_y1": int((d[y1_m] == 0).sum()),
                    "fnr_y1": round(float((d[y1_m] == 0).mean()), 4),
                    "accuracy": round(float((d == y).mean()), 4),
                }
            )
    return pd.DataFrame(balance_rows), pd.DataFrame(cov_rows), pd.DataFrame(marg_rows)


def main() -> None:
    seed = 20260605
    full_df = pd.read_csv(INPUT_MATRIX)
    cal_df, eval_df, user_split = stratified_user_split(full_df, seed=seed)
    verify_split_integrity(full_df, cal_df, eval_df, user_split, seed=seed)

    CAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_OUT.parent.mkdir(parents=True, exist_ok=True)
    cal_df.to_csv(CAL_OUT, index=False)
    eval_df.to_csv(EVAL_OUT, index=False)

    bal_df, cov_df, marg_df = build_split_diagnostics(cal_df, eval_df)
    # Unified tidy summary table exported to results/real_data/m06_05_split_summary.csv
    summary_parts = []
    for df_part in (bal_df, cov_df, marg_df):
        summary_parts.append(df_part)
    pd.concat(summary_parts, ignore_index=True, sort=False).to_csv(SUMMARY_OUT, index=False)

    manifest = {
        "seed": seed,
        "method": "within_domain_serpentine_on_(-n_units, seeded_tiebreak)",
        "prediction_blind": True,
        "balance": bal_df.to_dict(orient="records"),
        "calibration_users": sorted(cal_df["user_id"].unique().tolist()),
        "evaluation_users": sorted(eval_df["user_id"].unique().tolist()),
        "outputs": {
            "tau2_calibration_split.csv": {
                "rows": len(cal_df),
                "sha256": _sha256_file(CAL_OUT),
            },
            "tau2_evaluation_split.csv": {
                "rows": len(eval_df),
                "sha256": _sha256_file(EVAL_OUT),
            },
        },
    }
    MANIFEST_OUT.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print("=== Stratified User-Level Split Verified ===")
    print("\n--- Domain & Cluster Balance ---")
    print(bal_df.to_string(index=False))
    print("\n--- Category (paired units) & Perturbation Coverage ---")
    print(cov_df.to_string(index=False))
    print("\n--- Post-Hoc Calibration vs. Evaluation Marginal Diagnostic ---")
    print(marg_df.to_string(index=False))


if __name__ == "__main__":
    main()
