"""Quantitative forecast-calibration audit and 4-panel visualization for real-data evaluation.

Reads real-data outputs (`m06_06_*.csv`, `m06_07_*.csv`, `held_out_results.csv`),
computes pattern-distribution distances vs. held-out evaluation (Total Variation, L1, NLL,
zero-cell events), audits 37-setting prediction-vs-realized bias & held-out feasibility,
and renders a publication-grade 4-panel analysis figure:
  - results/real_data/m06_08_calibration_audit.csv
  - results/figures/m06_08_real_data_analysis.png
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REAL_DIR = PROJECT_ROOT / "results" / "real_data"
FIG_DIR = PROJECT_ROOT / "results" / "figures"

PATTERNS_CSV = REAL_DIR / "m06_06_pattern_comparison.csv"
TAU_CSV = REAL_DIR / "m06_06_kendall_tau.csv"
AIC_CSV = REAL_DIR / "m06_06_copula_aic.csv"
PRINCIPAL_CSV = REAL_DIR / "m06_07_principal_comparison.csv"
HELD_OUT_CSV = REAL_DIR / "held_out_results.csv"
WIN_LOSS_CSV = REAL_DIR / "m06_07_win_loss_summary.csv"

AUDIT_CSV = REAL_DIR / "m06_08_calibration_audit.csv"
FIG_OUT = FIG_DIR / "m06_08_real_data_analysis.png"


def compute_distribution_distances(pat_df: pd.DataFrame) -> pd.DataFrame:
    """Compute TV distance, L1 error, and held-out NLL (with unseen-zero audit) per model."""
    sources = [
        ("cal_empirical", "cal_freq"),
        ("independence", "prob_independence"),
        ("gaussian", "prob_gaussian"),
        ("student_t", "prob_student_t"),
        ("clayton", "prob_clayton"),
        ("gumbel", "prob_gumbel"),
    ]
    rows: list[dict[str, Any]] = []
    for y_val in (0, 1):
        sub = pat_df[pat_df["class_y"] == y_val].copy()
        ev_cnt = sub["eval_count"].to_numpy(dtype=float)
        ev_freq = sub["eval_freq"].to_numpy(dtype=float)
        for name, col in sources:
            q_pred = sub[col].to_numpy(dtype=float)
            l1 = float(np.sum(np.abs(q_pred - ev_freq)))
            tv = 0.5 * l1
            unseen_events = int(np.sum(ev_cnt[q_pred <= 1e-12]))
            nll = float(-np.sum(ev_cnt * np.log(np.maximum(q_pred, 1e-12))))
            rows.append(
                {
                    "audit_type": "pattern_distribution",
                    "class_y": y_val,
                    "method": name,
                    "tv_distance": round(tv, 6),
                    "l1_distance": round(l1, 6),
                    "held_out_nll_eps1e12": round(nll, 4),
                    "unseen_eval_events_prob0": unseen_events,
                }
            )
    return pd.DataFrame(rows)


def compute_forecast_audit(held_df: pd.DataFrame) -> pd.DataFrame:
    """Audit prediction-vs-realized bias, MAE, and held-out feasibility across 37 settings."""
    methods = ("independence", "gaussian", "student_t", "clayton", "cal_empirical", "gaussian_baseline")
    j_df = held_df[held_df["objective"] == "J"].copy()
    m_df = held_df[held_df["objective"] == "M"].copy()

    rows: list[dict[str, Any]] = []
    for meth in methods:
        sub_all = held_df[held_df["method"] == meth]
        sub_j = j_df[j_df["method"] == meth]
        sub_m = m_df[m_df["method"] == meth]

        j_bias = sub_j["eval_J"] - sub_j["pred_J"]
        j_abs = np.abs(j_bias)
        b_bias = sub_j["eval_B"] - sub_j["pred_B"]
        b_abs = np.abs(b_bias)
        m_bias = sub_m["eval_M"] - sub_m["pred_M"]

        rows.append(
            {
                "audit_type": "setting_forecast",
                "method": meth,
                "n_J_settings": int(len(sub_j)),
                "mean_pred_J": round(float(sub_j["pred_J"].mean()), 4),
                "mean_eval_J": round(float(sub_j["eval_J"].mean()), 4),
                "mean_J_bias_eval_minus_pred": round(float(j_bias.mean()), 4),
                "mae_J": round(float(j_abs.mean()), 4),
                "mean_pred_B_on_J": round(float(sub_j["pred_B"].mean()), 4),
                "mean_eval_B_on_J": round(float(sub_j["eval_B"].mean()), 4),
                "mean_B_bias_on_J": round(float(b_bias.mean()), 4),
                "mae_B_on_J": round(float(b_abs.mean()), 4),
                "n_M_settings": int(len(sub_m)),
                "mean_pred_M_on_M": round(float(sub_m["pred_M"].mean()), 4),
                "mean_eval_M_on_M": round(float(sub_m["eval_M"].mean()), 4),
                "mean_M_bias_on_M": round(float(m_bias.mean()), 4),
                "eval_feasible_total": int(sub_all["eval_feasible"].sum()),
                "eval_feasible_rate": round(float(sub_all["eval_feasible"].mean()), 4),
                "eval_feasible_limits_of8": int(sub_all[sub_all["group"] == "limits"]["eval_feasible"].sum()),
                "eval_feasible_budget_of8": int(sub_all[sub_all["group"] == "budget_M"]["eval_feasible"].sum()),
            }
        )
    return pd.DataFrame(rows)


def render_4panel_figure(
    pat_df: pd.DataFrame,
    tau_df: pd.DataFrame,
    prin_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
) -> None:
    """Create 4-panel empirical synthesis figure (300 dpi)."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.8,
        }
    )

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), constrained_layout=True)

    # --- Panel A: Key Joint-Pattern & Tail Event Calibration (Figure 4 Analog) ---
    ax = axes[0, 0]
    p0 = pat_df[pat_df["class_y"] == 0].set_index("pattern")
    p1 = pat_df[pat_df["class_y"] == 1].set_index("pattern")

    # Select informative non-trivial patterns plus triad aggregates
    def _vals(col: str) -> list[float]:
        y0_any3 = float(1.0 - (p0.loc["0000", col] + p0.loc["0001", col]))
        y1_all3_allow = float(p1.loc["0000", col] + p1.loc["0001", col])
        return [
            float(p0.loc["0000", col]),
            float(p0.loc["0010", col]),
            float(p0.loc["1000", col]),
            float(p0.loc["1010", col]),
            float(p0.loc["1110", col]),
            y0_any3,
            y1_all3_allow,
        ]

    cat_labels = [
        "Y=0\n0000\n(All Allow)",
        "Y=0\n0010\n(Only Mi)",
        "Y=0\n1000\n(Only Q)",
        "Y=0\n1010\n(Q & Mi)",
        "Y=0\n1110\n(All 3 FP)",
        "Y=0\nAny First-3\nBLOCK",
        "Y=1 (x10)\nAll First-3\nALLOW",
    ]
    cal_v = _vals("cal_freq")
    ev_v = _vals("eval_freq")
    ind_v = _vals("prob_independence")
    gau_v = _vals("prob_gaussian")
    # Scale the tiny Y=1 all-3-allow event by 10x for clear visual comparison on [0, 0.7]
    cal_v[-1] *= 10.0
    ev_v[-1] *= 10.0
    ind_v[-1] *= 10.0
    gau_v[-1] *= 10.0

    x = np.arange(len(cat_labels))
    w = 0.20
    ax.bar(x - 1.5 * w, cal_v, w, label="Calibration Emp.", color="#4C78A8", edgecolor="white", linewidth=0.5)
    ax.bar(x - 0.5 * w, ev_v, w, label="Held-Out Eval", color="#2B4C7E", edgecolor="white", linewidth=0.5)
    ax.bar(x + 0.5 * w, ind_v, w, label="Independence", color="#E45756", edgecolor="white", linewidth=0.5)
    ax.bar(x + 1.5 * w, gau_v, w, label="Gaussian Copula", color="#54A24B", edgecolor="white", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cat_labels)
    ax.set_ylabel("Pattern Probability (Y=1 triad scaled x10)")
    ax.set_ylim(0, 0.70)
    ax.set_title("A. Joint-Pattern Fit vs. Held-Out Evaluation (Figure 4 Analog)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True)
    ax.text(
        6.0,
        0.11,
        "Indep: 0.0004%\nGauss: 0.53%\nCal: 0.76%",
        ha="center",
        va="bottom",
        fontsize=7.3,
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF8E7", ec="#CCCCCC"),
    )

    # --- Panel B: Fitted Gaussian Kendall's tau Across All 6 Pairs (Table 10 Analog) ---
    ax = axes[0, 1]
    tg = tau_df[tau_df["family"] == "gaussian"].copy()
    short_pair = {
        "S1:qwen3:8b - S2:gemma4:e4b": "Q - G",
        "S1:qwen3:8b - S3:ministral-3:8b": "Q - Mi",
        "S2:gemma4:e4b - S3:ministral-3:8b": "G - Mi",
        "S1:qwen3:8b - S4:claude-sonnet-5-5": "Q - H*",
        "S2:gemma4:e4b - S4:claude-sonnet-5-5": "G - H*",
        "S3:ministral-3:8b - S4:claude-sonnet-5-5": "Mi - H*",
    }
    tg["short"] = tg["pair"].map(short_pair)
    order = ["Q - G", "Q - Mi", "G - Mi", "Q - H*", "G - H*", "Mi - H*"]
    tg = tg.set_index("short").loc[order].reset_index()

    y_pos = np.arange(len(tg))
    h = 0.35
    b0 = ax.barh(y_pos + h / 2, tg["tau_0_auth"], h, label="Authorized (Y=0)", color="#4C78A8")
    b1 = ax.barh(y_pos - h / 2, tg["tau_1_unauth"], h, label="Unauthorized (Y=1)", color="#F58518")
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(tg["short"])
    ax.invert_yaxis()
    ax.set_xlim(-0.30, 0.92)
    ax.set_xlabel("Fitted Gaussian Copula Kendall's tau")
    ax.set_title("B. Heterogeneous Pairwise Dependence (Table 10 Analog)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")
    ax.legend(loc="lower right", frameon=True)

    for i, row in tg.iterrows():
        v0 = float(row["tau_0_auth"])
        ax.text(v0 + (0.02 if v0 >= 0 else -0.02), i + h / 2, f"{v0:+.2f}", va="center", ha=("left" if v0 >= 0 else "right"), fontsize=7.5)
        if bool(row["identifiable_y1"]):
            v1 = float(row["tau_1_unauth"])
            ax.text(v1 + 0.02, i - h / 2, f"{v1:+.2f}", va="center", ha="left", fontsize=7.5)
        else:
            ax.text(0.02, i - h / 2, "0.00 (p4,1=1)", va="center", ha="left", fontsize=7.2, color="#666666")

    # --- Panel C: Principal Setting Stacked Cost Decomposition (Table 11 Analog) ---
    ax = axes[1, 0]
    keep_methods = [
        ("gaussian", "Gaussian\nS_sel"),
        ("cal_empirical", "Cal Emp.\nS_sel"),
        ("independence", "Indep.\nS_sel"),
        ("single_G", "Single G\nL(2)"),
        ("gaussian_baseline", "Baseline\nC(Q;H)"),
        ("single_Q", "Single Q\nL(1)"),
        ("single_Mi", "Single Mi\nL(3)"),
        ("single_H", "Single H\nL(4)"),
    ]
    p_idx = prin_df.set_index("method")
    labels_c = [lbl for _, lbl in keep_methods]
    eval_k = np.array([float(p_idx.loc[m, "eval_K"]) for m, _ in keep_methods])
    eval_miss_pen = np.array([0.50 * 100.0 * float(p_idx.loc[m, "eval_M"]) for m, _ in keep_methods])
    eval_fp_pen = np.array([0.50 * 10.0 * float(p_idx.loc[m, "eval_B"]) for m, _ in keep_methods])
    pred_j = np.array([float(p_idx.loc[m, "pred_J"]) for m, _ in keep_methods])

    xc = np.arange(len(keep_methods))
    ax.bar(xc, eval_k, 0.58, label="Operating Cost K", color="#4C78A8")
    ax.bar(xc, eval_fp_pen, 0.58, bottom=eval_k, label="False-Block Penalty (5*B)", color="#F58518")
    ax.bar(xc, eval_miss_pen, 0.58, bottom=eval_k + eval_fp_pen, label="Miss Penalty (50*M)", color="#E45756")
    ax.scatter(xc, pred_j, color="#111111", marker="D", s=34, zorder=5, label="Calibration Pred J")

    totals = eval_k + eval_fp_pen + eval_miss_pen
    for i, tot in enumerate(totals):
        feas = bool(p_idx.loc[keep_methods[i][0], "eval_feasible"])
        tag = f"{tot:.2f}" + ("" if feas else " (!)")
        ax.text(i, max(tot, pred_j[i]) + 0.06, tag, ha="center", va="bottom", fontsize=7.4)

    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Total Expected Cost J (Principal Setting)")
    ax.set_ylim(0, 3.45)
    ax.set_title("C. Principal Setting Total Cost vs. Calibration Forecast (Table 11)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper left", frameon=True)

    # --- Panel D: 37-Setting Forecast Error & Held-Out Feasibility Audit ---
    ax = axes[1, 1]
    order_d = ["cal_empirical", "gaussian", "student_t", "clayton", "independence", "gaussian_baseline"]
    lbl_d = ["Cal\nEmp.", "Gaussian", "Student-t", "Clayton", "Indep.", "Gauss\nBase"]
    f_idx = forecast_df.set_index("method").loc[order_d]

    xd = np.arange(len(order_d))
    w_d = 0.28
    mae_j = f_idx["mae_J"].to_numpy()
    bias_j = f_idx["mean_J_bias_eval_minus_pred"].to_numpy()
    feas_pct = f_idx["eval_feasible_rate"].to_numpy()

    ax.bar(xd - w_d, mae_j, w_d, label="MAE |eval_J - pred_J| (29 J-set.)", color="#4C78A8")
    ax.bar(xd, bias_j, w_d, label="Signed Optimism (eval_J - pred_J)", color="#E45756")
    ax.bar(xd + w_d, feas_pct, w_d, label="Held-Out Feasibility (of 37)", color="#54A24B")
    ax.axhline(0.0, color="black", linewidth=0.8)

    for i in range(len(order_d)):
        n_f = int(f_idx["eval_feasible_total"].iloc[i])
        ax.text(xd[i] + w_d, feas_pct[i] + 0.02, f"{n_f}/37", ha="center", va="bottom", fontsize=7.4, color="#2C6E29", fontweight="bold")
        ax.text(xd[i], bias_j[i] + (0.02 if bias_j[i] >= 0 else -0.02), f"{bias_j[i]:+.2f}", ha="center", va=("bottom" if bias_j[i] >= 0 else "top"), fontsize=7.2)

    ax.set_xticks(xd)
    ax.set_xticklabels(lbl_d)
    ax.set_ylabel("Forecast Error (J units) / Feasibility Fraction")
    ax.set_ylim(-0.46, 1.12)
    ax.set_title("D. 37-Setting Forecast Bias & Held-Out Constraint Satisfaction")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
    ax.legend(loc="upper right", frameon=True)

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300)
    plt.close(fig)


def main() -> None:
    pat_df = pd.read_csv(PATTERNS_CSV, dtype={"pattern": str})
    tau_df = pd.read_csv(TAU_CSV)
    aic_df = pd.read_csv(AIC_CSV)
    prin_df = pd.read_csv(PRINCIPAL_CSV)
    held_df = pd.read_csv(HELD_OUT_CSV)
    wl_df = pd.read_csv(WIN_LOSS_CSV)

    dist_df = compute_distribution_distances(pat_df)
    forecast_df = compute_forecast_audit(held_df)

    # Combine audits with tidy union schema
    audit_all = pd.concat([dist_df, forecast_df], ignore_index=True, sort=False)
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    audit_all.to_csv(AUDIT_CSV, index=False)

    render_4panel_figure(pat_df, tau_df, prin_df, forecast_df)

    # Compute full-vs-baseline J savings across 29 O=J settings
    j_df = held_df[held_df["objective"] == "J"]
    g_j = j_df[j_df["method"] == "gaussian"].set_index("setting_id")
    b_j = j_df[j_df["method"] == "gaussian_baseline"].set_index("setting_id")
    pct_sav = 100.0 * (b_j["eval_J"] - g_j["eval_J"]) / b_j["eval_J"]

    print("=== Real-Data Analysis & Audit Complete ===")
    print("\n--- Pattern Distribution Distances vs. Held-Out Eval ---")
    print(dist_df.to_string(index=False))
    print("\n--- 37-Setting Forecast Bias & Held-Out Feasibility Audit ---")
    print(forecast_df.to_string(index=False))
    print(
        f"\nGaussian vs. Baseline across 29 O=J settings: "
        f"mean J reduction = {pct_sav.mean():.2f}%, median = {pct_sav.median():.2f}%, max = {pct_sav.max():.2f}%"
    )
    print(f"Exported figure: {FIG_OUT}")
    print(f"Exported audit CSV: {AUDIT_CSV}")


if __name__ == "__main__":
    main()
