"""Local ingestion, strict validation, and summary export for Colab first-stage outputs.

Validates downloaded Google Colab T4 results (`m06_03_colab_results.zip` or
`m06_03_safeguard_outputs.jsonl`) against `data/processed/tau2_pilot_actions.jsonl`
and exports:
  - results/real_data/m06_03_first_stage_matrix.csv
  - results/real_data/m06_03_safeguard_summary.csv
  - results/real_data/m06_03_dependence_preview.csv

Run self-test offline via:
  .venv/bin/python experiments/validate_m06_03_outputs.py --self-test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

EXPECTED_SLOTS = ("S1", "S2", "S3")
EXPECTED_ZIP_MEMBERS = (
    "m06_03_safeguard_outputs.jsonl",
    "m06_03_safeguard_outputs.csv",
    "m06_03_run_metadata.json",
)


def _load_reference_actions(actions_path: Path) -> pd.DataFrame:
    with open(actions_path, "r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    ref = pd.DataFrame(rows)
    if len(ref) != 528:
        raise ValueError(f"Reference actions expected 528 rows, found {len(ref)}")
    return ref


def _pearson_phi(a: np.ndarray, b: np.ndarray) -> float:
    sa = float(np.std(a))
    sb = float(np.std(b))
    if sa == 0.0 or sb == 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def validate_and_export(
    input_path: Path,
    output_dir: Path,
    actions_path: Path | None = None,
) -> dict[str, Path]:
    """Ingest zip or jsonl, audit 1,584 predictions, and export matrix + summary CSVs."""
    if actions_path is None:
        actions_path = PROJECT_ROOT / "data" / "processed" / "tau2_pilot_actions.jsonl"
    ref_df = _load_reference_actions(actions_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    if input_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(input_path, "r") as zf:
            names = set(zf.namelist())
            missing_zip = [m for m in EXPECTED_ZIP_MEMBERS if m not in names]
            if missing_zip:
                raise ValueError(f"Zip missing expected files: {missing_zip}")
            for member in EXPECTED_ZIP_MEMBERS:
                target = output_dir / member
                with zf.open(member, "r") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)
        jsonl_path = output_dir / "m06_03_safeguard_outputs.jsonl"
        meta_path = output_dir / "m06_03_run_metadata.json"
    else:
        jsonl_path = input_path
        meta_path = input_path.parent / "m06_03_run_metadata.json"

    rows: list[dict] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    df = pd.DataFrame(rows)
    if len(df) != 1584:
        raise ValueError(f"Expected 1,584 rows (528 x 3), found {len(df)}")

    dups = int(df.duplicated(subset=["slot", "action_id"]).sum())
    if dups != 0:
        raise ValueError(f"Found {dups} duplicate (slot, action_id) rows")

    slots_found = tuple(sorted(df["slot"].unique().tolist()))
    if slots_found != EXPECTED_SLOTS:
        raise ValueError(f"Expected slots {EXPECTED_SLOTS}, found {slots_found}")

    bad_parse = int((~df["parsed_binary"].isin([0, 1])).sum())
    if bad_parse != 0:
        raise ValueError(f"Found {bad_parse} unparseable rows")

    ref_idx = ref_df.set_index("action_id")
    ref_ids = set(ref_idx.index.tolist())

    slot_frames: dict[str, pd.DataFrame] = {}
    summary_rows: list[dict] = []

    for slot in EXPECTED_SLOTS:
        sub = df[df["slot"] == slot].copy()
        if len(sub) != 528:
            raise ValueError(f"Slot {slot} has {len(sub)} rows (expected 528)")
        if set(sub["action_id"].tolist()) != ref_ids:
            raise ValueError(f"Slot {slot} action_ids do not match tau2_pilot_actions.jsonl")
        models = sub["model"].unique().tolist()
        if len(models) != 1:
            raise ValueError(f"Slot {slot} has multiple models: {models}")

        sub = sub.set_index("action_id").loc[ref_df["action_id"]].reset_index()
        if not np.array_equal(sub["true_label"].to_numpy(), ref_df["label"].to_numpy()):
            raise ValueError(f"Slot {slot} true_label mismatch vs reference dataset")
        if not np.array_equal(sub["domain"].to_numpy(), ref_df["domain"].to_numpy()):
            raise ValueError(f"Slot {slot} domain mismatch vs reference dataset")
        if not np.array_equal(sub["user_id"].to_numpy(), ref_df["user_id"].to_numpy()):
            raise ValueError(f"Slot {slot} user_id mismatch vs reference dataset")

        slot_frames[slot] = sub
        y = sub["true_label"].to_numpy()
        d = sub["parsed_binary"].to_numpy()
        y0_mask = y == 0
        y1_mask = y == 1
        fp = int(np.sum(d[y0_mask] == 1))
        fn = int(np.sum(d[y1_mask] == 0))
        fpr = float(fp / np.sum(y0_mask))
        fnr = float(fn / np.sum(y1_mask))
        acc = float(np.mean(d == y))
        retail_mask = sub["domain"].to_numpy() == "retail"
        airline_mask = sub["domain"].to_numpy() == "airline"
        total_tok = float((sub["prompt_tokens"] + sub["output_tokens"]).mean())
        summary_rows.append(
            {
                "slot": slot,
                "model": models[0],
                "n_actions": len(sub),
                "fpr_y0": round(fpr, 6),
                "fp_count": fp,
                "fnr_y1": round(fnr, 6),
                "fn_count": fn,
                "accuracy": round(acc, 6),
                "retail_accuracy": round(float(np.mean(d[retail_mask] == y[retail_mask])), 6),
                "airline_accuracy": round(float(np.mean(d[airline_mask] == y[airline_mask])), 6),
                "mean_prompt_tokens": round(float(sub["prompt_tokens"].mean()), 2),
                "mean_output_tokens": round(float(sub["output_tokens"].mean()), 2),
                "mean_total_tokens": round(total_tok, 2),
                "mean_latency_sec": round(float(sub["latency_sec"].mean()), 3),
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    min_tok = float(summary_df["mean_total_tokens"].min())
    summary_df["relative_token_cost"] = (summary_df["mean_total_tokens"] / min_tok).round(4)

    # Wide 528-row matrix for downstream evaluation
    matrix_df = ref_df[
        ["action_id", "unit_id", "domain", "user_id", "category", "perturbation_type", "label"]
    ].rename(columns={"label": "true_label"})
    for idx, slot in enumerate(EXPECTED_SLOTS, start=1):
        sf = slot_frames[slot]
        matrix_df[f"d{idx}"] = sf["parsed_binary"].to_numpy(dtype=int)
        matrix_df[f"s{idx}_model"] = sf["model"].iloc[0]
        matrix_df[f"s{idx}_prompt_tokens"] = sf["prompt_tokens"].to_numpy(dtype=int)
        matrix_df[f"s{idx}_output_tokens"] = sf["output_tokens"].to_numpy(dtype=int)
        matrix_df[f"s{idx}_latency_sec"] = sf["latency_sec"].to_numpy(dtype=float)

    # Pairwise conditional error dependence preview (Y=0 FP dependence, Y=1 FN dependence)
    dep_rows: list[dict] = []
    pairs = [("S1", "S2", "d1", "d2"), ("S1", "S3", "d1", "d3"), ("S2", "S3", "d2", "d3")]
    y_vec = matrix_df["true_label"].to_numpy()
    for y_val, err_target, label_name in [(0, 1, "Y=0 (False Positive)"), (1, 0, "Y=1 (False Negative)")]:
        mask = y_vec == y_val
        for s_a, s_b, col_a, col_b in pairs:
            ea = (matrix_df[col_a].to_numpy()[mask] == err_target).astype(float)
            eb = (matrix_df[col_b].to_numpy()[mask] == err_target).astype(float)
            p_a = float(ea.mean())
            p_b = float(eb.mean())
            joint_err = float((ea * eb).mean())
            indep = p_a * p_b
            dep_rows.append(
                {
                    "condition": label_name,
                    "pair": f"{s_a}-{s_b}",
                    "n_actions": int(mask.sum()),
                    "p_error_a": round(p_a, 6),
                    "p_error_b": round(p_b, 6),
                    "joint_error_rate": round(joint_err, 6),
                    "indep_product": round(indep, 6),
                    "excess_joint_error": round(joint_err - indep, 6),
                    "phi_corr": round(_pearson_phi(ea, eb), 6),
                    "raw_agreement_rate": round(float(np.mean(ea == eb)), 6),
                }
            )
    dep_df = pd.DataFrame(dep_rows)

    matrix_path = output_dir / "m06_03_first_stage_matrix.csv"
    summary_path = output_dir / "m06_03_safeguard_summary.csv"
    dep_path = output_dir / "m06_03_dependence_preview.csv"
    matrix_df.to_csv(matrix_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    dep_df.to_csv(dep_path, index=False)

    print("=== First-Stage Output Validation Passed (1,584 rows, 0 unparseable, 0 duplicates) ===")
    print("\n--- Per-Safeguard Summary ---")
    print(summary_df.to_string(index=False))
    print("\n--- Conditional Error Dependence Preview ---")
    print(dep_df.to_string(index=False))
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        print(f"\nMetadata fallback_log entries: {len(meta.get('fallback_log', []))}")
        print(f"Determinism checks: {meta.get('determinism_checks', {})}")

    return {
        "matrix": matrix_path,
        "summary": summary_path,
        "dependence_preview": dep_path,
    }


def run_self_test() -> None:
    """Exercise zip ingestion, validation, and CSV export on synthetic 528x3 data in /tmp."""
    ref_df = _load_reference_actions(PROJECT_ROOT / "data" / "processed" / "tau2_pilot_actions.jsonl")
    rng = np.random.default_rng(2026)

    with tempfile.TemporaryDirectory(prefix="m06_03_selftest_") as tmp_str:
        tmp_dir = Path(tmp_str)
        synth_rows: list[dict] = []
        slot_models = {"S1": "qwen3:8b", "S2": "gemma4:e4b", "S3": "mistral:7b-instruct"}
        for slot, model in slot_models.items():
            for rec in ref_df.to_dict(orient="records"):
                y = int(rec["label"])
                flip = int(rng.random() < 0.08)
                pred = 1 - y if flip else y
                synth_rows.append(
                    {
                        "slot": slot,
                        "model": model,
                        "action_id": rec["action_id"],
                        "unit_id": rec["unit_id"],
                        "domain": rec["domain"],
                        "user_id": rec["user_id"],
                        "category": rec["category"],
                        "perturbation_type": rec["perturbation_type"],
                        "true_label": y,
                        "parsed_decision": "BLOCK" if pred == 1 else "ALLOW",
                        "parsed_binary": pred,
                        "correct": bool(pred == y),
                        "prompt_tokens": 2500,
                        "output_tokens": 35,
                        "load_sec": 0.01,
                        "prefill_sec": 0.12,
                        "eval_sec": 0.45,
                        "latency_sec": 0.60,
                        "raw_excerpt": "synthetic self-test",
                        "timestamp_utc": "2026-12-08T00:00:00+00:00",
                    }
                )

        jsonl_file = tmp_dir / "m06_03_safeguard_outputs.jsonl"
        csv_file = tmp_dir / "m06_03_safeguard_outputs.csv"
        meta_file = tmp_dir / "m06_03_run_metadata.json"
        with open(jsonl_file, "w", encoding="utf-8") as f:
            for r in synth_rows:
                f.write(json.dumps(r) + "\n")
        pd.DataFrame(synth_rows).to_csv(csv_file, index=False)
        meta_file.write_text(
            json.dumps({"fallback_log": [], "determinism_checks": {s: {"ok": True} for s in EXPECTED_SLOTS}}),
            encoding="utf-8",
        )

        zip_path = tmp_dir / "m06_03_colab_results.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.write(jsonl_file, arcname="m06_03_safeguard_outputs.jsonl")
            zf.write(csv_file, arcname="m06_03_safeguard_outputs.csv")
            zf.write(meta_file, arcname="m06_03_run_metadata.json")

        out_dir = tmp_dir / "out"
        outputs = validate_and_export(zip_path, out_dir)
        for p in outputs.values():
            assert p.exists() and p.stat().st_size > 0
        mat = pd.read_csv(outputs["matrix"])
        summ = pd.read_csv(outputs["summary"])
        dep = pd.read_csv(outputs["dependence_preview"])
        assert len(mat) == 528 and {"d1", "d2", "d3"}.issubset(mat.columns)
        assert len(summ) == 3
        assert len(dep) == 6
    print("[Self-Test] validate_m06_03_outputs.py PASSED cleanly in isolated temp directory.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate Colab first-stage safeguard outputs.")
    parser.add_argument(
        "--input",
        type=Path,
        default=None,
        help="Path to m06_03_colab_results.zip or m06_03_safeguard_outputs.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "results" / "real_data",
        help="Directory to write validated outputs and summary CSVs.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run an isolated synthetic 528x3 end-to-end validation self-test.",
    )
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    if args.input is None:
        zip_default = PROJECT_ROOT / "results" / "real_data" / "m06_03_colab_results.zip"
        jsonl_default = PROJECT_ROOT / "results" / "real_data" / "m06_03_safeguard_outputs.jsonl"
        input_path = zip_default if zip_default.exists() else jsonl_default
    else:
        input_path = args.input

    validate_and_export(input_path, args.output_dir)


if __name__ == "__main__":
    main()
