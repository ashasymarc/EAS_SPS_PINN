#!/usr/bin/env python
"""Audit V4.2 causal batch-adaptation outputs.

Gate selection is based only on internal validation (batches 1-2).
Held-out batches 3-10 are used only for final reporting.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

PHYSICS = {
    "physics_weighted": "weighted_validation_log_rmse",
    "physics_weighted_median": "weighted_median_validation_log_rmse",
}
RIDGE = "data_only_ridge"


def choose_gates(validation):
    rows = []
    for gas, group in validation.groupby("gas"):
        for model, col in PHYSICS.items():
            candidates = group[
                (group["status"] == "ok")
                & group[col].notna()
                & (group["n_sensors"] >= 3)
            ].copy()
            if candidates.empty:
                rows.append({
                    "gas": gas, "model": model, "selected_gate": None,
                    "validation_log_rmse": np.nan, "n_sensors": 0,
                    "selection_status": "no_valid_gate",
                })
                continue
            # On an exact tie, prefer all16, then the less restrictive gate.
            candidates["tie_order"] = candidates["gate"].map(
                {"all16": 0, "r2_ge_0_50": 1, "r2_ge_0_70": 2}
            ).fillna(99)
            candidates = candidates.sort_values([col, "tie_order"])
            best = candidates.iloc[0]
            rows.append({
                "gas": gas, "model": model,
                "selected_gate": best["gate"],
                "validation_log_rmse": float(best[col]),
                "n_sensors": int(best["n_sensors"]),
                "selection_status": "selected_by_internal_validation",
            })
        rows.append({
            "gas": gas, "model": RIDGE, "selected_gate": "all16",
            "validation_log_rmse": np.nan, "n_sensors": np.nan,
            "selection_status": "ridge_gate_not_applicable",
        })
    return pd.DataFrame(rows)


def sample_summary(pred, model):
    pcol = f"c_{model}_ppmv"
    lcol = f"logc_{model}"
    y = pred["true_ppmv"].to_numpy(float)
    phat = pred[pcol].to_numpy(float)
    loghat = pred[lcol].to_numpy(float)
    finite = np.isfinite(phat) & np.isfinite(loghat) & np.isfinite(y)
    if not finite.any():
        return {
            "n_samples": len(pred), "pooled_rmse_ppmv": np.nan,
            "pooled_relative_rmse": np.nan, "pooled_log_rmse": np.nan,
            "finite_fraction": 0.0,
            "fraction_below_1": np.nan, "fraction_above_1000": np.nan,
        }
    err = y[finite] - phat[finite]
    logerr = np.log(np.maximum(y[finite], 1e-10)) - loghat[finite]
    rmse = float(np.sqrt(np.mean(err ** 2)))
    return {
        "n_samples": len(pred),
        "pooled_rmse_ppmv": rmse,
        "pooled_relative_rmse": rmse / max(float(np.mean(np.abs(y[finite]))), 1e-10),
        "pooled_log_rmse": float(np.sqrt(np.mean(logerr ** 2))),
        "finite_fraction": float(finite.mean()),
        "fraction_below_1": float(np.mean(phat[finite] < 1)),
        "fraction_above_1000": float(np.mean(phat[finite] > 1000)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results/bonus_uci270_v42_causal")
    args = ap.parse_args()
    root = Path(args.results_dir)
    metrics_path = root / "bonus_v42_metrics.csv"
    validation_path = root / "bonus_v42_validation.csv"
    predictions_path = root / "bonus_v42_predictions.csv"
    for path in (metrics_path, validation_path, predictions_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing required V4.2 output: {path}")

    metrics = pd.read_csv(metrics_path)
    validation = pd.read_csv(validation_path)
    predictions = pd.read_csv(predictions_path)

    choices = choose_gates(validation)
    choices.to_csv(root / "v42_audit_gate_selection.csv", index=False)

    summaries = []
    batch_comparisons = []
    flags = []
    for _, choice in choices.iterrows():
        gas, model, gate = choice["gas"], choice["model"], choice["selected_gate"]
        if not isinstance(gate, str) or not gate:
            continue
        p = predictions[
            (predictions["gas"] == gas)
            & (predictions["gate"] == gate)
            & (predictions["batch"] >= 3)
        ].copy()
        if p.empty or f"c_{model}_ppmv" not in p.columns:
            continue
        sm = sample_summary(p, model)
        summaries.append({
            "gas": gas, "model": model, "selected_gate": gate,
            "validation_log_rmse": choice["validation_log_rmse"],
            "n_sensors": choice["n_sensors"], **sm,
        })

        # Per-batch distribution checks.
        for batch, g in p.groupby("batch"):
            vals = g[f"c_{model}_ppmv"].to_numpy(float)
            finite = np.isfinite(vals)
            flags.append({
                "gas": gas, "model": model, "gate": gate, "batch": int(batch),
                "n": len(g), "finite_fraction": float(finite.mean()),
                "prediction_min": float(np.nanmin(vals)) if finite.any() else np.nan,
                "prediction_median": float(np.nanmedian(vals)) if finite.any() else np.nan,
                "prediction_q95": float(np.nanquantile(vals[finite], .95)) if finite.any() else np.nan,
                "prediction_max": float(np.nanmax(vals)) if finite.any() else np.nan,
                "fraction_below_1": float(np.mean(vals[finite] < 1)) if finite.any() else np.nan,
                "fraction_above_1000": float(np.mean(vals[finite] > 1000)) if finite.any() else np.nan,
            })

    summary = pd.DataFrame(summaries)
    summary.to_csv(root / "v42_audit_selected_summary.csv", index=False)
    flag_df = pd.DataFrame(flags)
    flag_df.to_csv(root / "v42_audit_prediction_flags.csv", index=False)

    # Compare each selected physics model against Ridge on the same gas/batch.
    for gas in sorted(predictions["gas"].dropna().unique()):
        ridge_choice = choices[(choices.gas == gas) & (choices.model == RIDGE)]
        if ridge_choice.empty:
            continue
        ridge_gate = ridge_choice.iloc[0]["selected_gate"]
        ridge_p = predictions[
            (predictions.gas == gas)
            & (predictions.gate == ridge_gate)
            & (predictions.batch >= 3)
        ]
        if ridge_p.empty:
            continue
        for model in PHYSICS:
            ch = choices[(choices.gas == gas) & (choices.model == model)]
            if ch.empty or not isinstance(ch.iloc[0]["selected_gate"], str):
                continue
            gate = ch.iloc[0]["selected_gate"]
            phys_p = predictions[
                (predictions.gas == gas)
                & (predictions.gate == gate)
                & (predictions.batch >= 3)
            ]
            for batch in sorted(set(phys_p.batch) & set(ridge_p.batch)):
                pm = phys_p[phys_p.batch == batch]
                rm = ridge_p[ridge_p.batch == batch]
                ps = sample_summary(pm, model)
                rs = sample_summary(rm, RIDGE)
                improvement = (
                    1 - ps["pooled_relative_rmse"] / rs["pooled_relative_rmse"]
                    if np.isfinite(ps["pooled_relative_rmse"])
                    and np.isfinite(rs["pooled_relative_rmse"])
                    and rs["pooled_relative_rmse"] > 0 else np.nan
                )
                batch_comparisons.append({
                    "gas": gas, "batch": int(batch), "physics_model": model,
                    "physics_gate": gate,
                    "physics_relative_rmse": ps["pooled_relative_rmse"],
                    "ridge_relative_rmse": rs["pooled_relative_rmse"],
                    "relative_rmse_improvement_vs_ridge": improvement,
                    "physics_log_rmse": ps["pooled_log_rmse"],
                    "ridge_log_rmse": rs["pooled_log_rmse"],
                    "wins_relative_vs_ridge": bool(
                        np.isfinite(improvement) and improvement > 0
                    ),
                })

    comp = pd.DataFrame(batch_comparisons)
    comp.to_csv(root / "v42_audit_batch_vs_ridge.csv", index=False)

    print("\n=== GATE SELECTION FROM INTERNAL VALIDATION ONLY ===")
    print(choices.to_string(index=False))
    print("\n=== SELECTED-MODEL HELD-OUT SUMMARY: BATCHES 3-10 ===")
    print(summary.to_string(index=False))
    print("\n=== SELECTED PHYSICS MODELS VS RIDGE, BY BATCH ===")
    if not comp.empty:
        print(comp.to_string(index=False))
    print("\n=== PREDICTION DISTRIBUTION FLAGS ===")
    if not flag_df.empty:
        print(flag_df.to_string(index=False))
    print("\nSaved V4.2 audit files to:", root.resolve())


if __name__ == "__main__":
    main()
