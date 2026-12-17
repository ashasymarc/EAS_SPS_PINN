#!/usr/bin/env python3
"""Run the complete P2 grid and collect outputs into canonical repository folders."""
from __future__ import annotations
import argparse, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "code/part3"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=24)
    args = ap.parse_args()
    # If P1 has been rerun, use its fresh checkpoint. Otherwise retain the
    # frozen checkpoint packaged with the completed P2 experiment.
    fresh_checkpoint = ROOT / "results/part2/part2_models.pt"
    workspace_checkpoint = WORK / "part2_models.pt"
    if fresh_checkpoint.is_file():
        shutil.copy2(fresh_checkpoint, workspace_checkpoint)
        print("Using latest P1 checkpoint:", fresh_checkpoint.relative_to(ROOT))
    elif not workspace_checkpoint.is_file():
        raise FileNotFoundError("P2 requires results/part2/part2_models.pt or the frozen code/part3/part2_models.pt.")
    subprocess.run(
        [sys.executable, "code/run_part3_all.py", "--root", ".", "--epochs", str(args.epochs)],
        cwd=WORK, check=True
    )
    table_dir = ROOT / "results/part3/tables"
    pred_dir = ROOT / "results/part3/predictions"
    fig_dir = ROOT / "figures/part3"
    for d in (table_dir, pred_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)
    patterns = {
        "tables": ["part3_*_grid_results.csv", "part3_*_physics_only.csv"],
        "predictions": ["part3_*_predictions.npz", "part3_*_physics_only_prediction.npz"],
        "figures": ["part3_heatmap_*.png", "part3_actual_vs_estimated_1200s_*.png"],
    }
    for target, globs in patterns.items():
        dest = {"tables": table_dir, "predictions": pred_dir, "figures": fig_dir}[target]
        for pattern in globs:
            for src in WORK.glob(pattern):
                shutil.copy2(src, dest / src.name)

    # Rebuild consolidated tables used by the report/dashboard from the newly generated
    # per-dataset CSVs, rather than leaving stale summaries after a rerun.
    import pandas as pd
    grid_files = [table_dir / f"part3_{key}_grid_results.csv"
                  for key in ("ethylene_CO", "ethylene_methane")]
    grids = [pd.read_csv(path) for path in grid_files]
    all_runs = pd.concat(grids, ignore_index=True)
    all_runs.to_csv(table_dir / "part3_all_90_runs.csv", index=False)

    grouped = all_runs.groupby(["dataset", "fraction", "lambda"], as_index=False).agg(
        rmse_x_mean=("rmse_x_ppm", "mean"), rmse_x_sd=("rmse_x_ppm", "std"),
        r2_x_mean=("r2_x", "mean"), r2_x_sd=("r2_x", "std"),
        lag_x_mean=("lag_x_s", "mean"), lag_x_sd=("lag_x_s", "std"),
        rmse_e_mean=("rmse_ethylene_ppm", "mean"), rmse_e_sd=("rmse_ethylene_ppm", "std"),
        r2_e_mean=("r2_ethylene", "mean"), r2_e_sd=("r2_ethylene", "std"),
        lag_e_mean=("lag_ethylene_s", "mean"), lag_e_sd=("lag_ethylene_s", "std"),
        physics_resid_mean=("test_physics_residual_norm", "mean"),
        val_objective_mean=("best_validation_objective", "mean"),
        val_objective_sd=("best_validation_objective", "std"),
        epoch_mean=("best_epoch", "mean"),
        n_label_blocks=("n_labelled_blocks", "mean"),
        n_label_samples=("n_labelled_samples", "mean"),
    )
    grouped.to_csv(table_dir / "part3_grid_summary_mean_sd.csv", index=False)

    selected = (grouped.sort_values("val_objective_mean")
                .groupby(["dataset", "fraction"], as_index=False).first())
    selected[["dataset", "fraction", "lambda", "val_objective_mean"]].rename(
        columns={"val_objective_mean": "validation_objective_mean"}
    ).to_csv(table_dir / "part3_lambda_selection_validation_only.csv", index=False)

    comparison_rows = []
    for dataset in ("ethylene_CO", "ethylene_methane"):
        for frac in (0.03, 0.1, 1.0):
            row = selected[(selected.dataset == dataset) & (selected.fraction == frac)].iloc[0]
            comparison_rows.append({
                "dataset": dataset, "method": f"PINN {frac:g} labels, lambda={row['lambda']:g}",
                "fraction": frac, "lambda": row["lambda"],
                "rmse_gasX_mean": row["rmse_x_mean"], "rmse_gasX_sd": row["rmse_x_sd"],
                "r2_gasX_mean": row["r2_x_mean"], "r2_gasX_sd": row["r2_x_sd"],
                "rmse_ethylene_mean": row["rmse_e_mean"], "rmse_ethylene_sd": row["rmse_e_sd"],
                "r2_ethylene_mean": row["r2_e_mean"], "r2_ethylene_sd": row["r2_e_sd"],
                "lag_gasX_mean_s": row["lag_x_mean"], "lag_ethylene_mean_s": row["lag_e_mean"],
                "test_physics_residual_norm": row["physics_resid_mean"],
            })
        data_only = grouped[(grouped.dataset == dataset) &
                            (grouped.fraction == 0.1) & (grouped["lambda"] == 0.0)].iloc[0]
        comparison_rows.append({
            "dataset": dataset, "method": "Data-only lambda=0, 10% labels",
            "fraction": 0.1, "lambda": 0.0,
            "rmse_gasX_mean": data_only["rmse_x_mean"], "rmse_gasX_sd": data_only["rmse_x_sd"],
            "r2_gasX_mean": data_only["r2_x_mean"], "r2_gasX_sd": data_only["r2_x_sd"],
            "rmse_ethylene_mean": data_only["rmse_e_mean"], "rmse_ethylene_sd": data_only["rmse_e_sd"],
            "r2_ethylene_mean": data_only["r2_e_mean"], "r2_ethylene_sd": data_only["r2_e_sd"],
            "lag_gasX_mean_s": data_only["lag_x_mean"], "lag_ethylene_mean_s": data_only["lag_e_mean"],
            "test_physics_residual_norm": data_only["physics_resid_mean"],
        })
        baseline_path = table_dir / f"part3_{dataset}_physics_only.csv"
        baseline = pd.read_csv(baseline_path).iloc[0]
        comparison_rows.append({
            "dataset": dataset, "method": "Physics-only pointwise",
            "fraction": float("nan"), "lambda": float("nan"),
            "rmse_gasX_mean": baseline["rmse_x_ppm"], "rmse_gasX_sd": float("nan"),
            "r2_gasX_mean": baseline["r2_x"], "r2_gasX_sd": float("nan"),
            "rmse_ethylene_mean": baseline["rmse_ethylene_ppm"], "rmse_ethylene_sd": float("nan"),
            "r2_ethylene_mean": baseline["r2_ethylene"], "r2_ethylene_sd": float("nan"),
            "lag_gasX_mean_s": baseline["lag_x_s"], "lag_ethylene_mean_s": baseline["lag_ethylene_s"],
            "test_physics_residual_norm": baseline["test_physics_residual_norm"],
        })
    pd.DataFrame(comparison_rows).to_csv(
        table_dir / "part3_baseline_and_selected_comparison.csv", index=False
    )

    # Refresh the combined figures referenced by the IEEE LaTeX report.
    from PIL import Image
    def combine_horizontal(left_path, right_path, output_path):
        left = Image.open(left_path).convert("RGB")
        right = Image.open(right_path).convert("RGB")
        target_h = max(left.height, right.height)
        if left.height != target_h:
            left = left.resize((round(left.width * target_h / left.height), target_h))
        if right.height != target_h:
            right = right.resize((round(right.width * target_h / right.height), target_h))
        canvas = Image.new("RGB", (left.width + right.width, target_h), "white")
        canvas.paste(left, (0, 0))
        canvas.paste(right, (left.width, 0))
        canvas.save(output_path, quality=95)

    combine_horizontal(
        fig_dir / "part3_heatmap_ethylene_CO.png",
        fig_dir / "part3_heatmap_ethylene_methane.png",
        fig_dir / "part3_heatmaps_both.png",
    )
    combine_horizontal(
        fig_dir / "part3_actual_vs_estimated_1200s_ethylene_CO.png",
        fig_dir / "part3_actual_vs_estimated_1200s_ethylene_methane.png",
        fig_dir / "part3_actual_estimated_both.png",
    )
    report_figs = ROOT / "report_latex/figures/part3"
    report_figs.mkdir(parents=True, exist_ok=True)
    for src in fig_dir.glob("*.png"):
        shutil.copy2(src, report_figs / src.name)

    # Preserve the native two-dataset JSON and build the concise assignment schema.
    native = WORK / "results/part3_results.json"
    if not native.is_file():
        raise FileNotFoundError(f"Runner did not create {native}")
    shutil.copy2(native, ROOT / "results/part3_results_all_datasets.json")
    subprocess.run([sys.executable, "code/build_submission_json.py"], cwd=ROOT, check=True)
    print("Part 3/P2 selesai. Grid, baseline, prediksi, heatmap, dan JSON telah dikumpulkan.")

if __name__ == "__main__":
    main()
