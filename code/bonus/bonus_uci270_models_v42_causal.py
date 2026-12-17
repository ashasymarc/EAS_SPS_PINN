#!/usr/bin/env python
"""
UCI-270 Bonus V4.1: training-only sensor quality gating.

Pre-specified configurations:
  all16      : all 16 sensors
  r2_ge_0_50 : sensors with training calibration R2 >= 0.50
  r2_ge_0_70 : sensors with training calibration R2 >= 0.70

For each configuration:
  - inverse-residual-variance weighted projection
  - weighted median of per-sensor log-concentration estimates

Sensor gates are calculated using labelled batches 1-2 only.
Batch 3-10 features are used for unsupervised drift adaptation.
Their concentration labels are used only after predictions are frozen.
No gate is selected using held-out performance.

If fewer than 3 sensors survive a gate, that gas/configuration is marked
insufficient and no prediction is generated.
"""
import argparse
import json
import sys
from pathlib import Path

# Make the shared dataset loader importable when this script is run from project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

import numpy as np
import pandas as pd
from eas_data import load_270, GAS_CODE_TO_NAME
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

EPS = 1e-10
ALPHAS = [1e-4, 1e-3, 1e-2, 1e-1, 1., 10., 100., 1e3, 1e4]
GATES = {"all16": None, "r2_ge_0_50": 0.50, "r2_ge_0_70": 0.70}


def weighted_median(values, weights):
    values = np.asarray(values, float)
    weights = np.asarray(weights, float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not valid.any():
        return np.nan
    values, weights = values[valid], weights[valid]
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    return float(values[np.searchsorted(np.cumsum(weights), 0.5 * weights.sum())])


def calibrate(z, logc, batch):
    n_sensor = z.shape[1]
    a = np.zeros(n_sensor)
    beta = np.zeros(n_sensor)
    gamma = np.zeros(n_sensor)
    variance = np.zeros(n_sensor)
    r2 = np.zeros(n_sensor)
    A = np.column_stack([np.ones(len(batch)), logc, (batch == 2).astype(float)])
    for s in range(n_sensor):
        coef, *_ = np.linalg.lstsq(A, z[:, s], rcond=None)
        a[s], beta[s], gamma[s] = coef
        residual = z[:, s] - A @ coef
        variance[s] = max(float(np.mean(residual ** 2)), 1e-6)
        ss_total = float(np.sum((z[:, s] - z[:, s].mean()) ** 2))
        r2[s] = 1.0 - float(np.sum(residual ** 2)) / max(ss_total, EPS)
    raw = 1.0 / variance
    cap = float(np.quantile(raw, 0.90))
    weights = np.minimum(raw, cap)
    weights /= max(float(weights.mean()), EPS)
    return a, beta, gamma, variance, r2, weights


def make_gate(r2, beta, threshold):
    if threshold is None:
        return np.abs(beta) > 1e-8
    return (r2 >= threshold) & (np.abs(beta) > 1e-8)


def project_batch_offset(z_batch, a, beta, weights, mask):
    b = beta * mask
    w = weights * mask
    denominator = float(np.sum(w * b ** 2))
    if denominator < 1e-10:
        return np.zeros_like(beta)
    centered = z_batch - a[None, :]
    latent = (centered * (w * b)[None, :]).sum(axis=1) / denominator
    residual = centered - latent[:, None] * b[None, :]
    delta = np.zeros_like(beta)
    delta[mask] = np.median(residual[:, mask], axis=0)
    delta -= b * (float(np.sum(w * b * delta)) / denominator)
    delta[~mask] = 0.0
    return delta


def fit_ridge(X, logc, validation_fraction):
    n = len(logc)
    n_val = max(1, int(np.ceil(n * validation_fraction)))
    cut = max(2, n - n_val)
    scores = {}
    for alpha in ALPHAS:
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        model.fit(X[:cut], logc[:cut])
        scores[str(alpha)] = float(np.mean((model.predict(X[cut:]) - logc[cut:]) ** 2))
    best = min(ALPHAS, key=lambda a: scores[str(a)])
    model = make_pipeline(StandardScaler(), Ridge(alpha=best))
    model.fit(X, logc)
    return model, best, scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="datasets")
    parser.add_argument("--output-dir", default="results/bonus_uci270_v42_causal")
    parser.add_argument("--validation-fraction", type=float, default=0.20)
    args = parser.parse_args()

    root = Path(args.data_root)
    data_dir = root / "uci270" if (root / "uci270").is_dir() else root
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = load_270(data_dir)
    X = np.asarray(data["X"], float)
    gas_code = np.asarray(data["gas_code"])
    concentration = np.asarray(data["concentration_ppmv"], float)
    batch = np.asarray(data["batch"])
    z = np.log(np.maximum(np.abs(X.reshape(-1, 16, 8)[:, :, 0]), EPS))
    logc = np.log(np.maximum(concentration, EPS))

    prediction_rows = []
    metric_rows = []
    gate_rows = []
    validation_rows = []
    drift_rows = []
    ridge_rows = []
    metadata = {
        "version": "V4.2 causal current-batch sensor quality gating",
        "labelled_calibration_batches": [1, 2],
        "unlabelled_drift_adaptation_batches": "current batch only, independently for each held-out batch",
        "held_out_evaluation_batches": list(range(3, 11)),
        "pre_specified_gates": GATES,
        "minimum_sensors_required": 3,
        "gate_selection_uses_held_out_labels": False,
        "held_out_labels_accessed_only_after_predictions_frozen": True,
        "models": ["physics_weighted", "physics_weighted_median", "data_only_ridge"],
    }

    for gas_code_value, gas_name in GAS_CODE_TO_NAME.items():
        gas_mask = gas_code == gas_code_value
        train_ids = np.flatnonzero(gas_mask & np.isin(batch, [1, 2]))
        if len(train_ids) < 20:
            continue

        n_val = max(1, int(np.ceil(len(train_ids) * args.validation_fraction)))
        fit_ids, val_ids = train_ids[:-n_val], train_ids[-n_val:]
        a_fit, beta_fit, gamma_fit, var_fit, r2_fit, w_fit = calibrate(
            z[fit_ids], logc[fit_ids], batch[fit_ids]
        )

        # Internal validation of each pre-specified gate, using training rows only.
        for gate_name, threshold in GATES.items():
            mask_fit = make_gate(r2_fit, beta_fit, threshold)
            n_keep = int(mask_fit.sum())
            if n_keep < 3:
                validation_rows.append({
                    "gas": gas_name, "gate": gate_name, "n_sensors": n_keep,
                    "weighted_validation_log_rmse": np.nan,
                    "weighted_median_validation_log_rmse": np.nan,
                    "status": "insufficient_sensors",
                })
                continue

            b_fit = beta_fit * mask_fit
            w_mask = w_fit * mask_fit
            den_fit = max(float(np.sum(w_mask * b_fit ** 2)), EPS)
            gamma_parallel = float(np.sum(w_mask * b_fit * gamma_fit)) / den_fit
            delta2_fit = (gamma_fit - b_fit * gamma_parallel) * mask_fit
            val_delta = (batch[val_ids] == 2).astype(float)[:, None] * delta2_fit[None, :]
            adjusted = z[val_ids] - a_fit[None, :] - val_delta

            pred_weighted = (
                adjusted * (w_mask * b_fit)[None, :]
            ).sum(axis=1) / den_fit

            sensor_estimates = adjusted[:, mask_fit] / beta_fit[mask_fit][None, :]
            pred_median = np.array([
                weighted_median(sensor_estimates[i], w_fit[mask_fit])
                for i in range(len(val_ids))
            ])
            validation_rows.append({
                "gas": gas_name, "gate": gate_name, "n_sensors": n_keep,
                "weighted_validation_log_rmse": float(
                    np.sqrt(np.mean((pred_weighted - logc[val_ids]) ** 2))
                ),
                "weighted_median_validation_log_rmse": float(
                    np.sqrt(np.mean((pred_median - logc[val_ids]) ** 2))
                ),
                "status": "ok",
            })

        # Ridge is refitted on all labelled batches 1-2.
        ridge, alpha, alpha_scores = fit_ridge(
            X[train_ids], logc[train_ids], args.validation_fraction
        )
        ridge_rows.append({
            "gas": gas_name,
            "ridge_alpha": float(alpha),
            **{f"validation_mse_alpha_{k}": v for k, v in alpha_scores.items()},
        })

        # Refit calibration on all labelled batches 1-2.
        a, beta, gamma, variance, r2, weights = calibrate(
            z[train_ids], logc[train_ids], batch[train_ids]
        )

        for gate_name, threshold in GATES.items():
            mask = make_gate(r2, beta, threshold)
            n_keep = int(mask.sum())
            gate_rows.append({
                "gas": gas_name,
                "gate": gate_name,
                "r2_threshold": threshold if threshold is not None else "none",
                "n_sensors_kept": n_keep,
                "excluded_sensors": ",".join(str(i + 1) for i in np.flatnonzero(~mask)),
                "median_kept_training_r2": (
                    float(np.median(r2[mask])) if n_keep else np.nan
                ),
                "status": "ok" if n_keep >= 3 else "insufficient_sensors",
            })
            if n_keep < 3:
                continue

            b = beta * mask
            w = weights * mask
            denominator = max(float(np.sum(w * b ** 2)), EPS)
            gamma_parallel = float(np.sum(w * b * gamma)) / denominator
            delta2 = (gamma - b * gamma_parallel) * mask

            for batch_value in range(1, 11):
                ids = np.flatnonzero(gas_mask & (batch == batch_value))
                if not len(ids):
                    continue
                if batch_value == 1:
                    delta = np.zeros(16)
                elif batch_value == 2:
                    delta = delta2
                else:
                    # Causal batch-level adaptation: use only the current batch's
                    # unlabeled sensor features. Never inspect future batches.
                    delta = project_batch_offset(z[ids], a, b, w, mask)

                adjusted = z[ids] - a[None, :] - delta[None, :]
                pred_weighted = (
                    adjusted * (w * b)[None, :]
                ).sum(axis=1) / denominator

                per_sensor = adjusted[:, mask] / beta[mask][None, :]
                pred_median = np.array([
                    weighted_median(per_sensor[i], weights[mask])
                    for i in range(len(ids))
                ])
                predictions = {
                    "physics_weighted": pred_weighted,
                    "physics_weighted_median": pred_median,
                }

                # Freeze predictions before accessing held-out concentration labels.
                pred_ridge = ridge.predict(X[ids])
                predictions["data_only_ridge"] = pred_ridge
                y = concentration[ids]
                true_log = logc[ids]

                for model_name, pred_log in predictions.items():
                    with np.errstate(over="ignore", invalid="ignore"):
                        pred_ppmv = np.exp(pred_log)
                    finite = np.isfinite(pred_ppmv)
                    rmse = (
                        float(np.sqrt(np.mean((y[finite] - pred_ppmv[finite]) ** 2)))
                        if finite.any() else float("inf")
                    )
                    metric_rows.append({
                        "gas": gas_name,
                        "batch": int(batch_value),
                        "gate": gate_name,
                        "n_sensors": n_keep,
                        "model": model_name,
                        "n_samples": int(len(ids)),
                        "rmse_ppmv": rmse,
                        "relative_rmse": rmse / max(float(np.mean(np.abs(y))), EPS),
                        "log_rmse": float(np.sqrt(np.mean((pred_log - true_log) ** 2))),
                        "finite_fraction": float(finite.mean()),
                        "fraction_below_1": float(np.mean(pred_ppmv < 1)),
                        "fraction_above_1000": float(np.mean(pred_ppmv > 1000)),
                    })

                for j, row_id in enumerate(ids):
                    row = {
                        "row_index": int(row_id),
                        "gas": gas_name,
                        "batch": int(batch_value),
                        "gate": gate_name,
                        "n_sensors": n_keep,
                        "true_ppmv": float(concentration[row_id]),
                    }
                    for model_name, pred_log in predictions.items():
                        row[f"logc_{model_name}"] = float(pred_log[j])
                        with np.errstate(over="ignore", invalid="ignore"):
                            row[f"c_{model_name}_ppmv"] = float(np.exp(pred_log[j]))
                    prediction_rows.append(row)

                if batch_value >= 3:
                    for sensor_id in range(16):
                        drift_rows.append({
                            "gas": gas_name,
                            "batch": int(batch_value),
                            "gate": gate_name,
                            "sensor": sensor_id + 1,
                            "included": bool(mask[sensor_id]),
                            "delta_log_response": float(delta[sensor_id]),
                        })

        print(
            f"{gas_name}: train={len(train_ids)}, ridge_alpha={alpha}, "
            f"R2 range=({r2.min():.3f},{r2.max():.3f})"
        )

    predictions_df = pd.DataFrame(prediction_rows)
    metrics_df = pd.DataFrame(metric_rows)
    gates_df = pd.DataFrame(gate_rows)
    validation_df = pd.DataFrame(validation_rows)

    predictions_df.to_csv(out / "bonus_v42_predictions.csv", index=False)
    metrics_df.to_csv(out / "bonus_v42_metrics.csv", index=False)
    gates_df.to_csv(out / "bonus_v42_sensor_gates.csv", index=False)
    validation_df.to_csv(out / "bonus_v42_validation.csv", index=False)
    pd.DataFrame(drift_rows).to_csv(out / "bonus_v42_drift_offsets.csv", index=False)
    pd.DataFrame(ridge_rows).to_csv(out / "bonus_v42_ridge_selection.csv", index=False)

    test = metrics_df[metrics_df["batch"] >= 3]
    summary = {}
    if not test.empty:
        for (gas_name, gate_name, model_name), group in test.groupby(
            ["gas", "gate", "model"], sort=True
        ):
            sample_weights = group["n_samples"].to_numpy(float)
            summary.setdefault(gas_name, {}).setdefault(gate_name, {})[model_name] = {
                "n_batches": int(group["batch"].nunique()),
                "weighted_mean_batch_relative_rmse": float(
                    np.average(group["relative_rmse"], weights=sample_weights)
                ),
                "weighted_log_rmse": float(
                    np.sqrt(np.average(group["log_rmse"] ** 2, weights=sample_weights))
                ),
            }

    metadata["held_out_summary"] = summary
    metadata["important_interpretation"] = (
        "Thresholds are pre-specified sensitivity configurations, not a licence "
        "to choose the best threshold from held-out batches. Drift offsets for "
        "each held-out batch are estimated from that batch only; no future-batch "
        "features or labels are used. This is batch-transductive, not per-sample "
        "online adaptation. Use internal validation for model selection and "
        "report held-out results once."
    )
    (out / "bonus_v42_results.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    print("\n=== SENSOR GATE COUNTS ===")
    print(gates_df.to_string(index=False))
    print("\n=== INTERNAL VALIDATION ===")
    print(validation_df.to_string(index=False))
    print("\n=== HELD-OUT SUMMARY: BATCHES 3-10 ===")
    print(json.dumps(summary, indent=2))
    print("\nSaved V4.2 outputs to:", out.resolve())


if __name__ == "__main__":
    main()
