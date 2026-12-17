"""
eas_pinn.py
Pipeline Bagian 2 (P1): identifikasi sistem dengan simulasi terdiferensiasi.

Mengikuti PDF EAS SPS Ganjil 2026/2027:
- Data latih: [1200, 24000) s.
- 20% terakhir rentang latih dipakai sebagai validasi: [19440, 24000) s.
- Data uji: [24000, akhir] s, tidak dipakai untuk training/early stopping.
- Multiple shooting: jendela acak W detik, keadaan awal setiap jendela dari y terukur.
- Free-run evaluasi diinisialisasi ulang setiap 1000 s.
- Ablasi: tau simetris/asimetris, chamber aktif/nonaktif, dua W.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from eas_physics import MOXArray, chamber_response


CHANNELS = [1] + list(range(3, 17))  # nomor sensor 1-based; sensor 2 dikeluarkan
DATASETS = {
    "ethylene_CO": {
        "filename": "ethylene_CO_1Hz.npz",
        "gas_x_name": "CO",
        "gas_x_scale_ppm": 600.0,
        "gas_e_scale_ppm": 20.0,
    },
    "ethylene_methane": {
        "filename": "ethylene_methane_1Hz.npz",
        "gas_x_name": "methane",
        "gas_x_scale_ppm": 300.0,
        "gas_e_scale_ppm": 20.0,
    },
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_step_initialization(results_root: Path, channels: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Ambil median tau Bagian 1.5 sebagai inisialisasi; fallback 10/20 s."""
    tau_up = np.full(len(channels), 10.0, dtype=np.float32)
    tau_down = np.full(len(channels), 20.0, dtype=np.float32)
    path = results_root / "part1" / "part1_5_sensor_summary.csv"
    if not path.is_file():
        return tau_up, tau_down

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        by_sensor = {int(row["sensor"]): row for row in rows if row.get("sensor")}
        for j, sensor in enumerate(channels):
            row = by_sensor.get(sensor)
            if not row:
                continue
            up = float(row.get("median_tau_up_s", "nan"))
            down = float(row.get("median_tau_down_s", "nan"))
            if np.isfinite(up) and 1.1 < up < 299:
                tau_up[j] = up
            if np.isfinite(down) and 1.1 < down < 299:
                tau_down[j] = down
    except Exception as exc:
        print(f"PERINGATAN: inisialisasi tau dari Bagian 1.5 gagal ({exc}); gunakan 10/20 s.")
    return tau_up, tau_down


def load_dataset(
    data_dir: Path,
    dataset_key: str,
    use_chamber: bool,
    tau_c_s: float,
    td_s: float,
) -> dict[str, Any]:
    spec = DATASETS[dataset_key]
    path = data_dir / spec["filename"]
    if not path.is_file():
        raise FileNotFoundError(
            f"Cache tidak ditemukan: {path}\n"
            "Pastikan Bagian 1.3 sudah membuat cache 1 Hz."
        )

    with np.load(path, allow_pickle=False) as z:
        time_s = z["time_s"].astype(np.float64)
        gas_x = z["gas_x_ppm"].astype(np.float64)
        gas_e = z["gas_e_ppm"].astype(np.float64)
        sensors = z["sensors"].astype(np.float64)

    if sensors.ndim != 2 or sensors.shape[1] != 16:
        raise ValueError(f"{path.name}: sensors harus berbentuk (N,16), ditemukan {sensors.shape}.")
    if not (len(time_s) == len(gas_x) == len(gas_e) == len(sensors)):
        raise ValueError(f"{path.name}: panjang kolom cache tidak konsisten.")
    if len(time_s) < 24010:
        raise ValueError(f"{path.name}: data tidak cukup untuk split latih/uji sampai 24000 s.")
    if np.any(np.diff(time_s) <= 0):
        raise ValueError(f"{path.name}: time_s harus monoton naik.")

    # Set point fisik tidak negatif. Nilai kecil negatif dapat muncul akibat
    # filter anti-aliasing zero-phase di sekitar perubahan set point.
    x_scale = float(spec["gas_x_scale_ppm"])
    e_scale = float(spec["gas_e_scale_ppm"])
    gas_x = np.clip(gas_x, 0.0, x_scale)
    gas_e = np.clip(gas_e, 0.0, e_scale)

    if use_chamber:
        x_ch = chamber_response(gas_x, dt=1.0, tau_c=tau_c_s, td_s=td_s)
        e_ch = chamber_response(gas_e, dt=1.0, tau_c=tau_c_s, td_s=td_s)
    else:
        x_ch = gas_x.astype(np.float32)
        e_ch = gas_e.astype(np.float32)

    # Sensor 2 (nomor kanal 2) dikeluarkan sesuai peringatan kualitas UCI 322.
    channel_indices = np.asarray([c - 1 for c in CHANNELS], dtype=int)
    selected = sensors[:, channel_indices]
    valid = np.isfinite(selected) & (selected > 0.0)
    if not np.all(valid[time_s >= 1200.0]):
        bad = np.argwhere(~valid & (time_s[:, None] >= 1200.0))
        raise ValueError(
            f"{path.name}: terdapat nilai sensor nonpositif/invalid setelah warm-up "
            f"pada kanal selain sensor 2 (contoh indeks {bad[:5].tolist()}). "
            "Perlu kebijakan penanganan eksplisit sebelum logaritma."
        )

    y = np.log(np.maximum(selected, 1e-8)).astype(np.float32)
    x_norm = (x_ch / x_scale).astype(np.float32)
    e_norm = (e_ch / e_scale).astype(np.float32)

    return {
        "dataset": dataset_key,
        "path": str(path),
        "time_s": time_s,
        "x_norm": x_norm,
        "e_norm": e_norm,
        "y": y,
        "gas_x_scale_ppm": x_scale,
        "gas_e_scale_ppm": e_scale,
        "gas_x_name": spec["gas_x_name"],
        "use_chamber": bool(use_chamber),
        "tau_c_s": float(tau_c_s),
        "td_s": float(td_s),
    }


def initial_linear_parameters(
    x: np.ndarray,
    e: np.ndarray,
    y: np.ndarray,
    start: int,
    end: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Inisialisasi g0, kX, kE dari regresi linear y ~ 1 + x_norm + e_norm.
    Ini hanya inisialisasi numerik; parameter akhir tetap dipelajari lewat ODE.
    """
    X = np.column_stack([
        np.ones(end - start, dtype=np.float64),
        x[start:end].astype(np.float64),
        e[start:end].astype(np.float64),
    ])
    g0 = np.zeros(y.shape[1], dtype=np.float32)
    kx = np.zeros(y.shape[1], dtype=np.float32)
    ke = np.zeros(y.shape[1], dtype=np.float32)
    for j in range(y.shape[1]):
        coef = np.linalg.lstsq(X, y[start:end, j].astype(np.float64), rcond=None)[0]
        g0[j] = float(coef[0])
        kx[j] = float(np.clip(coef[1], -4.8, 4.8))
        ke[j] = float(np.clip(coef[2], -4.8, 4.8))
    return g0, kx, ke


def r2_per_channel(y: np.ndarray, pred: np.ndarray, start: int, end: int) -> list[float]:
    values: list[float] = []
    for j in range(y.shape[1]):
        yt = y[start:end, j].astype(np.float64)
        yp = pred[start:end, j].astype(np.float64)
        mask = np.isfinite(yt) & np.isfinite(yp)
        yt = yt[mask]
        yp = yp[mask]
        if yt.size < 2:
            values.append(float("nan"))
            continue
        ss_res = float(np.sum((yt - yp) ** 2))
        ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
        values.append(float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan"))
    return values


def free_run_predict(
    model: MOXArray,
    x: np.ndarray,
    e: np.ndarray,
    y: np.ndarray,
    start: int,
    end: int,
    reinitialize_s: int = 1000,
) -> np.ndarray:
    """
    Free-run per segmen, dengan keadaan awal y terukur di-reset setiap 1000 s.
    Return hanya array sepanjang [start,end), shape (N,C).
    """
    pred = np.full((end - start, y.shape[1]), np.nan, dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for seg_start in range(start, end, reinitialize_s):
            seg_end = min(seg_start + reinitialize_s, end)
            tx = torch.from_numpy(x[seg_start:seg_end])
            te = torch.from_numpy(e[seg_start:seg_end])
            y0 = torch.from_numpy(y[seg_start])
            yp = model.simulate(y0, tx, te, dt=1.0).cpu().numpy()
            pred[seg_start - start:seg_end - start] = yp
    return pred


def evaluate_ranges(
    model: MOXArray,
    data: dict[str, Any],
    ranges: dict[str, tuple[int, int]],
) -> tuple[dict[str, list[float]], dict[str, np.ndarray]]:
    predictions: dict[str, np.ndarray] = {}
    scores: dict[str, list[float]] = {}
    for name, (start, end) in ranges.items():
        pred = free_run_predict(
            model, data["x_norm"], data["e_norm"], data["y"],
            start, end, reinitialize_s=1000,
        )
        predictions[name] = pred
        # Target dan prediksi dipotong ke rentang yang sama.
        scores[name] = r2_per_channel(
            data["y"][start:end], pred, 0, end - start
        )
    return scores, predictions


def make_validation_windows(
    start: int,
    end: int,
    window: int,
    count: int = 8,
) -> np.ndarray:
    max_start = end - (window + 1)
    if max_start < start:
        raise ValueError(f"Jendela W={window} terlalu panjang untuk rentang validasi.")
    starts = np.linspace(start, max_start, num=min(count, max_start - start + 1))
    return np.unique(starts.astype(np.int64))


def train_model(
    data: dict[str, Any],
    results_root: Path,
    channels: list[int],
    window_s: int,
    epochs: int,
    batch_windows: int,
    seed: int,
    asymmetric_tau: bool,
    use_chamber: bool,
    learning_rate: float = 0.01,
    patience: int = 60,
) -> tuple[MOXArray, dict[str, Any]]:
    t = data["time_s"]
    x = data["x_norm"]
    e = data["e_norm"]
    y = data["y"]
    train_start = int(np.searchsorted(t, 1200.0))
    train_core_end = int(np.searchsorted(t, 19440.0))
    validation_start = int(np.searchsorted(t, 19440.0))
    validation_end = int(np.searchsorted(t, 24000.0))
    window = int(window_s)

    if train_core_end - train_start <= window + 2:
        raise ValueError("Rentang training terlalu pendek dibanding W.")
    if validation_end - validation_start <= window + 2:
        raise ValueError("Rentang validasi terlalu pendek dibanding W.")

    g0_init, kx_init, ke_init = initial_linear_parameters(
        x, e, y, train_start, train_core_end
    )
    tau_up_init, tau_down_init = load_step_initialization(results_root, channels)

    model = MOXArray(
        g0_init, kx_init, ke_init,
        tau_up_init=tau_up_init,
        tau_down_init=tau_down_init,
        asymmetric_tau=asymmetric_tau,
    )
    optimizer = torch.optim.Adam(
        model.trainable_parameters(include_asymmetric_tau=asymmetric_tau),
        lr=learning_rate,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=20, min_lr=5e-4
    )

    xt = torch.from_numpy(x)
    et = torch.from_numpy(e)
    yt = torch.from_numpy(y)
    offsets = torch.arange(window + 1, dtype=torch.long)
    rng = np.random.default_rng(seed)

    val_starts = make_validation_windows(
        validation_start, validation_end, window, count=8
    )
    val_idx = torch.from_numpy(val_starts[:, None] + offsets.numpy()[None, :])
    val_x = xt[val_idx]
    val_e = et[val_idx]
    val_y = yt[val_idx].permute(0, 2, 1)

    best_val = float("inf")
    best_state = None
    best_epoch = 0
    no_improve = 0
    train_history: list[float] = []
    val_history: list[float] = []
    started = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        max_start = train_core_end - window - 1
        starts = rng.integers(train_start, max_start + 1, size=batch_windows)
        idx = torch.from_numpy(starts[:, None] + offsets.numpy()[None, :])

        batch_x = xt[idx]
        batch_e = et[idx]
        batch_y = yt[idx].permute(0, 2, 1)
        y0 = batch_y[:, :, 0]

        pred, positivity_penalty = model.simulate_batch(
            y0, batch_x, batch_e, dt=1.0
        )
        p = model.physical_parameters()
        data_loss = torch.mean((pred - batch_y) ** 2)
        parameter_penalty = 1e-5 * torch.mean(p["kX"] ** 2 + p["kE"] ** 2)
        loss = data_loss + 20.0 * positivity_penalty + parameter_penalty

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.trainable_parameters(asymmetric_tau), max_norm=10.0)
        optimizer.step()
        train_history.append(float(loss.detach().cpu()))

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            model.eval()
            with torch.no_grad():
                val_pred, val_penalty = model.simulate_batch(
                    val_y[:, :, 0], val_x, val_e, dt=1.0
                )
                val_loss = torch.mean((val_pred - val_y) ** 2) + 20.0 * val_penalty
            val_value = float(val_loss.cpu())
            val_history.append(val_value)
            scheduler.step(val_value)

            if val_value < best_val - 1e-7:
                best_val = val_value
                best_epoch = epoch
                best_state = {
                    key: value.detach().clone()
                    for key, value in model.state_dict().items()
                }
                no_improve = 0
            else:
                no_improve += 10

            if no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    info = {
        "window_s": int(window),
        "epochs_requested": int(epochs),
        "epochs_completed": int(epoch),
        "best_epoch": int(best_epoch),
        "best_validation_mse": float(best_val),
        "training_seconds": float(time.time() - started),
        "train_loss": train_history,
        "validation_loss": val_history,
        "train_range_s": [1200.0, 19440.0],
        "validation_range_s": [19440.0, 24000.0],
        "test_range_s": [24000.0, float(t[-1])],
        "free_run_reinitialize_s": 1000,
        "asymmetric_tau": bool(asymmetric_tau),
        "use_chamber": bool(use_chamber),
    }
    return model, info


def parameter_arrays(model: MOXArray) -> dict[str, list[float]]:
    with torch.no_grad():
        p = model.physical_parameters()
        return {
            name: [float(v) for v in tensor.detach().cpu().numpy().tolist()]
            for name, tensor in p.items()
        }


def plot_test_fit(
    data: dict[str, Any],
    prediction: np.ndarray,
    start: int,
    end: int,
    channels: list[int],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(channels)
    rows, cols = 5, 3
    fig, axes = plt.subplots(rows, cols, figsize=(16, 15), sharex=True)
    axes = axes.ravel()
    t = data["time_s"][start:end] - data["time_s"][start]
    measured = data["y"][start:end]
    pred = prediction
    for j, sensor in enumerate(channels):
        ax = axes[j]
        ax.plot(t, measured[:, j], lw=0.8, label="Terukur")
        ax.plot(t, pred[:, j], lw=0.8, label="Simulasi")
        ax.set_title(f"Sensor {sensor}")
        ax.grid(alpha=0.2)
        if j % cols == 0:
            ax.set_ylabel("ln G")
        if j >= (rows - 1) * cols:
            ax.set_xlabel("Waktu sejak awal uji (s)")
    for j in range(n, len(axes)):
        axes[j].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False)
    fig.suptitle(
        f"{data['dataset']}: free-run test 1000 s pertama (reset state di awal segmen)",
        y=0.995,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_training_curves(
    histories: dict[str, dict[str, Any]],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (dataset, info) in zip(axes, histories.items()):
        ax.plot(info["train_loss"], label="Training loss", lw=1)
        val_x = np.linspace(0, len(info["train_loss"]) - 1, len(info["validation_loss"]))
        ax.plot(val_x, info["validation_loss"], label="Validation MSE", marker="o", ms=3)
        ax.set_title(dataset)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE + penalty")
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def score_summary(scores: dict[str, list[float]]) -> dict[str, float]:
    return {
        f"mean_r2_{key}": float(np.nanmean(values))
        for key, values in scores.items()
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    torch.set_num_threads(max(1, int(args.threads)))
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    results_root = Path(args.results_dir)
    detailed_dir = results_root / "part2"
    figures_dir = Path(args.figures_dir)
    detailed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tau_c_s = 60.0 / (300.0 / 60.0)  # V=60 ml, Q=300 ml/min => 12 s
    dataset_results: dict[str, Any] = {}
    all_parameters: list[dict[str, Any]] = []
    ablation_rows: list[dict[str, Any]] = []
    model_states: dict[str, Any] = {}
    main_histories: dict[str, dict[str, Any]] = {}

    variants = [
        {
            "name": "main_asymmetric_chamber_W300",
            "window": args.window,
            "asymmetric_tau": True,
            "use_chamber": True,
            "main": True,
        },
        {
            "name": "ablation_symmetric_tau",
            "window": args.window,
            "asymmetric_tau": False,
            "use_chamber": True,
            "main": False,
        },
        {
            "name": "ablation_no_chamber",
            "window": args.window,
            "asymmetric_tau": True,
            "use_chamber": False,
            "main": False,
        },
        {
            "name": "ablation_longer_W",
            "window": args.window2,
            "asymmetric_tau": True,
            "use_chamber": True,
            "main": False,
        },
    ]

    for d_idx, dataset_key in enumerate(DATASETS):
        print(f"\n=== P1: {dataset_key} ===")
        ds_result: dict[str, Any] = {"gas_x_name": DATASETS[dataset_key]["gas_x_name"]}
        for v_idx, variant in enumerate(variants):
            if not variant["main"] and args.skip_ablation:
                continue
            print(
                f"\nTraining {variant['name']} | W={variant['window']} s | "
                f"asymmetric_tau={variant['asymmetric_tau']} | chamber={variant['use_chamber']}"
            )
            data = load_dataset(
                data_dir,
                dataset_key,
                use_chamber=variant["use_chamber"],
                tau_c_s=tau_c_s,
                td_s=args.transport_delay,
            )
            model, info = train_model(
                data=data,
                results_root=results_root,
                channels=CHANNELS,
                window_s=variant["window"],
                epochs=args.epochs,
                batch_windows=args.batch_windows,
                # Seed sama antar-varian dalam satu dataset agar ablation
                # memakai urutan jendela acak yang sebanding.
                seed=args.seed + d_idx * 100,
                asymmetric_tau=variant["asymmetric_tau"],
                use_chamber=variant["use_chamber"],
                learning_rate=args.learning_rate,
                patience=args.patience,
            )

            t = data["time_s"]
            ranges = {
                "train": (
                    int(np.searchsorted(t, 1200.0)),
                    int(np.searchsorted(t, 19440.0)),
                ),
                "validation": (
                    int(np.searchsorted(t, 19440.0)),
                    int(np.searchsorted(t, 24000.0)),
                ),
                "test": (
                    int(np.searchsorted(t, 24000.0)),
                    len(t),
                ),
            }
            scores, predictions = evaluate_ranges(model, data, ranges)
            p = parameter_arrays(model)
            variant_result = {
                "config": info,
                "scores": scores,
                "parameters": p,
                "summary": score_summary(scores),
            }
            ds_result[variant["name"]] = variant_result

            summary = score_summary(scores)
            ablation_rows.append({
                "dataset": dataset_key,
                "variant": variant["name"],
                "W_s": variant["window"],
                "tau_mode": "asymmetric" if variant["asymmetric_tau"] else "symmetric",
                "chamber": bool(variant["use_chamber"]),
                "epochs_completed": info["epochs_completed"],
                "best_epoch": info["best_epoch"],
                "validation_mse": info["best_validation_mse"],
                "mean_r2_train": summary["mean_r2_train"],
                "mean_r2_validation": summary["mean_r2_validation"],
                "mean_r2_test": summary["mean_r2_test"],
                "training_seconds": info["training_seconds"],
            })

            if variant["main"]:
                main_histories[dataset_key] = info
                model_states[dataset_key] = {
                    "state_dict": model.state_dict(),
                    "config": {
                        "channels": CHANNELS,
                        "window_s": variant["window"],
                        "tau_c_s": tau_c_s,
                        "transport_delay_s": args.transport_delay,
                        "gas_x_scale_ppm": data["gas_x_scale_ppm"],
                        "gas_e_scale_ppm": data["gas_e_scale_ppm"],
                        "asymmetric_tau": True,
                        "use_chamber": True,
                    },
                }
                # Plot 1000 s pertama pada data uji, dengan reset awal segmen.
                test_start, test_end = ranges["test"]
                plot_end = min(test_start + 1000, test_end)
                test_prediction = predictions["test"][:plot_end - test_start]
                plot_test_fit(
                    data, test_prediction, test_start, plot_end, CHANNELS,
                    figures_dir / f"part2_test_fit_1000s_{dataset_key}.png",
                )

                tau_init_up, tau_init_down = load_step_initialization(results_root, CHANNELS)
                for j, sensor in enumerate(CHANNELS):
                    all_parameters.append({
                        "dataset": dataset_key,
                        "sensor": sensor,
                        "g0": p["g0"][j],
                        "kX_normalized": p["kX"][j],
                        "kE_normalized": p["kE"][j],
                        "kX_per_ppm": p["kX"][j] / data["gas_x_scale_ppm"],
                        "kE_per_ppm": p["kE"][j] / data["gas_e_scale_ppm"],
                        "beta": p["beta"][j],
                        "tau_up_s": p["tau_up"][j],
                        "tau_down_s": p["tau_down"][j],
                        "tau_up_part1_5_init_s": float(tau_init_up[j]),
                        "tau_down_part1_5_init_s": float(tau_init_down[j]),
                        "r2_train": scores["train"][j],
                        "r2_validation": scores["validation"][j],
                        "r2_test": scores["test"][j],
                    })
                ds_result["main"] = variant_result
                ds_result["metadata"] = {
                    "source_cache": Path(data["path"]).name,
                    "gas_x_name": data["gas_x_name"],
                    "channels_used": CHANNELS,
                    "faulty_sensor_excluded": 2,
                    "sensor_signal": "ln(conductance)",
                    "concentration_normalization": {
                        "gas_x_scale_ppm": data["gas_x_scale_ppm"],
                        "ethylene_scale_ppm": data["gas_e_scale_ppm"],
                    },
                    "chamber": {
                        "volume_ml": 60.0,
                        "flow_ml_min": 300.0,
                        "tau_c_s": tau_c_s,
                        "transport_delay_fixed_s": args.transport_delay,
                    },
                    "data_split": {
                        "warmup_excluded_before_s": 1200.0,
                        "training_s": [1200.0, 19440.0],
                        "validation_s": [19440.0, 24000.0],
                        "test_s": [24000.0, float(t[-1])],
                    },
                }

        dataset_results[dataset_key] = ds_result

    # Figure kurva loss hanya untuk konfigurasi utama.
    plot_training_curves(main_histories, figures_dir / "part2_training_curves.png")

    # Tabel parameter utama dan tabel ablasi.
    parameter_path = detailed_dir / "part2_parameters.csv"
    if all_parameters:
        with parameter_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_parameters[0].keys()))
            writer.writeheader()
            writer.writerows(all_parameters)

    ablation_path = detailed_dir / "part2_ablation.csv"
    if ablation_rows:
        with ablation_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(ablation_rows[0].keys()))
            writer.writeheader()
            writer.writerows(ablation_rows)

    # Simpan bobot model utama agar hasil dapat diperiksa/dipakai ulang.
    torch.save(model_states, detailed_dir / "part2_models.pt")

    # Skema teratas mengikuti Lampiran A PDF untuk dataset utama ethylene_CO,
    # sedangkan kedua eksperimen disimpan lengkap di key "datasets".
    primary = dataset_results["ethylene_CO"]["main"]
    report = {
        "channels": CHANNELS,
        "r2_train": primary["scores"]["train"],
        "r2_validation": primary["scores"]["validation"],
        "r2_test": primary["scores"]["test"],
        "g0": primary["parameters"]["g0"],
        "tau_up": primary["parameters"]["tau_up"],
        "tau_down": primary["parameters"]["tau_down"],
        "beta": primary["parameters"]["beta"],
        "kX": primary["parameters"]["kX"],
        "kE": primary["parameters"]["kE"],
        "ablation": {
            key: {
                dataset: dataset_results[dataset][key]["summary"]
                for dataset in dataset_results
                if key in dataset_results[dataset]
            }
            for key in [v["name"] for v in variants if v["name"] != "main_asymmetric_chamber_W300"]
        },
        "datasets": dataset_results,
        "implementation": {
            "seed": int(args.seed),
            "python_torch_device": "cpu",
            "torch_version": str(torch.__version__),
            "tau_c_s": float(tau_c_s),
            "transport_delay_fixed_s": float(args.transport_delay),
            "main_window_s": int(args.window),
            "ablation_window_s": int(args.window2),
            "multiple_shooting_batch_windows": int(args.batch_windows),
            "epochs_requested": int(args.epochs),
            "validation_policy": "last 20% of [1200,24000) s; [19440,24000) s",
            "test_policy": "held out [24000, end); never used for training or early stopping",
            "free_run_policy": "reinitialize from measured state every 1000 s",
            "sensor_2_policy": "excluded from all fits because UCI 322 ethylene-CO channel 2 is faulty",
            "negative_setpoint_policy": "clip small negative filtered set points to zero before chamber model",
            "transport_delay_note": (
                "td is fixed by CLI (default 0 s), not trained, because the required per-sensor "
                "parameter list in task 2.2 contains g0,kX,kE,beta,tau_up,tau_down but not td."
            ),
        },
        "outputs": {
            "parameter_csv": str(parameter_path),
            "ablation_csv": str(ablation_path),
            "model_checkpoint": str(detailed_dir / "part2_models.pt"),
            "training_figure": str(figures_dir / "part2_training_curves.png"),
        },
    }
    metrics_path = detailed_dir / "part2_metrics_extended.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")

    print("\n=== RINGKASAN P1: KONFIGURASI UTAMA ===")
    for dataset_key in DATASETS:
        main = dataset_results[dataset_key]["main"]
        print(f"\n{dataset_key}")
        for split in ["train", "validation", "test"]:
            vals = np.asarray(main["scores"][split], dtype=float)
            print(f"mean R2 {split}: {np.nanmean(vals):.4f} | min={np.nanmin(vals):.4f} | max={np.nanmax(vals):.4f}")
        p = main["parameters"]
        print(f"median tau_up={np.median(p['tau_up']):.3f} s; median tau_down={np.median(p['tau_down']):.3f} s")
        print(f"best epoch={main['config']['best_epoch']}; val MSE={main['config']['best_validation_mse']:.6g}")

    print("\n=== ABLASI: MEAN R2 UJI ===")
    for row in ablation_rows:
        print(
            f"{row['dataset']} | {row['variant']} | "
            f"R2 test={row['mean_r2_test']:.4f} | W={row['W_s']} s"
        )

    print(f"\nMetrics: {metrics_path}")
    print(f"Parameter table: {parameter_path}")
    print(f"Ablation table: {ablation_path}")
    print(f"Model checkpoint: {detailed_dir / 'part2_models.pt'}")
    print("\nSELESAI P1.")
    return report



def part3(
    root: str | Path,
    key: str,
    frac: float = 1.0,
    lam: float = 0.0,
    seed: int = 2026,
    epochs: int = 50,
    patience: int = 9,
    steps: int = 12,
    batch: int = 256,
) -> dict[str, Any]:
    """
    Public P2 entry point.

    The EAS handout names `part3` as a required implementation but the
    referenced starter kit was not distributed. This repository therefore
    exposes and documents this explicit interface, delegating to the tested
    P2 implementation in code/part3/code/eas_pinn_part3.py.
    """
    project_root = Path(__file__).resolve().parents[2]
    workspace = project_root / "code" / "part3"
    implementation_dir = workspace / "code"
    for item in (workspace, implementation_dir):
        if str(item) not in sys.path:
            sys.path.insert(0, str(item))
    from eas_pinn_part3 import part3 as _part3
    return _part3(
        Path(root), key, frac=frac, lam=lam, seed=seed,
        epochs=epochs, patience=patience, steps=steps, batch=batch,
    )

def main() -> None:
    parser = argparse.ArgumentParser(description="EAS SPS PINN — Bagian 2 / P1.")
    parser.add_argument("--part", choices=["2"], default="2")
    parser.add_argument("--data-dir", default="processed/uci322")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--figures-dir", default="figures/part2")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-windows", type=int, default=4)
    parser.add_argument("--window", type=int, default=300)
    parser.add_argument("--window2", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=0.01)
    parser.add_argument("--patience", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--transport-delay", type=float, default=0.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--skip-ablation", action="store_true")
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_windows < 1:
        parser.error("--epochs dan --batch-windows harus positif.")
    if args.window < 10 or args.window2 < 10:
        parser.error("Window W harus minimal 10 detik.")
    if args.transport_delay < 0:
        parser.error("--transport-delay tidak boleh negatif.")

    try:
        run(args)
    except Exception as exc:
        print(f"\nERROR P1: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
