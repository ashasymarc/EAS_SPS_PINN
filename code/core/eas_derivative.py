#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bagian 1.4 EAS SPS PINN:
Implementasi turunan Savitzky-Golay mandiri dan pembanding beda hingga
terpusat pada cache UCI 322 1 Hz.

Tidak memakai scipy.signal.savgol_filter. Welch PSD diambil dari
implementasi mandiri eas_signal.py untuk mengukur energi frekuensi tinggi
turunan sebagai proksi derau.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Iterable, Tuple

import numpy as np

from eas_data import load_cache_322
from eas_signal import welch_psd


def savitzky_golay_coefficients(
    window_length: int, polyorder: int, delta: float = 1.0
) -> np.ndarray:
    """Koefisien turunan pertama SG dari least squares polinomial lokal."""
    if window_length < 3 or window_length % 2 != 1:
        raise ValueError("window_length harus ganjil dan >= 3.")
    if polyorder < 1 or polyorder >= window_length:
        raise ValueError("polyorder harus >= 1 dan < window_length.")
    if delta <= 0:
        raise ValueError("delta harus positif.")

    half = window_length // 2
    t = np.arange(-half, half + 1, dtype=np.float64) * float(delta)
    vandermonde = np.vander(t, N=polyorder + 1, increasing=True)
    # a = pinv(V) @ y; turunan di pusat (t=0) adalah koefisien a_1.
    return np.linalg.pinv(vandermonde)[1, :]


def savitzky_golay_derivative(
    x: np.ndarray,
    window_length: int,
    polyorder: int = 3,
    delta: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Turunan SG valid-only; mengembalikan turunan dan indeks pusat."""
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if not np.all(np.isfinite(x)):
        raise ValueError("Sinyal mengandung NaN atau inf.")
    coeff = savitzky_golay_coefficients(window_length, polyorder, delta)
    windows = np.lib.stride_tricks.sliding_window_view(x, window_length)
    derivative = windows @ coeff
    half = window_length // 2
    centers = np.arange(half, x.size - half, dtype=np.int64)
    return derivative, centers


def centered_finite_difference(
    x: np.ndarray, window_length: int, delta: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Beda hingga terpusat dengan rentang waktu sama dengan jendela SG.
    Untuk jendela 11, memakai (x[n+5]-x[n-5])/(10 delta).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if window_length < 3 or window_length % 2 != 1:
        raise ValueError("window_length harus ganjil dan >= 3.")
    if delta <= 0:
        raise ValueError("delta harus positif.")
    half = window_length // 2
    derivative = (x[2 * half:] - x[:-2 * half]) / (2.0 * half * delta)
    centers = np.arange(half, x.size - half, dtype=np.int64)
    return derivative, centers


def high_frequency_rms(
    derivative: np.ndarray,
    fs: float,
    band_low_hz: float = 0.10,
    nperseg: int = 256,
) -> Dict[str, float]:
    """
    RMS energi turunan pada pita 0.10 Hz hingga Nyquist.
    Ini dipakai sebagai proksi derau frekuensi tinggi, bukan estimasi
    derau absolut karena dinamika nyata pada pita tersebut juga dapat masuk.
    """
    d = np.asarray(derivative, dtype=np.float64).reshape(-1)
    if d.size < nperseg:
        nperseg = 1 << (d.size.bit_length() - 1)
    if nperseg < 8:
        raise ValueError("Data turunan terlalu pendek untuk PSD.")
    freq, psd, info = welch_psd(
        d, fs=fs, nperseg=nperseg, noverlap=nperseg // 2
    )
    band = (freq >= band_low_hz) & (freq <= fs / 2.0)
    if np.count_nonzero(band) < 2:
        raise ValueError("Tidak cukup bin PSD pada pita frekuensi tinggi.")
    power = float(np.trapezoid(psd[band], freq[band]))
    return {
        "hf_band_low_hz": float(band_low_hz),
        "hf_band_high_hz": float(fs / 2.0),
        "hf_derivative_rms": float(np.sqrt(max(power, 0.0))),
        "derivative_std": float(np.std(d)),
        "welch_nperseg": int(info["nperseg"]),
        "welch_frequency_resolution_hz": float(info["frequency_resolution_hz"]),
    }


def run_part14(
    cache_path: Path,
    results_dir: Path,
    figures_dir: Path,
    start_time_s: float = 14000.0,
    duration_s: float = 1200.0,
    channels: Iterable[int] = (4, 5, 9),
    windows: Iterable[int] = (11, 21),
    polyorder: int = 3,
) -> Dict:
    """Jalankan perbandingan SG dan beda hingga pada cache 1 Hz UCI 322."""
    cache = load_cache_322(cache_path)
    time_s = np.asarray(cache["time_s"], dtype=np.float64)
    sensors = np.asarray(cache["sensors"], dtype=np.float64)
    fs = float(cache["metadata"].get("sampling_rate_hz", 1.0))
    if not np.isclose(fs, 1.0):
        raise ValueError(f"Bagian 1.4 mengharapkan cache 1 Hz, ditemukan {fs} Hz.")
    if sensors.ndim != 2 or sensors.shape[1] != 16:
        raise ValueError(f"Harus ada 16 kanal sensor, ditemukan {sensors.shape}.")

    i0 = int(np.searchsorted(time_s, start_time_s, side="left"))
    i1 = int(np.searchsorted(time_s, start_time_s + duration_s, side="left"))
    if i1 - i0 < max(windows) + 16:
        raise ValueError("Jendela analisis terlalu pendek atau di luar cache.")
    t = time_s[i0:i1]
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    channels = tuple(int(c) for c in channels)
    windows = tuple(int(w) for w in windows)
    report: Dict = {
        "dataset": "UCI 322 ethylene_CO 1 Hz cache",
        "analysis_window_s": [float(t[0]), float(t[-1])],
        "sampling_rate_hz": fs,
        "channels_sensor_numbers_1_based": [int(c) for c in channels],
        "window_lengths_samples": [int(w) for w in windows],
        "window_spans_seconds": [float((w - 1) / fs) for w in windows],
        "polyorder": int(polyorder),
        "derivative_method": (
            "Savitzky-Golay first derivative from local polynomial least squares; "
            "custom implementation, valid-only edges"
        ),
        "finite_difference_method": (
            "Centered endpoint finite difference over the same total window span"
        ),
        "noise_proxy": (
            "RMS of derivative PSD integrated from 0.10 Hz to Nyquist (0.50 Hz); "
            "this is a high-frequency roughness proxy, not pure noise"
        ),
        "signal_representation": (
            "Sensor values used as stored in UCI 322 cache; no extra log or "
            "conductance transform is applied in this preprocessing comparison."
        ),
        "channels": {},
    }

    # Plot time excerpt, keeping the same center indices for all methods.
    excerpt_end = min(float(t[0]) + 300.0, float(t[-1]))
    fig, axes = plt.subplots(len(tuple(channels)), 2, figsize=(14, 3.6 * len(tuple(channels))))
    if len(tuple(channels)) == 1:
        axes = np.asarray([axes])
    bar_labels = []
    bar_values = []

    for row, sensor_no in enumerate(channels):
        if not 1 <= int(sensor_no) <= 16:
            raise ValueError(f"Nomor sensor harus 1..16, ditemukan {sensor_no}.")
        x = sensors[i0:i1, int(sensor_no) - 1]
        if not np.all(np.isfinite(x)):
            raise ValueError(f"sensor_{sensor_no:02d} mengandung NaN/inf.")
        sensor_key = f"sensor_{int(sensor_no):02d}"
        report["channels"][sensor_key] = {}

        for window in windows:
            sg, centers = savitzky_golay_derivative(
                x, int(window), polyorder=polyorder, delta=1.0 / fs
            )
            fd, fd_centers = centered_finite_difference(
                x, int(window), delta=1.0 / fs
            )
            if not np.array_equal(centers, fd_centers):
                raise RuntimeError("Indeks pusat SG dan beda hingga tidak cocok.")

            sg_noise = high_frequency_rms(sg, fs)
            fd_noise = high_frequency_rms(fd, fs)
            ratio = (
                float(sg_noise["hf_derivative_rms"] / fd_noise["hf_derivative_rms"])
                if fd_noise["hf_derivative_rms"] > 0 else None
            )
            report["channels"][sensor_key][str(window)] = {
                "window_length_samples": int(window),
                "window_span_seconds": float((window - 1) / fs),
                "savitzky_golay": sg_noise,
                "finite_difference": fd_noise,
                "sg_to_fd_hf_rms_ratio": ratio,
                "sg_noise_reduction_percent": (
                    float(100.0 * (1.0 - ratio)) if ratio is not None else None
                ),
                "n_derivative_samples": int(sg.size),
            }

            bar_labels.extend([
                f"{sensor_key}\nSG {window} samples",
                f"{sensor_key}\nFD {window} samples",
            ])
            bar_values.extend([
                sg_noise["hf_derivative_rms"],
                fd_noise["hf_derivative_rms"],
            ])

            center_time = t[centers]
            show = center_time <= excerpt_end
            axes[row, 0].plot(
                center_time[show], sg[show], label=f"SG window={window} samples"
            )
            axes[row, 1].plot(
                center_time[show], fd[show], label=f"Finite difference window={window} samples"
            )

        axes[row, 0].set_title(f"{sensor_key}: Savitzky-Golay")
        axes[row, 1].set_title(f"{sensor_key}: centered finite difference")
        for col in range(2):
            axes[row, col].set_xlabel("Time (s)")
            axes[row, col].set_ylabel("dy/dt (sensor units/s)")
            axes[row, col].grid(True, alpha=0.25)
            axes[row, col].legend(fontsize=8)

    fig.suptitle("Part 1.4: derivative comparison (first 300 s of analysis window)")
    fig.tight_layout()
    derivative_figure = figures_dir / "part1_4_derivative_comparison.png"
    fig.savefig(derivative_figure, dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    positions = np.arange(len(bar_values))
    ax.bar(positions, bar_values)
    ax.set_xticks(positions)
    ax.set_xticklabels(bar_labels, rotation=0, fontsize=8)
    ax.set_ylabel("High-frequency derivative RMS (sensor units/s)")
    ax.set_title("Derivative high-frequency roughness: SG vs finite difference")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    noise_figure = figures_dir / "part1_4_derivative_noise.png"
    fig.savefig(noise_figure, dpi=180, bbox_inches="tight")
    plt.close(fig)

    report["figures"] = {
        "derivative_comparison": str(derivative_figure),
        "derivative_noise": str(noise_figure),
    }
    report_path = results_dir / "part1_4_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Derivative figure: {derivative_figure}")
    print(f"Noise comparison figure: {noise_figure}")
    print(f"Part 1.4 metrics: {report_path}")
    for sensor_key, windows_data in report["channels"].items():
        for window, values in windows_data.items():
            sg_rms = values["savitzky_golay"]["hf_derivative_rms"]
            fd_rms = values["finite_difference"]["hf_derivative_rms"]
            reduction = values["sg_noise_reduction_percent"]
            print(
                f"{sensor_key} window={window} samples ({int(window) - 1}s span): "
                f"SG HF-RMS={sg_rms:.6g}; FD HF-RMS={fd_rms:.6g}; "
                f"SG reduction={reduction:.2f}%"
            )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bagian 1.4: turunan Savitzky-Golay vs beda hingga."
    )
    parser.add_argument(
        "--cache", default="processed/uci322/ethylene_CO_1Hz.npz",
        help="Path cache UCI 322 1 Hz yang dibuat Bagian 1.3."
    )
    parser.add_argument("--results-dir", default="results/part1")
    parser.add_argument("--figures-dir", default="figures/part1")
    parser.add_argument("--start-time", type=float, default=14000.0)
    parser.add_argument("--duration", type=float, default=1200.0)
    parser.add_argument("--channels", default="4,5,9")
    parser.add_argument("--windows", default="11,21")
    parser.add_argument("--polyorder", type=int, default=3)
    args = parser.parse_args()

    channels = tuple(int(v.strip()) for v in args.channels.split(",") if v.strip())
    windows = tuple(int(v.strip()) for v in args.windows.split(",") if v.strip())
    try:
        run_part14(
            Path(args.cache),
            Path(args.results_dir),
            Path(args.figures_dir),
            start_time_s=args.start_time,
            duration_s=args.duration,
            channels=channels,
            windows=windows,
            polyorder=args.polyorder,
        )
        print("\nSELESAI.")
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
