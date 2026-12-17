#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
EAS SPS PINN - Bagian 1.6: UCI 308 flow modulation.
Implementasi DFT (Bluestein + radix-2 FFT), Butterworth orde 3,
median filter, dan zero-phase forward-backward filtering.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


FS_HZ = 25.0
N_POINTS = 7500
N_SENSORS = 16
SAMPLE_DEFAULT = 3
DISPLAY_SENSOR_DEFAULT = 7
DFT_WINDOW_S = (40.0, 170.0)
LP_CUTOFF_HZ = 0.01
HP_CUTOFF_HZ = 0.07
FILTER_ORDER = 3
MEDIAN_WINDOW = 5
N_CYCLES = 13


# ----------------------------- DFT implementation -----------------------------

def fft_radix2(x: np.ndarray) -> np.ndarray:
    """Iterative Cooley-Tukey radix-2 FFT. Input length must be a power of two."""
    a = np.asarray(x, dtype=np.complex128).copy()
    n = a.size
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("FFT radix-2 requires a power-of-two length.")
    if n == 1:
        return a
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]
    m = 2
    while m <= n:
        half = m // 2
        tw = np.exp(-2j * np.pi * np.arange(half) / m)
        blocks = a.reshape(-1, m)
        even = blocks[:, :half].copy()
        odd = blocks[:, half:].copy() * tw[None, :]
        blocks[:, :half] = even + odd
        blocks[:, half:] = even - odd
        a = blocks.reshape(-1)
        m *= 2
    return a


def ifft_radix2(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft_radix2(np.conj(X))) / X.size


def next_power_of_two(n: int) -> int:
    return 1 << (int(n - 1).bit_length())


def dft_bluestein(x: np.ndarray) -> np.ndarray:
    """
    Exact-length DFT via Bluestein convolution, implemented with radix-2 FFT.
    Returns the full complex DFT for arbitrary N.
    """
    x = np.asarray(x, dtype=np.complex128).reshape(-1)
    n = x.size
    if n < 1:
        raise ValueError("DFT input cannot be empty.")
    m = next_power_of_two(2 * n - 1)
    k = np.arange(n, dtype=np.float64)
    chirp_neg = np.exp(-1j * np.pi * (k * k) / n)
    chirp_pos = np.exp(1j * np.pi * (k * k) / n)

    a = np.zeros(m, dtype=np.complex128)
    b = np.zeros(m, dtype=np.complex128)
    a[:n] = x * chirp_neg
    b[:n] = chirp_pos
    if n > 1:
        j = np.arange(1, n, dtype=np.float64)
        b[m - (n - 1):] = np.exp(1j * np.pi * (j[::-1] * j[::-1]) / n)

    conv = ifft_radix2(fft_radix2(a) * fft_radix2(b))
    return chirp_neg * conv[:n]


def linear_detrend(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    t = np.arange(x.size, dtype=np.float64)
    tc = t - t.mean()
    xc = x - x.mean()
    denom = float(np.dot(tc, tc))
    slope = float(np.dot(tc, xc) / denom) if denom > 0 else 0.0
    return xc - slope * tc


def hann_window(n: int) -> np.ndarray:
    if n <= 1:
        return np.ones(n, dtype=np.float64)
    i = np.arange(n, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * i / (n - 1))


def one_sided_amplitude_spectrum(x: np.ndarray, fs: float) -> Tuple[np.ndarray, np.ndarray]:
    x = linear_detrend(x)
    w = hann_window(x.size)
    X = dft_bluestein(x * w)
    n = x.size
    freq = np.fft.rfftfreq(n, d=1.0 / fs)
    mag = np.abs(X[: n // 2 + 1]) / max(float(np.sum(w)), 1e-15)
    if mag.size > 2:
        mag[1:-1] *= 2.0
    return freq, mag


# ----------------------------- Filter implementation -------------------------

def median_filter_1d(x: np.ndarray, window: int = 5) -> np.ndarray:
    """Centered median filter with edge replication; odd window length."""
    x = np.asarray(x, dtype=np.float64)
    if window < 1 or window % 2 == 0:
        raise ValueError("Median window must be a positive odd integer.")
    if window == 1:
        return x.copy()
    pad = window // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    view = np.lib.stride_tricks.sliding_window_view(xp, window)
    return np.median(view, axis=-1)


def butterworth3_sos(fc_hz: float, fs_hz: float, kind: str) -> np.ndarray:
    """
    Third-order Butterworth SOS derived from analog poles and bilinear transform.
    The order-3 prototype is factored into one first-order and one second-order section.
    """
    if not (0.0 < fc_hz < fs_hz / 2.0):
        raise ValueError("Cutoff must lie between 0 and Nyquist.")
    t = math.tan(math.pi * fc_hz / fs_hz)
    den1 = 1.0 + t
    den2 = 1.0 + t + t * t
    a1_1 = (t - 1.0) / (t + 1.0)
    a2_2 = np.array([
        1.0,
        (-2.0 + 2.0 * t * t) / den2,
        (1.0 - t + t * t) / den2,
    ], dtype=np.float64)

    if kind == "lowpass":
        b1 = np.array([t / den1, t / den1, 0.0])
        b2 = np.array([t * t / den2, 2.0 * t * t / den2, t * t / den2])
    elif kind == "highpass":
        b1 = np.array([1.0 / den1, -1.0 / den1, 0.0])
        b2 = np.array([1.0 / den2, -2.0 / den2, 1.0 / den2])
    else:
        raise ValueError("kind must be 'lowpass' or 'highpass'.")

    s1 = np.array([b1[0], b1[1], b1[2], 1.0, a1_1, 0.0])
    s2 = np.array([b2[0], b2[1], b2[2], *a2_2])
    return np.vstack([s1, s2]).astype(np.float64)


def sosfilt_custom(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
    """SOS cascade using direct-form II transposed and steady-state initialization."""
    y = np.asarray(x, dtype=np.float64).copy()
    for sec in np.asarray(sos, dtype=np.float64):
        b0, b1, b2, a0, a1, a2 = sec
        b0, b1, b2 = b0 / a0, b1 / a0, b2 / a0
        a1, a2 = a1 / a0, a2 / a0
        if y.size == 0:
            return y
        x0 = float(y[0])
        den = 1.0 + a1 + a2
        num = b0 + b1 + b2
        yss = (num / den) * x0 if abs(den) > 1e-30 else 0.0
        z1 = yss - b0 * x0
        z2 = b2 * x0 - a2 * yss
        out = np.empty_like(y)
        for i, xn in enumerate(y):
            yn = b0 * xn + z1
            z1 = b1 * xn - a1 * yn + z2
            z2 = b2 * xn - a2 * yn
            out[i] = yn
        y = out
    return y


def sosfiltfilt_custom(sos: np.ndarray, x: np.ndarray, padlen: int = 12) -> np.ndarray:
    """Forward-backward SOS filter with odd reflection and steady-state initialization."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size <= padlen + 1:
        raise ValueError("Input must be 1-D and longer than padlen+1.")
    left = 2.0 * x[0] - x[padlen:0:-1]
    right = 2.0 * x[-1] - x[-2:-padlen-2:-1]
    ext = np.concatenate([left, x, right])
    y = sosfilt_custom(sos, ext)
    y = sosfilt_custom(sos, y[::-1])[::-1]
    return y[padlen:-padlen]


# ----------------------------- Data and analysis -----------------------------

def load_uci308(data_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_path = data_dir / "rawdata.csv.gz"
    feat_path = data_dir / "features.csv"
    if not raw_path.exists():
        raise FileNotFoundError(f"Missing UCI 308 file: {raw_path}")
    if not feat_path.exists():
        raise FileNotFoundError(f"Missing UCI 308 file: {feat_path}")
    raw = pd.read_csv(raw_path, compression="gzip")
    features = pd.read_csv(feat_path)
    expected_cols = [f"dR_t{i}" for i in range(1, N_POINTS + 1)]
    missing = [c for c in expected_cols if c not in raw.columns]
    if missing:
        raise ValueError(f"Raw data missing time columns, first missing: {missing[:3]}")
    if raw.shape[0] != 58 * 16:
        raise ValueError(f"Expected 928 raw rows, found {raw.shape[0]}")
    if features.shape[0] != 58:
        raise ValueError(f"Expected 58 feature rows, found {features.shape[0]}")
    return raw, features


def estimate_breathing_frequency(
    sample_rows: pd.DataFrame,
    fs: float = FS_HZ,
    window_s: Tuple[float, float] = DFT_WINDOW_S,
) -> Dict:
    t = np.arange(N_POINTS, dtype=np.float64) / fs
    lo = int(round(window_s[0] * fs))
    hi = int(round(window_s[1] * fs))
    nwin = hi - lo
    if nwin < 32:
        raise ValueError("DFT window too short.")
    spectra = []
    freq_ref = None
    for _, row in sample_rows.sort_values("sensor").iterrows():
        x = row[[f"dR_t{i}" for i in range(1, N_POINTS + 1)]].to_numpy(dtype=np.float64)
        freq, mag = one_sided_amplitude_spectrum(x[lo:hi], fs)
        if freq_ref is None:
            freq_ref = freq
        # Normalize each sensor within the fundamental search band before averaging.
        band = (freq >= 0.04) & (freq <= 0.12)
        scale = float(np.max(mag[band])) if np.any(band) else 1.0
        spectra.append(mag / max(scale, 1e-15))
    mean_mag = np.mean(np.vstack(spectra), axis=0)
    search = (freq_ref >= 0.04) & (freq_ref <= 0.12)
    fb_idx = np.flatnonzero(search)[np.argmax(mean_mag[search])]
    fb = float(freq_ref[fb_idx])

    harmonics = []
    for h in (1, 2, 3):
        target = h * fb
        width = max(2.0 * fs / nwin, 0.015)
        band = (freq_ref >= max(0.0, target - width)) & (freq_ref <= target + width)
        if np.any(band):
            ids = np.flatnonzero(band)
            idx = ids[np.argmax(mean_mag[band])]
            harmonics.append({
                "harmonic": h,
                "expected_frequency_hz": float(target),
                "peak_frequency_hz": float(freq_ref[idx]),
                "peak_offset_hz": float(freq_ref[idx] - target),
                "relative_mean_amplitude": float(mean_mag[idx]),
            })
    return {
        "fb_hz": fb,
        "period_s": 1.0 / fb,
        "harmonics": harmonics,
        "frequency_resolution_hz": fs / nwin,
        "dft_window_s": list(window_s),
        "dft_window_samples": int(nwin),
        "window": "Hann",
        "detrend": "linear",
        "method": "exact-length DFT via Bluestein convolution and radix-2 FFT",
        "mean_normalized_spectrum": mean_mag,
        "frequency_hz": freq_ref,
    }


def reconstruct_features(
    sample_rows: pd.DataFrame,
    feature_row: pd.Series,
    fb_hz: float,
    display_sensor: int = 7,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, np.ndarray]]]:
    period = 1.0 / fb_hz
    records: List[Dict] = []
    filtered: Dict[int, Dict[str, np.ndarray]] = {}
    dR_cols = [f"dR_t{i}" for i in range(1, N_POINTS + 1)]
    for _, row in sample_rows.sort_values("sensor").iterrows():
        sensor = int(row["sensor"])
        raw_x = row[dR_cols].to_numpy(dtype=np.float64)
        med_x = median_filter_1d(raw_x, MEDIAN_WINDOW)
        lp_sos = butterworth3_sos(LP_CUTOFF_HZ, FS_HZ, "lowpass")
        hp_sos = butterworth3_sos(HP_CUTOFF_HZ, FS_HZ, "highpass")
        low = sosfiltfilt_custom(lp_sos, med_x)
        high = sosfiltfilt_custom(hp_sos, med_x)

        for cycle in range(1, N_CYCLES + 1):
            start_s = (cycle - 1) * period
            end_s = cycle * period
            a = max(0, int(round(start_s * FS_HZ)))
            b = min(N_POINTS, int(round(end_s * FS_HZ)))
            if b <= a:
                raise RuntimeError(f"Cycle {cycle} outside the recorded sample.")
            local_idx = int(np.argmax(np.abs(high[a:b])))
            idx = a + local_idx
            ahf = float(abs(high[idx]))
            alf = float(abs(low[idx]))
            records.append({
                "sensor": sensor,
                "cycle": cycle,
                "cycle_start_s": start_s,
                "cycle_end_s": end_s,
                "feature_time_s": idx / FS_HZ,
                "Alf_reconstructed": alf,
                "Ahf_reconstructed": ahf,
                "Alf_reference": float(feature_row[f"S{sensor}_r{cycle}_Alf"]),
                "Ahf_reference": float(feature_row[f"S{sensor}_r{cycle}_Ahf"]),
            })
        filtered[sensor] = {"raw": raw_x, "median": med_x, "low": low, "high": high}

    comp = pd.DataFrame(records)
    return comp, filtered


def regression_metrics(y_ref: np.ndarray, y_hat: np.ndarray) -> Dict[str, float]:
    y_ref = np.asarray(y_ref, dtype=np.float64)
    y_hat = np.asarray(y_hat, dtype=np.float64)
    err = y_hat - y_ref
    ss_tot = float(np.sum((y_ref - np.mean(y_ref)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else float("nan")
    corr = float(np.corrcoef(y_ref, y_hat)[0, 1]) if y_ref.size > 1 else float("nan")
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": r2,
        "pearson_r": corr,
        "bias_hat_minus_reference": float(np.mean(err)),
    }


def run(
    data_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    sample_no: int = SAMPLE_DEFAULT,
    display_sensor: int = DISPLAY_SENSOR_DEFAULT,
) -> Dict:
    raw, features = load_uci308(data_dir)
    sample_rows = raw[raw["sample"] == sample_no].copy()
    if sample_rows.shape[0] != N_SENSORS:
        raise ValueError(f"Sample {sample_no} should contain 16 sensor rows; got {sample_rows.shape[0]}")
    exp_no = int(sample_rows["exp"].iloc[0])
    feature_rows = features[features["exp"] == exp_no]
    if feature_rows.shape[0] != 1:
        raise ValueError(f"Could not uniquely match exp={exp_no} in features.csv.")
    feature_row = feature_rows.iloc[0]

    spec = estimate_breathing_frequency(sample_rows)
    fb = spec["fb_hz"]
    comp, filtered = reconstruct_features(sample_rows, feature_row, fb, display_sensor)

    metrics = {
        "dataset": "UCI 308 Gas Sensor Array Under Flow Modulation",
        "sample": int(sample_no),
        "experiment": exp_no,
        "label": str(sample_rows["lab"].iloc[0]),
        "gas": str(sample_rows["gas"].iloc[0]),
        "acetone_concentration_vol_percent": float(sample_rows["ace_conc"].iloc[0]),
        "ethanol_concentration_vol_percent": float(sample_rows["eth_conc"].iloc[0]),
        "sampling_rate_hz": FS_HZ,
        "record_duration_s": N_POINTS / FS_HZ,
        "sensor_count": N_SENSORS,
        "breathing_frequency": {
            k: v for k, v in spec.items()
            if k not in ("mean_normalized_spectrum", "frequency_hz")
        },
        "preprocessing": {
            "median_filter_window_samples": MEDIAN_WINDOW,
            "median_filter_window_seconds": MEDIAN_WINDOW / FS_HZ,
            "butterworth_order": FILTER_ORDER,
            "lowpass_cutoff_hz": LP_CUTOFF_HZ,
            "highpass_cutoff_hz": HP_CUTOFF_HZ,
            "phase": "zero-phase forward-backward filtering",
            "implementation": "custom bilinear-transform SOS Butterworth + custom SOS forward-backward filter",
        },
        "feature_reconstruction": {
            "cycles": N_CYCLES,
            "cycle_period_s": 1.0 / fb,
            "cycle_start_s": 0.0,
            "Ahf_definition": "maximum absolute high-pass value within each respiratory cycle",
            "Alf_definition": "absolute low-pass value at the same sample index where Ahf is measured",
            "comparison": "reconstructed features compared with features.csv for all 16 sensors and 13 cycles",
        },
    }

    all_metrics = {}
    for name in ("Alf", "Ahf"):
        all_metrics[name] = regression_metrics(
            comp[f"{name}_reference"].to_numpy(),
            comp[f"{name}_reconstructed"].to_numpy(),
        )
    metrics["feature_comparison_all_sensors"] = all_metrics

    per_sensor = []
    for sensor, g in comp.groupby("sensor"):
        row = {"sensor": int(sensor)}
        for name in ("Alf", "Ahf"):
            m = regression_metrics(
                g[f"{name}_reference"].to_numpy(),
                g[f"{name}_reconstructed"].to_numpy(),
            )
            row.update({f"{name}_{k}": v for k, v in m.items()})
        per_sensor.append(row)
    metrics["feature_comparison_per_sensor"] = per_sensor

    # Validate the custom SOS forward-backward filter against SciPy's reference.
    from scipy import signal
    validation = {}
    display = filtered[display_sensor]
    for kind, cutoff, key in (
        ("lowpass", LP_CUTOFF_HZ, "low"),
        ("highpass", HP_CUTOFF_HZ, "high"),
    ):
        sos = butterworth3_sos(cutoff, FS_HZ, kind)
        ref_sos = signal.butter(3, cutoff, btype=kind, fs=FS_HZ, output="sos")
        ref = signal.sosfiltfilt(ref_sos, display["median"])
        err = display[key] - ref
        validation[kind] = {
            "max_abs_error_vs_scipy": float(np.max(np.abs(err))),
            "rmse_vs_scipy": float(np.sqrt(np.mean(err ** 2))),
        }
    metrics["implementation_validation_vs_scipy"] = validation

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "part1_6_feature_comparison.csv"
    json_path = results_dir / "part1_6_metrics.json"
    comp.to_csv(csv_path, index=False, encoding="utf-8-sig")
    metrics["outputs"] = {
        "metrics_json": str(json_path),
        "feature_comparison_csv": str(csv_path),
    }

    # Main figure: sample sensor, mean DFT, and feature comparisons.
    fig, axes = plt.subplots(3, 1, figsize=(12, 12), constrained_layout=True)
    d = filtered[display_sensor]
    time = np.arange(N_POINTS) / FS_HZ
    axes[0].plot(time, d["raw"], lw=0.65, label="Raw")
    axes[0].plot(time, d["low"], lw=1.2, label="Butterworth LP 0.01 Hz")
    axes[0].set_xlim(0, 210)
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("(R-R0)/R0")
    axes[0].set_title(f"UCI 308 sample {sample_no}, sensor {display_sensor}: raw and low-frequency component")
    axes[0].legend()

    axes[1].plot(spec["frequency_hz"], spec["mean_normalized_spectrum"], lw=1.0)
    axes[1].axvline(fb, ls="--", label=f"fb = {fb:.5f} Hz")
    for h in (2, 3):
        axes[1].axvline(h * fb, ls=":", alpha=0.8, label=f"{h}fb = {h*fb:.3f} Hz")
    axes[1].set_xlim(0, 0.5)
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Mean normalized amplitude")
    axes[1].set_title("Mean normalized DFT spectrum (16 sensors; 40-170 s; detrended Hann)")
    axes[1].legend()

    g = comp[comp["sensor"] == display_sensor]
    cycles = g["cycle"].to_numpy()
    axes[2].plot(cycles, g["Alf_reference"], "o-", label="Alf reference")
    axes[2].plot(cycles, g["Alf_reconstructed"], "s--", label="Alf reconstructed")
    axes[2].plot(cycles, g["Ahf_reference"], "o-", label="Ahf reference")
    axes[2].plot(cycles, g["Ahf_reconstructed"], "s--", label="Ahf reconstructed")
    axes[2].set_xlabel("Respiratory cycle")
    axes[2].set_ylabel("Feature value")
    axes[2].set_title(f"13-cycle feature reconstruction: sensor {display_sensor}")
    axes[2].legend(ncol=2)

    fig_path = figures_dir / "part1_6_uci308_analysis.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    metrics["outputs"]["figure"] = str(fig_path)
    json_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"UCI 308 sample: {sample_no} | exp={exp_no} | label={metrics['label']}")
    print(f"DFT window: {DFT_WINDOW_S[0]:.0f}-{DFT_WINDOW_S[1]:.0f} s | N={spec['dft_window_samples']} | resolution={spec['frequency_resolution_hz']:.6f} Hz")
    print(f"Estimated breathing frequency fb={fb:.6f} Hz | period={1.0/fb:.3f} s")
    for h in spec["harmonics"]:
        print(
            f"Harmonic {h['harmonic']}: expected={h['expected_frequency_hz']:.6f} Hz; "
            f"peak={h['peak_frequency_hz']:.6f} Hz"
        )
    print(f"Butterworth validation max abs error: LP={validation['lowpass']['max_abs_error_vs_scipy']:.3e}; HP={validation['highpass']['max_abs_error_vs_scipy']:.3e}")
    for name in ("Alf", "Ahf"):
        m = all_metrics[name]
        print(f"{name}: MAE={m['mae']:.6g}; RMSE={m['rmse']:.6g}; R2={m['r2']:.5f}; r={m['pearson_r']:.5f}")
    print(f"Feature comparison CSV: {csv_path}")
    print(f"Metrics JSON: {json_path}")
    print(f"Figure: {fig_path}")
    print("SELESAI.")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="UCI 308 flow-modulation signal analysis (EAS Part 1.6).")
    parser.add_argument("--data-dir", type=Path, default=Path("datasets/uci308"))
    parser.add_argument("--results-dir", type=Path, default=Path("results/part1"))
    parser.add_argument("--figures-dir", type=Path, default=Path("figures/part1"))
    parser.add_argument("--sample", type=int, default=SAMPLE_DEFAULT)
    parser.add_argument("--sensor", type=int, default=DISPLAY_SENSOR_DEFAULT)
    args = parser.parse_args()
    run(args.data_dir, args.results_dir, args.figures_dir, args.sample, args.sensor)


if __name__ == "__main__":
    main()
