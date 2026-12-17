#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Bagian 1.5 EAS SPS PINN:
Deteksi perubahan set point UCI 322 ethylene-CO, pemodelan respons langkah
orde satu dengan waktu tunda, dan estimasi lag melalui korelasi silang.

Input:
  processed/uci322/ethylene_CO_100Hz.npy  (grid seragam 100 Hz)
  processed/uci322/ethylene_CO_1Hz.npz    (cache setelah FIR + desimasi)

Konvensi kolom dari berkas UCI:
  kolom 0 = waktu, kolom 1 = CO (ppm), kolom 2 = etilena (ppm),
  kolom 3..18 = sensor 1..16.
Sensor 2 dikecualikan karena kanal rusak pada berkas ethylene-CO.
Model respons dipasang pada y_i = ln(G_i), sesuai model MOX di PDF tugas.

Catatan interpretasi:
- tau hasil fit adalah konstanta waktu efektif respons sensor pada jendela lokal.
- delay hasil fit adalah dead-time efektif hasil fit.
- lag korelasi silang adalah lag respons efektif dari perubahan set point ke
  perubahan ln-konduktansi; bukan estimasi murni transport delay.
- tau_c = V/Q = 12 s adalah konstanta waktu chamber, bukan dead-time td.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from eas_data import load_cache_322


@dataclass
class StepEvent:
    time_s: float
    gas: str
    before_ppm: float
    after_ppm: float
    delta_ppm: float
    isolated: bool = False
    prev_gap_s: Optional[float] = None
    next_gap_s: Optional[float] = None
    group_index: int = -1


def detect_raw_step_events(
    raw_grid_path: Path,
    warmup_end_s: float = 1200.0,
    min_step_abs: float = 1e-6,
    group_tolerance_s: float = 0.05,
) -> Tuple[List[StepEvent], Dict[str, int]]:
    """Deteksi transisi set point dari grid 100 Hz menggunakan memory map."""
    raw = np.load(raw_grid_path, mmap_mode="r")
    if raw.ndim != 2 or raw.shape[1] < 3:
        raise ValueError(f"Grid 100 Hz harus memiliki minimal 3 kolom, ditemukan {raw.shape}.")
    time = raw[:, 0]
    changes: List[Tuple[float, str, float, float]] = []
    counts = {"gas_x": 0, "gas_e": 0}

    for col, gas in ((1, "gas_x"), (2, "gas_e")):
        values = raw[:, col]
        idx = np.flatnonzero(np.abs(np.diff(values)) > min_step_abs) + 1
        idx_after = idx[np.asarray(time[idx]) >= warmup_end_s]
        counts[gas] = int(idx_after.size)
        for j in idx_after:
            t0 = float(time[j])
            changes.append((t0, gas, float(values[j - 1]), float(values[j])))

    changes.sort(key=lambda z: z[0])
    grouped: List[List[Tuple[float, str, float, float]]] = []
    for item in changes:
        if not grouped or item[0] - grouped[-1][-1][0] > group_tolerance_s:
            grouped.append([item])
        else:
            grouped[-1].append(item)

    events: List[StepEvent] = []
    simultaneous = 0
    all_group_times = [float(np.mean([x[0] for x in group])) for group in grouped]
    for group_index, group in enumerate(grouped):
        gases = {x[1] for x in group}
        if len(gases) != 1:
            simultaneous += 1
            continue
        # If the same set point changed more than once in the grouping window,
        # retain the first-to-last transition as one event.
        gas = group[0][1]
        before = group[0][2]
        after = group[-1][3]
        if abs(after - before) <= min_step_abs:
            continue
        events.append(
            StepEvent(
                time_s=float(np.mean([x[0] for x in group])),
                gas=gas,
                before_ppm=before,
                after_ppm=after,
                delta_ppm=after - before,
                group_index=group_index,
            )
        )

    events.sort(key=lambda e: e.time_s)
    for event in events:
        gi = event.group_index
        if gi == 0 or gi == len(all_group_times) - 1:
            continue
        event.prev_gap_s = event.time_s - all_group_times[gi - 1]
        event.next_gap_s = all_group_times[gi + 1] - event.time_s
        event.isolated = (
            event.prev_gap_s >= 75.0 and event.next_gap_s >= 75.0
        )

    diagnostics = {
        "raw_gas_x_changes_after_warmup": counts["gas_x"],
        "raw_gas_e_changes_after_warmup": counts["gas_e"],
        "isolated_single_gas_events": int(sum(e.isolated for e in events)),
        "nonisolated_single_gas_events": int(sum(not e.isolated for e in events)),
        "simultaneous_or_grouped_multi_gas_events_skipped": simultaneous,
    }
    return events, diagnostics


def first_order_with_delay(
    t_rel: np.ndarray,
    b0: float,
    slope: float,
    amplitude: float,
    tau_s: float,
    delay_s: float,
) -> np.ndarray:
    """Model lokal: baseline linear + respons langkah orde satu tertunda."""
    z = np.maximum(np.asarray(t_rel, dtype=np.float64) - delay_s, 0.0)
    response = 1.0 - np.exp(-z / max(float(tau_s), 1e-9))
    return b0 + slope * np.asarray(t_rel, dtype=np.float64) + amplitude * response


def fit_one_step(
    t_rel: np.ndarray,
    y: np.ndarray,
    max_delay_s: float = 30.0,
    tau_bounds_s: Tuple[float, float] = (1.0, 300.0),
) -> Optional[Dict[str, float]]:
    """Fit robust least-squares dengan baseline dan drift lokal sebagai nuisance."""
    from scipy.optimize import least_squares

    t_rel = np.asarray(t_rel, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if t_rel.size < 30 or not np.all(np.isfinite(y)):
        return None

    pre = t_rel <= -5.0
    post = t_rel >= min(20.0, 0.35 * float(np.max(t_rel)))
    if np.count_nonzero(pre) < 5 or np.count_nonzero(post) < 5:
        return None

    # Baseline lokal awal dari bagian sebelum langkah.
    slope0, b00 = np.polyfit(t_rel[pre], y[pre], 1)
    post_t = t_rel[post]
    post_y = y[post]
    amp0 = float(np.median(post_y) - (b00 + slope0 * np.median(post_t)))
    if abs(amp0) < 1e-4:
        return None

    tau0 = 25.0
    x0 = np.array([b00, slope0, amp0, np.log(tau0), 2.0], dtype=np.float64)
    lower = np.array([-np.inf, -np.inf, -np.inf, np.log(tau_bounds_s[0]), 0.0])
    upper = np.array([np.inf, np.inf, np.inf, np.log(tau_bounds_s[1]), max_delay_s])

    def residual(p):
        b0, slope, amp, log_tau, delay = p
        pred = first_order_with_delay(t_rel, b0, slope, amp, np.exp(log_tau), delay)
        return pred - y

    try:
        result = least_squares(
            residual,
            x0,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=max(float(np.std(y[pre])) * 2.0, 1e-4),
            max_nfev=250,
        )
    except (ValueError, FloatingPointError):
        return None

    b0, slope, amp, log_tau, delay = result.x
    tau = float(np.exp(log_tau))
    pred = first_order_with_delay(t_rel, b0, slope, amp, tau, delay)
    err = y - pred
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
    rmse = float(np.sqrt(np.mean(err**2)))

    return {
        "tau_s": tau,
        "delay_s": float(delay),
        "amplitude_logG": float(amp),
        "baseline_logG": float(b0),
        "baseline_slope_per_s": float(slope),
        "r2": r2,
        "rmse_logG": rmse,
        "fit_success": bool(result.success),
        "tau_at_lower_bound": bool(tau <= tau_bounds_s[0] * 1.001),
        "tau_at_upper_bound": bool(tau >= tau_bounds_s[1] * 0.999),
        "delay_at_upper_bound": bool(delay >= max_delay_s * 0.999),
    }


def normalized_increment_xcorr(
    input_impulses: np.ndarray,
    response_increments: np.ndarray,
    max_lag_samples: int = 60,
) -> Dict[str, Optional[float]]:
    """
    Korelasi silang ternormalisasi antara perubahan set point (impuls delta)
    dan perubahan ln-konduktansi. Lag positif berarti respons tertinggal.
    """
    x = np.asarray(input_impulses, dtype=np.float64).reshape(-1)
    y = np.asarray(response_increments, dtype=np.float64).reshape(-1)
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    if n < max_lag_samples + 10 or np.linalg.norm(x) == 0 or np.linalg.norm(y) == 0:
        return {"lag_s": None, "correlation": None}

    scores = []
    for lag in range(max_lag_samples + 1):
        xa = x[: n - lag] if lag else x
        ya = y[lag:] if lag else y
        denom = float(np.linalg.norm(xa) * np.linalg.norm(ya))
        score = float(np.dot(xa, ya) / denom) if denom > 0 else 0.0
        scores.append(score)

    best = int(np.argmax(np.abs(scores)))
    return {"lag_s": float(best), "correlation": float(scores[best])}


def run_part15(
    cache_path: Path,
    raw_grid_path: Path,
    results_dir: Path,
    figures_dir: Path,
    warmup_end_s: float = 1200.0,
    min_gap_s: float = 75.0,
    pre_s: float = 15.0,
    post_s: float = 75.0,
    max_delay_s: float = 30.0,
    max_xcorr_lag_s: int = 60,
) -> Dict:
    cache = load_cache_322(cache_path)
    t = np.asarray(cache["time_s"], dtype=np.float64)
    gas_x = np.asarray(cache["gas_x_ppm"], dtype=np.float64)  # CO
    gas_e = np.asarray(cache["gas_e_ppm"], dtype=np.float64)  # ethylene
    sensors = np.asarray(cache["sensors"], dtype=np.float64)

    if sensors.ndim != 2 or sensors.shape[1] != 16:
        raise ValueError(f"Cache sensors harus (N,16), ditemukan {sensors.shape}.")
    if not (len(t) == len(gas_x) == len(gas_e) == len(sensors)):
        raise ValueError("Panjang time, set point, dan sensor tidak sama.")

    events, diagnostics = detect_raw_step_events(
        raw_grid_path, warmup_end_s, group_tolerance_s=0.05
    )
    # Re-evaluate the isolation threshold from the actual CLI argument using
    # the gaps to all grouped events, including simultaneous multi-gas events.
    # The detector stores those neighboring gaps for each single-gas event.
    for event in events:
        event.isolated = (
            event.prev_gap_s is not None
            and event.next_gap_s is not None
            and event.prev_gap_s >= min_gap_s
            and event.next_gap_s >= min_gap_s
        )

    event_rows: List[Dict] = []
    best_examples: Dict[int, Dict] = {}
    analysis_mask = t >= warmup_end_s

    for event_idx, event in enumerate(events):
        if not event.isolated:
            continue
        prev_t = events[event_idx - 1].time_s
        next_t = events[event_idx + 1].time_s
        local_pre = min(pre_s, event.time_s - prev_t - 5.0)
        local_post = min(post_s, next_t - event.time_s - 5.0)
        if local_pre < 8.0 or local_post < 35.0:
            continue

        window_mask = (
            (t >= event.time_s - local_pre)
            & (t <= event.time_s + local_post)
        )
        if np.count_nonzero(window_mask) < 40:
            continue
        t_rel = t[window_mask] - event.time_s

        for sensor_no in range(1, 17):
            if sensor_no == 2:
                continue  # faulty channel in ethylene-CO file
            sensor = sensors[window_mask, sensor_no - 1]
            if np.any(sensor <= 0) or not np.all(np.isfinite(sensor)):
                continue
            y = np.log(sensor)
            fit = fit_one_step(t_rel, y, max_delay_s=max_delay_s)
            if fit is None or not fit["fit_success"]:
                continue

            direction = "up" if fit["amplitude_logG"] >= 0 else "down"
            row = {
                "event_time_s": event.time_s,
                "gas": event.gas,
                "setpoint_before_ppm": event.before_ppm,
                "setpoint_after_ppm": event.after_ppm,
                "setpoint_delta_ppm": event.delta_ppm,
                "prev_gap_s": event.prev_gap_s,
                "next_gap_s": event.next_gap_s,
                "sensor": sensor_no,
                "response_direction_lnG": direction,
                **fit,
            }
            event_rows.append(row)

            old = best_examples.get(sensor_no)
            if old is None or fit["r2"] > old["r2"]:
                b0 = fit["baseline_logG"]
                slope = fit["baseline_slope_per_s"]
                amp = fit["amplitude_logG"]
                tau = fit["tau_s"]
                delay = fit["delay_s"]
                pred = first_order_with_delay(t_rel, b0, slope, amp, tau, delay)
                best_examples[sensor_no] = {
                    "sensor": sensor_no,
                    "event_time_s": event.time_s,
                    "gas": event.gas,
                    "t_rel": t_rel.copy(),
                    "observed": y.copy(),
                    "predicted": pred,
                    "r2": fit["r2"],
                }

    # Cross-correlation: set-point step impulses vs increments in ln(G).
    summary: List[Dict] = []
    for sensor_no in range(1, 17):
        if sensor_no == 2:
            continue
        valid = analysis_mask & (sensors[:, sensor_no - 1] > 0)
        if np.count_nonzero(valid) < 100:
            continue
        # The cache is 1 Hz and time-aligned from t=0.
        y_all = np.full(t.shape, np.nan, dtype=np.float64)
        y_all[valid] = np.log(sensors[valid, sensor_no - 1])
        # Use the contiguous post-warm-up region only.
        idx = np.flatnonzero(valid)
        start, end = idx[0], idx[-1] + 1
        yy = y_all[start:end]
        if not np.all(np.isfinite(yy)):
            continue
        dy = np.diff(yy)
        xcorr_by_gas = {}
        for gas in ("gas_x", "gas_e"):
            impulse = np.zeros(len(yy) - 1, dtype=np.float64)
            response_windowed = np.zeros(len(yy) - 1, dtype=np.float64)
            local_time = t[start:end]
            for event in events:
                if event.gas != gas or not event.isolated:
                    continue
                j = int(np.searchsorted(local_time, event.time_s))
                if 1 <= j < len(yy):
                    impulse[j - 1] += event.delta_ppm
                    # Keep only the response increments following isolated
                    # transitions of this gas; the >=75 s gap prevents overlap
                    # for the default 60 s lag search.
                    left = max(0, j - 1)
                    right = min(len(dy), j - 1 + max_xcorr_lag_s + 1)
                    response_windowed[left:right] = dy[left:right]
            xcorr_by_gas[gas] = normalized_increment_xcorr(
                impulse, response_windowed, max_lag_samples=max_xcorr_lag_s
            )

        sensor_fits = [r for r in event_rows if r["sensor"] == sensor_no]
        up = [r["tau_s"] for r in sensor_fits if r["response_direction_lnG"] == "up"]
        down = [r["tau_s"] for r in sensor_fits if r["response_direction_lnG"] == "down"]
        delays = [r["delay_s"] for r in sensor_fits]
        summary.append({
            "sensor": sensor_no,
            "n_fits": len(sensor_fits),
            "n_up": len(up),
            "n_down": len(down),
            "median_tau_up_s": float(np.median(up)) if up else None,
            "median_tau_down_s": float(np.median(down)) if down else None,
            "median_dead_time_s": float(np.median(delays)) if delays else None,
            "median_fit_r2": float(np.median([r["r2"] for r in sensor_fits])) if sensor_fits else None,
            "xcorr_CO_lag_s": xcorr_by_gas["gas_x"]["lag_s"],
            "xcorr_CO_correlation": xcorr_by_gas["gas_x"]["correlation"],
            "xcorr_ethylene_lag_s": xcorr_by_gas["gas_e"]["lag_s"],
            "xcorr_ethylene_correlation": xcorr_by_gas["gas_e"]["correlation"],
        })

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    json_path = results_dir / "part1_5_metrics.json"
    csv_path = results_dir / "part1_5_sensor_summary.csv"
    event_csv_path = results_dir / "part1_5_event_fits.csv"

    diagnostics.update({
        "total_single_gas_events_after_warmup": len(events),
        "isolated_events_used": int(sum(e.isolated for e in events)),
        "isolated_single_gas_events": int(sum(e.isolated for e in events)),
        "nonisolated_single_gas_events": int(sum(not e.isolated for e in events)),
        "events_used_by_gas": {
            gas: int(sum(e.isolated and e.gas == gas for e in events))
            for gas in ("gas_x", "gas_e")
        },
        "minimum_isolation_gap_s": float(min_gap_s),
        "warmup_exclusion_before_s": float(warmup_end_s),
        "faulty_sensor_excluded": 2,
    })

    report = {
        "dataset": "UCI 322 ethylene-CO",
        "input_mapping": {
            "gas_x_ppm": "CO concentration (ppm)",
            "gas_e_ppm": "ethylene concentration (ppm)",
            "sensor_output": "ln(conductance), y_i = ln(G_i)",
        },
        "sampling_rate_hz": 1.0,
        "fit_model": "b0 + slope*t + A*(1-exp(-(t-delay)/tau)) for t>=delay; baseline before delay",
        "response_direction": "tau_up/down classified by sign of fitted amplitude in ln(conductance)",
        "chamber_reference": {
            "volume_ml": 60.0,
            "flow_ml_per_min": 300.0,
            "tau_c_s": 12.0,
            "interpretation": "tau_c is the chamber mixing time constant, not the fitted sensor dead-time.",
        },
        "cross_correlation_method": (
            "normalized cross-correlation between isolated set-point change impulses "
            "and first differences of ln(conductance); positive lag means sensor response follows input"
        ),
        "cross_correlation_warning": (
            "reported lag is an effective dynamic response lag; it includes chamber and sensor dynamics "
            "and is not a pure transport delay"
        ),
        "fit_window": {
            "pre_s": float(pre_s),
            "post_s": float(post_s),
            "max_delay_s": float(max_delay_s),
            "tau_bounds_s": [1.0, 300.0],
        },
        "event_diagnostics": diagnostics,
        "sensor_summary": summary,
        "event_fits": event_rows,
        "outputs": {
            "sensor_summary_csv": str(csv_path),
            "event_fits_csv": str(event_csv_path),
        },
    }

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if summary:
        fieldnames = list(summary[0].keys())
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(summary)
    if event_rows:
        fieldnames = list(event_rows[0].keys())
        with event_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(event_rows)

    # Plot best-fit examples for the commonly inspected channels 4, 5, and 9.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    selected = [s for s in (4, 5, 9) if s in best_examples]
    if selected:
        fig, axes = plt.subplots(len(selected), 1, figsize=(10, 3.2 * len(selected)), squeeze=False)
        for ax, sensor_no in zip(axes[:, 0], selected):
            ex = best_examples[sensor_no]
            ax.plot(ex["t_rel"], ex["observed"], label="Measured ln(G)", lw=1.2)
            ax.plot(ex["t_rel"], ex["predicted"], label="First-order + delay fit", lw=1.5)
            ax.axvline(0.0, color="k", ls="--", lw=0.8, label="Set-point transition")
            ax.set_title(
                f"Sensor {sensor_no:02d}, {ex['gas']}, t0={ex['event_time_s']:.2f}s, R²={ex['r2']:.3f}"
            )
            ax.set_xlabel("Time relative to transition (s)")
            ax.set_ylabel("ln(conductance)")
            ax.grid(True, alpha=0.25)
            ax.legend()
        fig.tight_layout()
        fig_path = figures_dir / "part1_5_step_response_examples.png"
        fig.savefig(fig_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        report["outputs"]["step_response_figure"] = str(fig_path)

    print(f"Detected events: {len(events)}")
    print(f"Isolated events used: {diagnostics['isolated_events_used']}")
    print(f"Event fits: {len(event_rows)}")
    print(f"Sensor summary: {csv_path}")
    print(f"Event-level fits: {event_csv_path}")
    print(f"Metrics: {json_path}")
    if selected:
        print(f"Example figure: {fig_path}")
    print("\nMedian parameters by sensor:")
    print("sensor | nfit | tau_up(s) | tau_down(s) | dead_time(s) | xcorr CO(s) | xcorr ethylene(s)")
    for row in summary:
        print(
            f"{row['sensor']:>2} | {row['n_fits']:>4} | "
            f"{row['median_tau_up_s'] if row['median_tau_up_s'] is not None else float('nan'):>9.3f} | "
            f"{row['median_tau_down_s'] if row['median_tau_down_s'] is not None else float('nan'):>11.3f} | "
            f"{row['median_dead_time_s'] if row['median_dead_time_s'] is not None else float('nan'):>12.3f} | "
            f"{row['xcorr_CO_lag_s'] if row['xcorr_CO_lag_s'] is not None else float('nan'):>11.1f} | "
            f"{row['xcorr_ethylene_lag_s'] if row['xcorr_ethylene_lag_s'] is not None else float('nan'):>17.1f}"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Bagian 1.5: respons tangga UCI 322.")
    parser.add_argument("--cache", default="processed/uci322/ethylene_CO_1Hz.npz")
    parser.add_argument("--raw-grid", default="processed/uci322/ethylene_CO_100Hz.npy")
    parser.add_argument("--warmup-end", type=float, default=1200.0)
    parser.add_argument("--min-gap", type=float, default=75.0)
    parser.add_argument("--pre", type=float, default=15.0)
    parser.add_argument("--post", type=float, default=75.0)
    parser.add_argument("--max-delay", type=float, default=30.0)
    parser.add_argument("--max-xcorr-lag", type=int, default=60)
    args = parser.parse_args()

    cache_path = Path(args.cache)
    raw_path = Path(args.raw_grid)
    if not cache_path.is_file():
        raise FileNotFoundError(f"Cache 1 Hz tidak ditemukan: {cache_path}")
    if not raw_path.is_file():
        raise FileNotFoundError(f"Grid 100 Hz tidak ditemukan: {raw_path}")

    run_part15(
        cache_path=cache_path,
        raw_grid_path=raw_path,
        results_dir=Path("results/part1"),
        figures_dir=Path("figures/part1"),
        warmup_end_s=args.warmup_end,
        min_gap_s=args.min_gap,
        pre_s=args.pre,
        post_s=args.post,
        max_delay_s=args.max_delay,
        max_xcorr_lag_s=args.max_xcorr_lag,
    )


if __name__ == "__main__":
    main()
