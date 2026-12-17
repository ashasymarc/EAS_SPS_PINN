#!/usr/bin/env python
"""
eas_signal.py
Implementasi mandiri algoritma Bagian 1.2-1.3 EAS SPS PINN.

Algoritma utama:
- Welch PSD dengan Hann window dan radix-2 FFT yang ditulis di file ini.
- FIR low-pass metode window Kaiser.
- Konvolusi FIR overlap-save dengan zero-phase group-delay alignment.
- Decimation dua tahap 100 -> 10 -> 1 Hz.
- Verifikasi numerik dengan scipy.signal.decimate (hanya sebagai pembanding).

Catatan:
- Untuk PSD, gunakan jendela steady-state 1200 s mulai t=14000 s dan kanal 4, 5, 9
  seperti kanal yang ditampilkan pada gambar spektrum tugas. Kanal 2 yang rusak
  tidak digunakan sebagai kanal analisis.
- Cache 1 Hz mempertahankan seluruh kolom agar traceability terjaga. Kanal 2 tetap
  harus dikecualikan secara eksplisit saat fitting model.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from eas_data import cache_322


# ----------------------------- FFT / DFT ---------------------------------- #

def fft_radix2(x: np.ndarray) -> np.ndarray:
    """FFT radix-2 iteratif Cooley-Tukey; panjang input wajib pangkat dua."""
    a = np.asarray(x, dtype=np.complex128).copy()
    n = a.size
    if n == 0 or (n & (n - 1)) != 0:
        raise ValueError("Panjang FFT harus merupakan pangkat dua.")
    if n == 1:
        return a

    # Bit-reversal permutation.
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            a[i], a[j] = a[j], a[i]

    # Butterfly stages, vectorized per stage.
    m = 2
    while m <= n:
        half = m // 2
        twiddle = np.exp(-2j * np.pi * np.arange(half) / m)
        blocks = a.reshape(-1, m)
        even = blocks[:, :half].copy()
        odd = blocks[:, half:].copy() * twiddle[None, :]
        blocks[:, :half] = even + odd
        blocks[:, half:] = even - odd
        a = blocks.reshape(-1)
        m *= 2
    return a


def ifft_radix2(X: np.ndarray) -> np.ndarray:
    """Inverse FFT radix-2 yang konsisten dengan fft_radix2."""
    X = np.asarray(X, dtype=np.complex128)
    return np.conj(fft_radix2(np.conj(X))) / X.size


def next_power_of_two(n: int) -> int:
    if n < 1:
        return 1
    return 1 << (int(n - 1).bit_length())


def welch_psd(
    x: np.ndarray,
    fs: float,
    nperseg: int = 16384,
    noverlap: int | None = None,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Welch PSD satu sisi dengan detrend konstan, Hann window, dan FFT radix-2.
    PSD dinormalisasi dalam satuan x^2/Hz.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if fs <= 0:
        raise ValueError("fs harus positif.")
    if nperseg < 8 or (nperseg & (nperseg - 1)) != 0:
        raise ValueError("nperseg harus pangkat dua dan >= 8.")
    if x.size < nperseg:
        raise ValueError("Data lebih pendek daripada nperseg.")
    if not np.all(np.isfinite(x)):
        raise ValueError("Sinyal mengandung NaN atau inf.")
    if noverlap is None:
        noverlap = nperseg // 2
    if not 0 <= noverlap < nperseg:
        raise ValueError("noverlap harus berada pada [0, nperseg).")

    step = nperseg - noverlap
    window = 0.5 - 0.5 * np.cos(
        2.0 * np.pi * np.arange(nperseg, dtype=np.float64) / (nperseg - 1)
    )
    window_energy = float(np.sum(window**2))
    scale = fs * window_energy
    n_freq = nperseg // 2 + 1
    psd = np.zeros(n_freq, dtype=np.float64)
    n_segments = 0

    for start in range(0, x.size - nperseg + 1, step):
        segment = x[start : start + nperseg].copy()
        segment -= np.mean(segment)
        spectrum = fft_radix2(segment * window)[:n_freq]
        periodogram = (np.abs(spectrum) ** 2) / scale
        if nperseg % 2 == 0:
            periodogram[1:-1] *= 2.0
        else:
            periodogram[1:] *= 2.0
        psd += periodogram
        n_segments += 1

    if n_segments == 0:
        raise RuntimeError("Tidak ada segmen Welch yang dapat dihitung.")
    psd /= n_segments
    freq = np.arange(n_freq, dtype=np.float64) * fs / nperseg
    info = {
        "n_segments": int(n_segments),
        "nperseg": int(nperseg),
        "noverlap": int(noverlap),
        "frequency_resolution_hz": float(fs / nperseg),
        "window": "Hann",
        "detrend": "constant",
    }
    return freq, psd, info


def frequency_below_power_fraction(
    freq: np.ndarray, psd: np.ndarray, fraction: float = 0.99
) -> float:
    """Frekuensi terendah yang mencakup fraksi daya kumulatif yang diminta."""
    freq = np.asarray(freq, dtype=np.float64)
    psd = np.asarray(psd, dtype=np.float64)
    if not 0 < fraction < 1:
        raise ValueError("fraction harus berada di antara 0 dan 1.")
    if freq.size != psd.size or freq.size < 2:
        raise ValueError("freq dan psd harus berukuran sama dan minimal 2.")
    df = float(freq[1] - freq[0])
    power = np.maximum(psd, 0.0) * df
    total = float(np.sum(power))
    if total <= 0:
        return 0.0
    idx = int(np.searchsorted(np.cumsum(power), fraction * total, side="left"))
    return float(freq[min(idx, freq.size - 1)])


# -------------------------- FIR window design ----------------------------- #

def kaiser_beta(attenuation_db: float) -> float:
    """Parameter beta Kaiser dari target redaman stopband."""
    A = float(attenuation_db)
    if A > 50:
        return 0.1102 * (A - 8.7)
    if A >= 21:
        return 0.5842 * (A - 21) ** 0.4 + 0.07886 * (A - 21)
    return 0.0


def design_fir_kaiser(
    fs: float,
    passband_hz: float,
    stopband_hz: float,
    attenuation_db: float = 80.0,
) -> np.ndarray:
    """
    Desain FIR low-pass linear-phase dengan sinc ideal dan window Kaiser.
    Panjang filter diperkirakan dari rumus Kaiser; jumlah tap dibuat ganjil.
    """
    if not (fs > 0 and 0 < passband_hz < stopband_hz < fs / 2):
        raise ValueError("Harus memenuhi 0 < passband < stopband < Nyquist.")
    if attenuation_db < 21:
        raise ValueError("Target redaman minimal 21 dB untuk rumus Kaiser ini.")

    delta_omega = 2.0 * np.pi * (stopband_hz - passband_hz) / fs
    order = int(np.ceil((attenuation_db - 8.0) / (2.285 * delta_omega)))
    if order % 2:
        order += 1  # order genap -> jumlah tap ganjil
    n = np.arange(order + 1, dtype=np.float64)
    midpoint = order / 2.0
    cutoff = (passband_hz + stopband_hz) / 2.0
    ideal = (2.0 * cutoff / fs) * np.sinc(
        (2.0 * cutoff / fs) * (n - midpoint)
    )
    window = np.kaiser(order + 1, kaiser_beta(attenuation_db))
    h = ideal * window
    h /= np.sum(h)
    return h.astype(np.float64)


def fir_frequency_response(
    h: np.ndarray, fs: float, nfft: int = 131072
) -> Tuple[np.ndarray, np.ndarray]:
    """Respons frekuensi FIR menggunakan FFT radix-2."""
    h = np.asarray(h, dtype=np.float64)
    nfft = next_power_of_two(max(nfft, len(h)))
    H = fft_radix2(np.pad(h, (0, nfft - len(h))))[: nfft // 2 + 1]
    freq = np.arange(nfft // 2 + 1, dtype=np.float64) * fs / nfft
    mag_db = 20.0 * np.log10(np.maximum(np.abs(H), 1e-15))
    return freq, mag_db


def filter_design_metrics(
    h: np.ndarray,
    fs: float,
    passband_hz: float,
    stopband_hz: float,
) -> Dict[str, float]:
    f, db = fir_frequency_response(h, fs)
    passband = db[f <= passband_hz]
    stopband = db[f >= stopband_hz]
    return {
        "sampling_rate_hz": float(fs),
        "passband_edge_hz": float(passband_hz),
        "stopband_edge_hz": float(stopband_hz),
        "num_taps": int(len(h)),
        "group_delay_samples": int((len(h) - 1) // 2),
        "group_delay_seconds": float((len(h) - 1) / (2.0 * fs)),
        "passband_min_db": float(np.min(passband)),
        "passband_max_db": float(np.max(passband)),
        "stopband_max_db": float(np.max(stopband)),
        "minimum_stopband_attenuation_db": float(-np.max(stopband)),
    }


# ------------------------ Overlap-save convolution ------------------------ #

def overlap_save_full_convolution(
    x: np.ndarray,
    h: np.ndarray,
    nfft: int = 65536,
) -> np.ndarray:
    """
    Konvolusi linear menggunakan overlap-save.
    Mengembalikan full convolution (panjang N + M - 1).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    if x.size == 0 or h.size == 0:
        raise ValueError("x dan h tidak boleh kosong.")
    nfft = next_power_of_two(max(nfft, h.size))
    L = h.size
    hop = nfft - L + 1
    if hop <= 0:
        raise ValueError("nfft harus lebih besar dari panjang FIR.")

    x_ext = np.concatenate(
        [np.zeros(L - 1, dtype=np.float64), x, np.zeros(L - 1, dtype=np.float64)]
    )
    H = np.fft.rfft(h, n=nfft)
    n_out = x.size + L - 1
    out = np.empty(n_out, dtype=np.float64)
    written = 0
    start = 0

    while written < n_out:
        block = x_ext[start : start + nfft]
        if block.size < nfft:
            block = np.pad(block, (0, nfft - block.size))
        y_block = np.fft.irfft(np.fft.rfft(block) * H, n=nfft)
        valid = y_block[L - 1 :]
        take = min(hop, n_out - written)
        out[written : written + take] = valid[:take]
        written += take
        start += hop
    return out


def fir_zero_phase_filter(
    x: np.ndarray, h: np.ndarray, nfft: int = 65536
) -> np.ndarray:
    """
    FIR simetris dengan kompensasi group delay secara offline.
    Padding nol dipakai agar hasil dapat dibandingkan langsung dengan
    scipy.signal.decimate(..., ftype=dlti(h,[1]), zero_phase=True).
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    h = np.asarray(h, dtype=np.float64).reshape(-1)
    if h.size % 2 != 1:
        raise ValueError("FIR harus memiliki jumlah tap ganjil.")
    M = (h.size - 1) // 2
    x_pad = np.pad(x, (M, M), mode="constant")
    full = overlap_save_full_convolution(x_pad, h, nfft=nfft)
    # Input dipadding M di kiri dan FIR punya group delay M -> indeks 2M.
    return full[2 * M : 2 * M + x.size]


def fir_decimate(
    x: np.ndarray, h: np.ndarray, q: int, nfft: int = 65536
) -> np.ndarray:
    """Filter FIR zero-phase lalu ambil setiap q sampel."""
    if q < 1:
        raise ValueError("q harus >= 1.")
    filtered = fir_zero_phase_filter(x, h, nfft=nfft)
    return filtered[::q]


# ------------------------------ Part 1.2 ---------------------------------- #

DEFAULT_CHANNELS = (4, 5, 9)


def load_322_memmap(path: Path) -> Tuple[np.ndarray, dict]:
    meta_path = path.with_suffix(".meta.json")
    if not path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Tidak menemukan {path} dan/atau metadata {meta_path}. "
            "Jalankan eas_data.py --build-uniform-322 terlebih dahulu."
        )
    data = np.load(path, mmap_mode="r")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if data.ndim != 2 or data.shape[1] != 19:
        raise ValueError(f"{path.name}: bentuk array harus (N, 19), ditemukan {data.shape}.")
    return data, metadata


def run_part12(
    data_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    start_time_s: float = 14000.0,
    duration_s: float = 1200.0,
    nperseg: int = 16384,
) -> dict:
    """PSD Welch untuk sensor 4, 5, 9 pada jendela steady-state 1200 s."""
    source = data_dir / "ethylene_CO_100Hz.npy"
    data, meta = load_322_memmap(source)
    fs = float(meta["sampling_rate_hz"])
    t0 = float(meta["time_start_s"])
    i0 = int(round((start_time_s - t0) * fs))
    n = int(round(duration_s * fs))
    i1 = i0 + n
    if i0 < 0 or i1 > data.shape[0]:
        raise ValueError(
            f"Jendela [{start_time_s}, {start_time_s + duration_s}) s "
            f"di luar data [{t0}, {meta['time_end_s']}] s."
        )

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "UCI 322 ethylene_CO",
        "analysis_window_s": [float(start_time_s), float(start_time_s + duration_s)],
        "sampling_rate_hz": fs,
        "channels": {},
        "method": "custom Welch PSD; Hann window; constant detrend; 50% overlap",
        "aliasing_note": (
            "Tanpa anti-aliasing sebelum desimasi ke 1 Hz, komponen di atas "
            "0.5 Hz terlipat ke pita 0-0.5 Hz. Garis 40 Hz dapat teralias "
            "ke sekitar 0 Hz pada sampling 1 Hz."
        ),
    }

    fig = None
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for sensor_no in DEFAULT_CHANNELS:
        col = 2 + sensor_no  # col 3=sensor_01; col 6=sensor_04
        x = np.asarray(data[i0:i1, col], dtype=np.float64)
        freq, psd, info = welch_psd(x, fs, nperseg=nperseg)
        f99 = frequency_below_power_fraction(freq, psd, 0.99)
        # Untuk memilih pita sinyal lambat sebelum 1 Hz, hitung juga f99
        # pada baseband 0-0.5 Hz. Garis interferensi 40 Hz dilaporkan terpisah.
        baseband = freq <= 0.5
        f99_baseband = frequency_below_power_fraction(
            freq[baseband], psd[baseband], 0.99
        )
        band = (freq >= 38.0) & (freq <= 42.0)
        if np.any(band):
            peak_i = np.flatnonzero(band)[int(np.argmax(psd[band]))]
            peak_hz = float(freq[peak_i])
            peak_psd = float(psd[peak_i])
        else:
            peak_hz = float("nan")
            peak_psd = float("nan")

        name = f"sensor_{sensor_no:02d}"
        report["channels"][name] = {
            **info,
            "frequency_below_99_percent_power_hz": f99,
            "frequency_below_99_percent_baseband_power_hz": f99_baseband,
            "peak_38_42_hz": peak_hz,
            "peak_38_42_psd": peak_psd,
        }
        positive = freq > 0
        ax.loglog(freq[positive], psd[positive], label=f"{name} (f99={f99:.4f} Hz)")

    ax.axvline(0.5, color="black", linestyle="--", linewidth=1.0,
               label="Nyquist setelah 1 Hz (0.5 Hz)")
    ax.axvspan(38, 42, color="grey", alpha=0.15, label="Pita pemeriksaan 38-42 Hz")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("PSD (conductance$^2$/Hz)")
    ax.set_title(
        f"UCI 322 ethylene-CO: Welch PSD at 100 Hz\n"
        f"{start_time_s:.0f}-{start_time_s + duration_s:.0f} s"
    )
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig_path = figures_dir / "part1_2_welch_psd_100Hz.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    report["figure"] = str(fig_path)
    report_path = results_dir / "part1_2_metrics.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"PSD figure: {fig_path}")
    print(f"PSD metrics: {report_path}")
    for channel, values in report["channels"].items():
        print(
            f"{channel}: f99 total={values['frequency_below_99_percent_power_hz']:.6f} Hz; "
            f"f99 baseband={values['frequency_below_99_percent_baseband_power_hz']:.6f} Hz; "
            f"peak 38-42 Hz={values['peak_38_42_hz']:.6f} Hz"
        )
    return report


# ------------------------------ Part 1.3 ---------------------------------- #

def compare_with_scipy(
    x: np.ndarray, h1: np.ndarray, h2: np.ndarray, q: int = 10
) -> Dict[str, float]:
    """Bandingkan dua tahap FIR buatan sendiri dengan scipy.signal.decimate."""
    from scipy import signal

    x = np.asarray(x, dtype=np.float64)
    ours_stage1 = fir_decimate(x, h1, q)
    scipy_stage1 = signal.decimate(
        x, q, ftype=signal.dlti(h1, [1.0]), zero_phase=True
    )
    ours_stage2 = fir_decimate(ours_stage1, h2, q)
    scipy_stage2 = signal.decimate(
        scipy_stage1, q, ftype=signal.dlti(h2, [1.0]), zero_phase=True
    )
    n = min(ours_stage2.size, scipy_stage2.size)
    delta = ours_stage2[:n] - scipy_stage2[:n]
    return {
        "stage1_max_abs_error": float(
            np.max(np.abs(ours_stage1[: min(ours_stage1.size, scipy_stage1.size)]
                          - scipy_stage1[: min(ours_stage1.size, scipy_stage1.size)]))
        ),
        "stage2_max_abs_error": float(np.max(np.abs(delta))),
        "stage2_rmse": float(np.sqrt(np.mean(delta**2))),
        "comparison_samples_stage2": int(n),
    }


def run_part13(
    data_dir: Path,
    results_dir: Path,
    figures_dir: Path,
    compare_start_s: float = 14000.0,
    compare_duration_s: float = 1200.0,
    nfft: int = 65536,
) -> dict:
    """Desain FIR, verifikasi redaman, desimasi dua tahap, dan cache 1 Hz."""
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Tahap 2 dipilih dari f99 baseband (0-0.5 Hz), bukan f99 total,
    # karena garis interferensi sekitar 40 Hz memang harus dibuang.
    psd_metrics_path = results_dir / "part1_2_metrics.json"
    if not psd_metrics_path.is_file():
        raise FileNotFoundError(
            f"{psd_metrics_path} belum ada. Jalankan "
            "'python eas_signal.py --part 1.2' terlebih dahulu."
        )
    psd_metrics = json.loads(psd_metrics_path.read_text(encoding="utf-8"))
    f99_values = [
        float(v["frequency_below_99_percent_baseband_power_hz"])
        for v in psd_metrics["channels"].values()
    ]
    if not f99_values:
        raise ValueError("Tidak ada nilai f99 baseband dari hasil PSD Bagian 1.2.")
    max_f99_baseband = max(f99_values)
    # Passband minimal 0.1 Hz: di atas pita <0.05 Hz yang dilaporkan
    # dalam PDF, dengan margin untuk mempertahankan dinamika gas lambat.
    stage2_passband = max(
        0.10, math.ceil((1.5 * max_f99_baseband) / 0.01) * 0.01
    )
    if stage2_passband >= 0.45:
        raise ValueError(
            f"f99 baseband={max_f99_baseband:.4f} Hz terlalu dekat dengan "
            "Nyquist 0.5 Hz. Tinjau jendela PSD dan rancangan desimasi."
        )

    h1 = design_fir_kaiser(100.0, 4.0, 5.0, attenuation_db=80.0)
    h2 = design_fir_kaiser(10.0, stage2_passband, 0.5, attenuation_db=80.0)
    m1 = filter_design_metrics(h1, 100.0, 4.0, 5.0)
    m2 = filter_design_metrics(h2, 10.0, stage2_passband, 0.5)

    report = {
        "method": "custom Kaiser-window FIR + overlap-save + zero-phase alignment",
        "decimation": [100, 10, 1],
        "stage1": m1,
        "stage2": m2,
        "stage2_passband_selection": {
            "max_f99_baseband_from_part1_2_hz": max_f99_baseband,
            "guard_factor": 1.5,
            "selected_passband_hz": stage2_passband,
            "stopband_hz": 0.5,
        },
        "comparison_with_scipy": {},
        "caches": {},
        "channel_02_policy": (
            "Retained in cache for traceability; must be explicitly excluded "
            "from sensor-model fitting because the assignment flags it as faulty."
        ),
        "warmup_policy": (
            "The full 1 Hz cache is retained. Samples before t=1200 s must be "
            "excluded from model training, as required by the assignment."
        ),
    }

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=False)
    f1, db1 = fir_frequency_response(h1, 100.0)
    f2, db2 = fir_frequency_response(h2, 10.0)
    axes[0].plot(f1, db1, linewidth=1.0)
    axes[0].axvline(5.0, color="red", linestyle="--", label="Stopband starts 5 Hz")
    axes[0].set_xlim(0, 20)
    axes[0].set_ylim(-120, 5)
    axes[0].set_title(
        f"Stage 1: 100 -> 10 Hz | {len(h1)} taps | "
        f"stopband attenuation {m1['minimum_stopband_attenuation_db']:.1f} dB"
    )
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].grid(True, alpha=0.25)
    axes[0].legend()

    axes[1].plot(f2, db2, linewidth=1.0)
    axes[1].axvline(0.5, color="red", linestyle="--", label="New Nyquist 0.5 Hz")
    axes[1].set_xlim(0, 2)
    axes[1].set_ylim(-120, 5)
    axes[1].set_title(
        f"Stage 2: 10 -> 1 Hz | {len(h2)} taps | "
        f"stopband attenuation {m2['minimum_stopband_attenuation_db']:.1f} dB"
    )
    axes[1].set_xlabel("Frequency (Hz)")
    axes[1].set_ylabel("Magnitude (dB)")
    axes[1].grid(True, alpha=0.25)
    axes[1].legend()
    fig.tight_layout()
    response_path = figures_dir / "part1_3_fir_responses.png"
    fig.savefig(response_path, dpi=180)
    plt.close(fig)
    report["filter_response_figure"] = str(response_path)

    # Verifikasi numerik dengan SciPy pada jendela representatif dan tiga kanal.
    co_path = data_dir / "ethylene_CO_100Hz.npy"
    co, co_meta = load_322_memmap(co_path)
    fs = float(co_meta["sampling_rate_hz"])
    i0 = int(round((compare_start_s - float(co_meta["time_start_s"])) * fs))
    i1 = i0 + int(round(compare_duration_s * fs))
    if i0 < 0 or i1 > co.shape[0]:
        raise ValueError("Jendela perbandingan SciPy berada di luar rekaman UCI 322.")
    for sensor_no in DEFAULT_CHANNELS:
        col = 2 + sensor_no
        x = np.asarray(co[i0:i1, col], dtype=np.float64)
        report["comparison_with_scipy"][f"sensor_{sensor_no:02d}"] = compare_with_scipy(
            x, h1, h2, q=10
        )

    # Jalankan filter dan decimation pada kedua file; proses satu kanal per satu
    # waktu agar kebutuhan RAM tetap terkendali.
    for stem in ("ethylene_CO", "ethylene_methane"):
        source = data_dir / f"{stem}_100Hz.npy"
        data, meta = load_322_memmap(source)
        n_raw = data.shape[0]
        n_stage1 = (n_raw + 9) // 10
        n_stage2 = (n_stage1 + 9) // 10
        stage1 = np.empty((n_stage1, 18), dtype=np.float32)
        for j in range(18):
            x = np.asarray(data[:, j + 1], dtype=np.float64)
            y = fir_decimate(x, h1, 10, nfft=nfft)
            if y.size != n_stage1:
                raise RuntimeError("Panjang hasil desimasi tahap 1 tidak sesuai.")
            stage1[:, j] = y.astype(np.float32)
            del x, y

        one_hz = np.empty((n_stage2, 19), dtype=np.float32)
        t_start = float(meta["time_start_s"])
        one_hz[:, 0] = (t_start + np.arange(n_stage2, dtype=np.float64)).astype(
            np.float32
        )
        for j in range(18):
            y = fir_decimate(
                np.asarray(stage1[:, j], dtype=np.float64), h2, 10, nfft=nfft
            )
            if y.size != n_stage2:
                raise RuntimeError("Panjang hasil desimasi tahap 2 tidak sesuai.")
            one_hz[:, j + 1] = y.astype(np.float32)
            del y
        del stage1

        cache_path = data_dir / f"{stem}_1Hz.npz"
        cache_meta = {
            "source_file": source.name,
            "fs_input_hz": 100.0,
            "fs_intermediate_hz": 10.0,
            "fs_output_hz": 1.0,
            "decimation_factors": [10, 10],
            "stage1_filter": m1,
            "stage2_filter": m2,
            "method": report["method"],
            "time_start_s": t_start,
            "time_end_s": float(one_hz[-1, 0]),
            "warmup_exclusion_before_s": 1200.0,
            "faulty_sensor_channel": "sensor_02 for ethylene_CO",
        }
        cache_322(one_hz, cache_path, metadata=cache_meta)
        report["caches"][stem] = {
            "path": str(cache_path),
            "n_samples": int(one_hz.shape[0]),
            "n_columns": int(one_hz.shape[1]),
            "time_start_s": float(one_hz[0, 0]),
            "time_end_s": float(one_hz[-1, 0]),
        }
        print(
            f"{stem}: cache 1 Hz dibuat ({one_hz.shape[0]:,} sampel) -> {cache_path}"
        )
        del one_hz

    report_path = results_dir / "part1_3_metrics.json"
    report["comparison_window_s"] = [
        float(compare_start_s), float(compare_start_s + compare_duration_s)
    ]
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Filter response figure: {response_path}")
    print(f"Part 1.3 metrics: {report_path}")
    print(
        "Stopband attenuation: "
        f"stage1={m1['minimum_stopband_attenuation_db']:.2f} dB, "
        f"stage2={m2['minimum_stopband_attenuation_db']:.2f} dB"
    )
    for channel, values in report["comparison_with_scipy"].items():
        print(
            f"{channel}: SciPy max abs error stage1="
            f"{values['stage1_max_abs_error']:.3e}, stage2="
            f"{values['stage2_max_abs_error']:.3e}"
        )
    return report


# ---------------------------------- CLI ----------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Implementasi mandiri Bagian 1.2-1.3 EAS SPS PINN."
    )
    parser.add_argument(
        "--part", choices=("1.2", "1.3", "all"), default="1.2",
        help="Bagian yang dijalankan: 1.2 (PSD), 1.3 (FIR+decimation), atau all."
    )
    parser.add_argument("--data-dir", default="processed/uci322")
    parser.add_argument("--results-dir", default="results/part1")
    parser.add_argument("--figures-dir", default="figures/part1")
    parser.add_argument("--start-time", type=float, default=14000.0)
    parser.add_argument("--duration", type=float, default=1200.0)
    parser.add_argument("--nperseg", type=int, default=16384)
    parser.add_argument("--nfft", type=int, default=65536)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)

    try:
        if args.part in ("1.2", "all"):
            run_part12(
                data_dir, results_dir, figures_dir,
                start_time_s=args.start_time,
                duration_s=args.duration,
                nperseg=args.nperseg,
            )
        if args.part in ("1.3", "all"):
            run_part13(
                data_dir, results_dir, figures_dir,
                compare_start_s=args.start_time,
                compare_duration_s=args.duration,
                nfft=args.nfft,
            )
        print("\nSELESAI.")
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
