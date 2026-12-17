"""
eas_data.py
Pembaca dan pemeriksa dataset untuk EAS Sistem Pengolahan Sinyal 2026/2027.

Struktur folder yang diharapkan:
EAS_SPS_PINN/
    eas_data.py
    datasets/
        uci322/
            ethylene_CO.txt
            ethylene_methane.txt
        uci308/
            rawdata.csv.gz
            features.csv
        uci270/
            batch1.dat ... batch10.dat

Atau set environment variable EAS_DATA ke folder yang langsung berisi
uci322/, uci308/, dan uci270/.

Catatan:
- UCI 322 dibaca per chunk agar RAM tidak harus menampung seluruh rekaman.
- Interpolasi grid 100 Hz skala penuh memakai memory-mapped file.
- Implementasi FIR/DFT/Butterworth untuk Bagian 1 akan ditempatkan terpisah
  pada modul pemrosesan sinyal, bukan disamarkan sebagai fungsi SciPy.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple, Union

import numpy as np
import pandas as pd


UCI322_FILES = ("ethylene_CO.txt", "ethylene_methane.txt")
UCI308_RAW = "rawdata.csv.gz"
UCI308_FEATURES = "features.csv"
UCI270_BATCHES = tuple(f"batch{i}.dat" for i in range(1, 11))

GAS_CODE_TO_NAME = {
    1: "ethanol",
    2: "ethylene",
    3: "ammonia",
    4: "acetaldehyde",
    5: "acetone",
    6: "toluene",
}

UCI322_COLUMNS = (
    ["time_s", "gas_x_ppm", "gas_e_ppm"]
    + [f"sensor_{i:02d}" for i in range(1, 17)]
)
UCI322_VALUE_COLUMNS = UCI322_COLUMNS[1:]
UCI308_META_COLUMNS = [
    "sensor", "sample", "exp", "batch", "ace_conc", "eth_conc",
    "gas", "lab", "col"
]
UCI308_TIME_COLUMNS = [f"dR_t{i}" for i in range(1, 7501)]


def resolve_dataset_dirs(data_root: Optional[Union[str, Path]] = None) -> Dict[str, Path]:
    """Temukan direktori uci322, uci308, dan uci270."""
    root = Path(data_root or os.environ.get("EAS_DATA", "datasets")).expanduser()
    candidates = [root, root / "datasets"]
    for base in candidates:
        dirs = {name: base / name for name in ("uci322", "uci308", "uci270")}
        if all(path.is_dir() for path in dirs.values()):
            return dirs
    expected = (
        f"Tidak menemukan folder dataset di bawah: {root}\n"
        "Struktur yang diperlukan: uci322/, uci308/, dan uci270/.\n"
        "Jika folder bernama datasets berisi ketiganya, gunakan --data-root datasets."
    )
    raise FileNotFoundError(expected)


def _require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"File tidak ditemukan: {path}")
    return path


def read_322_chunks(
    path: Union[str, Path],
    chunksize: int = 200_000,
) -> Iterator[pd.DataFrame]:
    """
    Baca UCI 322 dalam potongan DataFrame.
    Baris pertama file adalah deskripsi kolom, sehingga dilewati.
    """
    path = _require_file(Path(path))
    reader = pd.read_csv(
        path,
        sep=r"\s+",
        skiprows=1,
        header=None,
        names=UCI322_COLUMNS,
        dtype=np.float64,
        chunksize=chunksize,
        engine="c",
    )
    for chunk in reader:
        if chunk.shape[1] != 19:
            raise ValueError(
                f"{path.name}: diharapkan 19 kolom, ditemukan {chunk.shape[1]}."
            )
        if chunk.isna().any().any():
            raise ValueError(f"{path.name}: ditemukan nilai kosong/NaN.")
        yield chunk


def inspect_322_file(
    path: Union[str, Path],
    chunksize: int = 200_000,
) -> Dict[str, Union[int, float, str]]:
    """
    Pemeriksaan streaming UCI 322:
    jumlah baris, timestamp duplikat, interval 0,02 s, timestamp mundur,
    dan kualitas kanal sensor_02.
    """
    path = _require_file(Path(path))
    n_rows = 0
    duplicate_dt = 0
    skipped_dt_002 = 0
    negative_dt = 0
    channel2_nonpositive = 0
    channel2_max = -np.inf
    t_min = np.inf
    t_max = -np.inf
    previous_time = None
    max_grid_error = 0.0

    for chunk in read_322_chunks(path, chunksize=chunksize):
        t = chunk["time_s"].to_numpy(dtype=np.float64, copy=False)
        s2 = chunk["sensor_02"].to_numpy(dtype=np.float64, copy=False)
        n_rows += len(chunk)
        t_min = min(t_min, float(np.min(t)))
        t_max = max(t_max, float(np.max(t)))
        channel2_nonpositive += int(np.count_nonzero(s2 <= 0))
        channel2_max = max(channel2_max, float(np.max(s2)))

        # Selisih antar-chunk ikut dihitung.
        if previous_time is not None:
            dt = np.diff(np.concatenate(([previous_time], t)))
        else:
            dt = np.diff(t)

        duplicate_dt += int(np.count_nonzero(np.isclose(dt, 0.0, atol=1e-10)))
        skipped_dt_002 += int(np.count_nonzero(np.isclose(dt, 0.02, atol=1e-8)))
        negative_dt += int(np.count_nonzero(dt < -1e-10))
        previous_time = float(t[-1])

        # Seberapa dekat timestamp terhadap grid nominal 100 Hz.
        local_error = np.abs((t - t[0]) * 100.0 - np.rint((t - t[0]) * 100.0))
        max_grid_error = max(max_grid_error, float(np.max(local_error)))

    if n_rows == 0:
        raise ValueError(f"Tidak ada baris data pada {path}")

    return {
        "file": path.name,
        "rows": n_rows,
        "time_start_s": float(t_min),
        "time_end_s": float(t_max),
        "duration_s": float(t_max - t_min),
        "duplicate_intervals_dt0": duplicate_dt,
        "skipped_intervals_dt002": skipped_dt_002,
        "negative_time_intervals": negative_dt,
        "sensor_02_nonpositive": channel2_nonpositive,
        "sensor_02_nonpositive_fraction": channel2_nonpositive / n_rows,
        "sensor_02_max": float(channel2_max),
        "max_100hz_grid_error_cycles": max_grid_error,
    }


def uniform_grid_interpolate(
    time_s: np.ndarray,
    values: np.ndarray,
    fs: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interpolasi ke grid seragam. Timestamp duplikat digabung dengan rata-rata.
    Fungsi ini ditujukan untuk potongan data/window yang muat di RAM.
    Untuk rekaman UCI 322 penuh gunakan interpolate_322_file().
    """
    t = np.asarray(time_s, dtype=np.float64).reshape(-1)
    x = np.asarray(values, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if len(t) != len(x):
        raise ValueError("Panjang time_s dan values harus sama.")
    if len(t) < 2:
        raise ValueError("Diperlukan minimal dua timestamp.")
    if fs <= 0:
        raise ValueError("fs harus positif.")
    if not np.all(np.isfinite(t)) or not np.all(np.isfinite(x)):
        raise ValueError("Input mengandung NaN atau inf.")

    order = np.argsort(t, kind="mergesort")
    t = t[order]
    x = x[order]
    unique_t, inverse = np.unique(t, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)

    averaged = np.empty((len(unique_t), x.shape[1]), dtype=np.float64)
    for col in range(x.shape[1]):
        sums = np.bincount(inverse, weights=x[:, col])
        averaged[:, col] = sums / counts

    first_tick = int(np.ceil(unique_t[0] * fs - 1e-10))
    last_tick = int(np.floor(unique_t[-1] * fs + 1e-10))
    ticks = np.arange(first_tick, last_tick + 1, dtype=np.int64)
    grid_t = ticks.astype(np.float64) / fs
    grid_x = np.column_stack([
        np.interp(grid_t, unique_t, averaged[:, col])
        for col in range(averaged.shape[1])
    ])
    return grid_t, grid_x


def interpolate_322_file(
    path: Union[str, Path],
    output_path: Union[str, Path],
    fs: float = 100.0,
    chunksize: int = 200_000,
) -> Path:
    """
    Buat grid seragam 100 Hz untuk satu file UCI 322 tanpa memuat seluruh file
    ke RAM. Output .npy berisi 19 kolom:
    [time_s, gas_x_ppm, gas_e_ppm, sensor_01, ..., sensor_16].

    Timestamp duplikat pada satu tick dirata-ratakan; tick yang hilang
    diinterpolasi linear dari tick valid terdekat.
    """
    path = _require_file(Path(path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Pass 1: cari rentang waktu dan validasi jumlah baris.
    n_rows = 0
    t_min = np.inf
    t_max = -np.inf
    previous_time = None
    duplicate_dt = 0
    skipped_dt_002 = 0
    for chunk in read_322_chunks(path, chunksize=chunksize):
        t = chunk["time_s"].to_numpy(dtype=np.float64, copy=False)
        n_rows += len(t)
        t_min = min(t_min, float(t.min()))
        t_max = max(t_max, float(t.max()))
        dt = np.diff(np.concatenate(([previous_time], t))) if previous_time is not None else np.diff(t)
        duplicate_dt += int(np.count_nonzero(np.isclose(dt, 0.0, atol=1e-10)))
        skipped_dt_002 += int(np.count_nonzero(np.isclose(dt, 0.02, atol=1e-8)))
        previous_time = float(t[-1])

    if n_rows == 0:
        raise ValueError(f"Tidak ada data di {path}")

    n_grid = int(round((t_max - t_min) * fs)) + 1
    if n_grid < 2:
        raise ValueError("Rentang waktu terlalu pendek untuk interpolasi.")

    # File sementara menggunakan memmap agar kebutuhan RAM tetap terkendali.
    sum_path = output_path.with_name(output_path.stem + ".sum.tmp")
    count_path = output_path.with_name(output_path.stem + ".count.tmp")
    sums = np.memmap(sum_path, mode="w+", dtype=np.float64, shape=(n_grid, 18))
    counts = np.memmap(count_path, mode="w+", dtype=np.uint16, shape=(n_grid,))
    sums[:] = 0.0
    counts[:] = 0

    try:
        # Pass 2: agregasi semua observasi ke tick 100 Hz terdekat.
        for chunk in read_322_chunks(path, chunksize=chunksize):
            t = chunk["time_s"].to_numpy(dtype=np.float64, copy=False)
            idx = np.rint((t - t_min) * fs).astype(np.int64)
            if np.any(idx < 0) or np.any(idx >= n_grid):
                raise RuntimeError("Timestamp menghasilkan indeks grid di luar rentang.")
            values = chunk[UCI322_VALUE_COLUMNS].to_numpy(dtype=np.float64, copy=False)
            np.add.at(sums, idx, values)
            np.add.at(counts, idx, 1)

        valid_idx = np.flatnonzero(counts > 0)
        if len(valid_idx) < 2:
            raise RuntimeError("Terlalu sedikit tick valid untuk interpolasi.")

        out = np.lib.format.open_memmap(
            output_path, mode="w+", dtype=np.float32, shape=(n_grid, 19)
        )
        grid_idx = np.arange(n_grid, dtype=np.float64)
        out[:, 0] = (t_min + grid_idx / fs).astype(np.float32)
        for col in range(18):
            mean_values = sums[valid_idx, col] / counts[valid_idx]
            out[:, col + 1] = np.interp(
                grid_idx, valid_idx.astype(np.float64), mean_values
            ).astype(np.float32)
        out.flush()
        del out

        metadata = {
            "source_file": path.name,
            "sampling_rate_hz": fs,
            "rows_raw": n_rows,
            "rows_uniform": n_grid,
            "time_start_s": float(t_min),
            "time_end_s": float(t_max),
            "duplicate_intervals_dt0": duplicate_dt,
            "skipped_intervals_dt002": skipped_dt_002,
            "missing_grid_ticks_interpolated": int(n_grid - len(valid_idx)),
            "columns": UCI322_COLUMNS,
            "duplicate_policy": "mean",
            "gap_policy": "linear_interpolation",
        }
        meta_path = output_path.with_suffix(".meta.json")
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    finally:
        sums.flush()
        counts.flush()
        del sums
        del counts
        # Hapus file kerja sementara setelah output .npy berhasil ditulis.
        if sum_path.exists():
            sum_path.unlink()
        if count_path.exists():
            count_path.unlink()

    return output_path


def cache_322(
    data_1hz: np.ndarray,
    cache_path: Union[str, Path],
    metadata: Optional[dict] = None,
) -> Path:
    """
    Simpan data UCI 322 yang SUDAH diproses dan didesimasi ke 1 Hz.
    Bentuk data: (N, 19) = waktu, dua set point gas, 16 kanal sensor.
    Desain FIR dan desimasi dua tahap dilakukan di modul signal processing.
    """
    arr = np.asarray(data_1hz)
    if arr.ndim != 2 or arr.shape[1] != 19:
        raise ValueError(
            "data_1hz harus berbentuk (N, 19): waktu + 2 set point + 16 sensor."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError("data_1hz mengandung NaN atau inf.")
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(metadata or {})
    meta.update({"sampling_rate_hz": 1.0, "n_samples": int(arr.shape[0])})
    np.savez_compressed(
        cache_path,
        time_s=arr[:, 0].astype(np.float32),
        gas_x_ppm=arr[:, 1].astype(np.float32),
        gas_e_ppm=arr[:, 2].astype(np.float32),
        sensors=arr[:, 3:].astype(np.float32),
        metadata_json=json.dumps(meta),
    )
    return cache_path


def load_cache_322(cache_path: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Buka cache 1 Hz yang dibuat oleh cache_322()."""
    with np.load(cache_path, allow_pickle=False) as data:
        return {
            "time_s": data["time_s"],
            "gas_x_ppm": data["gas_x_ppm"],
            "gas_e_ppm": data["gas_e_ppm"],
            "sensors": data["sensors"],
            "metadata": json.loads(str(data["metadata_json"])),
        }


def read_308_sample(
    data_dir: Union[str, Path],
    sample_id: int,
) -> Dict[str, object]:
    """
    Baca satu sampel UCI 308 sebagai matriks respons (16 sensor x 7500 titik).
    Sampling rate mentah adalah 25 Hz.
    """
    data_dir = Path(data_dir)
    raw_path = _require_file(data_dir / UCI308_RAW)
    usecols = UCI308_META_COLUMNS + UCI308_TIME_COLUMNS
    df = pd.read_csv(raw_path, compression="gzip", usecols=usecols)
    subset = df.loc[df["sample"] == sample_id].sort_values("sensor")
    if subset.empty:
        raise KeyError(f"sample={sample_id} tidak ditemukan di {raw_path.name}")
    if subset["sensor"].nunique() != 16 or len(subset) != 16:
        raise ValueError(
            f"sample={sample_id}: diharapkan 16 baris sensor, ditemukan {len(subset)}."
        )
    response = subset[UCI308_TIME_COLUMNS].to_numpy(dtype=np.float32)
    metadata = subset[UCI308_META_COLUMNS].iloc[0].to_dict()
    return {
        "sample_id": int(sample_id),
        "time_s": np.arange(7500, dtype=np.float32) / 25.0,
        "response": response,
        "metadata": metadata,
        "sampling_rate_hz": 25.0,
    }


def read_308_features(data_dir: Union[str, Path]) -> pd.DataFrame:
    """Baca features.csv UCI 308."""
    path = _require_file(Path(data_dir) / UCI308_FEATURES)
    return pd.read_csv(path)


def read_308_alf_ahf(
    data_dir: Union[str, Path],
    sample_row: int,
) -> Dict[str, np.ndarray]:
    """
    Ambil fitur Alf dan Ahf 13 siklus dari satu baris features.csv.
    Mengembalikan dua matriks berukuran (16, 13).
    sample_row adalah indeks baris berbasis nol pada features.csv.
    """
    df = read_308_features(data_dir)
    if sample_row < 0 or sample_row >= len(df):
        raise IndexError(f"sample_row harus antara 0 dan {len(df)-1}.")
    row = df.iloc[sample_row]
    result = {}
    for kind in ("Alf", "Ahf"):
        matrix = np.empty((16, 13), dtype=np.float64)
        for sensor in range(1, 17):
            cols = [f"S{sensor}_r{cycle}_{kind}" for cycle in range(1, 14)]
            missing = [c for c in cols if c not in df.columns]
            if missing:
                raise ValueError(f"Kolom fitur tidak ditemukan: {missing[:3]}")
            matrix[sensor - 1] = row[cols].to_numpy(dtype=np.float64)
        result[kind] = matrix
    result["metadata"] = row[["exp", "batch", "ace_conc", "eth_conc", "gas", "lab"]].to_dict()
    return result


def parse_270_line(line: str, n_features: int = 128) -> Tuple[int, float, np.ndarray]:
    """
    Parse satu baris format UCI 270/libsvm:
    <kode_gas>;<konsentrasi> <indeks>:<nilai> ...
    """
    line = line.strip()
    if not line:
        raise ValueError("Baris kosong pada file UCI 270.")
    try:
        label_text, feature_text = line.split(";", 1)
        label = int(label_text)
        tokens = feature_text.split()
        concentration = float(tokens[0])
        x = np.zeros(n_features, dtype=np.float32)
        for token in tokens[1:]:
            index_text, value_text = token.split(":", 1)
            index = int(index_text)
            if not 1 <= index <= n_features:
                raise ValueError(f"Indeks fitur di luar rentang: {index}")
            x[index - 1] = float(value_text)
    except (ValueError, IndexError) as exc:
        raise ValueError(f"Gagal mem-parsing baris UCI 270: {line[:100]}") from exc
    if label not in GAS_CODE_TO_NAME:
        raise ValueError(f"Kode gas tidak dikenal: {label}")
    return label, concentration, x


def read_270_batch(
    data_dir: Union[str, Path],
    batch_number: int,
) -> Dict[str, np.ndarray]:
    """Baca satu batch UCI 270 dan kembalikan label, konsentrasi, serta 128 fitur."""
    if not 1 <= batch_number <= 10:
        raise ValueError("batch_number harus 1 sampai 10.")
    path = _require_file(Path(data_dir) / f"batch{batch_number}.dat")
    labels, concentrations, rows = [], [], []
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                label, concentration, x = parse_270_line(line)
            except ValueError as exc:
                raise ValueError(f"{path.name}, baris {line_number}: {exc}") from exc
            labels.append(label)
            concentrations.append(concentration)
            rows.append(x)
    X = np.vstack(rows).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    c = np.asarray(concentrations, dtype=np.float32)
    return {
        "X": X,
        "gas_code": y,
        "gas_name": np.asarray([GAS_CODE_TO_NAME[int(v)] for v in y]),
        "concentration_ppmv": c,
        "batch": np.full(len(y), batch_number, dtype=np.int64),
    }


def load_270(data_dir: Union[str, Path]) -> Dict[str, np.ndarray]:
    """Gabungkan sepuluh batch UCI 270 menjadi satu struktur data."""
    batches = [read_270_batch(data_dir, i) for i in range(1, 11)]
    return {
        key: np.concatenate([batch[key] for batch in batches], axis=0)
        for key in batches[0]
    }


def summarize_270(data_dir: Union[str, Path]) -> Dict[str, object]:
    """Ringkasan jumlah sampel dan distribusi kode gas pada sepuluh batch."""
    all_data = load_270(data_dir)
    batch_counts = {
        str(i): int(np.count_nonzero(all_data["batch"] == i))
        for i in range(1, 11)
    }
    gas_counts = {
        GAS_CODE_TO_NAME[code]: int(np.count_nonzero(all_data["gas_code"] == code))
        for code in sorted(GAS_CODE_TO_NAME)
    }
    return {
        "n_samples": int(len(all_data["gas_code"])),
        "n_features": int(all_data["X"].shape[1]),
        "batch_counts": batch_counts,
        "gas_counts": gas_counts,
        "gas_mapping": GAS_CODE_TO_NAME,
    }


def validate_all_datasets(
    data_root: Optional[Union[str, Path]] = None,
    chunksize: int = 200_000,
    scan_322: bool = True,
    validate_270: bool = True,
) -> Dict[str, object]:
    """Validasi struktur ketiga dataset dan cetak ringkasan dasar."""
    dirs = resolve_dataset_dirs(data_root)
    report: Dict[str, object] = {"dataset_directories": {k: str(v) for k, v in dirs.items()}}

    print("\n=== UCI 322: Dynamic Gas Mixtures ===")
    uci322_report = {}
    for filename in UCI322_FILES:
        path = _require_file(dirs["uci322"] / filename)
        if scan_322:
            info = inspect_322_file(path, chunksize=chunksize)
            uci322_report[filename] = info
            print(
                f"{filename}: {info['rows']:,} baris | "
                f"{info['time_start_s']:.2f}-{info['time_end_s']:.2f} s | "
                f"duplikat={info['duplicate_intervals_dt0']:,} | "
                f"interval 0,02 s={info['skipped_intervals_dt002']:,} | "
                f"sensor_02 <= 0: {info['sensor_02_nonpositive_fraction']:.2%}"
            )
        else:
            print(f"{filename}: ditemukan ({path.stat().st_size:,} byte)")
    report["uci322"] = uci322_report

    print("\n=== UCI 308: Flow Modulation ===")
    raw_path = _require_file(dirs["uci308"] / UCI308_RAW)
    feature_path = _require_file(dirs["uci308"] / UCI308_FEATURES)
    meta = pd.read_csv(
        raw_path,
        compression="gzip",
        usecols=["sensor", "sample", "gas", "ace_conc", "eth_conc"],
    )
    feature_df = pd.read_csv(feature_path)
    sensor_counts = meta.groupby("sample")["sensor"].nunique()
    uci308_report = {
        "raw_rows": int(len(meta)),
        "n_samples": int(meta["sample"].nunique()),
        "n_sensors": int(meta["sensor"].nunique()),
        "sensor_count_per_sample": sorted(sensor_counts.unique().tolist()),
        "features_shape": [int(v) for v in feature_df.shape],
        "alf_columns": int(sum(c.endswith("_Alf") for c in feature_df.columns)),
        "ahf_columns": int(sum(c.endswith("_Ahf") for c in feature_df.columns)),
    }
    print(
        f"rawdata: {len(meta):,} baris = {meta['sample'].nunique()} sampel x "
        f"{meta['sensor'].nunique()} sensor"
    )
    print(f"features.csv: {feature_df.shape[0]} x {feature_df.shape[1]} kolom")
    print(f"Jumlah sensor per sampel: {uci308_report['sensor_count_per_sample']}")
    report["uci308"] = uci308_report

    if validate_270:
        print("\n=== UCI 270: Sensor Drift ===")
        uci270_report = summarize_270(dirs["uci270"])
        print(
            f"Total: {uci270_report['n_samples']:,} sampel | "
            f"{uci270_report['n_features']} fitur | 10 batch"
        )
        print(f"Jumlah per batch: {uci270_report['batch_counts']}")
        print(f"Jumlah per gas: {uci270_report['gas_counts']}")
        report["uci270"] = uci270_report
    else:
        print("\n=== UCI 270: validasi dilewati sesuai opsi CLI ===")
        report["uci270"] = {"status": "skipped_by_user"}

    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pemeriksaan dan pembacaan dataset EAS SPS PINN."
    )
    parser.add_argument(
        "--data-root",
        default=os.environ.get("EAS_DATA", "datasets"),
        help="Folder yang berisi uci322/, uci308/, dan uci270/.",
    )
    parser.add_argument(
        "--chunksize",
        type=int,
        default=200_000,
        help="Jumlah baris per chunk untuk pembacaan UCI 322.",
    )
    parser.add_argument(
        "--skip-322-scan",
        action="store_true",
        help="Lewati pemindaian penuh UCI 322 (lebih cepat untuk pemeriksaan awal).",
    )
    parser.add_argument(
        "--build-uniform-322",
        action="store_true",
        help="Bangun file .npy grid seragam 100 Hz untuk kedua file UCI 322.",
    )
    parser.add_argument(
        "--skip-270-validation",
        action="store_true",
        help="Lewati validasi UCI 270 jika raw batch files belum tersedia.",
    )
    parser.add_argument(
        "--output-dir",
        default="processed/uci322",
        help="Folder output untuk grid seragam UCI 322.",
    )
    args = parser.parse_args()

    try:
        dirs = resolve_dataset_dirs(args.data_root)
        report = validate_all_datasets(
            args.data_root,
            chunksize=args.chunksize,
            scan_322=not args.skip_322_scan,
            validate_270=not args.skip_270_validation,
        )
        if args.build_uniform_322:
            output_dir = Path(args.output_dir)
            for filename in UCI322_FILES:
                source = dirs["uci322"] / filename
                output = output_dir / f"{Path(filename).stem}_100Hz.npy"
                print(f"\nMembuat grid 100 Hz: {source.name} -> {output}")
                interpolate_322_file(
                    source, output, fs=100.0, chunksize=args.chunksize
                )
                print(f"Selesai: {output}")

        report_path = Path("results") / "dataset_validation.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nRingkasan disimpan ke: {report_path.resolve()}")
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        raise


if __name__ == "__main__":
    main()
