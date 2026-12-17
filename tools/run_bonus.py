#!/usr/bin/env python3
"""Rerun UCI 270 bonus after placing batch1.dat ... batch10.dat in datasets/uci270."""
from __future__ import annotations
import subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
def main():
    missing = [ROOT / f"datasets/uci270/batch{i}.dat" for i in range(1, 11)
               if not (ROOT / f"datasets/uci270/batch{i}.dat").is_file()]
    if missing:
        raise SystemExit("Raw UCI 270 batch files belum lengkap; lihat DATASET_SETUP.md.")
    subprocess.run([sys.executable, "code/bonus/bonus_uci270_models_v42_causal.py",
                    "--data-root", "datasets", "--output-dir", "results/bonus_uci270_v42_causal"],
                   cwd=ROOT, check=True)
    subprocess.run([sys.executable, "code/bonus/audit_bonus_uci270_v42.py",
                    "--results-dir", "results/bonus_uci270_v42_causal"], cwd=ROOT, check=True)
    print("Bonus UCI 270 selesai.")
if __name__ == "__main__":
    main()
