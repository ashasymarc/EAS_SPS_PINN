#!/usr/bin/env python3
"""Run Part 4 / P3 on the three selected UCI 308 samples."""
from __future__ import annotations
import argparse, subprocess, sys, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--samples", default="3,35,57")
    ap.add_argument("--tau-min", type=float, default=0.2)
    ap.add_argument("--lambda-multiplier", type=float, default=50.0)
    args = ap.parse_args()
    cmd = [sys.executable, "code/part4/code/eas_pinn_part4.py",
           "--data-dir", "datasets/uci308", "--out-dir", ".",
           "--samples", args.samples, "--steps", str(args.steps),
           "--tau-min", str(args.tau_min),
           "--lambda-multiplier", str(args.lambda_multiplier)]
    subprocess.run(cmd, cwd=ROOT, check=True)
    report_figs = ROOT / "report_latex/figures/part4"
    report_figs.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "figures/part4").glob("*.png"):
        shutil.copy2(src, report_figs / src.name)
    subprocess.run([sys.executable, "code/build_submission_json.py"], cwd=ROOT, check=True)
    print("Part 4/P3 selesai; tabel, figur, dan JSON telah diperbarui.")

if __name__ == "__main__":
    main()
