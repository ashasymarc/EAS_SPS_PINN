#!/usr/bin/env python3
"""Run Part 2 / P1 system identification and refresh assignment JSON."""
from __future__ import annotations
import argparse, subprocess, sys, shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--window", type=int, default=300)
    ap.add_argument("--window2", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--skip-ablation", action="store_true")
    args = ap.parse_args()
    cmd = [sys.executable, "code/core/eas_pinn.py", "--part", "2",
           "--epochs", str(args.epochs), "--window", str(args.window),
           "--window2", str(args.window2), "--seed", str(args.seed),
           "--results-dir", "results", "--figures-dir", "figures/part2"]
    if args.skip_ablation:
        cmd.append("--skip-ablation")
    subprocess.run(cmd, cwd=ROOT, check=True)
    report_figs = ROOT / "report_latex/figures/part2"
    report_figs.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "figures/part2").glob("*.png"):
        shutil.copy2(src, report_figs / src.name)
    subprocess.run([sys.executable, "code/build_submission_json.py"], cwd=ROOT, check=True)
    print("Part 2/P1 selesai; metrics JSON dan hasil native telah diperbarui.")

if __name__ == "__main__":
    main()
