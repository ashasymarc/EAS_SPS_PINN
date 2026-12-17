#!/usr/bin/env python3
"""Run all Part 1 analyses in rubric order and rebuild submission JSON.

Run from repository root:
    python tools/run_part1.py
Requires the two original UCI 322 text files in datasets/uci322/.
"""
from __future__ import annotations
import subprocess
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

def run(args):
    print("\n$", " ".join(map(str, args)), flush=True)
    subprocess.run([PY, *map(str, args)], cwd=ROOT, check=True)

def main():
    required = [
        ROOT / "datasets/uci322/ethylene_CO.txt",
        ROOT / "datasets/uci322/ethylene_methane.txt",
    ]
    missing = [p for p in required if not p.is_file()]
    if missing:
        msg = "\n".join(f"  - {p.relative_to(ROOT)}" for p in missing)
        raise SystemExit(
            "Raw UCI 322 belum tersedia. Unduh kedua file berikut dari UCI "
            "dan letakkan di datasets/uci322/:\n" + msg
        )
    run(["code/core/eas_data.py", "--data-root", "datasets",
         "--skip-270-validation", "--build-uniform-322", "--output-dir", "processed/uci322"])
    run(["code/core/eas_signal.py", "--part", "all", "--data-dir", "processed/uci322"])
    run(["code/core/eas_derivative.py"])
    run(["code/core/eas_step.py"])
    run(["code/core/eas_flow.py", "--data-dir", "datasets/uci308"])
    report_figs = ROOT / "report_latex/figures/part1"
    report_figs.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "figures/part1").glob("*.png"):
        shutil.copy2(src, report_figs / src.name)
    run(["code/build_submission_json.py"])
    print("\nPart 1 selesai. Metrics, tabel, cache, dan figur telah diperbarui.")

if __name__ == "__main__":
    main()
