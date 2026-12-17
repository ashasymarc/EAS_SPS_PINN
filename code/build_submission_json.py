#!/usr/bin/env python3
"""Build assignment-compatible JSON files from the full experiment outputs.

Run from the project root:
    python code/build_submission_json.py

The extended experiment outputs are preserved alongside the concise submission
schemas so no per-seed or second-dataset results are lost.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def load_json(path: Path):
    if not path.exists():
        raise FileNotFoundError(f"Required experiment result is missing: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def first_existing(*paths: Path) -> Path:
    for p in paths:
        if p.exists():
            return p
    raise FileNotFoundError("None of the expected experiment result paths exist:\n" + "\n".join(map(str, paths)))


def main():
    # Part 1 aggregation
    p1_src = first_existing(RESULTS / "part1" / "part1_metrics.json")
    p1 = load_json(p1_src)
    p1_subparts = p1.setdefault("subparts", {})
    p1_refresh = {
        "1.2_welch_psd": RESULTS / "part1" / "part1_2_metrics.json",
        "1.3_fir_decimation": RESULTS / "part1" / "part1_3_metrics.json",
        "1.4_savitzky_golay_derivative": RESULTS / "part1" / "part1_4_metrics.json",
        "1.5_step_response": RESULTS / "part1" / "part1_5_metrics.json",
        "1.6_uci308_flow_modulation": RESULTS / "part1" / "part1_6_metrics.json",
    }
    for key, source in p1_refresh.items():
        if source.exists():
            p1_subparts[key] = load_json(source)
    save_json(p1_src, p1)
    save_json(RESULTS / "part1_metrics.json", p1)

    # Part 2: assignment's compact schema, with the complete native output preserved.
    p2_src = first_existing(
        RESULTS / "part2" / "part2_metrics_extended.json",
        RESULTS / "part2" / "part2_metrics.json",
        RESULTS / "part2_metrics_extended.json",
        RESULTS / "part2_metrics.json",
    )
    p2_ext = load_json(p2_src)
    save_json(RESULTS / "part2_metrics_extended.json", p2_ext)
    ab = p2_ext.get("ablation", {})
    p2_submission = {
        "channels": p2_ext["channels"],
        "r2_train": p2_ext["r2_train"],
        "r2_test": p2_ext["r2_test"],
        "tau_up": p2_ext["tau_up"],
        "tau_down": p2_ext["tau_down"],
        "beta": p2_ext["beta"],
        "ablation": {
            "symmetric": ab.get("symmetric_tau", p2_ext.get("ablation_symmetric_tau", {})),
            "no_chamber": ab.get("no_chamber", p2_ext.get("ablation_no_chamber", {})),
            "W": ab.get("window_comparison", p2_ext.get("ablation_longer_W", {})),
        },
    }
    if not all(len(p2_submission[k]) == len(p2_submission["channels"]) for k in ["r2_train", "r2_test", "tau_up", "tau_down", "beta"]):
        raise ValueError("Part 2 per-sensor arrays do not match the channels length")
    save_json(RESULTS / "part2_metrics.json", p2_submission)

    # Part 3: assignment Appendix A describes the ethylene-CO (CO, C2H4) pair.
    # Preserve the second dataset and all diagnostics in the extended file.
    p3_src = first_existing(
        ROOT / "code" / "part3" / "results" / "part3_results.json",
        RESULTS / "part3" / "part3_results.json",
        RESULTS / "part3_results_all_datasets.json",
    )
    p3_ext = load_json(p3_src)
    save_json(RESULTS / "part3_results_all_datasets.json", p3_ext)
    if "ethylene_CO" not in p3_ext:
        raise KeyError("Part 3 extended results must contain ethylene_CO")
    co = p3_ext["ethylene_CO"]
    p3_submission = {}
    for key, value in co.items():
        if key == "metadata":
            continue
        if key == "physics_only":
            p3_submission[key] = {k: value[k] for k in ["rmse_ppm", "r2", "lag_s"] if k in value}
            continue
        p3_submission[key] = {
            k: value[k] for k in [
                "rmse_ppm", "r2", "lag_s", "seeds",
                "rmse_ppm_std", "r2_std", "lag_s_std", "per_seed",
                "validation_objective_mean", "mean_test_physics_residual_norm",
            ] if k in value
        }
    if "physics_only" not in p3_submission or len(p3_submission) != 16:
        raise ValueError("Part 3 submission JSON must contain 15 grid configurations plus physics_only")
    save_json(RESULTS / "part3_results.json", p3_submission)

    # Part 4: retain only the exact required fields; full sample diagnostics stay in extended JSON.
    p4_src = first_existing(
        ROOT / "code" / "part4" / "results" / "part4_results.json",
        RESULTS / "part4" / "part4_results.json",
        RESULTS / "part4_results_extended.json",
    )
    p4_ext = load_json(p4_src)
    save_json(RESULTS / "part4_results_extended.json", p4_ext)
    required = ["tau", "K", "fb", "ratio_measured", "ratio_theory"]
    p4_submission = {}
    for label, value in p4_ext.items():
        p4_submission[label] = {k: value[k] for k in required}
        for k in ["tau", "K", "ratio_measured", "ratio_theory"]:
            if len(p4_submission[label][k]) != 16:
                raise ValueError(f"Part 4 {label}: {k} must contain 16 sensor values")
    save_json(RESULTS / "part4_results.json", p4_submission)

    print("Created assignment-compatible files:")
    for name in ["part1_metrics.json", "part2_metrics.json", "part3_results.json", "part4_results.json"]:
        p = RESULTS / name
        print(f"  {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")
    print("Extended outputs preserved: part2_metrics_extended.json, part3_results_all_datasets.json, part4_results_extended.json")


if __name__ == "__main__":
    main()
