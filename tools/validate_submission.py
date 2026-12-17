#!/usr/bin/env python3
"""Validate the repository artifacts against the EAS submission checklist."""
from __future__ import annotations
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ERRORS: list[str] = []
WARNINGS: list[str] = []

def require(condition: bool, message: str) -> None:
    if not condition:
        ERRORS.append(message)

def load_json(rel: str):
    path = ROOT / rel
    require(path.is_file(), f"Missing required file: {rel}")
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"),
                          parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    except Exception as exc:
        ERRORS.append(f"Invalid strict JSON {rel}: {exc}")
        return {}

def main() -> int:
    # Required JSON deliverables.
    p1 = load_json("results/part1_metrics.json")
    p1_parts = p1.get("subparts", {})
    for key in ("1.1_uniform_grid", "1.2_welch_psd", "1.3_fir_decimation",
                "1.4_savitzky_golay_derivative", "1.5_step_response",
                "1.6_uci308_flow_modulation"):
        require(key in p1_parts, f"Part 1 JSON missing subpart {key}")

    p2 = load_json("results/part2_metrics.json")
    channels = p2.get("channels", [])
    require(len(channels) == 15, "Part 2 must report the 15 valid sensor channels (sensor 2 excluded).")
    for key in ("r2_train", "r2_test", "tau_up", "tau_down", "beta"):
        require(len(p2.get(key, [])) == len(channels), f"Part 2 {key} length does not match channels.")
    ablation = p2.get("ablation", {})
    for key in ("symmetric", "no_chamber", "W"):
        require(key in ablation, f"Part 2 ablation missing {key}")
    if "W" in ablation:
        for dataset in ("ethylene_CO", "ethylene_methane"):
            require(dataset in ablation["W"], f"Part 2 W ablation missing {dataset}")
            if dataset in ablation["W"]:
                require("W300_main" in ablation["W"][dataset] and "W600" in ablation["W"][dataset],
                        f"Part 2 W ablation for {dataset} must compare W=300 and W=600.")

    p3 = load_json("results/part3_results.json")
    grid_keys = [f"{f}_{lam}" for f in ("0.03", "0.1", "1")
                 for lam in ("0", "0.001", "0.01", "0.1", "1")]
    # The JSON uses the same compact decimal spelling as the EAS Appendix A.
    for key in grid_keys:
        require(key in p3, f"Part 3 JSON missing grid configuration {key}")
        if key in p3:
            for metric in ("rmse_ppm", "r2", "lag_s"):
                require(len(p3[key].get(metric, [])) == 2, f"Part 3 {key}.{metric} must have two gas values.")
            require(p3[key].get("seeds") == [2026, 2027, 2028],
                    f"Part 3 {key} must record seeds 2026, 2027, 2028.")
            for spread in ("rmse_ppm_std", "r2_std", "lag_s_std"):
                require(len(p3[key].get(spread, [])) == 2,
                        f"Part 3 {key}.{spread} must contain the across-seed standard deviations.")
            require(len(p3[key].get("per_seed", [])) == 3,
                    f"Part 3 {key} must preserve all three per-seed records.")
    require("physics_only" in p3, "Part 3 JSON missing physics_only baseline.")

    p4 = load_json("results/part4_results.json")
    require(len(p4) >= 3, "Part 4 must contain at least three UCI 308 samples.")
    for label, row in p4.items():
        for key in ("tau", "K", "ratio_measured", "ratio_theory"):
            require(len(row.get(key, [])) == 16, f"Part 4 {label}.{key} must contain 16 sensor values.")
        require("fb" in row, f"Part 4 {label} missing fb.")

    # Report page limit and source/figure completeness.
    report_pdf = ROOT / "report/EAS_SPS_Final_Report_IEEE.pdf"
    require(report_pdf.is_file(), "Integrated IEEE report PDF is missing.")
    if report_pdf.is_file():
        try:
            from pypdf import PdfReader
            pages = len(PdfReader(str(report_pdf)).pages)
            require(pages <= 12, f"Report exceeds 12-page limit: {pages} pages.")
            print(f"Report PDF: {pages} pages")
        except ImportError:
            ERRORS.append(
                "PDF page-count check needs pypdf. Install it with: "
                "python -m pip install pypdf"
            )
        except Exception as exc:
            ERRORS.append(f"Could not inspect report PDF: {exc}")

    tex_path = ROOT / "report_latex/main.tex"
    require(tex_path.is_file(), "LaTeX source report_latex/main.tex is missing.")
    if tex_path.is_file():
        tex = tex_path.read_text(encoding="utf-8", errors="replace")
        refs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tex)
        graphic_dirs = re.findall(r"\\graphicspath\{((?:\{[^{}]*\})+)\}", tex)
        search_dirs = [ROOT / "report_latex"]
        for group in graphic_dirs:
            for rel_dir in re.findall(r"\{([^}]+)\}", group):
                search_dirs.append(ROOT / "report_latex" / rel_dir)
        for ref in refs:
            candidates = [base / (ref + ext) for base in search_dirs
                          for ext in ("", ".png", ".pdf", ".jpg", ".jpeg")]
            require(any(p.is_file() for p in candidates), f"LaTeX figure reference not found: {ref}")
        require("Penggunaan AI dideklarasikan" in tex,
                "Report is missing the required AI-use declaration.")
        require(len(refs) >= 8, "Report appears to be missing required figure coverage.")

    # Static dashboard asset references (the live Streamlit UI is checked separately).
    app_path = ROOT / "app.py"
    require(app_path.is_file(), "Dashboard app.py is missing.")
    if app_path.is_file():
        app = app_path.read_text(encoding="utf-8", errors="replace")
        for helper in ("load_json", "load_csv", "show_figure"):
            pattern = rf"{helper}\(\s*['\"]([^'\"]+)['\"]"
            for rel in re.findall(pattern, app):
                require((ROOT / rel).is_file(), f"Dashboard {helper} asset not found: {rel}")
        for dataset in ("ethylene_CO", "ethylene_methane"):
            rel = f"processed/uci322/{dataset}_1Hz.npz"
            require((ROOT / rel).is_file(), f"Dashboard cache missing: {rel}")

    # Code, README, tests, and presentation placeholder.
    for rel in ("README.md", "PRE_PUSH_CHECKLIST.md", "requirements.txt", "requirements-dashboard.txt",
                "tools/run_part1.py", "tools/run_part2.py", "tools/run_part3.py",
                "tools/run_part4.py", "tools/update_manifest.py", "tests/test_pinn_apis.py",
                "presentation/EAS_SPS_PINN_Project_Presentation.pdf"):
        require((ROOT / rel).is_file(), f"Missing repository component: {rel}")

    if not (ROOT / "datasets/uci322/ethylene_CO.txt").exists():
        WARNINGS.append("Raw UCI 322 text files are not included; full Part 1 raw-to-cache reproduction requires download.")
    if not (ROOT / "datasets/uci270/batch1.dat").exists():
        WARNINGS.append("Raw UCI 270 batches are not included; rerunning the bonus requires batch1.dat ... batch10.dat.")
    print(f"Part 1 subparts: {len(p1_parts)}")
    print(f"Part 2 channels: {len(channels)}; ablations: {sorted(ablation)}")
    print(f"Part 3 grid: {len(grid_keys)} configurations; seeds: 2026/2027/2028")
    print(f"Part 4 samples: {len(p4)}")
    if WARNINGS:
        print("\nWARNINGS:")
        for item in WARNINGS:
            print(" -", item)
    if ERRORS:
        print("\nERRORS:")
        for item in ERRORS:
            print(" -", item)
        return 1
    print("\nPASS: required EAS JSON schemas, report, figures, and repository files are present.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
