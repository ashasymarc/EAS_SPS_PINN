# Source code guide

## Main entry points

| Task | Main file |
|---|---|
| Dataset loading and validation | `code/core/eas_data.py` |
| PSD and FIR processing | `code/core/eas_signal.py` |
| Savitzky–Golay derivative analysis | `code/core/eas_derivative.py` |
| Step-response identification | `code/core/eas_step.py` |
| UCI 308 flow-modulation analysis | `code/core/eas_flow.py` |
| Part 2 / P1 system identification | `code/core/eas_pinn.py` |
| Part 3 / P2 inverse PINN | `code/part3/code/run_part3_all.py` |
| Part 4 / P3 continuous-time PINN | `code/part4/code/eas_pinn_part4.py` |
| Bonus UCI 270 drift | `code/bonus/bonus_uci270_models_v42_causal.py` |
| Bonus audit | `code/bonus/audit_bonus_uci270_v42.py` |
| Assignment-compatible JSON builder | `code/build_submission_json.py` |
| Streamlit dashboard | `app.py` |
| One-command Part 1 pipeline | `tools/run_part1.py` |
| One-command P1 runner | `tools/run_part2.py` |
| One-command P2 runner | `tools/run_part3.py` |
| One-command P3 runner | `tools/run_part4.py` |
| JSON and deliverable validation | `code/build_submission_json.py`, `tools/validate_submission.py` |
| API regression tests | `tests/test_pinn_apis.py` |
| IEEE report source | `report_latex/main.tex` |

## Runtime requirements

- Python 3.10 or newer
- Dependencies in `requirements.txt`
- Dashboard-only dependencies in `requirements-dashboard.txt`

## Important path conventions

Run dashboard and root-level commands from the repository root. The Part 3 runner is a self-contained workspace and must be run from `code/part3`, as documented in its README. Part 4 can be run from the repository root using the command in the main README.

## Rebuilding the report

Install MiKTeX or TeX Live with `pdflatex`, then run `build_report.ps1` from `report_latex/`.
