# Repository and experiment audit

## Repository packaging

This GitHub-oriented version reflects the files that are currently present. Outdated references to a 12-slide editable deck, a presentation script DOCX, and legacy submission checklists have been removed. The current presentation PDF is retained as a replaceable project artifact; the group will replace it with the revised PDF before final push.

The repository keeps one canonical copy of the dashboard cache in `processed/uci322/`. The dashboard reads this folder directly. Duplicate backup dashboard code, duplicate data-support folders, intermediate part-wise report PDFs, and superseded bonus model variants are excluded from the GitHub-ready package.

## Current experiment artifacts

- Part 1 signal-processing metrics, figures, and derived UCI 322 caches are present.
- Part 2/P1 system-identification metrics, parameters, ablations, and model checkpoint are present.
- Part 3/P2 inverse-problem grid results and supporting tables are present.
- Part 4/P3 continuous-time PINN results, sensor parameters, and validation tables are present.
- Bonus UCI 270 V4.2 results, predictions, validation, and audit tables are present.
- Integrated IEEE report and its LaTeX source/figures are present. The author block was changed to three aligned columns only; a two-pass LaTeX compile succeeded, the PDF remains 8 pages, and page-by-page word counts match the previous report.
- Current presentation PDF is present as a replaceable placeholder; the group will overwrite it with the revised presentation before final push.

## Technical checks performed

- ZIP integrity check: passed.
- Python source syntax check: all 24 retained Python files passed `py_compile` in the final validation.
- Four API regression tests passed: differentiable MOX simulation, the discrete MOX residual and concentration gradients, the public P2 `part3(...)` entry points, and P3 `torch.autograd.grad` backpropagation.
- A lightweight one-configuration P2 smoke test completed successfully through the new `MOXArray.residual` integration; the full 90-configuration grid was not rerun during packaging.
- `tools/validate_submission.py` checks the four JSON deliverables, required fields, report page limit, LaTeX figure references, and AI-use declaration.
- One-command runners are provided for Part 1, P1, P2, P3, and the optional UCI 270 bonus.
- JSON, CSV, and NPZ artifacts were readable in the audit environment.
- No individual file in the source ZIP exceeded GitHub's 100 MB single-file limit.
- Live Streamlit browser verification remains to be performed on the target Windows machine.

## Dataset availability and reproducibility limits

- UCI 308 raw data and features are included.
- UCI 322 raw text files are not included. The processed 1 Hz caches and metadata are included. Rebuilding the complete raw-to-100-Hz-to-1-Hz preprocessing chain requires the original UCI 322 files.
- UCI 270 raw batch files are not included. The saved bonus outputs are included, but rerunning the bonus requires batches 1–10 from the official UCI source.
- Part 2/P1 can be rerun using the packaged UCI 322 1 Hz caches.
- Part 3/P2 can be rerun using the local caches and frozen Part 2 model assets in `code/part3/`; the runner collects its tables, predictions, figures, and JSON into canonical repository folders.
- Part 4/P3 can be rerun using the included UCI 308 dataset.

## Scientific limitations to preserve

- Part 1 cross-correlation lag is an effective dynamic lag, not pure transport delay.
- Part 2/P1 has negative test R² on ethylene–CO sensors 9, 10, and 13.
- Part 3/P2 selects lambda using validation only; test labels are not used for training, early stopping, or lambda selection.
- Part 4/P3 covers three UCI 308 samples only. R² is sensor-response fit, not latent concentration accuracy.
- Bonus V4.2 is batch-transductive, not online per sample. Physics decoding is not superior for every gas; ethanol is a failure case.

## Starter-kit availability

The EAS handout references a starter kit, but it was not distributed to the group. The repository follows the equations, required component names, data splits, and JSON schema documented in the handout. `MOXArray.residual` and a documented `part3(...)` API are provided and tested. Their signatures cannot be claimed to match an unavailable starter-kit file.

## Before making the repository public

1. Confirm the group agrees to publish the author names and included report/presentation.
2. Select a license for the group's own source code. No license is added automatically.
3. Confirm that redistribution of the included UCI 308 data and course-specific materials is permitted.
4. Run the dashboard locally and verify the report PDF and presentation PDF open correctly.
