# Core SPS modules

This folder contains the final shared implementations for dataset loading, signal processing, sensor physics, and Part 2/P1 system identification.

| File | Purpose |
|---|---|
| `eas_data.py` | Dataset readers, validation, and UCI 322 preprocessing input |
| `eas_signal.py` | Welch PSD, FIR anti-aliasing, and decimation |
| `eas_derivative.py` | Savitzky–Golay derivative comparison |
| `eas_step.py` | Step-response event detection and fitting |
| `eas_flow.py` | UCI 308 flow-modulation analysis |
| `eas_physics.py` | Chamber and MOX sensor physics |
| `eas_pinn.py` | Part 2/P1 system-identification PINN |

Run commands from the repository root so the default relative paths resolve correctly. Dataset availability and raw-data requirements are described in `DATASET_SETUP.md`.
