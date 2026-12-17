# Part 3 (P2) — Inverse Problem PINN

This folder is a self-contained execution workspace for the inverse-problem experiment.

## Included assets

- `code/eas_pinn_part3.py` — estimator, frozen Part 2 decoder, physics residual, training loop, and physics-only baseline.
- `code/run_part3_all.py` — runner for both UCI 322 mixtures and the 90-configuration grid.
- `ethylene_CO_1Hz.npz`, `ethylene_methane_1Hz.npz` — UCI 322 1 Hz caches.
- `part2_models.pt` and `eas_physics.py` — frozen Part 2 checkpoint and physics implementation.
- `results/part3_results.json` — saved native run summary.

## Run

From the repository root:

```powershell
Set-Location code/part3
python code/run_part3_all.py --root . --epochs 24
```

The runner evaluates two datasets, three label fractions (100%, 10%, 3%), five lambda values (0, 0.001, 0.01, 0.1, 1), and three seeds (2026, 2027, 2028).

## Public API and residual implementation

- `MOXArray.residual(c_x, c_e, y, y_dot, parameters=None)` implements the discrete ODE residual from Equation (5) of the EAS handout.
- `part3(root, key, frac, lam, seed=2026, ...)` runs one dataset / label-fraction / lambda / seed configuration.
- The full grid runner calls this public `part3(...)` entry point.
- The handout references a starter kit, but it was not distributed to the group. These explicit repository interfaces follow the equations and required function names stated in the handout; they are not claimed to reproduce an unavailable starter-kit signature.

## Protocol notes

- Sampling rate: 1 Hz.
- Input: 11-second windows from 15 sensor channels; sensor 2 is excluded.
- Labels are sampled in contiguous 200-second blocks.
- Training, validation, and test intervals are separated chronologically.
- Part 2 parameters are frozen.
- Lambda selection uses validation only. Test labels are not used for training, early stopping, or lambda selection.
- Physics-only baseline performs pointwise nonnegative inversion without a neural network or concentration labels.

After rerunning, compare generated outputs with the consolidated files in the repository-level `results/` and `figures/` before replacing published results.
