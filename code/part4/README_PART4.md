# Part 4 (P3) — Continuous-Time PINN

## Objective

Estimate a shared nonnegative latent chamber input `u(t)` and 16 sensor responses using the first-order sensor model:

`tau_i * dy_i/dt = K_i * u(t) - y_i`

The implementation differentiates the network output with `torch.autograd.grad`.

## Selected UCI 308 samples

- Sample 3: eth-1, day-1-morning.
- Sample 35: ace-0.3, day-2-afternoon.
- Sample 57: ace-0.1-eth-1, day-4-afternoon.

Each sample contains 16 sensor channels, 7,500 raw points at 25 Hz, and a duration of 300 seconds.

## Run from repository root

```powershell
python code/part4/code/eas_pinn_part4.py --data-dir datasets/uci308 --out-dir . --samples 3,35,57 --steps 1000 --tau-min 0.2 --lambda-multiplier 50
```

To run one sample:

```powershell
python code/part4/code/run_part4_sample.py --sample 3 --data-dir datasets/uci308 --out-dir . --steps 1000 --tau-min 0.2 --lambda-multiplier 50
```

Repeat with `--sample 35` and `--sample 57` if running individually.

## Method summary

- FIR Hamming low-pass filter: 201 taps, 2.0 Hz cutoff at 25 Hz.
- Decimation: 25 Hz to 5 Hz.
- Network outputs: 16 sensor responses and one shared latent input.
- `u(t)` is constrained nonnegative using softplus.
- Scale ambiguity is fixed by setting `K1 = 1`.
- Time constants are constrained by `tau_i = tau_min + exp(theta_i)`.
- Physics residual derivatives are calculated using `torch.autograd.grad`.
- Selected settings: Adam, learning rate 0.001, 1,000 steps, seed 2026, batch size 512, and 256 collocation points per step.

## Interpretation limits

Only three UCI 308 samples were evaluated. The reported R² measures sensor-response fit, not latent concentration accuracy, because ground truth for `u(t)` is unavailable. Sensor gains are normalized gains because each sensor trace is scale-normalized before fitting.

## Data citation

Ziyatdinov, A., & Fonollosa, J. (2015). *Gas sensor array under flow modulation* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BG7G
