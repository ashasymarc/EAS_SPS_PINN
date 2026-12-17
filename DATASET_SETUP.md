# Dataset setup, availability, and provenance

The repository uses three datasets from the UCI Machine Learning Repository.

| Dataset | Official source | Required raw files | Included in this repository |
|---|---|---|---|
| UCI 322 — Gas Sensor Array Under Dynamic Gas Mixtures | https://doi.org/10.24432/C5WP4C | `ethylene_CO.txt`, `ethylene_methane.txt` | No raw files. Processed 1 Hz caches and metadata are included in `processed/uci322/`. |
| UCI 308 — Gas Sensor Array Under Flow Modulation | https://doi.org/10.24432/C5BG7G | `rawdata.csv.gz`, `features.csv` | Yes, in `datasets/uci308/`. |
| UCI 270 — Gas Sensor Array Drift at Different Concentrations | https://doi.org/10.24432/C5MK6M | `batch1.dat` ... `batch10.dat` | No raw batch files. Download them from the official UCI source before rerunning the bonus analysis. |

## Expected layout for full raw-data reproduction

```text
datasets/
  uci322/
    ethylene_CO.txt
    ethylene_methane.txt
  uci308/
    rawdata.csv.gz
    features.csv
  uci270/
    batch1.dat
    ...
    batch10.dat
processed/
  uci322/
    ethylene_CO_1Hz.npz
    ethylene_methane_1Hz.npz
```

## What can be reproduced from the repository as-is?

- The dashboard can be opened using the packaged results, figures, and UCI 322 1 Hz cache.
- Part 2/P1 can be rerun from the included UCI 322 1 Hz cache.
- Part 3/P2 can be rerun from the local cache and frozen Part 2 model assets in `code/part3/`.
- Part 4/P3 can be rerun using the included UCI 308 raw data.
- The full raw-to-processed Part 1 pipeline requires the two raw UCI 322 files.
- The UCI 270 bonus requires the ten raw batch files.

## Data citations

1. UCI Machine Learning Repository. *Gas Sensor Array Under Dynamic Gas Mixtures*. https://doi.org/10.24432/C5WP4C
2. UCI Machine Learning Repository. *Gas Sensor Array Under Flow Modulation*. https://doi.org/10.24432/C5BG7G
3. UCI Machine Learning Repository. *Gas Sensor Array Drift at Different Concentrations*. https://doi.org/10.24432/C5MK6M

Do not rename the source files unless the corresponding loader configuration is updated.
