# Dashboard packaging and validation report

## Packaged components

- `app.py`: Streamlit dashboard with six navigation sections.
- `requirements-dashboard.txt`: minimal dashboard dependencies.
- `results/`: experiment metrics, tables, and predictions.
- `figures/`: static experiment figures.
- `processed/uci322/`: 1 Hz signal caches used by the Part 1 signal explorer.

## Static checks completed for this repository build

- All Python files passed `py_compile` in the packaging environment.
- Required dashboard JSON, CSV, NPZ, and figure assets were checked for presence.
- Dashboard cache path was aligned to the canonical `processed/uci322/` folder.
- The dashboard is designed to read saved results; it does not train PINN models at launch.

## Remaining local check

A live Streamlit browser session was not run in the packaging environment because Streamlit was not installed there. Complete the runtime check on the target Windows computer:

```powershell
python -m pip install -r requirements-dashboard.txt
python -m streamlit run app.py
```

Verify that all six dashboard sections load and that the Part 1 signal explorer can open both UCI 322 1 Hz caches.
