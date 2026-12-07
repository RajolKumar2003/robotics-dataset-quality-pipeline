# Project 2 — Robotics Dataset Engineering & Quality Validation

## Scope
A reproducible pipeline for robot trajectory CSVs. It validates schema and numeric fields, identifies missing cells and duplicate episode-step keys, checks per-episode timestamp monotonicity, summarises sampling intervals, flags joint-limit violations and IQR outliers, and writes validated data, a JSON report, a dataset manifest with SHA-256 and a visual quality dashboard.

## Setup
`pip install -r requirements.txt` (Python 3.10–3.12 recommended).

## Run end-to-end with Project 1 reference data
1. From Project 1 run `python src/generate_reference_dataset.py --episodes 5 --samples 500`.
2. From this folder run `python src/validate_dataset.py --input data/reference_trajectories.csv --output outputs --expected-dt 0.02`.

For MuJoCo trajectories, pass Project 1's `outputs/trajectories.csv` instead. Simulator output should be labelled simulated; hardware output should include provenance and calibration metadata.

## Data quality principles
The pipeline preserves flagged rows rather than silently deleting them. Outlier flags are diagnostic, not proof of bad data. Coordinate-frame semantics and units must be supplied by dataset metadata; numerical checks alone cannot infer them reliably.
