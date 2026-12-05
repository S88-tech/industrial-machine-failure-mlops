# Industrial Machine Failure Prediction — MLOps Lab (Set 06)

## Aim
Predict whether a machine is at **High** or **Normal** risk of failure during its next operating shift. Demonstrate data versioning, reusable feature engineering, model training/evaluation, MLflow registration, Prefect orchestration, CI tests and FastAPI serving.

## Architecture
```text
V1 normal data + V2 increased-workload data
                 |
       Reserve common held-out rows
                 |
    Reusable preprocessing and features
                 |
     V1 Random Forest baseline
     V2 Gradient Boosting evolution
                 |
       MLflow tracking/registry
                 |
  Validation selects production model
                 |
       FastAPI /health + /predict
```

## Data design
Six inputs available before the next shift: temperature, vibration, pressure, operating hours since service, workload percentage, and days since maintenance. Target: `failure_risk` = `High` or `Normal`. The synthetic probability of High risk increases with workload, heat, vibration, pressure deviation, usage and maintenance age, with random variation.

- `data/raw/machines_v1.csv`: 300 normal-production rows.
- `data/raw/machines_v2.csv`: all V1 rows plus 140 high-workload/stress rows.
- `data/raw/heldout.csv`: fixed 20% holdout sampled from both conditions before fitting.
- `data/processed/`: separately stored engineered features and split manifest.
- `CHANGELOG.txt` documents V1 to V2 changes.

## Engineered features
- `thermal_load = temperature_c * workload_pct / 100`
- `maintenance_stress = operating_hours_since_service * vibration_mm_s`
- `pressure_deviation = abs(pressure_bar - 7.0)`

The same `build_features()` function is used for training and online inference.

## Run (PowerShell, from this folder)
Use the existing lab environment. No fresh installation is needed if dependencies are already present.

```powershell
# Generate/refresh versioned datasets and shared holdout
python -m src.data_pipeline

# Run Prefect flow: preprocessing, training, evaluation, MLflow registration
python -m src.train_pipeline

# Start API in a second terminal
uvicorn src.api:app --host 127.0.0.1 --port 8000

# Run tests
python -m unittest discover -s tests -v
```

Dependencies expected in the existing environment: Python 3.10+, pandas, numpy, scikit-learn, mlflow, prefect, fastapi, uvicorn, joblib, requests. If permitted and a dependency is missing: `pip install -r requirements.txt`.

## API demonstration (no Swagger UI)
```powershell
curl.exe http://127.0.0.1:8000/health

# Normal workload
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"temperature_c\":61,\"vibration_mm_s\":2.2,\"pressure_bar\":7.1,\"operating_hours_since_service\":120,\"workload_pct\":48,\"days_since_maintenance\":12}"

# High workload
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"temperature_c\":82,\"vibration_mm_s\":8.1,\"pressure_bar\":8.2,\"operating_hours_since_service\":620,\"workload_pct\":95,\"days_since_maintenance\":75}"
```

## Model decisions and evaluation
- Baseline: Random Forest trained only on V1 training rows.
- Evolved: Gradient Boosting trained on combined V1 + V2 training rows.
- Both models use the exact same held-out records. Results are reported overall and separately for `normal` and `high_workload`.
- Report precision, recall, positive-class (`High`) F1, and confusion matrix. Positive-class F1 is the primary metric.
- Validation positive-class F1 selects production. Held-out records are never used for tuning.
- `artifacts/model_comparison.json` contains actual results after the workflow runs; do not invent metrics.

## CI and submission
GitHub Actions runs input-validation/API tests on push and pull request. Upload the complete repository to GitHub. For the report, add actual screenshots of: Prefect completion, data versions/features, MLflow runs and registered versions, passing GitHub Actions, and `/health` plus both `/predict` calls. `report.pdf` is an initial report; update its results/evidence section after execution.

**Educational limitation:** the dataset is synthetic. This is not a validated industrial safety system.
