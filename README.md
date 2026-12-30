# PredictOps AI

**End-to-end machine learning and MLOps portfolio project** · v0.1.0

[![PredictOps CI](https://github.com/PushpaSamunuru/PredictOps-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/PushpaSamunuru/PredictOps-AI/actions/workflows/ci.yml)

**Live demo:** [Dashboard](https://predictops-ai-hyiv.onrender.com) · [API documentation](https://predictops-ai-hyiv.onrender.com/docs) · [Health check](https://predictops-ai-hyiv.onrender.com/health)

Hosted on Render's free plan. The initial deploy was verified on December 30, 2026: dashboard, health, model metadata, prediction, outcome feedback, feature drift (5 alerts), and concept drift endpoints all returned HTTP 200. Cold starts are possible.

PredictOps AI estimates equipment failure risk from synthetic sensor telemetry, compares model candidates, records experiment results in MLflow, serves a versioned model through FastAPI, and monitors distribution shift and outcome-based performance.

> **Demonstration, not an industrial safety system.** All telemetry and failure outcomes are generated locally. The score is a model output, not a calibrated probability of real equipment failure. Neither the model nor the decision threshold is validated on real machines.

## Architecture

```mermaid
flowchart LR
    A[Synthetic sensor data] --> B[Stratified split]
    B --> C[Feature engineering + preprocessing]
    C --> D[4-fold CV / randomized search]
    D --> E[Select by CV average precision]
    D --> F[MLflow tracking]
    E --> G[Validation threshold tuning]
    G --> H[Held-out test]
    H --> I[Model + SHA-256 manifest]
    I --> J[FastAPI inference]
    J --> K[SQLite prediction events]
    L[Delayed labels] --> K
    K --> M[PSI + observed metrics]
    J --> N[Browser dashboard]
    M --> N
```

## Quick start (Python 3.12)

Extract this project, open a terminal in its directory, and create an isolated environment.

```bash
python -m venv .venv
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate
python -m pip install -r requirements-train.txt
python -m uvicorn predictops.server:app --host 127.0.0.1 --port 8000
```

- Dashboard: http://127.0.0.1:8000
- OpenAPI / Swagger: http://127.0.0.1:8000/docs
- Health: http://127.0.0.1:8000/health

The archive contains a trained model and its manifest, so you can start the server without retraining. The loader verifies the artifact checksum and scikit-learn version before serving.

## Retraining and experiment tracking

From the project root:

```bash
python -m predictops.train
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open the MLflow UI at http://127.0.0.1:5000. The training command creates the local SQLite tracking database and artifact storage. Each candidate logs the selected parameters, cross-validation/validation scores and all search trial results. A fifth, champion run logs held-out metrics, the model artifact and training manifest. A prior-only dummy baseline is also logged. To use a separately configured tracking service, set **MLFLOW_TRACKING_URI** before training. An explicit `--no-mlflow` flag disables tracking if needed.

The bundled `evidence/mlflow_runs.json` is an export of the actual five completed runs from the initial build. The SQLite experiment database is not bundled because its local artifact paths are workspace-specific; rerun training to create your own live, browsable MLflow experiment.

### Dataset and leakage controls

- Seven raw variables: temperature, vibration, pressure, RPM, load, accumulated operating hours and days since service.
- Four engineered features: thermal load, vibration under load, accumulated wear proxy and pressure deviation.
- Reproducible random generator with a stochastic, nonlinear simulated failure mechanism.
- 6,000 rows, split into 3,600 training, 1,200 validation and 1,200 test records.
- Fitting and hyperparameter optimization use training folds only. Shared scikit-learn pipelines avoid validation/test preprocessing leakage.
- Select the champion by four-fold CV mean average precision; tune the classification threshold to maximize validation F1; evaluate the selected model on the held-out test set.
- Three candidates, eight randomized hyperparameter configurations per candidate, 24 configurations total / 96 CV fits (excluding refits).
- A prior-only dummy sets the validation average-precision baseline.

### Initial verified results (seed 42)

| Candidate | CV average precision | Validation AP |
| --- | ---: | ---: |
| Logistic regression (selected) | 0.5873 | 0.6371 |
| Random forest | 0.5461 | 0.6015 |
| Histogram gradient boosting | 0.5526 | 0.5999 |

Validation baseline AP: **0.1217**.

| Held-out test metric | Result |
| --- | ---: |
| Average precision | 0.6114 |
| ROC-AUC | 0.8738 |
| F1 | 0.5455 |
| Precision | 0.5571 |
| Recall | 0.5342 |
| Accuracy | 0.8917 |
| Test positive prevalence | 0.1217 |

Threshold: 0.79. Because failures are uncommon in the simulator, accuracy alone is not an adequate evaluation. The chosen threshold trades missed simulated failures against unnecessary inspection suggestions; production thresholding would require domain-specific costs, calibration, validation and review.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Model readiness |
| GET | `/api/model` | Training and model metadata |
| POST | `/api/predict` | Validate one sensor reading and log its risk score |
| POST | `/api/predict/batch` | Score up to 250 readings |
| POST | `/api/feedback` | Attach a delayed binary outcome to a live prediction |
| GET | `/api/monitor?source=live&window=200` | Recent events, drift and labeled performance |
| POST | `/api/simulate` | Generate isolated labeled scenarios; nominal, feature drift or concept drift |

Example request body for `POST /api/predict` (also available in Swagger):

```json
{
  "temperature_c": 72,
  "vibration_mm_s": 3.4,
  "pressure_bar": 6.0,
  "rpm": 2200,
  "load_pct": 65,
  "operating_hours": 6500,
  "days_since_service": 75
}
```

The response includes a prediction ID, score, decision, threshold and artifact-derived model ID. Attach an observed outcome with `{"prediction_id":"ID_FROM_RESPONSE","failure":1}` at `/api/feedback`. Each prediction accepts feedback once.

## Monitoring

A SQLite event store saves model ID, inputs, scores, decisions, average per-item inference latency and optional outcomes. The last N events are filtered by model and scenario. Population stability index compares observed feature histograms with the reference training distribution. Demo alert thresholds: PSI 0.10 watch, 0.25 alert; 0.10 absolute decline in observed F1 or AP compared against the test reference flags possible performance degradation. These are project-defined heuristics—not validated universal alert thresholds.

- **Nominal:** feature distribution and target-generation mechanism are unchanged.
- **Feature drift:** shifts load, temperature, vibration and pressure distributions.
- **Concept drift:** leaves sensor distributions unchanged but alters the simulated relationship between features and failures.

Benchmark scenarios are isolated from live prediction data. PSI requires at least 30 readings, and classification performance requires at least 30 labels. Sample count and label coverage are displayed; ROC-AUC and AP are unavailable when labels contain only one class. Alerts require investigation, and this version does not automatically retrain or promote models.

## Tests and deployment

```bash
python -m unittest discover -s tests -v
```

The expanded test suite passed **28/28** tests. See `evidence/test_results.txt`, `evidence/monitor_examples.json`, and `evidence/mlflow_runs.json` for machine-generated evidence. JavaScript syntax was checked; a full browser interaction test could not be executed because the workspace's Chromium executable was missing.

Docker packaging is included:

```bash
docker build -t predictops-ai .
docker run --rm -p 8000:8000 predictops-ai
```

A Render Blueprint (`render.yaml`) and a GitHub Actions workflow are included for subsequent deployment and CI. GitHub Actions completed successfully; the application was deployed using Render's web service settings and the public API was smoke-tested. The separate Docker and Blueprint deployment paths have not been executed. The runtime installs only serving requirements; MLflow runs in the training environment. For public deployment, use generated data only, add authentication, rate limiting and persistent storage, and do not expose a training or MLflow control plane publicly. Public demo mode (`PREDICTOPS_PUBLIC_DEMO=1`) applies a shared limit of 60 POST requests per minute, a Content-Length guard and retention of the latest 8,000 recorded events. It remains unauthenticated and the local SQLite store is ephemeral on the free host. Use simulated readings only; public demo requests and aggregate monitoring share a single store. These lightweight limits are not production security controls.

## Project structure

```
predictops/
  data.py            synthetic data + feature engineering
  train.py           candidate search, selection, MLflow, model artifact
  monitor.py         event storage, PSI, performance metrics
  api.py             validated HTTP routes
  server.py          ASGI entry point
  static/index.html   model operations dashboard
artifacts/
  model.joblib        trained pipeline (trusted local artifact only)
  report.json         test metrics, feature reference, checksum and run IDs
evidence/
  mlflow_runs.json
  monitor_examples.json
  test_results.txt
tests/
  test_predictops.py
.github/workflows/
  ci.yml
Dockerfile
render.yaml
requirements.txt
requirements-train.txt
```

## Next milestones

- [x] Publish source repository and execute CI.
- [x] Deploy and verify the public demonstration on a free Render service.
- [ ] Add an authentic licensed maintenance dataset, temporal-split evaluation, probability calibration, and cost-sensitive threshold selection.
- [ ] Implement MLflow model registry promotion, monitored retraining with approval gates, rollback, and production-grade telemetry.
