# Heart Disease Risk Prediction — End-to-End MLOps Pipeline

**Course:** Machine Learning Operations (AIMLCZG523) — Assignment 01
**Student:** _<Your Name> (<Student ID>)_
**Repository:** _https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1_
**Demo video:** _<link to video>_

---

## 1. Project Overview

The goal is a classifier that predicts whether a patient has heart disease from 13 routine clinical measurements, delivered as a reproducible, tested, containerised and monitored API.
The solution follows a standard MLOps lifecycle:

1. **Data:** a scripted, idempotent download from UCI, deterministic cleaning, and a versioned cleaned CSV.
2. **Experimentation:** EDA notebooks, then three model families tuned with cross-validated grid search. Every run is tracked in MLflow.
3. **Packaging:** preprocessing and model are saved together as one sklearn `Pipeline` (joblib, plus MLflow model format in the registry), with pinned requirements.
4. **Automation:** a GitHub Actions pipeline runs lint → unit tests → training → Docker build and smoke test, and uploads artifacts.
5. **Serving:** a FastAPI service in a non-root Docker image, deployed on Kubernetes with a LoadBalancer Service, Ingress and HPA.
6. **Observability:** structured JSON request logs, Prometheus metrics and a provisioned Grafana dashboard.

![Architecture](architecture.png)

*Figure 1 – System architecture.*

### Technology stack

| Concern | Tooling |
|---|---|
| Language / data | Python 3.12, pandas, NumPy |
| Visualisation | Matplotlib, Seaborn |
| Modelling | scikit-learn (Pipeline, ColumnTransformer, GridSearchCV), XGBoost |
| Experiment tracking | MLflow (SQLite backend, model registry) |
| Serving | FastAPI, Uvicorn, Pydantic validation |
| Testing / quality | pytest, httpx TestClient, flake8 |
| CI/CD | GitHub Actions |
| Containers / orchestration | Docker (multi-stage), Kubernetes (Minikube / any managed cluster) |
| Monitoring | prometheus-client, Prometheus, Grafana |

---

## 2. Data Acquisition and Cleaning

- **Source:** UCI Machine Learning Repository, Heart Disease dataset, `processed.cleveland.data` (303 patients).
- **Acquisition:** `python scripts/download_data.py` downloads the file once (`--force` re-downloads), cleans it and writes `data/processed/heart_clean.csv`.

Cleaning steps (`heart_disease.data.clean`):

| Step | Detail |
|---|---|
| Missing markers | `?` is parsed as NaN. Only `ca` (4 rows, 1.3%) and `thal` (2 rows, 0.7%) have missing values. |
| Type coercion | All columns are converted to numeric; discrete codes become nullable integers. |
| Duplicates | Exact duplicate rows are dropped (none in the Cleveland file; the step guards future data). |
| Target | `num` (0–4) is binarised: 0 → *no disease* (164), 1–4 → *disease* (139). |
| Validity | Physiologically impossible values (`chol` ≤ 0, `trestbps` ≤ 0) are set to NaN so they get imputed. |

**Design decision:** imputation is not applied to the saved CSV.
It happens inside the model pipeline, so imputer statistics are learned from training folds only (no leakage), and the API can accept requests with `ca` or `thal` missing.

---

## 3. Exploratory Data Analysis

All figures are produced by `scripts/eda.py` and `notebooks/01_eda.ipynb`.

![Class balance](../reports/figures/02_class_balance.png)

*Figure 2 – Class balance: 54% no disease vs 46% disease. The data is balanced enough that no resampling is needed; all splits are stratified.*

![Missing values](../reports/figures/01_missing_values.png)

*Figure 3 – Missing values per column.*

![Numeric histograms](../reports/figures/03_numeric_histograms.png)

*Figure 4 – Numeric feature distributions by diagnosis.*

![Categorical](../reports/figures/04_categorical_counts.png)

*Figure 5 – Categorical features by diagnosis.*

![Correlation heatmap](../reports/figures/05_correlation_heatmap.png)

*Figure 6 – Correlation heatmap.*

![Target correlation](../reports/figures/06_target_correlation.png)

*Figure 7 – Feature correlation with the target.*

![Age vs thalach](../reports/figures/07_age_vs_thalach.png)

*Figure 8 – Maximum heart rate against age, with the 220 − age reference line.*

### Key findings

- **Strongest predictors:** `thal` (reversible defect), `ca` (number of vessels coloured), `exang`, `oldpeak` and `cp`, which are positively associated with disease, and `thalach` (maximum heart rate), which is negatively associated.
- **Chest pain type:** asymptomatic chest pain (`cp = 4`) has a 73% disease rate, versus 18–30% for the other types.
- **Heart-rate reserve:** diseased patients reach a lower fraction of their age-predicted maximum heart rate (Fig. 8). This motivated the engineered feature `hr_reserve_ratio`.
- **Weak predictors:** `chol` and `fbs` are weak on their own (|r| < 0.1).
- **Outliers:** a few extreme values (`chol` = 564, `oldpeak` = 6.2) are clinically plausible, so they are kept and handled by scaling and regularisation.
- **Nominal codes:** `cp`, `restecg`, `slope` and `thal` are category codes, not ordinal quantities, so they are one-hot encoded.

---

## 4. Feature Engineering and Model Development

### 4.1 Preprocessing pipeline (`heart_disease.features.build_preprocessor`)

| Stage | Columns | Transform |
|---|---|---|
| Feature engineering | — | `hr_reserve_ratio = thalach / (220 − age)`, `chol_age_ratio = chol / age` |
| Numeric | age, trestbps, chol, thalach, oldpeak, ca + 2 engineered | median imputation → `StandardScaler` |
| Binary | sex, fbs, exang | most-frequent imputation |
| Nominal | cp, restecg, slope, thal | most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")` |

The preprocessor and classifier form one sklearn `Pipeline`. As a result:

- cross-validation refits preprocessing within each fold;
- the exact same transformations run at inference time;
- unseen category codes do not crash the API.

### 4.2 Models and tuning

- **Split:** stratified 80/20 train/test split (242 / 61 rows).
- **Tuning:** `GridSearchCV` on the training set with 5-fold `StratifiedKFold`, optimising ROC-AUC.
- **Evaluation:** the best configuration is re-evaluated with `cross_validate` on five metrics, then scored once on the held-out test set.

| Model | Search space | Grid size | Best parameters |
|---|---|---|---|
| Logistic Regression | C ∈ {0.01, 0.1, 0.5, 1, 5}, penalty ∈ {l1, l2} | 10 | C = 0.5, l2 |
| Random Forest | n_estimators {200, 400}, max_depth {None, 4, 8}, min_samples_leaf {1, 3, 5}, max_features {sqrt, 0.5} | 36 | 400 trees, depth None, min_leaf 5, sqrt |
| XGBoost | n_estimators {100, 300}, max_depth {2, 3, 4}, learning_rate {0.03, 0.1}, subsample {0.8, 1.0} | 24 | 100 trees, depth 2, lr 0.03, subsample 0.8 |

### 4.3 Results

| Model | CV Accuracy | CV Precision | CV Recall | CV F1 | **CV ROC-AUC** | Test Accuracy | Test Precision | Test Recall | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.847 | 0.879 | 0.783 | 0.824 | **0.907 ± 0.020** | 0.869 | 0.813 | 0.929 | 0.867 | 0.960 |
| Random Forest | 0.810 | 0.825 | 0.756 | 0.783 | 0.895 ± 0.026 | 0.885 | 0.839 | 0.929 | 0.881 | 0.956 |
| XGBoost | 0.834 | 0.854 | 0.783 | 0.811 | 0.891 ± 0.018 | 0.902 | 0.867 | 0.929 | 0.897 | 0.955 |

![ROC LR](../reports/figures/model_roc_logistic_regression.png)

*Figure 9 – ROC curve, Logistic Regression (test set).*

![Confusion LR](../reports/figures/model_confusion_logistic_regression.png)

*Figure 10 – Confusion matrix, Logistic Regression (test set).*

![Importance LR](../reports/figures/model_importance_logistic_regression.png)

*Figure 11 – Largest absolute coefficients, Logistic Regression.*

### 4.4 Model selection

The production model is chosen by **mean cross-validated ROC-AUC**, not by test-set metrics.
With only 61 test rows, a difference of one patient moves accuracy by 1.6 points, so the test set is too noisy to rank models.

Logistic Regression wins on CV ROC-AUC. It also has:

- the highest CV precision and F1;
- coefficients that are directly interpretable, which matters in a clinical setting;
- negligible latency and memory footprint for serving.

The tree ensembles did not beat it, which suggests the signal in this small dataset is mostly additive.
For screening use, recall could be increased by lowering the 0.5 decision threshold; the API already returns the raw probability, so a client can apply its own threshold.

---

## 5. Experiment Tracking (MLflow)

- **Setup:** `heart_disease.train` logs to the MLflow experiment `heart-disease-classification` (SQLite backend at `mlflow.db`, artifacts under `mlruns/`). There is one run per model family.

What each run records:

| Category | Logged items |
|---|---|
| Parameters | best hyperparameters, CV folds, test size, train/test counts, grid size |
| Metrics | `cv_*_mean` / `cv_*_std` for 5 metrics, `test_*` for 5 metrics, `grid_best_roc_auc` |
| Artifacts | ROC curve, confusion matrix, feature-importance plot, classification report, full `cv_results.csv` |
| Model | sklearn flavour (skops-serialised) with input example, signature and bundled source code |
| Registry | the best model is registered as **`heart-disease-classifier`** (version 1) |
| Tags | `model_family`, `quick_mode` |

To browse the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

> 📸 *Insert screenshots:* `screenshots/mlflow_runs.png` (experiment run list with metrics), `screenshots/mlflow_run_detail.png` (parameters, metrics and artifacts of one run), `screenshots/mlflow_registry.png`.

---

## 6. Model Packaging and Reproducibility

- **Model artifact:** `models/model.joblib` holds the full Pipeline (feature engineering + ColumnTransformer + classifier). `models/model_meta.json` records the model name, MLflow run ID, timestamp, feature order, hyperparameters and the comparison table.
- **MLflow format:** the same model is also stored in MLflow model format, so it can be loaded with `mlflow.pyfunc.load_model("models:/heart-disease-classifier/1")`.
- **Dependencies:** `requirements.txt` (full dev and training environment) and `requirements-serve.txt` (minimal runtime used by Docker) pin exact versions. `pyproject.toml` makes the `heart_disease` package installable.
- **Determinism:** a fixed `random_state = 42` is used for the split, CV folds and all estimators.
- **Clean-setup check:** `pip install -r requirements.txt && pip install -e . && python scripts/download_data.py && python -m heart_disease.train && pytest` runs end-to-end in a fresh virtual environment. The CI pipeline repeats this on every push.

---

## 7. CI/CD Pipeline and Automated Testing

### 7.1 Unit tests (`tests/`, 25 tests)

| File | What it checks |
|---|---|
| `test_data.py` | `?` parsed as NaN, target binarisation, duplicate removal, impossible values become NaN, missing-value report, integrity of the processed dataset |
| `test_features.py` | engineered feature values, division-by-zero safety, no NaNs after preprocessing, robustness to unseen categories and missing values |
| `test_model.py` | the model beats an ROC-AUC threshold, output shape and value range from `predict_records`, quick end-to-end training run (MLflow to a temp DB, model and metadata saved), grid naming |
| `test_api.py` | `/health`, `/predict` response contract and request-id header, optional fields, 422 on invalid or missing input, batch endpoint, `/metrics` content, 503 when the model is missing |

### 7.2 GitHub Actions (`.github/workflows/ci-cd.yml`)

```
lint (flake8) ──► test (pytest + JUnit) ──► train (MLflow) ──► docker (build, run, smoke /predict) ──► deploy-k8s (kind cluster, verify /predict + Prometheus)
```

- Each job `needs` the previous one, and `set -o pipefail` is used, so a lint error or failing test stops the pipeline with a red status and full logs.
- **Artifacts per run:**
  - `test-results`: JUnit XML and the pytest log;
  - `model-artifacts`: the model, `mlflow.db`, `mlruns/` and the training log;
  - `docker-image`: the saved image tarball.
- **Container logs:** these are printed even when a step fails (`if: always()`).

> 📸 *Insert screenshots:* `screenshots/ci_pipeline_success.png` (workflow graph), `screenshots/ci_artifacts.png`, and optionally `screenshots/ci_failure.png` showing the pipeline failing on a deliberately broken test.

---

## 8. Model Containerisation

The `Dockerfile` is a multi-stage build:

- **Builder stage:** installs only `requirements-serve.txt` into a virtual environment.
- **Runtime stage:** `python:3.12-slim` plus `libgomp1` (needed by XGBoost) and the copied virtual environment, source code and model.

The image runs as non-root user `appuser` (UID 10001) and has a `HEALTHCHECK` on `/health`.
A `.dockerignore` keeps notebooks, data and MLflow runs out of the image.

```bash
docker build -t heart-disease-api:latest .
docker run -d -p 8000:8000 heart-disease-api:latest
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
{"prediction":0,"label":"no heart disease","probability_disease":0.2668,"confidence":0.7332}
```

The API validates input with Pydantic: types, clinical ranges and required fields, with `ca` and `thal` optional.
It returns the class, a readable label, the disease probability and the confidence (the probability of the predicted class).
Swagger UI is served at `/docs`.

> 📸 *Insert screenshots (taken from the GitHub Actions run, which builds and runs the container on a GitHub-hosted runner):* `screenshots/docker_build.png` ("Build image" step log), `screenshots/docker_run_predict.png` ("Docker proof" section of the run summary: `docker images`, `docker ps`, `/health`, `/predict`), `screenshots/swagger_ui.png` (local `uvicorn` at http://localhost:8000/docs).

---

## 9. Production Deployment (Kubernetes)

The manifests in `k8s/` are:

| Manifest | Purpose |
|---|---|
| `namespace.yaml` | isolated `heart-disease` namespace |
| `deployment.yaml` | 2 replicas; rolling update with `maxUnavailable: 0`; readiness and liveness probes on `/health`; CPU and memory requests and limits; non-root security context; Prometheus scrape annotations |
| `service.yaml` | `LoadBalancer` on port 80 → 8000 (external IP on EKS/GKE/AKS; `minikube tunnel` locally) |
| `ingress.yaml` | NGINX Ingress for host `heart.local` |
| `hpa.yaml` | autoscaling from 2 to 5 pods at 70% CPU |
| `monitoring.yaml` | Prometheus (Kubernetes pod discovery with RBAC) and Grafana |

Deployment steps (Minikube):

```bash
minikube start
minikube addons enable ingress
minikube addons enable metrics-server
docker build -t heart-disease-api:latest .
minikube image load heart-disease-api:latest
kubectl apply -f k8s/namespace.yaml
kubectl apply -f k8s/
kubectl -n heart-disease get pods,svc,ingress,hpa
minikube tunnel        # then: curl http://<EXTERNAL-IP>/predict ...
```

The same deployment runs automatically in CI: the `deploy-k8s` job creates a kind cluster on the GitHub runner, applies the manifests and verifies the endpoints. It can also run interactively in GitHub Codespaces with `./scripts/k8s_deploy.sh`.

> 📸 *Insert screenshots (from the `deploy-k8s` job):* `screenshots/k8s_resources.png` ("Cluster resources" step: deployment, pods, service, HPA), `screenshots/k8s_predict.png` ("Verify endpoints through the Service" step / run summary).

**Access instructions:** the API is not publicly hosted. Deployment is verified automatically in CI on a kind cluster. To reproduce locally, follow the Minikube steps above or use GitHub Codespaces with `./scripts/k8s_deploy.sh`.

---

## 10. Monitoring and Logging

- **Request logging:** HTTP middleware writes one JSON line per request with `request_id` (also returned in the `x-request-id` header), method, path, status, latency in ms and client IP. Each prediction is also logged with its inputs and output. In Kubernetes these logs are read with `kubectl logs -l app=heart-disease-api`, or collected by any log shipper.
- **Metrics (`/metrics`):**

  | Metric | Type | Purpose |
  |---|---|---|
  | `api_requests_total{method,path,status}` | counter | traffic and error rate |
  | `api_request_latency_seconds{path}` | histogram | p50/p95/p99 latency |
  | `model_predictions_total{label}` | counter | class mix of predictions (a simple concept-drift signal) |
  | `model_prediction_probability` | histogram | distribution of predicted probabilities (drift indicator) |
  | `model_loaded` | gauge | model availability |

- **Dashboard:** the Grafana dashboard `monitoring/grafana/dashboards/heart-disease-api.json` is auto-provisioned. Its panels show model status, total predictions, request rate, error %, requests by endpoint and status, latency percentiles, predictions by class and the probability distribution. Run `docker compose up` locally (or apply `k8s/monitoring.yaml`), then generate traffic with `python scripts/load_test.py -n 300`.

> 📸 *Insert screenshots:* `screenshots/grafana_dashboard.png`, `screenshots/prometheus_targets.png`, `screenshots/api_logs.png`.

---

## 11. Conclusions and Future Work

The pipeline turns the UCI dataset into a monitored prediction service.
Every step is scripted, tested and automated, and the tuned Logistic Regression reaches a cross-validated ROC-AUC of **0.91** (test ROC-AUC 0.96).

Possible extensions:

- decision-threshold optimisation for screening recall;
- probability calibration;
- data-drift detection (for example Evidently) comparing live feature distributions with training data;
- continuous deployment to a managed cluster on merge to `main`, with image tags taken from the Git SHA;
- DVC for data versioning;
- a canary or shadow rollout for new model versions pulled from the MLflow registry.

---

## Appendix A – Setup Instructions

See `README.md` for the full commands. In short:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py && python scripts/eda.py
python -m heart_disease.train && mlflow ui --backend-store-uri sqlite:///mlflow.db
flake8 src api scripts tests && pytest
uvicorn api.main:app --port 8000
docker compose up --build
```

## Appendix B – Repository Link

_https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1_
