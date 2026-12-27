# Heart Disease Risk Prediction — End-to-End MLOps Pipeline

**Course:** Machine Learning Operations (AIMLCZG523) — Assignment 01
**Student:** Mayank Jain
**Student ID / Email:** 2025aa05863@wilp.bits-pilani.ac.in
**Repository:** https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1
**CI/CD runs:** https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1/actions
**Demo video:** _<add video link>_

---

## 1. Project Overview

**Problem.** Predict whether a patient has heart disease from 13 routine clinical measurements, and serve the model as a reproducible, tested, containerised and monitored API.

**Approach.** The project follows a standard MLOps lifecycle:

| Stage | Implementation |
|---|---|
| Data | Scripted download from UCI, deterministic cleaning, cleaned CSV committed to the repo |
| Experimentation | EDA notebook; Logistic Regression, Random Forest and XGBoost tuned with GridSearchCV + 5-fold CV |
| Tracking | MLflow: parameters, metrics, plots, models and a model registry |
| Packaging | One sklearn `Pipeline` (preprocessing + model) saved with joblib and in MLflow format; pinned requirements |
| CI/CD | GitHub Actions: lint → unit tests → training → Docker build/run → Kubernetes deploy + verification |
| Serving | FastAPI in a non-root Docker image; Kubernetes Deployment, LoadBalancer Service, Ingress, HPA |
| Monitoring | JSON request logs, Prometheus metrics, provisioned Grafana dashboard |

![Architecture](architecture.png)

*Figure 1 – System architecture.*

**Tech stack:**

- **Language and data:** Python 3.12, pandas, NumPy
- **Visualisation:** Matplotlib, Seaborn
- **Modelling:** scikit-learn, XGBoost
- **Experiment tracking:** MLflow
- **Serving:** FastAPI, Uvicorn, Pydantic
- **Testing and linting:** pytest, flake8
- **CI/CD:** GitHub Actions
- **Containers and orchestration:** Docker, Kubernetes (kind with MetalLB in CI; Minikube locally)
- **Monitoring:** Prometheus, Grafana

---

## 2. Data Acquisition and Cleaning

- **Source:** UCI Machine Learning Repository, Heart Disease, `processed.cleveland.data` (303 patients, 13 features and a target).
- **Download script:** `python scripts/download_data.py` downloads the raw file (add `--force` to re-download), cleans it and writes `data/processed/heart_clean.csv`.

| Cleaning step | Detail |
|---|---|
| Missing markers | `?` is parsed as NaN. Only `ca` (4 rows, 1.3%) and `thal` (2 rows, 0.7%) are missing. |
| Types | All columns are coerced to numeric; discrete codes become nullable integers. |
| Duplicates | Exact duplicate rows are removed (a guard; the Cleveland file has none). |
| Target | `num` 0 → 0 (no disease, 164 rows); `num` 1–4 → 1 (disease, 139 rows). |
| Validity | `chol` ≤ 0 or `trestbps` ≤ 0 are set to NaN so they get imputed. |

**Design choice:** imputation happens inside the model pipeline, not in the saved CSV.
The imputers are therefore fitted on training folds only (no leakage), and the API accepts requests with `ca` or `thal` missing.

---

## 3. Exploratory Data Analysis

The analysis is in `notebooks/01_eda.ipynb`; `scripts/eda.py` writes the figures to `reports/figures/`.

![Class balance](../reports/figures/02_class_balance.png) ![Missing values](../reports/figures/01_missing_values.png)

*Figure 2 – Class balance (left) and missing values per column (right).*

![Numeric histograms](../reports/figures/03_numeric_histograms.png)

*Figure 3 – Distributions of the numeric features, split by diagnosis.*

![Correlation heatmap](../reports/figures/05_correlation_heatmap.png) ![Age vs thalach](../reports/figures/07_age_vs_thalach.png)

*Figure 4 – Correlation heatmap (left) and maximum heart rate vs age, with the 220 − age line (right).*

**Findings:**

- **Class balance:** classes are close to balanced (54% / 46%), so no resampling is needed; all splits are stratified.
- **Strongest correlations with the target:**
  - positive: `thal` (0.53), `ca` (0.46), `exang` (0.43), `oldpeak` (0.43), `cp` (0.41);
  - negative: `thalach` (−0.42).
- **Chest pain:** asymptomatic chest pain (`cp = 4`) has a 73% disease rate, versus 18–30% for the other types.
- **Heart-rate reserve:** patients with disease reach a lower share of their age-predicted maximum heart rate. This motivated the engineered feature `hr_reserve_ratio`.
- **Weak features:** `chol` (0.09) and `fbs` (0.03) are weak on their own.
- **Outliers:** values such as `chol` = 564 and `oldpeak` = 6.2 are clinically plausible, so they are kept.
- **Nominal codes:** `cp`, `restecg`, `slope` and `thal` are category codes, so they are one-hot encoded rather than treated as ordinal.

---

## 4. Feature Engineering and Model Development

**Preprocessing pipeline** (`src/heart_disease/features.py`):

| Stage | Columns | Transform |
|---|---|---|
| Engineered features | — | `hr_reserve_ratio = thalach / (220 − age)`, `chol_age_ratio = chol / age` |
| Numeric | age, trestbps, chol, thalach, oldpeak, ca, plus the 2 engineered | median imputation → `StandardScaler` |
| Binary | sex, fbs, exang | most-frequent imputation |
| Nominal | cp, restecg, slope, thal | most-frequent imputation → `OneHotEncoder(handle_unknown="ignore")` |

**Tuning and evaluation:**

- **Split:** stratified 80/20 train/test (242 / 61 rows).
- **Tuning:** `GridSearchCV` with 5-fold `StratifiedKFold`, scored on ROC-AUC.
- **Evaluation:** the best configuration is re-scored with `cross_validate` on five metrics, then evaluated once on the test set.

| Model | Search space (grid size) | Best parameters |
|---|---|---|
| Logistic Regression | C {0.01, 0.1, 0.5, 1, 5} × penalty {l1, l2} (10) | C = 0.5, l2 |
| Random Forest | trees {200, 400} × depth {None, 4, 8} × min_leaf {1, 3, 5} × max_features {sqrt, 0.5} (36) | 400, None, 5, sqrt |
| XGBoost | trees {100, 300} × depth {2, 3, 4} × learning rate {0.03, 0.1} × subsample {0.8, 1} (24) | 100, 2, 0.03, 0.8 |

| Model | CV Acc | CV Prec | CV Rec | CV F1 | **CV ROC-AUC** | Test Acc | Test Prec | Test Rec | Test F1 | Test ROC-AUC |
|---|---|---|---|---|---|---|---|---|---|---|
| **Logistic Regression** | 0.847 | 0.879 | 0.783 | 0.824 | **0.907 ± 0.020** | 0.869 | 0.813 | 0.929 | 0.867 | 0.960 |
| Random Forest | 0.810 | 0.825 | 0.756 | 0.783 | 0.895 ± 0.026 | 0.885 | 0.839 | 0.929 | 0.881 | 0.956 |
| XGBoost | 0.834 | 0.854 | 0.783 | 0.811 | 0.891 ± 0.018 | 0.902 | 0.867 | 0.929 | 0.897 | 0.955 |

![ROC LR](../reports/figures/model_roc_logistic_regression.png) ![Confusion LR](../reports/figures/model_confusion_logistic_regression.png)

*Figure 5 – Logistic Regression on the test set: ROC curve (left) and confusion matrix (right).*

**Model selection:** the production model is chosen by mean cross-validated ROC-AUC, not by test metrics.
With only 61 test rows, a single patient changes accuracy by 1.6 points, so the test set cannot rank the models reliably.

Logistic Regression is selected because it has:

- the best CV ROC-AUC, precision and F1;
- a low CV standard deviation;
- interpretable coefficients;
- negligible serving cost.

The API returns the raw probability, so a screening setting can lower the 0.5 threshold to raise recall.

---

## 5. Experiment Tracking (MLflow)

Each run of `python -m heart_disease.train` creates one MLflow run per model family in the experiment `heart-disease-classification` (SQLite backend `mlflow.db`).

| Category | Logged items |
|---|---|
| Parameters | best hyperparameters, CV folds, test size, train/test row counts, grid size |
| Metrics | CV mean and std for accuracy, precision, recall, F1 and ROC-AUC; the same five metrics on the test set; `grid_best_roc_auc` |
| Artifacts | ROC curve, confusion matrix, feature-importance plot, classification report, `cv_results.csv` |
| Model | sklearn flavour with signature and input example; the best model is registered as **`heart-disease-classifier`** |

To browse the runs: `mlflow ui --backend-store-uri sqlite:///mlflow.db`, then open http://127.0.0.1:5000.

> 📸 **S1 – MLflow experiment: all runs compared** | file: screenshots/s01_mlflow_runs.png | show: MLflow UI → Experiments → heart-disease-classification, table view with the 3 runs and the metric columns cv_roc_auc_mean, test_accuracy and test_roc_auc visible

> 📸 **S2 – MLflow run detail: parameters, metrics and artifacts** | file: screenshots/s02_mlflow_run_detail.png | show: click the logistic_regression run → Overview tab with the Parameters (C, penalty, cv_folds …) and Metrics sections; if space allows, also the Artifacts tab showing plots/ and model/

---

## 6. Model Packaging and Reproducibility

- **Model artifact:** `models/model.joblib` holds the full pipeline (feature engineering, preprocessing and classifier), so inference applies exactly the training transformations.
- **Metadata:** `models/model_meta.json` records the model name, MLflow run ID, timestamp, feature order, hyperparameters and the model-comparison table.
- **MLflow format:** the same model is stored in MLflow format and registered, so it can be loaded with `mlflow.pyfunc.load_model("models:/heart-disease-classifier/<version>")`.
- **Environment:**
  - `requirements.txt` pins the full development environment;
  - `requirements-serve.txt` is the minimal runtime used in Docker;
  - `pyproject.toml` makes `heart_disease` an installable package.
- **Determinism:** `random_state = 42` is used for the split, the CV folds and every estimator.
- **Clean-setup proof:** each CI run starts from a fresh Ubuntu runner, installs `requirements.txt`, downloads the data, trains, tests and builds the image.

---

## 7. CI/CD Pipeline and Automated Testing

**Unit tests** (`tests/`, 25 pytest tests):

| File | Checks |
|---|---|
| `test_data.py` | `?` → NaN, target binarisation, duplicate removal, impossible values → NaN, integrity of the processed dataset |
| `test_features.py` | engineered feature values, division by zero, no NaNs after preprocessing, unseen categories handled |
| `test_model.py` | ROC-AUC above a threshold, prediction output contract, a quick end-to-end training run with MLflow |
| `test_api.py` | `/health`, `/predict` schema, optional fields, 422 on invalid input, batch endpoint, `/metrics`, 503 when no model is loaded |

**Pipeline** (`.github/workflows/ci-cd.yml`), triggered on every push and pull request:

```
lint ──► test ──► train ──► docker ──► deploy-k8s
```

| Job | What it does | Artifacts |
|---|---|---|
| lint | flake8 on src, api, scripts and tests | — |
| test | pytest with a JUnit report | `test-results` |
| train | download data → train 3 models with MLflow | `model-artifacts` (model, mlflow.db, mlruns, log) |
| docker | build image → run container → smoke-test `/predict` → print container logs | `docker-image` |
| deploy-k8s | kind + MetalLB → deploy → test via the LoadBalancer IP → load test → Prometheus check → screenshots | `k8s-verification`, `monitoring-screenshots` |

**About the CI screenshots:** S3 and the job graph in S5 are captures of the public GitHub Actions pages.
GitHub shows step logs only to signed-in users, so S4–S8 and S11 reproduce the step output of the same runs, taken unedited from the GitHub API (`gh run view --log`).
The run link is printed at the top of each image, so every value can be checked against the live run.

**Failure handling:**

- Every job `needs` the previous one, and output is piped with `set -o pipefail`.
- A lint error or a failing test therefore turns the run red, skips all later jobs, and shows the exact error in the log (screenshot S5).

> 📸 **S3 – Successful pipeline run** | file: screenshots/s03_ci_pipeline_success.png | show: GitHub → Actions → latest CI-CD run on main → Summary page with the job graph (lint → test → train → docker → deploy-k8s, all green) and the total duration

> 📸 **S4 – Unit tests and artifacts** | file: screenshots/s04_ci_tests_artifacts.png | show: the same run → "Unit tests (pytest)" job → expand the "Run tests" step so the "25 passed" line is visible (optionally add the Artifacts list from the bottom of the Summary page)

> 📸 **S5 – Pipeline stops on a failing test** | file: screenshots/s05_ci_failure.png | show: Actions → the failed run on branch demo/ci-failure-check → graph with lint green, test red and the remaining jobs skipped, plus the "Run tests" step showing the AssertionError

---

## 8. Model Containerisation

**`Dockerfile`:**

- **Builder stage:** a multi-stage build; the first stage installs only `requirements-serve.txt` into a virtual environment.
- **Runtime stage:** `python:3.12-slim` with `libgomp1` (needed by XGBoost), plus the source code and the model.
- **Security:** the container runs as a non-root user (UID 10001).
- **Health:** a `HEALTHCHECK` calls `/health`.

**API endpoints** (FastAPI, `api/main.py`):

- `POST /predict` takes JSON patient data. Pydantic validates types, clinical ranges and required fields; `ca` and `thal` are optional.
  It returns `prediction`, `label`, `probability_disease` and `confidence` (the probability of the predicted class).
- `POST /predict/batch`, `GET /health`, `GET /model` and `GET /metrics` are also exposed; Swagger UI is at `/docs` (CI captures it as `swagger_ui.png`).

```
docker build -t heart-disease-api:latest .
docker run -d -p 8000:8000 heart-disease-api:latest
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
{"prediction":0,"label":"no heart disease","probability_disease":0.2668,"confidence":0.7332}
```

**Where the container was tested:** company policy blocks Docker on my laptop.
The image is therefore built and run on a GitHub-hosted runner in the `docker` job, with the same commands and the same sample input.

> 📸 **S6 – Container running and /predict response** | file: screenshots/s06_docker_run_predict.png | show: the run's Summary page → the "Docker build & run verification" section (docker images, docker ps, /health and /predict output)

---

## 9. Production Deployment (Kubernetes)

**Manifests** (`k8s/`):

| File | Contents |
|---|---|
| `deployment.yaml` | 2 replicas; rolling update with `maxUnavailable: 0`; readiness and liveness probes on `/health`; resource requests and limits; non-root security context; Prometheus scrape annotations |
| `service.yaml` | **LoadBalancer** Service, port 80 → 8000 |
| `ingress.yaml` | NGINX Ingress for host `heart.local` |
| `hpa.yaml` | autoscaling from 2 to 5 pods at 70% CPU |
| `monitoring.yaml` | Prometheus (Kubernetes pod discovery, RBAC) and Grafana (provisioned datasource and dashboard) |

**Deployment in CI:**

- **Cluster:** the `deploy-k8s` job creates a kind cluster on the GitHub runner and installs MetalLB, so the LoadBalancer Service gets a real external IP, as it would on EKS, GKE or AKS.
- **Rollout:** the job applies the manifests and waits for the rollouts to finish.
- **Verification:** it calls `/health`, `/predict` and `/model` through that external IP.
- **Locally:** the same deployment runs on Minikube with `./scripts/k8s_deploy.sh`, for example in GitHub Codespaces; see the README.

**Access instructions:** the API is not hosted publicly. Every CI run deploys it and verifies it end-to-end.
To run it yourself, follow README §5–7: run locally with uvicorn, use Docker, or deploy to Minikube.

> 📸 **S7 – Kubernetes resources** | file: screenshots/s07_k8s_resources.png | show: "Deploy to Kubernetes (kind) & verify" job → "Cluster resources" step: deployment 2/2, two pods Running, the heart-disease-api service of TYPE LoadBalancer with an EXTERNAL-IP, and the HPA

> 📸 **S8 – Endpoints verified through the LoadBalancer** | file: screenshots/s08_k8s_lb_predict.png | show: the same job → "Verify endpoints through the LoadBalancer" step with the /health, /predict and /model responses from http://<EXTERNAL-IP>


---

## 10. Monitoring and Logging

**Request logging:** an HTTP middleware writes one JSON log line per request with:

- `request_id` (also returned in the `x-request-id` header);
- method, path and status;
- latency in milliseconds;
- client IP.

Each prediction is also logged with its input and output. In Kubernetes these logs are read with `kubectl logs -l app=heart-disease-api`.

**Prometheus metrics (`/metrics`):**

| Metric | Type | Used for |
|---|---|---|
| `api_requests_total{method,path,status}` | counter | traffic and error rate |
| `api_request_latency_seconds{path}` | histogram | p50 / p95 / p99 latency |
| `model_predictions_total{label}` | counter | class mix of predictions (drift signal) |
| `model_prediction_probability` | histogram | distribution of predicted probabilities (drift signal) |
| `model_loaded` | gauge | model availability |

**Collection and dashboard:**

- Prometheus finds the API pods through their annotations.
- The Grafana dashboard `monitoring/grafana/dashboards/heart-disease-api.json` is provisioned automatically, both in Kubernetes and in `docker compose`. Its panels show:
  - model status and total predictions;
  - request rate and error percentage;
  - requests by endpoint and status, and latency percentiles;
  - predictions by class and the probability distribution.
- In CI, `scripts/load_test.py` sends about 1,500 requests (5% deliberately invalid) through the LoadBalancer before the screenshots are taken.

> 📸 **S9 – Grafana dashboard** | file: screenshots/s09_grafana_dashboard.png | show: grafana_dashboard.png from the run's "monitoring-screenshots" artifact (request rate, latency, predictions by class)

> 📸 **S10 – Prometheus scraping the API pods** | file: screenshots/s10_prometheus_targets.png | show: prometheus_targets.png from the "monitoring-screenshots" artifact (both API pods UP), or prometheus_query.png

> 📸 **S11 – Structured API request logs** | file: screenshots/s11_api_logs.png | show: "Deploy to Kubernetes (kind) & verify" job → "API pod logs" step with the JSON lines (request_id, path, status, latency_ms) and the prediction logs

---

## 11. Conclusions and Future Work

**Summary:** every stage, from raw UCI data to a load-balanced, monitored Kubernetes deployment, is scripted, tested and automated.
The tuned Logistic Regression reaches a cross-validated ROC-AUC of **0.91** and a test ROC-AUC of 0.96.

**Possible extensions:**

- decision-threshold tuning for screening recall, plus probability calibration;
- data-drift detection (for example Evidently) against the training distribution;
- continuous deployment to a managed cluster, with image tags taken from the Git SHA;
- DVC for data versioning;
- canary or shadow rollouts for new model versions pulled from the MLflow registry.

---

## Appendix A – Setup Instructions

```
git clone https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1.git
cd MLOps-Experimental-Learning-Assignment-1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
python scripts/download_data.py && python scripts/eda.py
python -m heart_disease.train
mlflow ui --backend-store-uri sqlite:///mlflow.db
flake8 src api scripts tests && pytest
uvicorn api.main:app --port 8000          # http://localhost:8000/docs
docker compose up --build                 # API + Prometheus + Grafana
./scripts/k8s_deploy.sh                   # Minikube deployment
```
