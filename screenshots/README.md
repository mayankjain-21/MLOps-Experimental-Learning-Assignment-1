# Screenshot guide

Save each screenshot here with the **exact file name** shown, then rebuild the report:

```bash
python scripts/build_report.py --pdf
```

Each file automatically replaces its placeholder box in `docs/MLOps_Assignment_Report.docx` and the PDF.

On macOS, press **Cmd + Shift + 4** to capture a region of the screen.
Crop the shot to the relevant part, and keep the browser zoom at 100% or less so the text stays readable.

**Links used below:**

- **Actions (all runs):** https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1/actions
- **Green run:** the most recent **CI-CD** run on branch **main** with a green tick.
- **Failure run:** the run on branch **demo/ci-failure-check**.

## Local (on your laptop, no Docker needed)

Start the MLflow UI:

```bash
cd <project folder>
.venv/bin/mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

Then open http://127.0.0.1:5000.

| # | File name | Where | What must be visible |
|---|---|---|---|
| S1 | `s01_mlflow_runs.png` | MLflow → **Experiments** → `heart-disease-classification` | The run table with logistic_regression, random_forest and xgboost, and metric columns such as `cv_roc_auc_mean`, `test_accuracy` and `test_roc_auc`. Use the **Columns** button to add them if they're hidden. |
| S2 | `s02_mlflow_run_detail.png` | Click the **logistic_regression** run → **Overview** | The **Parameters** (C, penalty, cv_folds, …) and **Metrics** sections. If space allows, include the **Artifacts** tab with `plots/` and `model/`. |

## GitHub Actions (green run on `main`)

| # | File name | Where | What must be visible |
|---|---|---|---|
| S3 | `s03_ci_pipeline_success.png` | The green run → **Summary** (top of the page) | The job graph **lint → test → train → docker → deploy-k8s**, all green, with the run status and duration. |
| S4 | `s04_ci_tests_artifacts.png` | Same run → left sidebar **Unit tests (pytest)** → expand the **Run tests** step | The test names with PASSED and the final line **`25 passed`**. Optionally add the **Artifacts** list from the bottom of the Summary page as a second crop. |
| S6 | `s06_docker_run_predict.png` | Same run → **Summary** → scroll to **"Docker build & run verification"** | The `docker images` and `docker ps` output (container Up), the `GET /health` response, and the `POST /predict` JSON with prediction and confidence. |
| S7 | `s07_k8s_resources.png` | Same run → job **Deploy to Kubernetes (kind) & verify** → expand **Cluster resources** | `deployment.apps/heart-disease-api 2/2`, two pods **Running**, and `service/heart-disease-api` of **TYPE LoadBalancer** with an **EXTERNAL-IP**; the HPA too. |
| S8 | `s08_k8s_lb_predict.png` | Same job → expand **Verify endpoints through the LoadBalancer** | The `GET http://<EXTERNAL-IP>/health`, `POST …/predict` and `GET …/model` responses. |
| S11 | `s11_api_logs.png` | Same job → expand **API pod logs** | The JSON log lines with `request_id`, `path`, `status` and `latency_ms`, plus the `"msg": "prediction"` lines. |

## GitHub Actions artifact (images already captured by CI)

On the green run's **Summary** page, scroll to **Artifacts** and download **monitoring-screenshots**. Unzip it, then copy and rename:

| # | File name | Copy from the artifact | What it shows |
|---|---|---|---|
| S9 | `s09_grafana_dashboard.png` | `grafana_dashboard.png` | The Grafana dashboard: request rate, latency, predictions by class, probability distribution |
| S10 | `s10_prometheus_targets.png` | `prometheus_targets.png` (or `prometheus_query.png`) | Prometheus scraping both API pods (state **UP**) |
| (optional) | — | `swagger_ui.png` | The Swagger UI of the deployed API, if you want an extra image |

## GitHub Actions (failure demo run)

| # | File name | Where | What must be visible |
|---|---|---|---|
| S5 | `s05_ci_failure.png` | Actions → filter by branch **demo/ci-failure-check** → open the red run | The job graph with lint green, **Unit tests red**, and train, docker and deploy-k8s **skipped**. Then click the failed job and expand **Run tests** to show the `AssertionError` / `1 failed, 24 passed` line. Put both crops in one image if possible. |

## Video (≈ 3–5 minutes)

Suggested walkthrough:

1. Repo structure and README.
2. EDA notebook.
3. `python -m heart_disease.train` and the MLflow UI.
4. The Actions run graph and each job's key step.
5. The Docker and Kubernetes summaries.
6. The Grafana screenshot.
7. The failure-demo run.
