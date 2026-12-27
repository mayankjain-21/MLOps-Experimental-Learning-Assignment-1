# Heart Disease Risk Prediction — End-to-End MLOps

This project predicts heart-disease risk from 13 clinical features in the UCI Heart Disease (Cleveland) dataset.
It covers the full model lifecycle: data acquisition, EDA, model training and tuning, MLflow tracking, reproducible packaging, CI/CD, Docker, Kubernetes, and monitoring.

| Item | Location |
|---|---|
| Final report | [docs/REPORT.md](docs/REPORT.md), plus `docs/MLOps_Assignment_Report.docx` and `.pdf` (built with `python scripts/build_report.py --pdf`) |
| Screenshot guide | [screenshots/README.md](screenshots/README.md) |
| Architecture diagram | [docs/architecture.png](docs/architecture.png) |
| Repository | `https://github.com/mayankjain-21/MLOps-Experimental-Learning-Assignment-1` |

![architecture](docs/architecture.png)

## Repository layout

```
├── api/main.py                 FastAPI service (/predict, /predict/batch, /health, /model, /metrics)
├── src/heart_disease/          Reusable Python package
│   ├── config.py               paths, feature groups, constants
│   ├── data.py                 download + cleaning
│   ├── features.py             feature engineering + sklearn preprocessing pipeline
│   ├── train.py                GridSearchCV tuning, CV evaluation, MLflow logging, model export
│   └── predict.py              inference helpers
├── scripts/
│   ├── download_data.py        fetch the UCI data and write data/processed/heart_clean.csv
│   ├── eda.py                  generate EDA figures in reports/figures/
│   ├── load_test.py            send traffic to the API (monitoring demo)
│   └── architecture_diagram.py
├── notebooks/                  01_eda, 02_model_training, 03_inference (executed)
├── data/processed/heart_clean.csv   cleaned dataset
├── models/                     model.joblib (full pipeline), model_meta.json, model_comparison.csv
├── tests/                      pytest unit tests (data, features, model, API)
├── .github/workflows/ci-cd.yml lint → test → train → docker build + smoke test
├── Dockerfile, docker-compose.yml
├── k8s/                        namespace, deployment, service (LoadBalancer), ingress, hpa, monitoring
├── monitoring/                 Prometheus config + Grafana provisioning and dashboard
├── reports/figures/            EDA and model evaluation plots
└── screenshots/                screenshots used in the report
```

## 1. Setup (from a clean machine)

Python 3.11 or newer is required.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

> **macOS only:** XGBoost needs the OpenMP runtime. Install it with `brew install libomp`.
> If XGBoost can't be loaded, training logs a warning and continues with LR and RF only.

## 2. Data and EDA

```bash
python scripts/download_data.py      # downloads from UCI, writes data/processed/heart_clean.csv
python scripts/eda.py                # writes figures to reports/figures/
jupyter notebook notebooks/01_eda.ipynb
```

## 3. Training and experiment tracking

```bash
python -m heart_disease.train        # full grid search (≈1 min); add --quick for a smoke run
mlflow ui --backend-store-uri sqlite:///mlflow.db    # open http://127.0.0.1:5000
```

Each model family gets its own MLflow run with:

- best hyperparameters
- 5-fold CV mean and standard deviation for accuracy, precision, recall, F1 and ROC-AUC
- held-out test metrics
- ROC curve, confusion matrix, feature-importance plot and classification report
- full CV grid results

The model is logged in MLflow format. The model with the best CV ROC-AUC is registered as `heart-disease-classifier` and exported to `models/model.joblib`.

## 4. Tests and lint

```bash
flake8 src api scripts tests
pytest -v
```

## 5. Serve locally

```bash
uvicorn api.main:app --port 8000          # Swagger UI at http://localhost:8000/docs
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
# {"prediction":0,"label":"no heart disease","probability_disease":0.2668,"confidence":0.7332}
```

## 6. Docker

```bash
docker build -t heart-disease-api:latest .
docker run -d -p 8000:8000 --name heart-api heart-disease-api:latest
curl localhost:8000/health
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d @sample_request.json
```

To run the API with Prometheus and Grafana:

```bash
docker compose up --build
```

- API: http://localhost:8000
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (login `admin`/`admin`; the dashboard is under *MLOps → Heart Disease API*)

Generate some traffic so the dashboard has data:

```bash
python scripts/load_test.py -n 300
```

## 7. Kubernetes (Minikube)

```bash
minikube start
minikube addons enable ingress
minikube addons enable metrics-server
docker build -t heart-disease-api:latest .
minikube image load heart-disease-api:latest
kubectl apply -f k8s/namespace.yaml
kubectl -n heart-disease create configmap grafana-dashboards --from-file=monitoring/grafana/dashboards/
kubectl apply -f k8s/
kubectl -n heart-disease get pods,svc,ingress,hpa
```

Access the API in one of these ways:

- **LoadBalancer:** run `minikube tunnel` in another terminal, then `curl http://<EXTERNAL-IP>/health`.
- **Ingress:** add `$(minikube ip) heart.local` to `/etc/hosts`, then `curl http://heart.local/predict ...`.
- **Quick option:** `minikube service heart-disease-api -n heart-disease --url`.

Monitoring in the cluster:

```bash
minikube service prometheus -n heart-disease
minikube service grafana -n heart-disease
```

Logs:

```bash
kubectl -n heart-disease logs -l app=heart-disease-api -f
```

**Public cloud (GKE/EKS/AKS):**

1. Push the image to a registry (GCR, ECR or ACR).
2. Set `image:` in `k8s/deployment.yaml` to the registry path.
3. Run `kubectl apply -f k8s/`. The `LoadBalancer` Service gets a public IP.

## 7b. No Docker or Kubernetes on your machine?

You can run everything in the cloud with GitHub.

**Option A: GitHub Codespaces (interactive, good for screenshots)**

1. On the repo page, click **Code → Codespaces → Create codespace**. The `.devcontainer/` config installs Python, Docker, kubectl and Minikube automatically.
2. In the Codespace terminal, run:

   ```bash
   python scripts/download_data.py
   python -m heart_disease.train
   mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000   # MLflow screenshots
   docker compose up --build -d          # Docker + Prometheus + Grafana screenshots
   python scripts/load_test.py -n 300
   docker compose down
   ./scripts/k8s_deploy.sh               # Minikube deployment + smoke test
   ```

3. Open forwarded ports in the **Ports** tab: 8000 (API, `/docs`), 5000 (MLflow), 9090 (Prometheus) and 3000 (Grafana, login `admin`/`admin`).

**Option B: GitHub Actions only (no interaction needed)**

On every push, the `deploy-k8s` job:

- creates a throwaway Kubernetes cluster (kind) on the GitHub runner;
- deploys the image with the manifests in `k8s/`;
- calls `/health` and `/predict` through the Service;
- confirms Prometheus is scraping the pods;
- prints the pod logs.

Screenshot the job logs as deployment proof.

## 8. CI/CD

[.github/workflows/ci-cd.yml](.github/workflows/ci-cd.yml) runs on every push and pull request:

1. **lint** — flake8 (the pipeline fails on any violation).
2. **test** — pytest with a JUnit report, uploaded as an artifact.
3. **train** — downloads the data, trains with MLflow and uploads `models/`, `mlflow.db`, `mlruns/` and the training log.
4. **docker** — builds the image, runs the container, smoke-tests `/predict`, prints the container logs and uploads the image tarball.
5. **deploy-k8s** — creates a kind Kubernetes cluster with MetalLB so the `LoadBalancer` Service gets a real external IP. It then:
   - deploys the API, Prometheus and Grafana;
   - calls `/health`, `/predict` and `/model` through the load-balancer IP;
   - sends test traffic and confirms Prometheus is scraping the pods;
   - uploads screenshots of Grafana, Prometheus and Swagger as the `monitoring-screenshots` artifact.

Each stage depends on the previous one, so a failure stops the pipeline with clear logs.

## API reference

| Method | Path | Description |
|---|---|---|
| GET | `/health` | Liveness and readiness check (reports whether the model is loaded) |
| GET | `/model` | Name, hyperparameters and training time of the served model |
| POST | `/predict` | One patient → `prediction`, `label`, `probability_disease`, `confidence` |
| POST | `/predict/batch` | `{"patients": [...]}` → list of predictions |
| GET | `/metrics` | Prometheus metrics: request count, latency histogram, predictions per class, probability histogram |

`ca` and `thal` are optional because the pipeline imputes them. Input values are range-checked, and invalid requests return HTTP 422.
