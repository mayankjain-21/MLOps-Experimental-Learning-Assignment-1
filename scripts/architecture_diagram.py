"""Render docs/architecture.png (system architecture diagram)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "docs" / "architecture.png"

BOXES = {
    "uci": (0.5, 6.2, "UCI Repository\n(raw Cleveland data)", "#ecf0f1"),
    "data": (3.2, 6.2, "download_data.py\nclean -> heart_clean.csv", "#d6eaf8"),
    "eda": (5.9, 6.2, "EDA\nnotebook / eda.py", "#d6eaf8"),
    "train": (3.2, 4.4, "train.py\nPipeline + GridSearchCV\nLR | RF | XGBoost", "#d5f5e3"),
    "mlflow": (0.5, 4.4, "MLflow\nparams, metrics, plots,\nmodel registry", "#fdebd0"),
    "model": (5.9, 4.4, "models/model.joblib\n(preprocess + clf)", "#d5f5e3"),
    "gh": (8.6, 6.2, "GitHub Actions\nlint -> test -> train\n-> docker build/smoke", "#e8daef"),
    "docker": (8.6, 4.4, "Docker image\nFastAPI + uvicorn", "#e8daef"),
    "k8s": (8.6, 2.4, "Kubernetes\nDeployment (2+ pods)\nService LB / Ingress / HPA", "#fadbd8"),
    "client": (11.3, 2.4, "Client\ncurl / Swagger UI\nPOST /predict", "#ecf0f1"),
    "prom": (5.9, 2.4, "Prometheus\nscrapes /metrics", "#fcf3cf"),
    "graf": (3.2, 2.4, "Grafana\ndashboard", "#fcf3cf"),
    "logs": (8.6, 0.6, "JSON request logs\n(kubectl logs)", "#fcf3cf"),
}
ARROWS = [("uci", "data"), ("data", "eda"), ("data", "train"), ("train", "mlflow"),
          ("train", "model"), ("model", "docker"), ("gh", "docker"), ("docker", "k8s"),
          ("client", "k8s"), ("k8s", "prom"), ("prom", "graf"), ("k8s", "logs")]
W, H = 2.3, 1.15


def edge_points(a, b):
    """Arrow endpoints on the facing edges of boxes a and b."""
    ax_, ay, *_ = BOXES[a]
    bx, by, *_ = BOXES[b]
    if abs(ay - by) < 0.01:  # same row
        if bx > ax_:
            return (ax_ + W, ay + H / 2), (bx, by + H / 2)
        return (ax_, ay + H / 2), (bx + W, by + H / 2)
    if abs(ax_ - bx) < 0.01:  # same column
        if by < ay:
            return (ax_ + W / 2, ay), (bx + W / 2, by + H)
        return (ax_ + W / 2, ay + H), (bx + W / 2, by)
    return (ax_ + W / 2, ay), (bx + W / 2, by + H)


def main():
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 7.8)
    ax.axis("off")
    for x, y, text, colour in BOXES.values():
        ax.add_patch(FancyBboxPatch((x, y), W, H, boxstyle="round,pad=0.05",
                                    fc=colour, ec="#34495e", lw=1.3))
        ax.text(x + W / 2, y + H / 2, text, ha="center", va="center", fontsize=9)
    for a, b in ARROWS:
        start, end = edge_points(a, b)
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14,
                                     color="#2c3e50", lw=1.2, shrinkA=3, shrinkB=3))
    for y, label in [(7.55, "Data & Experimentation"), (5.75, "Training & Packaging"),
                     (3.75, "Serving & Monitoring")]:
        ax.text(0.5, y, label, fontsize=11, weight="bold", color="#2c3e50")
    ax.set_title("Heart Disease MLOps - System Architecture", fontsize=14, weight="bold")
    OUT.parent.mkdir(exist_ok=True)
    fig.savefig(OUT, dpi=140, bbox_inches="tight")
    print("saved", OUT)


if __name__ == "__main__":
    main()
