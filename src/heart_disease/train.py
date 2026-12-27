"""Model training, tuning, evaluation and MLflow experiment tracking.

Usage:
    python -m heart_disease.train [--quick]
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt  # noqa: E402
import mlflow  # noqa: E402
import mlflow.sklearn  # noqa: E402
import numpy as np  # noqa: E402
import skops.io as sio  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (  # noqa: E402
    GridSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline  # noqa: E402

from heart_disease import config  # noqa: E402
from heart_disease.data import load_clean, prepare_dataset  # noqa: E402
from heart_disease.features import build_preprocessor, split_xy  # noqa: E402

logger = logging.getLogger(__name__)

try:  # XGBoost needs the OpenMP runtime (macOS: `brew install libomp`)
    from xgboost import XGBClassifier
except Exception as _exc:  # pragma: no cover - environment dependent
    XGBClassifier = None
    logger.warning("XGBoost unavailable, skipping it: %s",
                   next((ln.strip() for ln in str(_exc).splitlines() if ln.strip()), _exc))

CV_SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def candidate_models(quick: bool = False) -> dict[str, tuple[object, dict]]:
    """Estimators and their hyper-parameter grids (prefixed for the pipeline)."""
    rs = config.RANDOM_STATE
    models = {
        "logistic_regression": (
            LogisticRegression(max_iter=5000, solver="liblinear", random_state=rs),
            {"clf__C": [0.01, 0.1, 0.5, 1.0, 5.0], "clf__penalty": ["l1", "l2"]},
        ),
        "random_forest": (
            RandomForestClassifier(random_state=rs, n_jobs=-1),
            {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [None, 4, 8],
                "clf__min_samples_leaf": [1, 3, 5],
                "clf__max_features": ["sqrt", 0.5],
            },
        ),
    }
    if XGBClassifier is not None:
        models["xgboost"] = (
            XGBClassifier(random_state=rs, eval_metric="logloss", n_jobs=2),
            {
                "clf__n_estimators": [100, 300],
                "clf__max_depth": [2, 3, 4],
                "clf__learning_rate": [0.03, 0.1],
                "clf__subsample": [0.8, 1.0],
            },
        )
    if quick:  # tiny grids for CI smoke-training
        models = {
            name: (est, {k: v[:1] for k, v in grid.items()})
            for name, (est, grid) in models.items()
        }
    return models


def build_pipeline(estimator) -> Pipeline:
    return Pipeline([("preprocess", build_preprocessor()), ("clf", estimator)])


def evaluate(model, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
    }


def _save_plots(model, X_test, y_test, name: str, out_dir: Path) -> list[Path]:
    paths = []
    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax, name=name)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_title(f"ROC curve - {name}")
    p = out_dir / f"roc_{name}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, ax=ax, cmap="Blues",
        display_labels=["No disease", "Disease"], colorbar=False,
    )
    ax.set_title(f"Confusion matrix - {name}")
    p = out_dir / f"confusion_{name}.png"
    fig.tight_layout()
    fig.savefig(p, dpi=120)
    plt.close(fig)
    paths.append(p)

    clf = model.named_steps["clf"]
    importances = getattr(clf, "feature_importances_", None)
    if importances is None and hasattr(clf, "coef_"):
        importances = np.abs(clf.coef_[0])
    if importances is not None:
        names = model.named_steps["preprocess"].named_steps["columns"].get_feature_names_out()
        s = pd.Series(importances, index=names).sort_values().tail(15)
        fig, ax = plt.subplots(figsize=(6, 5))
        s.plot.barh(ax=ax, color="#c0392b")
        ax.set_title(f"Top features - {name}")
        p = out_dir / f"importance_{name}.png"
        fig.tight_layout()
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def train(quick: bool = False, tracking_uri: str | None = None) -> dict:
    """Train and tune all candidates, log to MLflow, persist the best model."""
    tracking_uri = tracking_uri or os.getenv(
        "MLFLOW_TRACKING_URI", f"sqlite:///{config.PROJECT_ROOT / 'mlflow.db'}"
    )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(config.MLFLOW_EXPERIMENT)

    df = load_clean() if config.CLEAN_FILE.exists() else prepare_dataset()
    X, y = split_xy(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)

    results: dict[str, dict] = {}
    for name, (estimator, grid) in candidate_models(quick).items():
        logger.info("Tuning %s over %d combinations", name,
                    int(np.prod([len(v) for v in grid.values()])))
        with mlflow.start_run(run_name=name) as run:
            search = GridSearchCV(
                build_pipeline(estimator), grid, scoring="roc_auc", cv=cv,
                n_jobs=-1, refit=True,
            )
            search.fit(X_train, y_train)
            best = search.best_estimator_

            cv_scores = cross_validate(best, X_train, y_train, cv=cv, scoring=CV_SCORING)
            cv_metrics = {f"cv_{m}_mean": float(np.mean(cv_scores[f"test_{m}"]))
                          for m in CV_SCORING}
            cv_metrics.update({f"cv_{m}_std": float(np.std(cv_scores[f"test_{m}"]))
                               for m in CV_SCORING})
            test_metrics = {f"test_{k}": float(v)
                            for k, v in evaluate(best, X_test, y_test).items()}

            mlflow.set_tags({"model_family": name, "quick_mode": str(quick)})
            mlflow.log_params({k.replace("clf__", ""): v
                               for k, v in search.best_params_.items()})
            mlflow.log_params({"cv_folds": 5, "test_size": config.TEST_SIZE,
                               "n_train": len(X_train), "n_test": len(X_test),
                               "grid_size": len(search.cv_results_["params"])})
            mlflow.log_metrics({**cv_metrics, **test_metrics,
                                "grid_best_roc_auc": float(search.best_score_)})

            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                for p in _save_plots(best, X_test, y_test, name, tmp):
                    mlflow.log_artifact(str(p), artifact_path="plots")
                report = classification_report(y_test, best.predict(X_test))
                (tmp / "classification_report.txt").write_text(report)
                pd.DataFrame(search.cv_results_).to_csv(tmp / "cv_results.csv", index=False)
                mlflow.log_artifact(str(tmp / "classification_report.txt"))
                mlflow.log_artifact(str(tmp / "cv_results.csv"))

            # Our own pipeline: trust the types skops flags (custom feature fn etc.)
            trusted = sio.get_untrusted_types(data=sio.dumps(best))
            model_info = mlflow.sklearn.log_model(
                best, name="model", input_example=X_train.head(3),
                skops_trusted_types=trusted,
                code_paths=[str(Path(__file__).resolve().parent)],
            )
            results[name] = {"model": best, "run_id": run.info.run_id,
                             "model_uri": model_info.model_uri,
                             "params": search.best_params_,
                             **cv_metrics, **test_metrics}
            logger.info("%s: cv_roc_auc=%.4f test_roc_auc=%.4f", name,
                        cv_metrics["cv_roc_auc_mean"], test_metrics["test_roc_auc"])

    # Select on cross-validated ROC-AUC (not the test set) to avoid optimistic bias.
    best_name = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    best = results[best_name]
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best["model"], config.MODEL_FILE)

    summary = {
        "best_model": best_name,
        "run_id": best["run_id"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "features": config.RAW_FEATURES,
        "params": {k: (v if isinstance(v, (int, float, str)) or v is None else str(v))
                   for k, v in best["params"].items()},
        "comparison": {
            n: {k: round(v, 4) for k, v in r.items() if k.startswith(("cv_", "test_"))}
            for n, r in results.items()
        },
    }
    config.MODEL_META_FILE.write_text(json.dumps(summary, indent=2))
    pd.DataFrame(summary["comparison"]).T.to_csv(config.MODELS_DIR / "model_comparison.csv")

    try:
        mlflow.register_model(best["model_uri"], "heart-disease-classifier")
    except Exception as exc:  # registry unavailable with some backends
        logger.warning("Model registration skipped: %s", exc)

    logger.info("Best model: %s -> %s", best_name, config.MODEL_FILE)
    return summary


def main() -> None:
    matplotlib.use("Agg")  # headless CLI / CI; notebooks keep their inline backend
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true",
                        help="use minimal grids (CI smoke training)")
    args = parser.parse_args()
    summary = train(quick=args.quick)
    print(json.dumps(summary["comparison"], indent=2))
    print(f"Best model: {summary['best_model']}")


if __name__ == "__main__":
    main()
