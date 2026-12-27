"""Exploratory data analysis - writes figures to reports/figures/.

Usage:
    python scripts/eda.py
The same analysis is available interactively in notebooks/01_eda.ipynb.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

from heart_disease import config  # noqa: E402
from heart_disease.data import clean, load_raw, missing_report, prepare_dataset  # noqa: E402

sns.set_theme(style="whitegrid", palette="Set2")
OUT = config.FIGURES_DIR
LABELS = {0: "No disease", 1: "Disease"}


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=130)
    plt.close(fig)
    print("saved", OUT / name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = prepare_dataset()
    raw = clean(load_raw())
    plot_df = df.assign(diagnosis=df[config.TARGET].map(LABELS))

    # 1. Missing values
    mr = missing_report(raw)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    mr["missing"].plot.bar(ax=ax, color="#e67e22")
    ax.set_title("Missing values per column (raw data)")
    ax.set_ylabel("count")
    save(fig, "01_missing_values.png")

    # 2. Class balance
    fig, ax = plt.subplots(figsize=(5, 4))
    counts = plot_df["diagnosis"].value_counts()
    sns.barplot(x=counts.index, y=counts.values, ax=ax, hue=counts.index, legend=False)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 2, f"{v} ({v / len(df):.0%})", ha="center")
    ax.set_title("Class balance")
    ax.set_ylabel("patients")
    save(fig, "02_class_balance.png")

    # 3. Numeric histograms by class
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, col in zip(axes.ravel(), config.NUMERIC_FEATURES):
        sns.histplot(plot_df, x=col, hue="diagnosis", kde=True, ax=ax,
                     element="step", stat="density", common_norm=False)
        ax.set_title(col)
    fig.suptitle("Distribution of numeric features by diagnosis")
    save(fig, "03_numeric_histograms.png")

    # 4. Categorical features vs target (disease rate)
    cat_cols = config.BINARY_FEATURES + config.CATEGORICAL_FEATURES
    fig, axes = plt.subplots(2, 4, figsize=(15, 7))
    for ax, col in zip(axes.ravel(), cat_cols):
        sns.countplot(plot_df, x=col, hue="diagnosis", ax=ax)
        ax.set_title(col)
    axes.ravel()[-1].axis("off")
    fig.suptitle("Categorical features by diagnosis")
    save(fig, "04_categorical_counts.png")

    # 5. Correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df.corr(numeric_only=True)
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax,
                square=True, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation heatmap")
    save(fig, "05_correlation_heatmap.png")

    # 6. Correlation with target
    fig, ax = plt.subplots(figsize=(6, 5))
    corr[config.TARGET].drop(config.TARGET).sort_values().plot.barh(ax=ax, color="#2980b9")
    ax.set_title("Correlation with target")
    save(fig, "06_target_correlation.png")

    # 7. Feature relationships
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.scatterplot(plot_df, x="age", y="thalach", hue="diagnosis", ax=ax, alpha=0.8)
    ax.plot([29, 77], [220 - 29, 220 - 77], "k--", lw=1, label="220 - age")
    ax.legend()
    ax.set_title("Max heart rate vs age")
    save(fig, "07_age_vs_thalach.png")

    g = sns.pairplot(plot_df[["age", "chol", "thalach", "oldpeak", "diagnosis"]],
                     hue="diagnosis", corner=True, plot_kws={"alpha": 0.6, "s": 18})
    g.figure.suptitle("Pairwise feature relationships", y=1.02)
    g.savefig(OUT / "08_pairplot.png", dpi=110)
    plt.close(g.figure)
    print("saved", OUT / "08_pairplot.png")

    # 9. Outliers
    fig, ax = plt.subplots(figsize=(10, 4))
    z = (df[config.NUMERIC_FEATURES] - df[config.NUMERIC_FEATURES].mean()) / \
        df[config.NUMERIC_FEATURES].std()
    sns.boxplot(z, ax=ax)
    ax.set_title("Standardised numeric features (outlier check)")
    save(fig, "09_boxplots.png")

    summary = df.describe().T.round(2)
    summary.to_csv(config.FIGURES_DIR.parent / "eda_summary.csv")
    print(summary)
    print("\nDisease rate by chest-pain type:\n",
          df.groupby("cp")[config.TARGET].mean().round(2).to_string())


if __name__ == "__main__":
    main()
