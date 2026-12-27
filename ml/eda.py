"""Phase 3: exploratory data analysis. Writes PNG charts to reports/.

    python ml/eda.py          (add --show to open the windows as well)
"""
import argparse
import sys
from pathlib import Path

import matplotlib

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CLASS_LIST, CLASS_NAMES, FEATURES, PROCESSED_CSV, REPORTS_DIR, TARGET  # noqa: E402

# Status colours: Normal / Suspect / Pathological
PALETTE = {"Normal": "#0aac23", "Suspect": "#f2a600", "Pathological": "#dc3c3d"}


def main():
    """Write the five EDA charts to reports/ and print summary statistics."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    import seaborn as sns

    df = pd.read_csv(PROCESSED_CSV)
    REPORTS_DIR.mkdir(exist_ok=True)
    df["health_label"] = df[TARGET].map(CLASS_NAMES)
    sns.set_theme(style="whitegrid")

    def save(name):
        plt.tight_layout()
        plt.savefig(REPORTS_DIR / name, dpi=130)
        if args.show:
            plt.show()
        plt.close()

    plt.figure(figsize=(8, 5))
    ax = sns.countplot(data=df, x="health_label", order=CLASS_LIST, hue="health_label",
                       palette=PALETTE, legend=False)
    for p in ax.patches:
        ax.annotate(f"{int(p.get_height())}", (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom")
    plt.title("Fetal Health Class Distribution")
    plt.xlabel("Fetal Health")
    plt.ylabel("Number of Records")
    save("class_distribution.png")

    numeric = df.select_dtypes(include="number")
    plt.figure(figsize=(16, 12))
    sns.heatmap(numeric.corr(), cmap="coolwarm", center=0, annot=True, fmt=".1f",
                annot_kws={"size": 7})
    plt.title("CTG Feature Correlation Matrix")
    save("correlation_matrix.png")

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="health_label", y="LB", order=CLASS_LIST, hue="health_label",
                palette=PALETTE, legend=False)
    plt.title("Baseline Fetal Heart Rate by Class")
    plt.xlabel("Fetal Health")
    plt.ylabel("Baseline Heart Rate (bpm)")
    save("heart_rate_distribution.png")

    _fig, axes = plt.subplots(7, 3, figsize=(15, 24))
    for ax, col in zip(axes.flat, FEATURES, strict=True):
        sns.kdeplot(data=df, x=col, hue="health_label", hue_order=CLASS_LIST, palette=PALETTE,
                    common_norm=False, fill=True, alpha=0.25, ax=ax, warn_singular=False)
        ax.set_title(col)
    plt.suptitle("Feature distributions by class", y=1.0)
    save("feature_distributions.png")

    corr_target = numeric.corr()[TARGET].drop(TARGET).sort_values()
    plt.figure(figsize=(8, 7))
    corr_target.plot.barh(color=["#dc3c3d" if v > 0 else "#0f766e" for v in corr_target])
    plt.title("Correlation of each feature with the class label")
    plt.xlabel("Pearson r")
    save("target_correlation.png")

    print(df.describe().T.to_string())
    print(f"\nCharts written to {REPORTS_DIR}")


if __name__ == "__main__":
    main()
