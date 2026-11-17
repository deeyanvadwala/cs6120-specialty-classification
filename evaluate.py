"""Step 7: Shared evaluation so every model is scored the same way.

Every model must save its test predictions as a CSV with two columns:
    label  (the true specialty)
    pred   (the model's predicted specialty)
Rows must be in the same order as data/test.csv.

Usage:
    python evaluate.py --preds results/tfidf_preds.csv --name tfidf
    python evaluate.py --preds results/bert_preds.csv  --name bert

Outputs in results/<name>/:
    metrics.json          accuracy and macro-F1
    per_class_report.csv  precision, recall, F1, support per specialty
    confusion_matrix.png  normalized confusion matrix
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def evaluate(y_true, y_pred, labels, name, out_root="results"):
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)

    # Predictions outside the label list count as wrong
    invalid = sum(p not in labels for p in y_pred)

    metrics = {
        "model": name,
        "n_test": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 4),
        "invalid_predictions": invalid,
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame(report).T.loc[labels].round(3)
    per_class.to_csv(os.path.join(out, "per_class_report.csv"))

    cm = confusion_matrix(y_true, y_pred, labels=labels, normalize="true")
    size = max(8, len(labels) * 0.7)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(
        ax=ax, cmap="Blues", values_format=".2f", xticks_rotation=90, colorbar=False
    )
    ax.set_title(f"{name}: normalized confusion matrix")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "confusion_matrix.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(metrics, indent=2))
    print(f"Saved results to {out}/")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preds", required=True, help="CSV with columns: label, pred")
    parser.add_argument("--name", required=True, help="Model name, e.g. tfidf, bert, qwen_lora")
    parser.add_argument("--labels", default="data/labels.json")
    args = parser.parse_args()

    preds = pd.read_csv(args.preds)
    with open(args.labels) as f:
        labels = json.load(f)
    evaluate(preds["label"].astype(str).tolist(), preds["pred"].astype(str).tolist(), labels, args.name)


if __name__ == "__main__":
    main()
