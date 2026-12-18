"""Score a model's test predictions the same way for every model.

Usage:
    python scripts/evaluate.py --preds results/tfidf/test_preds.csv --name tfidf
    python scripts/evaluate.py --preds results/bert_headtail_lr5e-5/test_preds.csv --name bert_headtail_lr5e-5
    python scripts/evaluate.py --preds results/qwen_lora_r16_len4096/test_preds.csv --name qwen_lora_r16_len4096

Saves metrics.json, per_class_report.csv and confusion_matrix.png to results/<name>/.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")  # save plots to files 
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

# Set the project folder as the working directory.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def bootstrap_ci(y_true, y_pred, labels, n=1000, seed=42):
    """ Calculate 95% confidence intervals using bootstrap resampling."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    accs, f1s = [], []
    for _ in range(n):
        # Sample test examples with replacement to estimate metric uncertainty.
        idx = rng.integers(0, len(y_true), len(y_true))
        accs.append(accuracy_score(y_true[idx], y_pred[idx]))
        f1s.append(f1_score(y_true[idx], y_pred[idx], labels=labels, average="macro", zero_division=0))
    return np.percentile(accs, [2.5, 97.5]).round(4).tolist(), np.percentile(f1s, [2.5, 97.5]).round(4).tolist()


def evaluate(y_true, y_pred, labels, name, out_root="results"):
    """Compute the metrics, per-class report and confusion matrix and save them."""
    out = os.path.join(out_root, name)
    os.makedirs(out, exist_ok=True)

    # Count predictions outside the known labels as invalid.
    invalid = sum(p not in labels for p in y_pred)
    acc_ci, f1_ci = bootstrap_ci(y_true, y_pred, labels)

    metrics = {
        "model": name,
        "n_test": len(y_true),
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "accuracy_95ci": acc_ci,
        "macro_f1": round(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0), 4),
        "macro_f1_95ci": f1_ci,
        "invalid_predictions": invalid,
    }
    with open(os.path.join(out, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    per_class = pd.DataFrame(report).T.loc[labels].round(3)
    per_class.to_csv(os.path.join(out, "per_class_report.csv"))

    # Normalize each row to show the proportion of predictions per true class.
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
    """Read a predictions CSV (columns: label, pred) and evaluate it."""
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
