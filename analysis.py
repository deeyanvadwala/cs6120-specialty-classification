# Week 3 comparison of the three main models on the test set.
# Run evaluate.py on each model first; everything is written to results/analysis/.
import json
import os

import pandas as pd
from sklearn.metrics import f1_score

MODELS = {"tfidf": "tfidf", "bert": "bert_lr5e-5", "qwen": "qwen_lora_r16"}
OUT = "results/analysis"
os.makedirs(OUT, exist_ok=True)

labels = json.load(open("data/labels.json"))
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
for name, run in MODELS.items():
    preds = pd.read_csv(f"results/{run}_preds.csv")
    assert (preds["id"] == test["id"]).all()
    test[name] = preds["pred"].values

# overall results
rows = []
for name, run in MODELS.items():
    m = json.load(open(f"results/{run}/metrics.json"))
    rows.append({"model": name, "run": run,
                 "accuracy": m["accuracy"], "accuracy_95ci": m["accuracy_95ci"],
                 "macro_f1": m["macro_f1"], "macro_f1_95ci": m["macro_f1_95ci"]})
results = pd.DataFrame(rows)
results.to_csv(f"{OUT}/results_table.csv", index=False)
print(results.to_string(index=False), "\n")

# F1 per specialty, sorted by training size; top half = common, bottom half = rare
per_class = pd.DataFrame({
    "train_n": train["label"].value_counts(),
    "test_n": test["label"].value_counts(),
})
for name in MODELS:
    per_class[name] = f1_score(test["label"], test[name], labels=labels, average=None, zero_division=0)
per_class = per_class.sort_values("train_n", ascending=False).round(3)
per_class["group"] = ["common"] * 5 + ["rare"] * (len(per_class) - 5)
per_class.to_csv(f"{OUT}/per_class_f1.csv")
print(per_class.to_string(), "\n")
print("mean F1, common vs rare:")
print(per_class.groupby("group")[list(MODELS)].mean().round(3).to_string(), "\n")

# which true -> predicted mistakes happen most, counted per model
pairs = []
for name in MODELS:
    wrong = test[test["label"] != test[name]]
    counts = wrong.groupby(["label", name]).size()
    for (true, pred), n in counts.items():
        pairs.append({"true": true, "pred": pred, "model": name, "n": n})
pairs = pd.DataFrame(pairs).pivot_table(index=["true", "pred"], columns="model", values="n", fill_value=0)
pairs = pairs[list(MODELS)].astype(int)
pairs["total"] = pairs.sum(axis=1)
pairs = pairs.sort_values("total", ascending=False)
pairs.to_csv(f"{OUT}/confused_pairs.csv")
print("most confused pairs (true -> predicted):")
print(pairs.head(10).to_string(), "\n")

# BERT vs Qwen
bert_ok = test["bert"] == test["label"]
qwen_ok = test["qwen"] == test["label"]
agreement = pd.Series({
    "both right": (bert_ok & qwen_ok).sum(),
    "only bert right": (bert_ok & ~qwen_ok).sum(),
    "only qwen right": (~bert_ok & qwen_ok).sum(),
    "both wrong, same answer": (~bert_ok & ~qwen_ok & (test["bert"] == test["qwen"])).sum(),
    "both wrong, different answers": (~bert_ok & ~qwen_ok & (test["bert"] != test["qwen"])).sum(),
})
agreement.to_csv(f"{OUT}/bert_vs_qwen.csv", header=["notes"])
print("bert vs qwen:")
print(agreement.to_string(), "\n")

# every note at least one model got wrong, for reading
test["n_wrong"] = sum((test[name] != test["label"]).astype(int) for name in MODELS)
test["words"] = test["text"].str.split().str.len()
test["text_start"] = test["text"].str[:300]
missed = test[test["n_wrong"] > 0].sort_values("n_wrong", ascending=False)
missed = missed[["id", "label", *MODELS, "n_wrong", "words", "sample_name", "description", "text_start"]]
missed.to_csv(f"{OUT}/misclassified.csv", index=False)
print(f"{len(missed)} notes misclassified by at least one model, "
      f"{(missed['n_wrong'] == len(MODELS)).sum()} by all three")
