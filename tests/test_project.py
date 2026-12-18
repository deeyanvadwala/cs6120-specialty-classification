"""Unit tests for the project.

Run from the project folder:
    python -m unittest tests/test_project.py -v

Tests text cleaning, BERT tokenization, evaluation, data splits,
and saved model predictions.
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
os.chdir(ROOT)

from clean_and_split import MIN_WORDS, tidy_text  # noqa: E402
from evaluate import bootstrap_ci, evaluate  # noqa: E402

REPORTED_RUNS = ["tfidf", "bert_headtail_lr5e-5", "qwen_lora_r16_len4096"]


def load_json(path):
    """Read a json file and close it."""
    with open(path) as f:
        return json.load(f)


class TestTidyText(unittest.TestCase):
    """Test corrections for text formatting artifacts."""

    def test_comma_after_colon(self):
        self.assertEqual(tidy_text("HISTORY: ,The patient"), "HISTORY: The patient")

    def test_comma_after_full_stop(self):
        self.assertEqual(tidy_text("pregnancy.,ECLAMPSIA"), "pregnancy. ECLAMPSIA")

    def test_comma_before_number_list(self):
        self.assertEqual(tidy_text("DIAGNOSIS,1. Fever"), "DIAGNOSIS 1. Fever")

    def test_number_comma_kept(self):
        self.assertEqual(tidy_text("platelets 184,000 today"), "platelets 184,000 today")

    def test_extra_spaces_removed(self):
        self.assertEqual(tidy_text("  a   b \n c  "), "a b c")

    def test_empty_text(self):
        self.assertEqual(tidy_text(""), "")


class TestHeadTail(unittest.TestCase):
    """Test head-tail tokenization used by Bio_ClinicalBERT."""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        from train_bert import head_tail_encode
        cls.encode = staticmethod(head_tail_encode)
        # the tokenizer is saved with the BERT checkpoint, so nothing is downloaded
        cls.tokenizer = AutoTokenizer.from_pretrained("checkpoints/bert_headtail_lr5e-5")

    def test_long_note_cut_to_512(self):
        text = " ".join(f"word{i}" for i in range(1500))
        ids = self.encode([text], self.tokenizer, 512, 128)["input_ids"][0]
        self.assertEqual(len(ids), 512)

    def test_long_note_keeps_head_and_tail(self):
        text = " ".join(f"word{i}" for i in range(1500))
        full = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        ids = self.encode([text], self.tokenizer, 512, 128)["input_ids"][0]
        self.assertEqual(ids[1:129], full[:128])
        self.assertEqual(ids[129:-1], full[-382:])

    def test_special_tokens_added(self):
        ids = self.encode(["short note"], self.tokenizer, 512, 128)["input_ids"][0]
        self.assertEqual(ids[0], self.tokenizer.cls_token_id)
        self.assertEqual(ids[-1], self.tokenizer.sep_token_id)

    def test_short_note_not_cut(self):
        text = "chest pain and shortness of breath"
        full = self.tokenizer(text, add_special_tokens=False)["input_ids"]
        enc = self.encode([text], self.tokenizer, 512, 128)
        self.assertEqual(enc["input_ids"][0][1:-1], full)
        self.assertEqual(len(enc["attention_mask"][0]), len(full) + 2)


class TestEvaluate(unittest.TestCase):
    """Test evaluation metrics and output files."""

    labels = ["A", "B", "C"]

    def test_perfect_predictions(self):
        y = ["A", "B", "C"] * 10
        acc_ci, f1_ci = bootstrap_ci(y, y, self.labels, n=200)
        self.assertEqual(acc_ci, [1.0, 1.0])
        self.assertEqual(f1_ci, [1.0, 1.0])

    def test_ci_contains_accuracy(self):
        y_true = ["A", "B", "C"] * 20
        y_pred = ["A", "B", "A"] * 20
        acc_ci, _ = bootstrap_ci(y_true, y_pred, self.labels, n=500)
        self.assertLessEqual(acc_ci[0], 2 / 3)
        self.assertGreaterEqual(acc_ci[1], 2 / 3)

    def test_same_seed_same_ci(self):
        y_true = ["A", "B", "C"] * 20
        y_pred = ["A", "C", "C"] * 20
        self.assertEqual(bootstrap_ci(y_true, y_pred, self.labels, n=200),
                         bootstrap_ci(y_true, y_pred, self.labels, n=200))

    def test_evaluate_saves_files(self):
        y_true = ["A", "B", "C", "A"]
        y_pred = ["A", "B", "B", "unknown"]
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()):
                evaluate(y_true, y_pred, self.labels, "toy", out_root=tmp)
            out = os.path.join(tmp, "toy")
            for name in ["metrics.json", "per_class_report.csv", "confusion_matrix.png"]:
                self.assertTrue(os.path.exists(os.path.join(out, name)))
            metrics = load_json(os.path.join(out, "metrics.json"))
        self.assertEqual(metrics["accuracy"], 0.5)
        self.assertEqual(metrics["invalid_predictions"], 1)
        self.assertEqual(metrics["n_test"], 4)


class TestDataSplits(unittest.TestCase):
    """Test dataset splits and data integrity."""

    @classmethod
    def setUpClass(cls):
        cls.splits = {name: pd.read_csv(f"data/{name}.csv") for name in ["train", "val", "test"]}
        cls.labels = load_json("data/labels.json")

    def test_sizes(self):
        sizes = {name: len(df) for name, df in self.splits.items()}
        self.assertEqual(sizes, {"train": 1234, "val": 264, "test": 265})

    def test_columns_and_no_keywords(self):
        for df in self.splits.values():
            self.assertEqual(list(df.columns), ["id", "label", "text", "description", "sample_name"])
            self.assertNotIn("keywords", df.columns)

    def test_no_note_in_two_splits(self):
        ids = [set(df["id"]) for df in self.splits.values()]
        texts = [set(df["text"].str.lower()) for df in self.splits.values()]
        for first, second in [(0, 1), (0, 2), (1, 2)]:
            self.assertFalse(ids[first] & ids[second])
            self.assertFalse(texts[first] & texts[second])

    def test_labels_match_labels_json(self):
        self.assertEqual(len(self.labels), 10)
        self.assertEqual(self.labels, sorted(self.labels))
        for df in self.splits.values():
            self.assertEqual(sorted(df["label"].unique()), self.labels)

    def test_no_short_or_empty_notes(self):
        for df in self.splits.values():
            self.assertTrue((df["text"].str.split().str.len() >= MIN_WORDS).all())

    def test_split_is_stratified(self):
        train_share = self.splits["train"]["label"].value_counts(normalize=True)
        test_share = self.splits["test"]["label"].value_counts(normalize=True)
        self.assertLess((train_share - test_share).abs().max(), 0.02)


class TestPredictionFiles(unittest.TestCase):
    """Test saved predictions and metrics for the reported models."""

    def test_reported_runs(self):
        test = pd.read_csv("data/test.csv")
        labels = set(load_json("data/labels.json"))
        for run in REPORTED_RUNS:
            with self.subTest(run=run):
                preds = pd.read_csv(f"results/{run}/test_preds.csv")
                self.assertEqual(list(preds["id"]), list(test["id"]))
                self.assertEqual(list(preds["label"]), list(test["label"]))
                self.assertTrue(set(preds["pred"]) <= labels)

    def test_metrics_match_predictions(self):
        from sklearn.metrics import accuracy_score
        for run in REPORTED_RUNS:
            with self.subTest(run=run):
                preds = pd.read_csv(f"results/{run}/test_preds.csv")
                metrics = load_json(f"results/{run}/metrics.json")
                self.assertAlmostEqual(accuracy_score(preds["label"], preds["pred"]),
                                       metrics["accuracy"], places=4)


if __name__ == "__main__":
    unittest.main()
