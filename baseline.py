# TF-IDF + logistic regression baseline.
# Saves test predictions to results/tfidf_preds.csv, then run:
#   python evaluate.py --preds results/tfidf_preds.csv --name tfidf
import os

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

train = pd.read_csv("data/train.csv")
val = pd.read_csv("data/val.csv")
test = pd.read_csv("data/test.csv")

# unigrams + bigrams, ignore words that appear in only one note
vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
X_train = vectorizer.fit_transform(train["text"])

model = LogisticRegression(max_iter=1000, class_weight="balanced")
model.fit(X_train, train["label"])

val_pred = model.predict(vectorizer.transform(val["text"]))
print(f"val accuracy: {accuracy_score(val['label'], val_pred):.4f}")
print(f"val macro-F1: {f1_score(val['label'], val_pred, average='macro'):.4f}")

os.makedirs("results", exist_ok=True)
test["pred"] = model.predict(vectorizer.transform(test["text"]))
test[["id", "label", "pred"]].to_csv("results/tfidf_preds.csv", index=False)
