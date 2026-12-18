"""Clean the MTSamples dataset and create fixed train, validation, and test splits.

Usage:
    python scripts/clean_and_split.py --data data/mtsamples.csv --out data
"""
import argparse
import json
import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

# Set the project folder as the working directory.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# labels that are note types or overlap with many specialties
NOTE_TYPE_LABELS = [
    "Consult - History and Phy.",
    "Discharge Summary",
    "SOAP / Chart / Progress Notes",
    "Office Notes",
    "Letters",
    "Emergency Room Reports",
    "IME-QME-Work Comp etc.",
]
EXTRA_DROP_LABELS = ["Surgery", "Radiology"]
MIN_WORDS = 20
MIN_NOTES_PER_CLASS = 50
SPLIT = (0.70, 0.15, 0.15)
SEED = 42


def tidy_text(text: str) -> str:
    # change extra commas to spaces, but keep commas in numbers
    text = re.sub(r"([:.])\s*,", r"\1 ", text)
    text = re.sub(r"(?<!\d),(?=\S)|,(?=[^\s\d])", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def main():
    # Clean the raw data, split it and save everything
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/mtsamples.csv")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    assert abs(sum(SPLIT) - 1.0) < 1e-9, f"split proportions must add up to 1, got {sum(SPLIT)}"
    os.makedirs(args.out, exist_ok=True)

    raw = pd.read_csv(args.data)
    df = pd.DataFrame({
        "id": raw.index,
        "label": raw["medical_specialty"].astype(str).str.strip(),
        "text": raw["transcription"].fillna("").astype(str).map(tidy_text),
        "description": raw["description"].fillna("").astype(str).str.strip(),
        "sample_name": raw["sample_name"].fillna("").astype(str).str.strip(),
    })
    # keywords removed

    df = df[df["text"] != ""]
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    df = df[~df["label"].isin(set(NOTE_TYPE_LABELS) | set(EXTRA_DROP_LABELS))]

    # find duplicates using lowercase text with extra spaces removed
    df["norm"] = df["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    df = df.drop_duplicates(subset=["norm", "label"])

    # drop small specialties and notes with 2+ labels
    kept = set(df["label"])
    while True:
        cur = df[df["label"].isin(kept)]
        n_labels = cur.groupby("norm")["label"].transform("nunique")
        cur = cur[n_labels == 1]
        counts = cur["label"].value_counts()
        new_kept = set(counts[counts >= MIN_NOTES_PER_CLASS].index)
        if new_kept == kept:
            break
        kept = new_kept
    df = cur.drop(columns="norm")

    # split into train and rest, then split rest into val and test
    df = df.sort_values("id").reset_index(drop=True)
    train_frac, val_frac, test_frac = SPLIT
    train, temp = train_test_split(
        df, test_size=val_frac + test_frac, stratify=df["label"], random_state=SEED
    )
    val, test = train_test_split(
        temp, test_size=test_frac / (val_frac + test_frac),
        stratify=temp["label"], random_state=SEED,
    )

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump(sorted(df["label"].unique().tolist()), f, indent=2)
    print(f"Saved train.csv, val.csv, test.csv and labels.json to {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
