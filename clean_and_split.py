"""Steps 4-5: Clean MTSamples and make one fixed train/val/test split.

Usage:
    python clean_and_split.py --data mtsamples.csv --out data/

Outputs (both team members use these files for every model):
    data/train.csv, data/val.csv, data/test.csv   (columns: text, label)
    data/labels.json                              (sorted list of kept labels)
    data/cleaning_report.txt                      (numbers for your report/update)

TEAM DECISIONS: review the settings below together and justify them in your report.
"""
import argparse
import json
import os

import pandas as pd
from sklearn.model_selection import train_test_split

# ---- Settings to decide as a team ----------------------------------------
# Labels that describe a note TYPE, not a specialty. Check the exact names
# printed by explore.py and edit this list.
NOTE_TYPE_LABELS = [
    "Consult - History and Phy.",
    "Discharge Summary",
    "SOAP / Chart / Progress Notes",
    "Office Notes",
    "Letters",
    "Emergency Room Reports",
    "IME-QME-Work Comp etc.",
]
# Optional: other labels you decide to drop (e.g. "Surgery", which overlaps
# with many surgical specialties). Leave empty to keep them.
EXTRA_DROP_LABELS = ["Surgery", "Radiology"]
MIN_NOTES_PER_CLASS = 50          # drop specialties with fewer notes than this
DROP_CONFLICTING_DUPLICATES = True  # same text, different labels -> drop all copies
SPLIT = (0.70, 0.15, 0.15)
SEED = 42
# --------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="mtsamples.csv")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = []

    def log(msg):
        print(msg)
        report.append(msg)

    df = pd.read_csv(args.data)
    df["label"] = df["medical_specialty"].astype(str).str.strip()
    df["text"] = df["transcription"].fillna("").astype(str).str.strip()
    log(f"Starting rows: {len(df)}, labels: {df['label'].nunique()}")

    # 1. Remove empty notes
    df = df[df["text"] != ""]
    log(f"After removing empty notes: {len(df)}")

    # 1b. Remove very short notes
    MIN_WORDS = 20
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    log(f"After removing notes under {MIN_WORDS} words: {len(df)}")

    # 2. Drop note-type and extra labels
    drop = set(NOTE_TYPE_LABELS) | set(EXTRA_DROP_LABELS)
    missing = drop - set(df["label"])
    if missing:
        log(f"WARNING: these drop labels were not found (check spelling): {sorted(missing)}")
    df = df[~df["label"].isin(drop)]
    log(f"After dropping note-type labels: {len(df)}")

    # 3. Handle duplicates (compare lowercased, whitespace-normalized text)
    df["norm"] = df["text"].str.lower().str.split().str.join(" ")
    if DROP_CONFLICTING_DUPLICATES:
        n_labels = df.groupby("norm")["label"].transform("nunique")
        before = len(df)
        df = df[n_labels == 1]
        log(f"Removed {before - len(df)} rows whose text had conflicting labels")
    before = len(df)
    df = df.drop_duplicates(subset="norm")
    log(f"Removed {before - len(df)} exact duplicate rows -> {len(df)} rows")

    # 4. Drop small specialties
    counts = df["label"].value_counts()
    small = counts[counts < MIN_NOTES_PER_CLASS].index.tolist()
    df = df[~df["label"].isin(small)]
    log(f"Dropped {len(small)} specialties with < {MIN_NOTES_PER_CLASS} notes")
    log(f"Final: {len(df)} notes, {df['label'].nunique()} specialties")
    log("\nNotes per kept specialty:\n" + df["label"].value_counts().to_string())

    # 5. Stratified split: train vs. temp, then temp -> val and test
    df = df[["text", "label"]].reset_index(drop=True)
    train_frac, val_frac, test_frac = SPLIT
    train, temp = train_test_split(
        df, test_size=val_frac + test_frac, stratify=df["label"], random_state=SEED
    )
    val, test = train_test_split(
        temp, test_size=test_frac / (val_frac + test_frac),
        stratify=temp["label"], random_state=SEED,
    )
    log(f"\nSplit sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")

    train.to_csv(os.path.join(args.out, "train.csv"), index=False)
    val.to_csv(os.path.join(args.out, "val.csv"), index=False)
    test.to_csv(os.path.join(args.out, "test.csv"), index=False)
    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump(sorted(df["label"].unique().tolist()), f, indent=2)
    with open(os.path.join(args.out, "cleaning_report.txt"), "w") as f:
        f.write("\n".join(report))
    print(f"\nSaved files to {args.out}/")


if __name__ == "__main__":
    main()
