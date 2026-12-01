"""Clean MTSamples and make one fixed train/val/test split.

Usage:
    python clean_and_split.py --data mtsamples.csv --out data

Outputs (both team members use these files for every model):
    data/train.csv, data/val.csv, data/test.csv
        columns: id, label, text, description, sample_name
        - models train on `text` -> `label` only
        - `id` is the row number in the original mtsamples.csv (for tracing notes)
        - `description` / `sample_name` are kept for error analysis and the
          optional "description instead of full note" experiment
    data/labels.json            sorted list of the kept specialties
    data/cleaning_report.txt    row counts after every step (numbers for the report)

See DATA.md for the reasoning behind each step.
"""
import argparse
import json
import os
import re

import pandas as pd
from sklearn.model_selection import train_test_split

# ---- Team decisions (justified in DATA.md) -------------------------------
# Labels that describe a note TYPE or a cross-cutting category, not a specialty.
NOTE_TYPE_LABELS = [
    "Consult - History and Phy.",
    "Discharge Summary",
    "SOAP / Chart / Progress Notes",
    "Office Notes",
    "Letters",
    "Emergency Room Reports",
    "IME-QME-Work Comp etc.",
]
# Broad labels that overlap with many specialties (the same note is usually
# also filed under the specific specialty).
EXTRA_DROP_LABELS = ["Surgery", "Radiology"]
MIN_WORDS = 20              # drop notes shorter than this (stubs, not real notes)
MIN_NOTES_PER_CLASS = 50    # drop specialties with fewer unique notes than this
SPLIT = (0.70, 0.15, 0.15)
SEED = 42
# --------------------------------------------------------------------------


def tidy_text(t: str) -> str:
    """Undo the scraping artifact where line breaks became commas.

    'HISTORY: ,The patient'  -> 'HISTORY: The patient'
    'pregnancy.,ECLAMPSIA'   -> 'pregnancy. ECLAMPSIA'
    'DIAGNOSIS,1. Carpal'    -> 'DIAGNOSIS 1. Carpal'
    '1,000 mg' is left alone (comma between digits).
    """
    t = re.sub(r"([:.])\s*,", r"\1 ", t)
    # a comma glued to the next word is a lost line break, not prose
    t = re.sub(r"(?<!\d),(?=\S)|,(?=[^\s\d])", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="mtsamples.csv")
    parser.add_argument("--out", default="data")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    report = []

    def log(msg=""):
        print(msg)
        report.append(msg)

    raw = pd.read_csv(args.data)
    df = pd.DataFrame({
        "id": raw.index,
        "label": raw["medical_specialty"].astype(str).str.strip(),
        "text": raw["transcription"].fillna("").astype(str).map(tidy_text),
        "description": raw["description"].fillna("").astype(str).str.strip(),
        "sample_name": raw["sample_name"].fillna("").astype(str).str.strip(),
    })
    # Note: the `keywords` column is deliberately NOT kept: it usually starts
    # with the specialty name, so it would leak the label.
    log(f"1. Raw data: {len(df)} rows, {df['label'].nunique()} labels")

    # 2. Empty and very short notes
    df = df[df["text"] != ""]
    log(f"2. After removing empty notes: {len(df)}")
    df = df[df["text"].str.split().str.len() >= MIN_WORDS]
    log(f"   After removing notes under {MIN_WORDS} words: {len(df)}")

    # 3. Non-specialty labels
    drop = set(NOTE_TYPE_LABELS) | set(EXTRA_DROP_LABELS)
    missing = drop - set(df["label"])
    if missing:
        log(f"WARNING: these drop labels were not found (check spelling): {sorted(missing)}")
    df = df[~df["label"].isin(drop)]
    log(f"3. After dropping note-type labels + {EXTRA_DROP_LABELS}: {len(df)}")

    # 4. Exact duplicates with the same label (compare lowercased,
    #    whitespace-normalized text)
    df["norm"] = df["text"].str.lower()
    before = len(df)
    df = df.drop_duplicates(subset=["norm", "label"])
    log(f"4. Removed {before - len(df)} same-label duplicates -> {len(df)}")

    # 5 + 6. Small specialties and label conflicts, repeated until stable.
    #    A conflict = the same note filed under two kept specialties (e.g.
    #    Neurology and Orthopedic). We cannot tell which is right, so we drop
    #    all copies. Conflicts are only checked among specialties we keep,
    #    so a note filed under Orthopedic + Podiatry (dropped as too small)
    #    is kept as Orthopedic.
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
    dropped_labels = sorted(set(df["label"]) - kept)
    n_conflict = len(df[df["label"].isin(kept)]) - len(cur)
    log(f"5. Dropped {len(dropped_labels)} specialties with < {MIN_NOTES_PER_CLASS} unique notes:")
    log("   " + ", ".join(dropped_labels))
    log(f"6. Removed {n_conflict} rows whose text was filed under 2+ kept specialties")
    df = cur.drop(columns="norm")
    log(f"\nFinal: {len(df)} notes, {df['label'].nunique()} specialties")
    words = df["text"].str.split().str.len()
    log(f"Note length (words): median {int(words.median())}, "
        f"mean {int(words.mean())}, max {words.max()}; "
        f"{(words > 380).mean():.0%} likely exceed 512 BERT tokens")

    # 7. Stratified split: train vs. temp, then temp -> val and test
    df = df.sort_values("id").reset_index(drop=True)
    train_frac, val_frac, test_frac = SPLIT
    train, temp = train_test_split(
        df, test_size=val_frac + test_frac, stratify=df["label"], random_state=SEED
    )
    val, test = train_test_split(
        temp, test_size=test_frac / (val_frac + test_frac),
        stratify=temp["label"], random_state=SEED,
    )
    log(f"\n7. Split sizes -> train: {len(train)}, val: {len(val)}, test: {len(test)}")
    table = pd.DataFrame({
        "train": train["label"].value_counts(),
        "val": val["label"].value_counts(),
        "test": test["label"].value_counts(),
    })
    table["total"] = table.sum(axis=1)
    table = table.sort_values("total", ascending=False)
    log("\nNotes per specialty and split:\n" + table.to_string())

    for name, part in [("train", train), ("val", val), ("test", test)]:
        part.to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    with open(os.path.join(args.out, "labels.json"), "w") as f:
        json.dump(sorted(df["label"].unique().tolist()), f, indent=2)
    with open(os.path.join(args.out, "cleaning_report.txt"), "w") as f:
        f.write("\n".join(report) + "\n")
    print(f"\nSaved files to {args.out}/")


if __name__ == "__main__":
    main()
