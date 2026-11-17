"""Step 3: Explore the MTSamples dataset before cleaning.

Usage:
    python explore.py --data mtsamples.csv
"""
import argparse

import pandas as pd


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="mtsamples.csv", help="Path to the Kaggle CSV")
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    # Kaggle labels have a leading space (e.g. " Surgery"), so strip them
    df["medical_specialty"] = df["medical_specialty"].astype(str).str.strip()

    print(f"Total rows: {len(df)}")
    print(f"Columns: {list(df.columns)}\n")

    # Notes per specialty
    counts = df["medical_specialty"].value_counts()
    print(f"Number of specialty labels: {len(counts)}\n")
    print("Notes per specialty:")
    print(counts.to_string())

    # Empty notes
    text = df["transcription"].fillna("").astype(str).str.strip()
    print(f"\nEmpty transcriptions: {(text == '').sum()}")

    # Note lengths (in words)
    lengths = text[text != ""].str.split().str.len()
    print("\nNote length in words:")
    print(lengths.describe().round(1).to_string())
    print(f"Notes over ~380 words (likely over 512 BERT tokens): {(lengths > 380).sum()}")

    # Duplicates
    norm = text.str.lower().str.split().str.join(" ")
    dup_mask = norm.duplicated(keep=False) & (norm != "")
    print(f"\nRows whose transcription appears more than once: {dup_mask.sum()}")
    dup_labels = df[dup_mask].groupby(norm[dup_mask])["medical_specialty"].nunique()
    print(f"Duplicate texts with conflicting labels: {(dup_labels > 1).sum()}")


if __name__ == "__main__":
    main()
