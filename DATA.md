# Data

Source: [MTSamples on Kaggle](https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions)
(`mtsamples.csv`, 4,999 transcribed medical notes, 40 labels).

Generate the cleaned split with:

```bash
python clean_and_split.py --data mtsamples.csv --out data
```

The script is deterministic (seed 42). Anyone who runs it gets the same files.
Exact counts for each step are written to `data/cleaning_report.txt`.

## The files every model uses

| File | Rows | Use |
|---|---|---|
| `data/train.csv` | 1,234 | training |
| `data/val.csv` | 264 | choosing hyperparameters (learning rate, LoRA rank, epochs) |
| `data/test.csv` | 265 | **final scores only**. Don't tune on it |
| `data/labels.json` | 10 | the label list, in a fixed order |

Columns in each CSV:

| Column | Meaning |
|---|---|
| `id` | row number in the original `mtsamples.csv`, to trace a note back |
| `label` | the medical specialty (what we predict) |
| `text` | the full transcription (model input) |
| `description` | a one-line summary of the note (error analysis and the optional "description only" experiment) |
| `sample_name` | the note's title on MTSamples (error analysis only) |

The `keywords` column is **not** included because it usually starts with the
specialty name (for example `"allergy / immunology, allergic rhinitis, ..."`), which would
give away the label.

## Cleaning steps and why

| # | Step | Rows left | Why |
|---|---|---|---|
| 1 | Raw data | 4,999 | |
| 2 | Remove empty notes and notes under 20 words | 4,904 | Empty notes and stubs carry no signal |
| 3 | Drop note-type labels: Consult - History and Phy., Discharge Summary, SOAP / Chart / Progress Notes, Office Notes, Letters, Emergency Room Reports, IME-QME-Work Comp | | These say *what kind of document* a note is, not which specialty wrote it |
| 3 | Drop **Surgery** and **Radiology** | 2,613 | These cut across specialties. Most Surgery and Radiology notes are also filed under the specific specialty (for example Orthopedic + Surgery), so keeping them would create the same text with two labels |
| 4 | Remove exact duplicates with the same label | 2,612 | Duplicates could land in both train and test |
| 5 | Drop specialties with fewer than 50 unique notes (21 labels) | | Too few to train on and to score reliably. Test would have fewer than 8 notes |
| 6 | Remove notes filed under 2+ of the kept specialties (225 rows) | **1,763** | For example, the same note is labeled both Neurology and Orthopedic. We can't tell which is right, and keeping both copies would put identical text with different labels into train and test |

Steps 5 and 6 are repeated until nothing changes. Conflicts are only counted
between specialties we keep. A note filed under Orthopedic and Podiatry
(a dropped label) is kept as Orthopedic, not thrown away.

**Text tidying.** The scraped text lost its line breaks, which became commas
(`HISTORY: ,The patient`, `pregnancy.,ECLAMPSIA`, `DIAGNOSIS,1.`). These are
turned back into spaces. Commas inside numbers (`184,000`) are left alone. No
other changes are made: we don't lowercase or remove stop words, because each model
handles that itself.

## Final dataset: 10 specialties

| Specialty | Train | Val | Test | Total |
|---|---|---|---|---|
| Cardiovascular / Pulmonary | 240 | 51 | 52 | 343 |
| Orthopedic | 215 | 46 | 47 | 308 |
| General Medicine | 156 | 33 | 34 | 223 |
| Gastroenterology | 140 | 30 | 30 | 200 |
| Neurology | 124 | 27 | 27 | 178 |
| Urology | 101 | 22 | 21 | 144 |
| Obstetrics / Gynecology | 99 | 21 | 21 | 141 |
| ENT - Otolaryngology | 62 | 13 | 13 | 88 |
| Ophthalmology | 56 | 12 | 12 | 80 |
| Hematology - Oncology | 41 | 9 | 8 | 58 |
| **Total** | **1,234** | **264** | **265** | **1,763** |

The split is stratified 70/15/15, so every specialty has the same share in each
split.

## Things to keep in mind (for Limitations)

- **Imbalance.** The largest class is about 6× the smallest. Report macro-F1 alongside
  accuracy, because accuracy alone rewards ignoring the rare classes.
- **Small test set.** 265 notes, with as few as 8 for Hematology – Oncology, so a
  single error moves that class's F1 a lot.
- **Long notes.** The median note is about 408 words, and about 54% likely exceed 512
  BERT tokens, so Bio_ClinicalBERT sees only the start of those notes.
- **Noisy labels.** MTSamples labels are assigned by the website, not by
  clinicians, and some specialties overlap by nature (Neurology vs. Orthopedic for spine
  cases, General Medicine vs. everything else).
