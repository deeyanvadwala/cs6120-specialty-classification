# Specialty Classification from Medical Transcription

CS6120 Natural Language Processing – Final Project (Project 32)
Team: Deeyan Kartik Vadwala, Kenil Jitendrakumar Patel

## Goal
Predict the medical specialty of each note in the MTSamples dataset and compare:
- TF-IDF + logistic regression (baseline)
- Bio_ClinicalBERT, fully fine-tuned (Kenil)
- Qwen-2.5 1.5B, fine-tuned with LoRA (Deeyan)

## Setup
```bash
pip install -r requirements.txt
```
Download the dataset from https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions
and save it as `mtsamples.csv` in the project folder.

## How to run (in order)
```bash
python explore.py --data mtsamples.csv
python clean_and_split.py --data mtsamples.csv --out data   # see DATA.md
python baseline.py
python evaluate.py --preds results/tfidf_preds.csv --name tfidf
# train_bert.py and train_qwen_lora.py: to be added
```

## Results
_To be added._

## AI usage
See `AI_USAGE_LOG.md`.
