# Specialty Classification from Medical Transcription

CS6120 Natural Language Processing – Final Project (Project 111)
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
The cleaned train/val/test splits (`data/train.csv`, `data/val.csv`, `data/test.csv`) and
`data/labels.json` are included, so training, evaluation, the notebook and the demo work as is.
The raw file is not included: to re-run the cleaning step, download `mtsamples.csv` from
https://www.kaggle.com/datasets/tboyle10/medicaltranscriptions and put it in `data/`.

## Project layout
```
demo.py              Streamlit demo, run with: python demo.py
scripts/             all code (cleaning, models, evaluation)
data/                cleaned splits and labels.json (raw mtsamples.csv goes here, see Setup)
checkpoints/         trained BERT and Qwen LoRA models used by the demo
results/<run>/       predictions, metrics, confusion matrix for each run
results/tables/      comparison tables made by the notebook
results/figures/     charts made by the notebook
notebooks/           results_analysis_main.ipynb (all results and analysis)
tests/               unit tests (test_project.py)
```

## How to run (in order, from this folder)
```bash
python scripts/clean_and_split.py --data data/mtsamples.csv --out data   # optional, needs the raw file
python scripts/baseline.py
python scripts/evaluate.py --preds results/tfidf/test_preds.csv --name tfidf
python scripts/train_bert.py --truncation head_tail --lr 5e-5 --run_name bert_headtail_lr5e-5
python scripts/evaluate.py --preds results/bert_headtail_lr5e-5/test_preds.csv --name bert_headtail_lr5e-5
python scripts/train_qwen_lora.py --rank 16 --max_len 4096
python scripts/evaluate.py --preds results/qwen_lora_r16_len4096/test_preds.csv --name qwen_lora_r16_len4096
jupyter nbconvert --to notebook --execute --inplace notebooks/results_analysis_main.ipynb
python demo.py
```
Training needs a GPU. The checkpoints are included, so the demo works without training.

## Unit tests
```bash
python -m unittest tests/test_project.py -v
```
22 tests, takes a few seconds on a CPU.

## Results (test set, 265 notes)
| Model | Accuracy | Macro-F1 (95% CI) |
|---|---|---|
| TF-IDF + logistic regression | 83.8% | 0.821 (0.757 - 0.872) |
| Bio_ClinicalBERT (head + tail) | 92.1% | 0.925 (0.886 - 0.954) |
| Qwen2.5-1.5B + LoRA r16 (full note) | 90.9% | 0.904 (0.858 - 0.939) |

Both pretrained models beat TF-IDF (McNemar p = 0.0013 and 0.0054). BERT and Qwen
are not significantly different (p = 0.68).

