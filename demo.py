"""
Demo for our project: Specialty Classification from Medical Transcriptions.

Paste a medical note (or pick one from our test set) and see which of the 10
specialties each of our three models predicts, with how confident it is.

Python version:
    Tested with Python 3.12.

How to run:
    1. Open a terminal in this folder.
    2. Install the packages:
          pip install -r requirements.txt
    3. Start the demo:
          python demo.py
       The demo opens in your browser at http://localhost:8501

The three models:
    - TF-IDF + logistic regression: our baseline with no pretraining. It is
      trained on data/train.csv every time the demo starts.
    - Bio_ClinicalBERT: fine-tuned on our notes. It reads the first 128 and last
      382 tokens of long notes. Loaded from checkpoints/bert_headtail_lr5e-5.
    - Qwen2.5-1.5B + LoRA: reads the whole note. Our LoRA weights are loaded from
      checkpoints/qwen_lora_r16_len4096, on top of the Qwen base model.

Notes:
    - The first time Qwen runs it downloads the base model (about 3 GB) from
      Hugging Face, so the first prediction takes a while. After that it is cached.
"""
import json
import os
import sys
import time

import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from streamlit import runtime

# so data/ and checkpoints/ are found from any folder
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# "python demo.py" starts streamlit
if __name__ == "__main__" and not runtime.exists():
    from streamlit.web import cli
    sys.argv = ["streamlit", "run", os.path.abspath(__file__)]
    sys.exit(cli.main())

# trained models are in checkpoints/<run>/
MODELS = {
    "TF-IDF + LogReg": "tfidf",
    "Bio_ClinicalBERT": "bert_headtail_lr5e-5",
    "Qwen2.5-1.5B + LoRA": "qwen_lora_r16_len4096",
}
QWEN_BASE = "Qwen/Qwen2.5-1.5B"

st.set_page_config(page_title="Specialty Classifier", layout="wide")
labels = json.load(open("data/labels.json"))
test = pd.read_csv("data/test.csv")


@st.cache_resource
def load_tfidf():
    """Train TF-IDF"""
    train = pd.read_csv("data/train.csv")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, stop_words="english")
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(vec.fit_transform(train["text"]), train["label"])
    return vec, clf


@st.cache_resource
def load_bert():
    """Load our BERT model."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    path = f"checkpoints/{MODELS['Bio_ClinicalBERT']}"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return tokenizer, model, device


@st.cache_resource
def load_qwen():
    """Load Qwen with our LoRA weights."""
    import torch
    from peft import PeftModel
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(QWEN_BASE)
    base = AutoModelForSequenceClassification.from_pretrained(
        QWEN_BASE, num_labels=len(labels), dtype=torch.float16 if device == "cuda" else torch.float32)
    # Qwen predicts from the last non-padding token, so it needs the pad id
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, f"checkpoints/{MODELS['Qwen2.5-1.5B + LoRA']}").to(device).eval()
    return tokenizer, model, device


def predict_tfidf(text):
    """TF-IDF probabilities."""
    vec, clf = load_tfidf()
    return dict(zip(clf.classes_, clf.predict_proba(vec.transform([text]))[0]))


def predict_bert(text):
    """BERT probabilities."""
    import torch
    tokenizer, model, device = load_bert()
    # long notes: keep first 128 + last 382 tokens
    ids = tokenizer(text, add_special_tokens=False)["input_ids"]
    if len(ids) > 510:
        ids = ids[:128] + ids[-382:]
    ids = torch.tensor([[tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]], device=device)
    with torch.no_grad():
        probs = torch.softmax(model(input_ids=ids).logits.float(), dim=-1)[0].cpu().numpy()
    return dict(zip(labels, probs))


def predict_qwen(text):
    """Qwen probabilities on the whole note."""
    import torch
    tokenizer, model, device = load_qwen()
    enc = tokenizer(text, truncation=True, max_length=4096, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = torch.softmax(model(**enc).logits.float(), dim=-1)[0].cpu().numpy()
    return dict(zip(labels, probs))


PREDICT = {
    "TF-IDF + LogReg": predict_tfidf,
    "Bio_ClinicalBERT": predict_bert,
    "Qwen2.5-1.5B + LoRA": predict_qwen,
}

st.title("Medical Specialty Classifier")
st.write("Paste a medical note, or pick one from the test set, and compare the models.")

selected = []
for col, (name, run) in zip(st.columns(len(MODELS)), MODELS.items()):
    ready = run == "tfidf" or os.path.isdir(f"checkpoints/{run}")
    if col.checkbox(name, value=ready, disabled=not ready,
                    help=None if ready else f"checkpoints/{run} not found"):
        selected.append(name)

examples = {"Write my own": None}
for _, row in test.iterrows():
    examples[f"#{row['id']} · {row['sample_name']} ({row['label']})"] = row


def fill_example():
    """Fill the text box with the notes."""
    row = examples[st.session_state.example]
    st.session_state.note = "" if row is None else row["text"]


st.selectbox("Example note from the test set", list(examples), key="example", on_change=fill_example)
text = st.text_area("Medical note", key="note", height=260)

if st.button("Classify", type="primary", disabled=not text.strip() or not selected):
    # true label only 
    example = examples[st.session_state.example]
    if example is not None and text == example["text"]:
        st.write(f"True label: **{example['label']}**")

    results = {}
    for col, name in zip(st.columns(len(selected)), selected):
        with col:
            st.caption(name)
            try:
                with st.spinner("Running..."):
                    start = time.time()
                    probs = PREDICT[name](text)
                    secs = time.time() - start
            except Exception as e:
                st.error(f"Could not run: {e}")
                continue
            top = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            st.subheader(top[0][0])
            st.write(f"{top[0][1]:.0%} confidence, {secs:.2f}s")
            for label, p in top[:3]:
                st.progress(float(p), text=f"{label}: {p:.0%}")
            results[name] = probs

    if results:
        with st.expander("All specialty probabilities"):
            st.bar_chart(pd.DataFrame(results).loc[labels], horizontal=True, stack=False)
