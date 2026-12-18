"""Fine-tune Bio_ClinicalBERT for specialty classification.

Trains on data/train.csv, picks the best epoch using val macro-F1, then
predicts data/test.csv and saves the predictions to results/<run_name>/ for evaluate.py.
The best model is saved to checkpoints/<run_name>/.

Usage:
    python scripts/train_bert.py --quick     (small test run)
    python scripts/train_bert.py
    python scripts/train_bert.py --truncation head_tail --run_name bert_headtail
    python scripts/train_bert.py --truncation head_tail --lr 5e-5 --run_name bert_headtail_lr5e-5   
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
)

# Set the project folder as the working directory.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def set_seed(seed):
    """Fix all random seeds so runs can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def head_tail_encode(texts, tokenizer, max_len, head_tokens):
    """Tokenize notes, keeping the first head_tokens and the last tokens of long notes."""
    # keep the start and the end of long notes and drop the middle
    keep = max_len - 2  # room for [CLS] and [SEP]
    encodings = {"input_ids": [], "token_type_ids": [], "attention_mask": []}
    for text in texts:
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if len(ids) > keep:
            ids = ids[:head_tokens] + ids[-(keep - head_tokens):]
        ids = [tokenizer.cls_token_id] + ids + [tokenizer.sep_token_id]
        encodings["input_ids"].append(ids)
        encodings["token_type_ids"].append([0] * len(ids))
        encodings["attention_mask"].append([1] * len(ids))
    return encodings


class NotesDataset(Dataset):
    """Tokenized notes and label ids for the DataLoader."""

    def __init__(self, texts, label_ids, tokenizer, max_len, truncation="head", head_tokens=128):
        """Tokenize all notes once, either cutting the end (head) or the middle (head_tail)."""
        if truncation == "head":
            # notes longer than max_len get cut off at the end
            self.encodings = tokenizer(texts, truncation=True, max_length=max_len)
        else:
            self.encodings = head_tail_encode(texts, tokenizer, max_len, head_tokens)
        self.label_ids = label_ids

    def __len__(self):
        """Number of notes."""
        return len(self.label_ids)

    def __getitem__(self, idx):
        """Return one note's token ids, attention mask and label."""
        item = {key: self.encodings[key][idx] for key in self.encodings}
        item["labels"] = self.label_ids[idx]
        return item


def make_loader(dataset, tokenizer, batch_size, shuffle):
    """Return a DataLoader that pads each batch to its longest note instead of always 512."""
    def collate(batch):
        """Pad the notes in one batch to the same length."""
        return tokenizer.pad(batch, return_tensors="pt")

    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def predict(model, loader, device):
    """Run the model on a loader and return predicted label ids."""
    model.eval()
    preds = []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
    return preds


def train_one_epoch(model, loader, optimizer, scheduler, scaler, device):
    """Train for one epoch and return the average loss."""
    model.train()
    total_loss = 0.0
    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        # fp16 to save memory on colab
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            loss = model(**batch).loss

        # fp16 training: scale the loss, clip gradients, then step
        optimizer.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        if (step + 1) % 20 == 0:
            print(f"  step {step + 1}/{len(loader)}  loss {loss.item():.4f}")

    return total_loss / len(loader)


def main():
    """Train BERT, keep the best epoch, then save predictions and logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="emilyalsentzer/Bio_ClinicalBERT")
    parser.add_argument("--data_dir", default="data")
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--truncation", default="head", choices=["head", "head_tail"])
    parser.add_argument("--head_tokens", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run_name", default="bert")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    print(vars(args))

    train_df = pd.read_csv(os.path.join(args.data_dir, "train.csv"))
    val_df = pd.read_csv(os.path.join(args.data_dir, "val.csv"))
    test_df = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
    with open(os.path.join(args.data_dir, "labels.json")) as f:
        labels = json.load(f)

    # small run to check the code works
    if args.quick:
        train_df = train_df.sample(64, random_state=args.seed)
        val_df = val_df.sample(32, random_state=args.seed)
        args.epochs = 1

    label2id = {label: i for i, label in enumerate(labels)}
    id2label = {i: label for label, i in label2id.items()}
    print(f"train {len(train_df)}, val {len(val_df)}, test {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def build(df):
        """Turn a dataframe into a NotesDataset."""
        texts = df["text"].astype(str).tolist()
        label_ids = df["label"].map(label2id).tolist()
        return NotesDataset(texts, label_ids, tokenizer, args.max_len, args.truncation, args.head_tokens)

    train_set = build(train_df)
    val_set = build(val_df)
    test_set = build(test_df)

    n_cut = sum(len(ids) >= args.max_len for ids in train_set.encodings["input_ids"])
    print(f"truncated: {n_cut}/{len(train_set)} train notes")

    train_loader = make_loader(train_set, tokenizer, args.batch_size, shuffle=True)
    val_loader = make_loader(val_set, tokenizer, args.batch_size * 2, shuffle=False)
    test_loader = make_loader(test_set, tokenizer, args.batch_size * 2, shuffle=False)

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels), id2label=id2label, label2id=label2id
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(args.warmup_ratio * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")

    best_f1 = -1.0
    best_epoch = 0
    history = []
    ckpt_dir = os.path.join("checkpoints", args.run_name)
    val_true = val_df["label"].tolist()

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        print(f"\nepoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, scaler, device)

        val_pred = [id2label[i] for i in predict(model, val_loader, device)]
        val_acc = accuracy_score(val_true, val_pred)
        val_f1 = f1_score(val_true, val_pred, labels=labels, average="macro", zero_division=0)
        mins = (time.time() - start) / 60
        print(f"train loss {train_loss:.4f}, val acc {val_acc:.4f}, val macro-f1 {val_f1:.4f} ({mins:.1f} min)")

        history.append({
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_accuracy": round(val_acc, 4),
            "val_macro_f1": round(val_f1, 4),
        })

        # save the best epoch by val macro-f1
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_epoch = epoch
            model.save_pretrained(ckpt_dir)
            tokenizer.save_pretrained(ckpt_dir)
            print("saved best model")

    print(f"\nbest epoch {best_epoch}, val macro-f1 {best_f1:.4f}")

    # reload best model and predict val + test
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir).to(device)
    val_pred = [id2label[i] for i in predict(model, val_loader, device)]
    test_pred = [id2label[i] for i in predict(model, test_loader, device)]

    os.makedirs(f"results/{args.run_name}", exist_ok=True)
    val_out = pd.DataFrame({"id": val_df["id"], "label": val_df["label"], "pred": val_pred})
    val_out.to_csv(f"results/{args.run_name}/val_preds.csv", index=False)
    test_out = pd.DataFrame({"id": test_df["id"], "label": test_df["label"], "pred": test_pred})
    test_out.to_csv(f"results/{args.run_name}/test_preds.csv", index=False)

    with open(f"results/{args.run_name}/train_log.json", "w") as f:
        json.dump({"settings": vars(args), "best_epoch": best_epoch, "history": history}, f, indent=2)

    print(f"saved results/{args.run_name}/")


if __name__ == "__main__":
    main()
