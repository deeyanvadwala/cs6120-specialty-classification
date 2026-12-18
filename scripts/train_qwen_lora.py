"""Fine-tune Qwen2.5-1.5B with LoRA for specialty classification.

Picks the best epoch using val macro-F1, saves predictions to results/<run_name>/
and the LoRA weights to checkpoints/<run_name>/.

Usage:
    python scripts/train_qwen_lora.py --quick       (small test run)
    python scripts/train_qwen_lora.py               (rank 8)
    python scripts/train_qwen_lora.py --rank 16
    python scripts/train_qwen_lora.py --rank 16 --max_len 4096   (full notes, no truncation)
"""
import argparse
import json
import os
import random
import time

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

# Set the project folder as the working directory.
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def get_loader(df, tokenizer, label2id, max_len, batch_size, shuffle):
    """Tokenize the notes and return a DataLoader with per-batch padding."""
    enc = tokenizer(df["text"].tolist(), truncation=True, max_length=max_len)
    rows = [{"input_ids": ids, "attention_mask": mask, "labels": label2id[label]}
            for ids, mask, label in zip(enc["input_ids"], enc["attention_mask"], df["label"])]
    # pad each batch only up to its longest note
    return DataLoader(rows, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=lambda batch: tokenizer.pad(batch, return_tensors="pt"))


@torch.no_grad()
def get_predictions(model, loader, device):
    """Run the model on a loader and return predicted label ids."""
    model.eval()
    preds = []
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(**batch).logits
        preds += logits.argmax(-1).tolist()
    return preds


def main():
    """Train Qwen with LoRA, keep the best epoch, then save predictions and logs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_len", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    print(vars(args))

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")

    train_df = pd.read_csv("data/train.csv")
    val_df = pd.read_csv("data/val.csv")
    test_df = pd.read_csv("data/test.csv")
    with open("data/labels.json") as f:
        labels = json.load(f)
    label2id = {label: i for i, label in enumerate(labels)}

    # small run to check the code works
    if args.quick:
        train_df = train_df.sample(100, random_state=args.seed)
        val_df = val_df.sample(50, random_state=args.seed)
        args.epochs = 1

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_loader = get_loader(train_df, tokenizer, label2id, args.max_len, args.batch_size, shuffle=True)
    val_loader = get_loader(val_df, tokenizer, label2id, args.max_len, args.batch_size * 2, shuffle=False)
    test_loader = get_loader(test_df, tokenizer, label2id, args.max_len, args.batch_size * 2, shuffle=False)

    # loaded in fp32 because the grad scaler can't handle fp16 weights;
    # the forward pass still runs in fp16 through autocast
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(labels), dtype=torch.float32)
    # Qwen predicts from the last non-padding token, so it needs to know the pad id
    model.config.pad_token_id = tokenizer.pad_token_id
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # SEQ_CLS also makes the new classification head trainable
    lora = LoraConfig(task_type="SEQ_CLS", r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(model, lora).to(device)
    model.print_trainable_parameters()

    params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)
    scaler = torch.amp.GradScaler()

    best_f1, best_epoch, best_weights = -1, 0, None
    history = []

    for epoch in range(1, args.epochs + 1):
        start = time.time()
        model.train()
        total_loss = 0
        for step, batch in enumerate(train_loader, 1):
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss

            # fp16 training: scale the loss, clip gradients, then step
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            total_loss += loss.item()
            if step % 20 == 0:
                print(f"  step {step}/{len(train_loader)}  loss {loss.item():.4f}")

        val_pred = [labels[i] for i in get_predictions(model, val_loader, device)]
        acc = accuracy_score(val_df["label"], val_pred)
        f1 = f1_score(val_df["label"], val_pred, average="macro")
        train_loss = total_loss / len(train_loader)
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val acc {acc:.4f}, val macro-f1 {f1:.4f} "
              f"({(time.time() - start) / 60:.1f} min)")
        history.append({"epoch": epoch, "train_loss": round(train_loss, 4),
                        "val_accuracy": round(acc, 4), "val_macro_f1": round(f1, 4)})

        # only LoRA and the head are trained, so those are the only weights worth keeping
        if f1 > best_f1:
            best_f1, best_epoch = f1, epoch
            best_weights = {name: param.detach().cpu().clone()
                            for name, param in model.named_parameters() if param.requires_grad}

    print(f"\nbest epoch {best_epoch}, val macro-f1 {best_f1:.4f}")
    model.load_state_dict(best_weights, strict=False)

    run_name = f"qwen_lora_r{args.rank}"
    if args.max_len != 512:
        run_name += f"_len{args.max_len}"
    if args.quick:
        run_name += "_quick"
    model.save_pretrained(f"checkpoints/{run_name}")

    os.makedirs(f"results/{run_name}", exist_ok=True)
    for name, df, loader in [("val_preds", val_df, val_loader), ("test_preds", test_df, test_loader)]:
        pred = [labels[i] for i in get_predictions(model, loader, device)]
        pd.DataFrame({"id": df["id"], "label": df["label"], "pred": pred}) \
            .to_csv(f"results/{run_name}/{name}.csv", index=False)
    with open(f"results/{run_name}/train_log.json", "w") as f:
        json.dump({"settings": vars(args), "best_epoch": best_epoch, "history": history}, f, indent=2)

    print(f"saved results/{run_name}/")


if __name__ == "__main__":
    main()
