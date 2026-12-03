"""Fine-tune t5-small on the Inshorts headline data, then predict on the test set.

Run from the repo root:
    python train_t5.py                 # full run (use a GPU)
    python train_t5.py --small 1000    # quick smoke test

Outputs go to --out_dir: t5_best/ (checkpoint, do not commit), t5_training_history.csv,
t5_loss_curve.png, t5_predictions.csv
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")  # no display needed, we only save the plot
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader

from models.t5 import T5_MODEL_NAME, generate, load_t5, make_collate


# ---------- helpers ----------

def early_stopping_epoch(val_losses):
    """Index of the lowest validation loss (the earlier one if there is a tie)."""
    return min(range(len(val_losses)), key=lambda k: (val_losses[k], k))


def evaluate(model, loader, device):
    # average of the batch losses, no weight updates
    model.eval()
    total = 0.0
    with torch.no_grad():
        for batch in loader:
            total += model(**batch.to(device)).loss.item()
    return total / len(loader)


def plot_learning_curves(hist, best_k, path):
    plt.figure(figsize=(5, 3.5))
    plt.plot(hist["epoch"], hist["train_loss"], marker="o", label="train")
    plt.plot(hist["epoch"], hist["val_loss"], marker="o", label="val")
    # dashed line marks the epoch we actually keep
    plt.axvline(hist["epoch"].iloc[best_k], color="gray", linestyle="--", label="early stopping")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=200)


# ---------- part 1: arguments ----------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", default="data")
    p.add_argument("--out_dir", default="results/t5")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--clip", type=float, default=1.0)  # max gradient norm
    p.add_argument("--seed", type=int, default=413)
    p.add_argument("--small", type=int, default=None)  # only use N training rows
    return p.parse_args()


# ---------- part 2: data ----------

def load_data(data_dir, small):
    train = pd.read_csv(f"{data_dir}/train.csv")
    val = pd.read_csv(f"{data_dir}/val.csv")
    test = pd.read_csv(f"{data_dir}/test.csv")

    # shrink train and val for a quick test run (test set stays full)
    if small:
        train = train.head(small)
        val = val.head(max(small // 5, 1))

    return train, val, test


def make_pairs(df):
    return list(zip(df["article"].astype(str), df["headline"].astype(str)))


def make_loaders(train, val, tok, batch_size):
    collate = make_collate(tok)
    # only the training data gets shuffled
    train_loader = DataLoader(make_pairs(train), batch_size=batch_size, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(make_pairs(val), batch_size=batch_size, shuffle=False, collate_fn=collate)
    return train_loader, val_loader


# ---------- part 3: training ----------

def train_one_epoch(model, loader, opt, clip, device):
    model.train()
    total = 0.0
    grad_norms = []

    for batch in loader:
        batch = batch.to(device)
        loss = model(**batch).loss

        opt.zero_grad()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        grad_norms.append(norm.item())
        opt.step()

        total += loss.item()

    return total / len(loader), grad_norms


def train_model(model, tok, train_loader, val_loader, args, best_dir, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    history = []

    for epoch in range(1, args.epochs + 1):
        train_loss, grad_norms = train_one_epoch(model, train_loader, opt, args.clip, device)
        val_loss = evaluate(model, val_loader, device)

        mean_norm = sum(grad_norms) / len(grad_norms)
        max_norm = max(grad_norms)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                        "mean_grad_norm": mean_norm, "max_grad_norm": max_norm})
        print(f"epoch {epoch}: train {train_loss:.4f} | val {val_loss:.4f} | "
              f"grad norm mean {mean_norm:.2f} max {max_norm:.2f}")

        # save only if this epoch is the best so far
        val_losses = [h["val_loss"] for h in history]
        if early_stopping_epoch(val_losses) == epoch - 1:
            model.save_pretrained(best_dir)
            tok.save_pretrained(best_dir)
            print("  saved new best checkpoint")

    return pd.DataFrame(history)


# ---------- part 4: results ----------

def save_history(hist, out_dir):
    # note: all epochs still run, we just pick the best one afterwards
    best_k = early_stopping_epoch(hist["val_loss"].tolist())
    print(f"early stopping selects epoch {best_k + 1} (val loss {hist['val_loss'][best_k]:.4f})")
    hist.to_csv(os.path.join(out_dir, "t5_training_history.csv"), index=False)
    plot_learning_curves(hist, best_k, os.path.join(out_dir, "t5_loss_curve.png"))


def predict_test(test, best_dir, out_dir, device):
    # reload the best checkpoint, not whatever the last epoch left us with
    tok, model = load_t5(best_dir, device)
    articles = test["article"].astype(str).tolist()
    preds = generate(model, tok, articles, device, batch_size=64, num_beams=4)

    out = pd.DataFrame({"article": test["article"], "reference": test["headline"], "prediction": preds})
    out.to_csv(os.path.join(out_dir, "t5_predictions.csv"), index=False)
    print("wrote", len(out), "predictions")


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    train, val, test = load_data(args.data_dir, args.small)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok, model = load_t5(T5_MODEL_NAME, device)
    print("device:", device, "| params:", sum(x.numel() for x in model.parameters()))

    train_loader, val_loader = make_loaders(train, val, tok, args.batch)
    print(f"{len(train)} train / {len(val)} val / {len(test)} test | "
          f"{len(train_loader)} iterations per epoch")

    best_dir = os.path.join(args.out_dir, "t5_best")
    hist = train_model(model, tok, train_loader, val_loader, args, best_dir, device)

    save_history(hist, args.out_dir)
    predict_test(test, best_dir, args.out_dir, device)


if __name__ == "__main__":
    main()
