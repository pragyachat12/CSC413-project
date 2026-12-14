"""Score LSTM and T5-small predictions against the Lead-10 baseline.

Taken from Part 4 of notebooks/news_headline_generation.ipynb. Run from the repo root:
    python evaluate.py
"""
import argparse
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from rouge_score import rouge_scorer

parser = argparse.ArgumentParser()
parser.add_argument("--lstm", default="results/predictions/lstm_predictions.csv")
parser.add_argument("--t5", default="results/predictions/t5_predictions.csv")
parser.add_argument("--out_dir", default="results/metrics")
args = parser.parse_args()

lstm_df = pd.read_csv(args.lstm, keep_default_na=False).astype(str)
t5_df = pd.read_csv(args.t5, keep_default_na=False).astype(str)

# Both models must be scored on the same test articles, in the same order
assert lstm_df["article"].tolist() == t5_df["article"].tolist(), "Different test articles or ordering"
assert lstm_df["reference"].tolist() == t5_df["reference"].tolist(), "Different reference headlines"

articles = lstm_df["article"].tolist()
references = lstm_df["reference"].tolist()

systems = {
    "Lead-10 baseline": [" ".join(a.split()[:10]) for a in articles],
    "LSTM + Attention": lstm_df["prediction"].tolist(),
    "T5-small": t5_df["prediction"].tolist(),
}

scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

def words(text):
    return re.findall(r"<unk>|[a-z0-9]+", text.lower())

def has_repetition(text):
    w = words(text)
    bigrams = list(zip(w, w[1:]))
    return any(a == b for a, b in bigrams) or len(bigrams) != len(set(bigrams))

def has_new_number(article, pred):
    nums = lambda t: set(re.findall(r"\d+", t.replace(",", "")))
    return bool(nums(pred) - nums(article))

rows, per_example_rougeL = [], {}
for name, preds in systems.items():
    scores = [scorer.score(r, p) for r, p in zip(references, preds)]
    per_example_rougeL[name] = [s["rougeL"].fmeasure for s in scores]
    n = len(preds)
    rows.append({
        "Model": name,
        "ROUGE-1": 100 * np.mean([s["rouge1"].fmeasure for s in scores]),
        "ROUGE-2": 100 * np.mean([s["rouge2"].fmeasure for s in scores]),
        "ROUGE-L": 100 * np.mean([s["rougeL"].fmeasure for s in scores]),
        "Avg words": np.mean([len(p.split()) for p in preds]),
        "Repetition %": 100 * np.mean([has_repetition(p) for p in preds]),
        "Unknown token %": 100 * np.mean(["<unk>" in p.lower() for p in preds]),
        "New number %": 100 * np.mean([has_new_number(a, p) for a, p in zip(articles, preds)]),
        "Exact match %": 100 * np.mean([p.strip().lower() == r.strip().lower() for p, r in zip(preds, references)]),
    })

results_table = pd.DataFrame(rows).set_index("Model").round(2)

os.makedirs(args.out_dir, exist_ok=True)
results_table.to_csv(os.path.join(args.out_dir, "results_table.csv"))
print(results_table.to_string())

# Bar chart of ROUGE scores
ax = results_table[["ROUGE-1", "ROUGE-2", "ROUGE-L"]].plot(kind="bar", figsize=(8, 4.5), rot=0)
ax.set_ylabel("F1 score (%)")
ax.set_title("ROUGE Scores on the Test Set")
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(args.out_dir, "rouge_comparison.png"), dpi=300, bbox_inches="tight")
