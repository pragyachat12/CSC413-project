"""ROUGE, Lead-10 baseline, repetition checks and a manual review sheet.

Works on any predictions file with columns article, reference, prediction.
    python rouge_eval.py T5=outputs/t5_predictions.csv LSTM=outputs/lstm_predictions.csv
Also works with just one file. Outputs go to results/eval/.
"""
import os
import re
import sys

import pandas as pd
from rouge_score import rouge_scorer

OUT = "results/eval"
METRICS = ["rouge1", "rouge2", "rougeL"]
scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)


def words(text):
    return re.findall(r"<unk>|[a-z0-9]+", text.lower())


def repeats(text):
    w = words(text)
    bigrams = list(zip(w, w[1:]))
    return any(a == b for a, b in bigrams) or len(bigrams) != len(set(bigrams))


def new_number(article, pred):
    nums = lambda t: set(re.findall(r"\d+", t.replace(",", "")))
    return bool(nums(pred) - nums(article))


def main():
    if len(sys.argv) < 2 or any("=" not in a for a in sys.argv[1:]):
        raise SystemExit(__doc__)
    os.makedirs(OUT, exist_ok=True)

    base, systems = None, {}
    for arg in sys.argv[1:]:
        name, path = arg.split("=", 1)
        df = pd.read_csv(path, keep_default_na=False).astype(str)
        if base is None:
            base = df[["article", "reference"]]
        elif not base.equals(df[["article", "reference"]]):
            raise SystemExit(f"{path} has a different test set or row order than the first file.")
        systems[name] = df["prediction"].tolist()

    articles, refs = base["article"].tolist(), base["reference"].tolist()
    systems = {"Lead-10": [" ".join(a.split()[:10]) for a in articles], **systems}

    rows, rougel = [], {}
    for name, preds in systems.items():
        s = [scorer.score(r, p) for r, p in zip(refs, preds)]
        row = {"Model": name}
        for m, label in zip(METRICS, ["ROUGE-1", "ROUGE-2", "ROUGE-L"]):
            row[label] = round(100 * sum(x[m].fmeasure for x in s) / len(s), 2)
        rougel[name] = [x["rougeL"].fmeasure for x in s]
        n = len(preds)
        row["Avg words"] = round(sum(len(p.split()) for p in preds) / n, 1)
        row["Repetition %"] = round(100 * sum(map(repeats, preds)) / n, 2)
        row["Unknown token %"] = round(100 * sum("<unk>" in p.lower() for p in preds) / n, 2)
        row["New number %"] = round(100 * sum(map(new_number, articles, preds)) / n, 2)
        row["Exact match %"] = round(100 * sum(p.strip().lower() == r.strip().lower() for p, r in zip(preds, refs)) / n, 2)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(f"{OUT}/results_table.csv", index=False)
    print(table.to_string(index=False))

    # side by side examples; 50 random rows to label by hand
    side = base.copy()
    for name, preds in systems.items():
        side[name] = preds
    sample = side.sample(min(50, len(side)), random_state=413)
    for name in list(systems)[1:]:
        sample[f"{name}_made_up (y/n)"] = ""
        sample[f"{name}_bad_grammar (y/n)"] = ""
    sample.to_csv(f"{OUT}/manual_review.csv", index_label="test_row")

    last = list(systems)[1]  # rank examples by the first model given
    order = sorted(range(len(refs)), key=lambda i: rougel[last][i])
    picks = order[-3:][::-1] + order[:3]
    side.iloc[picks].to_csv(f"{OUT}/examples.csv", index_label="test_row")
    print(f"\nSaved results_table.csv, examples.csv and manual_review.csv in {OUT}/")


if __name__ == "__main__":
    main()
