"""Clean the Inshorts data and save train/val/test CSVs for the whole group.

Usage: python3 prep_data.py english_news_dataset.csv
Outputs: train.csv, val.csv, test.csv (columns: article, headline)
"""
import sys
import pandas as pd

ARTICLE_COL = "Content"
HEADLINE_COL = "Headline"
SEED = 413

df = pd.read_csv(sys.argv[1], encoding="utf-8", on_bad_lines="skip")
print("Raw rows:", len(df))

df = df.dropna(subset=[ARTICLE_COL, HEADLINE_COL])
df[ARTICLE_COL] = df[ARTICLE_COL].astype(str).str.strip()
df[HEADLINE_COL] = df[HEADLINE_COL].astype(str).str.strip()
print("After dropping missing:", len(df))

# Dedupe on the article only, so no article can end up in two splits
df = df.drop_duplicates(subset=[ARTICLE_COL])
print("After removing duplicate articles:", len(df))

df["a_len"] = df[ARTICLE_COL].str.split().str.len()
df["h_len"] = df[HEADLINE_COL].str.split().str.len()

lo, hi = df["a_len"].quantile(0.01), df["a_len"].quantile(0.99)
df = df[df["a_len"].between(lo, hi) & (df["h_len"] >= 2)]
print("After length filter:", len(df))

df = df.rename(columns={ARTICLE_COL: "article", HEADLINE_COL: "headline"})
df = df[["article", "headline"]]

# 80/10/10 split with a fixed seed
train = df.sample(frac=0.8, random_state=SEED)
rest = df.drop(train.index)
val = rest.sample(frac=0.5, random_state=SEED)
test = rest.drop(val.index)

train.to_csv("train.csv", index=False)
val.to_csv("val.csv", index=False)
test.to_csv("test.csv", index=False)
print("Saved. Train/val/test sizes:", len(train), len(val), len(test))
