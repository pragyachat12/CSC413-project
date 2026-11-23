"""EDA + split for the Inshorts headline-generation data section.

Usage: python eda.py path/to/inshorts.csv
Edit ARTICLE_COL / HEADLINE_COL after the first run prints the real column names.
"""
import sys
import pandas as pd
import matplotlib.pyplot as plt

ARTICLE_COL = "Short"      # CHECK against printed columns
HEADLINE_COL = "Headline"  # CHECK against printed columns
SEED = 413

df = pd.read_csv(sys.argv[1], encoding="utf-8", on_bad_lines="skip")
print("Columns:", list(df.columns))
print("Rows:", len(df))
print("\nMissing values per column:\n", df.isna().sum())

df = df.dropna(subset=[ARTICLE_COL, HEADLINE_COL])
df[ARTICLE_COL] = df[ARTICLE_COL].astype(str).str.strip()
df[HEADLINE_COL] = df[HEADLINE_COL].astype(str).str.strip()
print("\nRows after dropping missing:", len(df))

print("Exact duplicate rows:", df.duplicated(subset=[ARTICLE_COL, HEADLINE_COL]).sum())
print("Duplicate articles:", df.duplicated(subset=[ARTICLE_COL]).sum())
print("Duplicate headlines:", df.duplicated(subset=[HEADLINE_COL]).sum())
df = df.drop_duplicates(subset=[ARTICLE_COL, HEADLINE_COL])

df["a_len"] = df[ARTICLE_COL].str.split().str.len()
df["h_len"] = df[HEADLINE_COL].str.split().str.len()
print("\nWord lengths (articles):\n", df["a_len"].describe())
print("\nWord lengths (headlines):\n", df["h_len"].describe())
print("\n95th percentile, article / headline:",
      df["a_len"].quantile(0.95), "/", df["h_len"].quantile(0.95))

# Optional: filter extreme outliers so max lengths are reasonable
lo_a, hi_a = df["a_len"].quantile(0.01), df["a_len"].quantile(0.99)
df = df[(df["a_len"].between(lo_a, hi_a)) & (df["h_len"] >= 2)]
print("Rows after outlier filter:", len(df))

# 80/10/10 split
train = df.sample(frac=0.8, random_state=SEED)
rest = df.drop(train.index)
val = rest.sample(frac=0.5, random_state=SEED)
test = rest.drop(val.index)
print("\nSplit sizes train/val/test:", len(train), len(val), len(test))

fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
ax[0].hist(df["a_len"], bins=40)
ax[0].set_xlabel("Article length (words)")
ax[0].set_ylabel("Count")
ax[1].hist(df["h_len"], bins=range(0, int(df["h_len"].max()) + 2))
ax[1].set_xlabel("Headline length (words)")
plt.tight_layout()
plt.savefig("length_hist.pdf")
print("Saved length_hist.pdf")

print("\nSample rows:")
print(df[[ARTICLE_COL, HEADLINE_COL]].head(3).to_string())
