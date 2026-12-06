import json
import random
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from models.lstm import Encoder, Attention, Decoder, Seq2Seq


# ==========================================
# 1. Configuration
# ==========================================

SEED = 42

EMBEDDING_DIM = 256
HIDDEN_DIM = 256
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 10

MAX_ARTICLE_LEN = 128
MAX_HEADLINE_LEN = 30
MIN_WORD_FREQ = 3

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
SOS_TOKEN = "<sos>"
EOS_TOKEN = "<eos>"

PAD_IDX = 0
UNK_IDX = 1
SOS_IDX = 2
EOS_IDX = 3

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

best_model_path = OUTPUT_DIR / "best_lstm_model.pt"


# ==========================================
# 2. Reproducibility and Device
# ==========================================

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print(f"Using device: {device}")


# ==========================================
# 3. Load Dataset
# ==========================================

train_df = pd.read_csv(DATA_DIR / "train.csv")
val_df = pd.read_csv(DATA_DIR / "val.csv")
test_df = pd.read_csv(DATA_DIR / "test.csv")

# Check required columns
required_columns = {"article", "headline"}

for name, df in [
    ("Training", train_df),
    ("Validation", val_df),
    ("Test", test_df),
]:
    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{name} dataset is missing columns: {missing_columns}"
        )

# Remove missing text entries
train_df = train_df.dropna(subset=["article", "headline"])
val_df = val_df.dropna(subset=["article", "headline"])
test_df = test_df.dropna(subset=["article", "headline"])

# Convert text columns to strings
for df in [train_df, val_df, test_df]:
    df["article"] = df["article"].astype(str)
    df["headline"] = df["headline"].astype(str)

train_articles = train_df["article"].tolist()
train_headlines = train_df["headline"].tolist()

val_articles = val_df["article"].tolist()
val_headlines = val_df["headline"].tolist()

test_articles = test_df["article"].tolist()
test_headlines = test_df["headline"].tolist()

print("\nDataset sizes:")
print(f"Training: {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test: {len(test_df)}")


# ==========================================
# 4. Tokenization
# ==========================================

def tokenize(text):
    """
    Convert text to lowercase tokens.
    Preserve punctuation as separate tokens.
    """
    return re.findall(r"\b\w+\b|[^\w\s]", str(text).lower())


# ==========================================
# 5. Vocabulary
# ==========================================

class Vocabulary:

    def __init__(self, min_freq=MIN_WORD_FREQ):
        self.min_freq = min_freq

        self.word2idx = {
            PAD_TOKEN: PAD_IDX,
            UNK_TOKEN: UNK_IDX,
            SOS_TOKEN: SOS_IDX,
            EOS_TOKEN: EOS_IDX,
        }

        self.idx2word = {
            index: word
            for word, index in self.word2idx.items()
        }

    def build(self, texts):
        counter = Counter()

        for text in texts:
            counter.update(tokenize(text))

        for word, frequency in counter.items():
            if frequency >= self.min_freq:
                if word not in self.word2idx:
                    index = len(self.word2idx)

                    self.word2idx[word] = index
                    self.idx2word[index] = word

    def encode(self, tokens):
        return [
            self.word2idx.get(token, UNK_IDX)
            for token in tokens
        ]

    def decode(self, indices):
        return [
            self.idx2word.get(index, UNK_TOKEN)
            for index in indices
        ]

    def __len__(self):
        return len(self.word2idx)


# Build vocabulary using training data only
vocab = Vocabulary(min_freq=MIN_WORD_FREQ)

vocab.build(
    train_articles + train_headlines
)

VOCAB_SIZE = len(vocab)

print(f"\nVocabulary size: {VOCAB_SIZE}")


# Save vocabulary
with open(
    OUTPUT_DIR / "lstm_vocabulary.json",
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        vocab.word2idx,
        f,
        ensure_ascii=False,
        indent=2,
    )


# ==========================================
# 6. Dataset
# ==========================================

class NewsHeadlineDataset(Dataset):

    def __init__(
        self,
        articles,
        headlines,
        vocab,
        max_article_len=MAX_ARTICLE_LEN,
        max_headline_len=MAX_HEADLINE_LEN,
    ):
        self.articles = articles
        self.headlines = headlines
        self.vocab = vocab

        self.max_article_len = max_article_len
        self.max_headline_len = max_headline_len

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, index):

        article_tokens = tokenize(self.articles[index])
        headline_tokens = tokenize(self.headlines[index])

        # Encode article and append EOS
        article_ids = self.vocab.encode(article_tokens)
        article_ids = article_ids[:self.max_article_len - 1]
        article_ids.append(EOS_IDX)

        # Encode headline with SOS and EOS
        headline_ids = self.vocab.encode(headline_tokens)
        headline_ids = headline_ids[:self.max_headline_len - 2]

        headline_ids = (
            [SOS_IDX] + headline_ids + [EOS_IDX]
        )

        return (
            torch.tensor(article_ids, dtype=torch.long),
            torch.tensor(headline_ids, dtype=torch.long),
        )


# ==========================================
# 7. Collate Function
# ==========================================

def collate_fn(batch):

    articles, headlines = zip(*batch)

    articles = pad_sequence(
        articles,
        batch_first=True,
        padding_value=PAD_IDX,
    )

    headlines = pad_sequence(
        headlines,
        batch_first=True,
        padding_value=PAD_IDX,
    )

    return articles, headlines


# ==========================================
# 8. DataLoaders
# ==========================================

train_dataset = NewsHeadlineDataset(
    train_articles,
    train_headlines,
    vocab,
)

val_dataset = NewsHeadlineDataset(
    val_articles,
    val_headlines,
    vocab,
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_fn,
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_fn,
)

print("\nDataLoader information:")
print(f"Training batches: {len(train_loader)}")
print(f"Validation batches: {len(val_loader)}")


# ==========================================
# 9. Initialize Model
# ==========================================

encoder = Encoder(
    VOCAB_SIZE,
    EMBEDDING_DIM,
    HIDDEN_DIM,
)

attention = Attention(HIDDEN_DIM)

decoder = Decoder(
    VOCAB_SIZE,
    EMBEDDING_DIM,
    HIDDEN_DIM,
    attention,
)

model = Seq2Seq(
    encoder,
    decoder,
).to(device)

total_parameters = sum(
    parameter.numel()
    for parameter in model.parameters()
)

print(f"\nModel parameters: {total_parameters:,}")


# ==========================================
# 10. Optimizer and Loss Function
# ==========================================

optimizer = optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

criterion = nn.CrossEntropyLoss(
    ignore_index=PAD_IDX
)


# ==========================================
# 11. Training Function
# ==========================================

def train_epoch(model, loader, optimizer, criterion):

    model.train()

    epoch_loss = 0

    for src, trg in loader:

        src = src.to(device)
        trg = trg.to(device)

        optimizer.zero_grad()

        outputs = model(
            src,
            trg,
            teacher_forcing_ratio=0.5,
        )

        # Exclude SOS position from loss calculation
        outputs = outputs[:, 1:, :].reshape(
            -1,
            outputs.size(-1),
        )

        targets = trg[:, 1:].reshape(-1)

        loss = criterion(outputs, targets)

        loss.backward()

        # Prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )

        optimizer.step()

        epoch_loss += loss.item()

    return epoch_loss / len(loader)


# ==========================================
# 12. Evaluation Function
# ==========================================

def evaluate_epoch(model, loader, criterion):

    model.eval()

    epoch_loss = 0

    with torch.no_grad():

        for src, trg in loader:

            src = src.to(device)
            trg = trg.to(device)

            outputs = model(
                src,
                trg,
                teacher_forcing_ratio=0.0,
            )

            outputs = outputs[:, 1:, :].reshape(
                -1,
                outputs.size(-1),
            )

            targets = trg[:, 1:].reshape(-1)

            loss = criterion(outputs, targets)

            epoch_loss += loss.item()

    return epoch_loss / len(loader)


# ==========================================
# 13. Training Loop
# ==========================================

best_val_loss = float("inf")

train_losses = []
val_losses = []

for epoch in range(NUM_EPOCHS):

    print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

    train_loss = train_epoch(
        model,
        train_loader,
        optimizer,
        criterion,
    )

    val_loss = evaluate_epoch(
        model,
        val_loader,
        criterion,
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    # Save the model with the lowest validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            best_model_path,
        )

        print("Saved new best model.")

    print(f"Training Loss: {train_loss:.4f}")
    print(f"Validation Loss: {val_loss:.4f}")


print("\nTraining complete!")
print(f"Best validation loss: {best_val_loss:.4f}")


# ==========================================
# 14. Save Training History
# ==========================================

training_history = pd.DataFrame({
    "epoch": range(1, len(train_losses) + 1),
    "training_loss": train_losses,
    "validation_loss": val_losses,
})

training_history.to_csv(
    OUTPUT_DIR / "lstm_training_history.csv",
    index=False,
)


# ==========================================
# 15. Plot Training and Validation Loss
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    marker="o",
    label="Training Loss",
)

plt.plot(
    range(1, len(val_losses) + 1),
    val_losses,
    marker="o",
    label="Validation Loss",
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("LSTM Training and Validation Loss")
plt.xticks(range(1, len(train_losses) + 1))
plt.legend()
plt.grid(True)

plt.savefig(
    OUTPUT_DIR / "lstm_loss_curve.png",
    dpi=300,
    bbox_inches="tight",
)

plt.show()
plt.close()


# ==========================================
# 16. Load Best Model Checkpoint
# ==========================================

model.load_state_dict(
    torch.load(
        best_model_path,
        map_location=device,
        weights_only=True,
    )
)

model.eval()


# ==========================================
# 17. Headline Generation
# ==========================================

def generate_headline(
    model,
    article,
    vocab,
    max_length=MAX_HEADLINE_LEN,
):
    """
    Generate a headline using greedy decoding.
    """

    model.eval()

    tokens = tokenize(article)

    article_ids = vocab.encode(tokens)
    article_ids = article_ids[:MAX_ARTICLE_LEN - 1]
    article_ids.append(EOS_IDX)

    src = torch.tensor(
        article_ids,
        dtype=torch.long,
        device=device,
    ).unsqueeze(0)

    with torch.no_grad():

        encoder_outputs, hidden, cell = model.encoder(src)

        hidden = hidden[-1]
        cell = cell[-1]

        src_mask = src != PAD_IDX

        input_token = torch.tensor(
            [SOS_IDX],
            dtype=torch.long,
            device=device,
        )

        generated_tokens = []

        for _ in range(max_length):

            prediction, hidden, cell, _ = model.decoder(
                input_token,
                hidden,
                cell,
                encoder_outputs,
                src_mask,
            )

            predicted_token = prediction.argmax(dim=1).item()

            if predicted_token == EOS_IDX:
                break

            # Exclude special tokens from the generated headline
            if predicted_token not in (
                PAD_IDX,
                SOS_IDX,
                UNK_IDX,
            ):
                generated_tokens.append(predicted_token)

            input_token = torch.tensor(
                [predicted_token],
                dtype=torch.long,
                device=device,
            )

    words = vocab.decode(generated_tokens)

    return " ".join(words)


# ==========================================
# 18. Generate Test Predictions
# ==========================================

print("\nGenerating test predictions...")

lstm_predictions = [
    generate_headline(model, article, vocab)
    for article in test_articles
]


# ==========================================
# 19. Export Predictions
# ==========================================

lstm_results = pd.DataFrame({
    "article": test_articles,
    "reference": test_headlines,
    "prediction": lstm_predictions,
})

predictions_path = OUTPUT_DIR / "lstm_predictions.csv"

lstm_results.to_csv(
    predictions_path,
    index=False,
    encoding="utf-8",
)


# ==========================================
# 20. Completion Summary
# ==========================================

print(f"\nSaved {len(lstm_results)} test predictions.")
print(f"Best model: {best_model_path}")
print(f"Training history: {OUTPUT_DIR / 'lstm_training_history.csv'}")
print(f"Loss curve: {OUTPUT_DIR / 'lstm_loss_curve.png'}")
print(f"Vocabulary: {OUTPUT_DIR / 'lstm_vocabulary.json'}")
print(f"Predictions: {predictions_path}")

print(f"\nAll outputs saved in: {OUTPUT_DIR}")
