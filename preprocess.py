"""Text preprocessing for the LSTM model: tokenizer, vocabulary, dataset and padding.

Taken from notebooks/news_headline_generation.ipynb.
"""
import re
from collections import Counter

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

MAX_ARTICLE_LEN = 128
MAX_HEADLINE_LEN = 30
MIN_WORD_FREQ = 3

PAD_TOKEN, UNK_TOKEN, SOS_TOKEN, EOS_TOKEN = "<pad>", "<unk>", "<sos>", "<eos>"
PAD_IDX, UNK_IDX, SOS_IDX, EOS_IDX = 0, 1, 2, 3


def tokenize(text):
    """
    Convert text into lowercase word tokens.
    """
    text = str(text).lower()

    # Separate words and punctuation
    tokens = re.findall(r"\b\w+\b|[^\w\s]", text)

    return tokens


class Vocabulary:

    def __init__(self, min_freq=3):

        self.min_freq = min_freq

        # Reserve indices for special tokens
        self.word2idx = {
            PAD_TOKEN: 0,
            UNK_TOKEN: 1,
            SOS_TOKEN: 2,
            EOS_TOKEN: 3
        }

        self.idx2word = {
            0: PAD_TOKEN,
            1: UNK_TOKEN,
            2: SOS_TOKEN,
            3: EOS_TOKEN
        }

    def build(self, articles, headlines):

        counter = Counter()

        # Count words in training articles
        for article in articles:
            counter.update(tokenize(article))

        # Count words in training headlines
        for headline in headlines:
            counter.update(tokenize(headline))

        # Add words that meet the minimum frequency
        for word, count in counter.items():

            if count >= self.min_freq and word not in self.word2idx:

                idx = len(self.word2idx)

                self.word2idx[word] = idx
                self.idx2word[idx] = word

        print("Vocabulary size:", len(self.word2idx))

    def encode(self, tokens):

        return [
            self.word2idx.get(token, UNK_IDX)
            for token in tokens
        ]

    def decode(self, indices):

        return [
            self.idx2word.get(idx, UNK_TOKEN)
            for idx in indices
        ]

    def __len__(self):
        return len(self.word2idx)


class NewsHeadlineDataset(Dataset):

    def __init__(self, articles, headlines, vocab):
        self.articles = articles
        self.headlines = headlines
        self.vocab = vocab

    def __len__(self):
        return len(self.articles)

    def __getitem__(self, idx):

        # Tokenize article and headline
        article_tokens = tokenize(self.articles[idx])
        headline_tokens = tokenize(self.headlines[idx])

        # Convert article words into IDs
        article_ids = self.vocab.encode(article_tokens)

        # Truncate article and append EOS
        article_ids = article_ids[:MAX_ARTICLE_LEN - 1]
        article_ids.append(EOS_IDX)

        # Convert headline words into IDs
        headline_ids = self.vocab.encode(headline_tokens)

        # Reserve space for SOS and EOS
        headline_ids = headline_ids[:MAX_HEADLINE_LEN - 2]

        # Add start and end tokens
        headline_ids = (
            [SOS_IDX] + headline_ids + [EOS_IDX]
        )

        return (
            torch.tensor(article_ids, dtype=torch.long),
            torch.tensor(headline_ids, dtype=torch.long)
        )


def collate_fn(batch):

    # Separate articles and headlines
    articles, headlines = zip(*batch)

    # Pad sequences to the longest sequence in the batch
    articles = pad_sequence(
        articles,
        batch_first=True,
        padding_value=PAD_IDX
    )

    headlines = pad_sequence(
        headlines,
        batch_first=True,
        padding_value=PAD_IDX
    )

    return articles, headlines
