import torch
from transformers import T5TokenizerFast, T5ForConditionalGeneration


T5_MODEL_NAME = "t5-small"
T5_PREFIX = "summarize: "
T5_MAX_IN = 128   # max tokens for the article
T5_MAX_OUT = 48   # as the headlines are short in length


def load_t5(path=T5_MODEL_NAME, device="cpu"):
    # path can be the model name or a folder with a saved checkpoint
    tokenizer = T5TokenizerFast.from_pretrained(path)
    model = T5ForConditionalGeneration.from_pretrained(path)
    model = model.to(device)
    return tokenizer, model

def tokenize_articles(tokenizer, articles):
    # add the task prefix, then pad to the longest article in the batch
    inputs = [T5_PREFIX + a for a in articles]
    return tokenizer(
        inputs,
        max_length=T5_MAX_OUT,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )


def tokenize_headlines(tokenizer, headlines):
    # same idea for the targets
    labels = tokenizer(
        text_target=headlines,
        max_length=T5_MAX_OUT,
        truncation=True,
        padding=True,
        return_tensors="pt",
    ).input_ids

    labels[labels == tokenizer.pad_token_id] = -100
    return labels


def make_collate(tokenizer):
    # wrapper so that collate can use the tokenizer
    def collate(batch):
        articles = [article for article, headline in batch]
        headlines = [headline for article, headline in batch]

        enc = tokenize_articles(tokenizer, articles)
        enc["labels"] = tokenize_headlines(tokenizer, headlines)
        return enc

    return collate

def encode_batch(tokenizer, batch_articles, device):
    # needs the same prefix as in training
    chunk = [T5_PREFIX + a for a in batch_articles]

    enc = tokenizer(
        chunk,
        max_length=T5_MAX_IN,
        truncation=True,
        padding=True,
        return_tensors="pt",
    )
    return enc.to(device)

def decode_batch(model, tokenizer, enc, num_beams):
    # no gradients needed for inference
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=T5_MAX_OUT,
            num_beams=num_beams,  
            early_stopping=True,
        )

    # turn token ids back into text
    return tokenizer.batch_decode(out, skip_special_tokens=True)

def generate(model, tokenizer, articles, device, batch_size=64, num_beams=4):
    model.eval()  
    outputs = []

    # go through in batches
    for start in range(0, len(articles), batch_size):
        batch_articles = articles[start:start + batch_size]
        enc = encode_batch(tokenizer, batch_articles, device)
        outputs.extend(decode_batch(model, tokenizer, enc, num_beams))

    return outputs
