# Evaluating LSTM and Transformer Models for News Headline Generation

## Introduction
This project investigates automatic news headline generation using two deep learning approaches: an attention-based Long Short-Term Memory (LSTM) encoder-decoder model and the pretrained T5-small Transformer model. Given a news article, each model generates a concise headline intended to capture its main information.

The project compares the models' ability to produce relevant, readable, and informative headlines using quantitative evaluation metrics and qualitative analysis. It also examines the challenges of abstractive headline generation, including information preservation, grammatical quality, repetition, and factual consistency.

## Model

## Data

### Dataset Source and Description

We use the [Inshorts English News dataset from Kaggle](https://www.kaggle.com/datasets/shivamtaneja2304/inshorts-dataset-english), which was scraped from the Inshorts News app and contains news articles covering various topics, primarily related to India. Each record consists of a short news article paired with its human-written headline. The article serves as the model input, while the headline is the target output. The dataset is distributed under the Apache 2.0 license.

The raw dataset contains 307,696 records with four fields: headline, content, news category, and date. We retain only the headline and content fields, as category and date information are not required for headline generation. No fields contain missing values. However, 230,917 records (75%) are exact duplicates of another article-headline pair. We remove these duplicates to prevent repeated examples from inflating evaluation results, leaving 76,779 unique pairs.

### Dataset Statistics and Preprocessing

Articles are relatively short and uniform in length. They average 57 words (standard deviation 4.1; range 24–61), with a 95th percentile of 60 words. Headlines average 10.3 words (standard deviation 2.2; range 3–21), with a 95th percentile of 14 words.

These short inputs make training computationally manageable. However, because the articles contain relatively little information beyond what their headlines express, the task may be easier than generating headlines from full-length news articles. Furthermore, the dataset comes from a single news outlet and focuses primarily on Indian news, limiting the diversity of topics and headline styles represented.

After deduplication, we remove excess whitespace and exclude articles outside the 1st–99th percentile of article length. This produces 76,180 article-headline pairs. The data is shuffled using a fixed random seed and divided into training, validation, and test sets using an 80/10/10 split.

For the LSTM implementation, the split files used for training contain the following examples:

| Split | Number of pairs | Purpose |
|---|---:|---|
| Training | 60,858 | Model training |
| Validation | 7,607 | Model selection and checkpoint selection |
| Test | 7,607 | Final evaluation |
| **Total** | **76,072** | |

### Model-Specific Preprocessing

For the LSTM, we construct a word-level vocabulary using the training set only. Words appearing fewer than three times are mapped to an unknown token. Each headline receives start-of-sequence and end-of-sequence tokens, and sequences are padded within batches to ensure consistent input dimensions. Articles are truncated to a maximum of 128 tokens and headlines to 30 tokens.

For T5-small, we use its pretrained tokenizer and prepend the task-specific `summarize:` prefix to each article. Inputs are truncated to 128 tokens.

Both models are intended to use the same training, validation, and test splits to ensure a fair comparison. Their final split files should be verified to confirm that the same examples are used for evaluation.

## Training

## Results

## Ethical Considerations

There are several ethical considerations associated with this project, particularly regarding data collection, representation, factual accuracy, sensitive topics, and potential misuse.

### Data Collection

The Inshorts dataset is released on Kaggle under the Apache 2.0 license, which permits its use. However, the underlying articles were originally written by Inshorts and scraped by the dataset uploader, meaning the content may still be subject to Inshorts' copyright and terms of use. We use the dataset solely for a non-commercial course project and do not redistribute it.

### Representation

All articles originate from a single news outlet and primarily cover Indian news. Consequently, the models' learning is limited to that outlet's headline style and framing of events, including which individuals, communities, and regions are represented. Their performance may not generalize to other news outlets, regions, or languages.

### Factual Accuracy

Abstractive models may generate fluent headlines containing details unsupported by the source article, such as incorrect names, numbers, or causal relationships. Such inaccuracies could contribute to misinformation. These errors may be harder to identify in fluent outputs from models such as T5. Furthermore, ROUGE measures lexical overlap rather than factual correctness, so it cannot independently establish whether a generated headline is accurate. We therefore manually review a sample of generated headlines for unsupported or misleading details.

### Sensitive Topics

The dataset includes articles covering sensitive topics such as violence, accidents, and suicide. News organizations generally follow reporting standards intended to avoid sensationalizing such events. However, models trained primarily to imitate existing headlines do not inherently understand or enforce these standards. We therefore review generated headlines involving sensitive topics separately.

### Potential Misuse

A fast headline-generation system could potentially be misused to produce clickbait or attach misleading headlines to articles at scale. Our model is intended solely as a research prototype and should not be used to publish headlines without human editorial review.

## Authors

This project was completed collaboratively by three team members, with responsibilities divided according to the different components of the implementation and evaluation.

| Team Member | Contributions |
|---|---|
| Pragya | Dataset collection, cleaning, preprocessing, train/validation/test splitting, T5-small implementation and fine-tuning, and T5 headline generation. |
| Samaah | LSTM encoder-decoder implementation with Bahdanau attention, vocabulary construction, model training and validation, hyperparameter configuration, training curve generation, checkpoint selection, and LSTM headline generation. |
| Madeeha | ROUGE evaluation implementation, baseline generation, quantitative comparison of both models, qualitative analysis of generated headlines, and evaluation of model performance. |

All team members contributed to reviewing the experimental results, interpreting model performance, and preparing the final project report.
