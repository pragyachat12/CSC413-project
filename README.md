# Evaluating LSTM and Transformer Models for News Headline Generation

## Table of Contents

- [Introduction](#introduction)
- [Models](#models)
  - [LSTM Encoder-Decoder with Bahdanau Attention](#lstm-encoder-decoder-with-bahdanau-attention)
  - [T5-small Transformer](#t5-small-transformer)
- [Data](#data)
  - [Dataset Source and Description](#dataset-source-and-description)
  - [Dataset Statistics and Preprocessing](#dataset-statistics-and-preprocessing)
  - [Model-Specific Preprocessing](#model-specific-preprocessing)
- [Training](#training)
- [Results](#results)
  - [Quantitative Evaluation](#quantitative-evaluation)
  - [Qualitative Evaluation](#qualitative-evaluation)
- [Ethical Considerations](#ethical-considerations)
  - [Data Collection](#data-collection)
  - [Representation](#representation)
  - [Factual Accuracy](#factual-accuracy)
  - [Sensitive Topics](#sensitive-topics)
  - [Potential Misuse](#potential-misuse)
- [Installation and Usage](#installation-and-usage)
- [Repository Structure](#repository-structure)
- [Authors](#authors)

## Introduction
This project investigates automatic news headline generation using two deep learning approaches: an attention-based Long Short-Term Memory (LSTM) encoder-decoder model and the pretrained T5-small Transformer model. Given a news article, each model generates a concise headline intended to capture its main information.

The project compares the models' ability to produce relevant, readable, and informative headlines using quantitative evaluation metrics and qualitative analysis. It also examines challenges associated with abstractive headline generation, including information preservation, grammatical quality, repetition, and factual consistency.

## Models

We implement and compare two sequence-to-sequence approaches:

### LSTM Encoder-Decoder with Bahdanau Attention

The first model is an LSTM encoder-decoder architecture with additive (Bahdanau) attention. The encoder processes the input article and produces a sequence of hidden states. At each decoding step, the attention mechanism calculates weights over the encoder outputs, allowing the decoder to focus on relevant parts of the article when generating each headline token.

The model is trained from scratch using a word-level vocabulary constructed from the training data.

**Key configuration**:
- Embedding dimension: 256
- Hidden dimension: 256
- Batch size: 64
- Optimizer: Adam
- Learning rate: 0.001
- Training epochs: 10
- Teacher forcing ratio: 0.5
- Dropout: 0.3

The best checkpoint is selected based on validation loss.

### T5-small Transformer

The second model is T5-small, a pretrained Transformer encoder-decoder model fine-tuned for news headline generation. T5 treats headline generation as a text-to-text task, using the article as input and its corresponding headline as the target output.

The pretrained tokenizer is used to process the input articles, with the task-specific summarize: prefix added before tokenization. Fine-tuning allows the model to adapt its pretrained language representations to the headline-generation task.

## Data

### Dataset Source and Description

We use the [Inshorts English News dataset from Kaggle](https://www.kaggle.com/datasets/shivamtaneja2304/inshorts-dataset-english), which was scraped from the Inshorts News app and contains news articles covering various topics, primarily related to India. Each record consists of a short news article paired with its human-written headline. The article serves as the model input, while the headline is the target output. The dataset is distributed under the Apache 2.0 license.

The raw dataset contains 307,696 records with four fields: headline, content, news category, and date. We retain only the headline and content fields, as category and date information are not required for headline generation. No fields contain missing values. However, 230,917 records (75%) are exact duplicates of another article-headline pair. We remove these duplicates to prevent repeated examples from inflating evaluation results, leaving 76,779 unique pairs.

### Dataset Statistics and Preprocessing

Articles are relatively short and uniform in length. They average 57 words (standard deviation 4.1; range 24–61), with a 95th percentile of 60 words. Headlines average 10.3 words (standard deviation 2.2; range 3–21), with a 95th percentile of 14 words.

These short inputs make training computationally manageable. However, because the articles contain relatively little information beyond what their headlines express, the task may be easier than generating headlines from full-length news articles. Furthermore, the dataset comes from a single news outlet and focuses primarily on Indian news, limiting the diversity of topics and headline styles represented.

After deduplication, we remove excess whitespace and exclude articles outside the 1st–99th percentile of article length. This produces 76,180 article-headline pairs. The data is shuffled using a fixed random seed and divided into training, validation, and test sets using an 80/10/10 split.

The current LSTM split files contain the following examples:

| Split | Number of pairs | Purpose |
|---|---:|---|
| Training | 60,858 | Model training |
| Validation | 7,607 | Model selection and checkpoint selection |
| Test | 7,607 | Final evaluation |
| **Total** | **76,072** | |

### Model-Specific Preprocessing

For the LSTM, we construct a word-level vocabulary using the training set only. Words appearing fewer than three times are mapped to an unknown token. Each headline receives start-of-sequence and end-of-sequence tokens, and sequences are padded within batches to ensure consistent input dimensions. Articles are truncated to a maximum of 128 tokens and headlines to 30 tokens.

For T5-small, we use its pretrained tokenizer and prepend the task-specific `summarize:` prefix to each article. Inputs are truncated to 128 tokens.

Both models are intended to use the same training, validation, and test splits to ensure a fair comparison. The split files should be verified to confirm that both models are evaluated on the same test examples.

## Training

Both models are trained using their respective preprocessing pipelines and model architectures.

### LSTM Training

The LSTM encoder-decoder model with Bahdanau attention is trained from scratch using the Adam optimizer and cross-entropy loss. A teacher forcing ratio of 0.5 is used during training. The model is trained for 10 epochs, and the checkpoint with the lowest validation loss is selected for test-set prediction.

### T5-small Fine Tuning

T5-small is fine-tuned using the pretrained model and tokenizer. The article is provided as input, and the corresponding reference headline is used as the target sequence. The fine-tuned model is subsequently used to generate headlines for the test set.

## Results

The models are evaluated using both quantitative and qualitative approaches.

### Quantitative Evaluation

We use ROUGE-1, ROUGE-2, and ROUGE-L to measure the overlap between generated headlines and reference headlines:

- ROUGE-1: Measures unigram overlap.
- ROUGE-2: Measures bigram overlap.
- ROUGE-L: Measures the longest common subsequence between generated and reference headlines.

### Qualitative Evaluation

We also compare generated headlines against reference headlines for selected test articles. This allows us to examine differences in relevance, readability, information preservation, repetition, and factual consistency that may not be fully captured by automatic evaluation metrics.

_Insert the final ROUGE comparison table and selected qualitative examples here._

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

A fast headline-generation system could potentially be misused to produce clickbait or attach misleading headlines to articles at scale. Our models are intended solely as research prototypes and should not be used to publish headlines without human editorial review.

## Installation and Usage

### Environment

Model training and experimentation were conducted using [Google Colab](https://colab.research.google.com/), which provided the Python environment and computational resources required to train and fine-tune the models.

The project dependencies are listed in `requirements.txt`.

### Running the Project

To reproduce the experiments:

1. Open the project notebooks in Google Colab.
2. Upload or mount the dataset files.
3. Install the required dependencies.
4. Run the preprocessing and training steps.
5. Generate predictions and evaluate the models using ROUGE.

The main project scripts are:

| Script | Description |
|---|---|
| `prep_data.py` | Cleans and splits the dataset. |
| `preprocess.py` | Handles text preprocessing and tokenization. |
| `train_lstm.py` | Trains the LSTM encoder-decoder model. |
| `train_t5.py` | Fine-tunes the T5-small model. |
| `evaluate.py` | Evaluates generated headlines. |
| `eda.py` | Performs exploratory data analysis. |

Individual scripts can also be executed in a local Python environment if the required dependencies and computational resources are available.

## Repository Structure

```text
├── data/
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
│
├── models/
│   ├── __init__.py
│   ├── lstm.py
│   └── t5.py
│
├── results/
│   ├── figures/
│   │   └── lstm_loss_curve.png
│   ├── predictions/
│   │   └── lstm_predictions.csv
│   └── metrics/
│
├── notebooks/
│   └── news_headline_generation.ipynb
│
├── rouge_eval/
├── eda.py
├── prep_data.py
├── preprocess.py
├── train_lstm.py
├── train_t5.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Authors

This project was completed collaboratively by three team members, with responsibilities divided across dataset preparation, model implementation, training, and evaluation.

| Team Member | Contributions |
|---|---|
| Pragya | Dataset collection, cleaning, preprocessing, train/validation/test splitting, T5-small implementation and fine-tuning, and T5 headline generation. |
| Samaah | LSTM encoder-decoder implementation with Bahdanau attention, vocabulary construction, model training and validation, hyperparameter configuration, training curve generation, checkpoint selection, and LSTM headline generation. |
| Madeeha | ROUGE evaluation implementation, baseline generation, quantitative comparison of both models, qualitative analysis of generated headlines, and evaluation of model performance. |

All team members contributed to reviewing and interpreting the experimental results and preparing the final project report.
