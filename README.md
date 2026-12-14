# Evaluating LSTM and Transformer Models for News Headline Generation

## Table of Contents

- [Introduction](#introduction)
- [Models](#models)
  - [LSTM Encoder-Decoder with Bahdanau Attention](#lstm-encoder-decoder-with-bahdanau-attention)
  - [T5-small Transformer](#t5-small-transformer)
  - [Model Architecture Diagram](#model-architecture-diagram)
  - [Parameter Count](#parameter-count)
  - [Example Predictions](#example-predictions)
- [Data](#data)
  - [Dataset Source and Description](#dataset-source-and-description)
  - [Dataset Statistics](#dataset-statistics)
  - [Dataset Preprocessing](#dataset-preprocessing)
  - [Train, Validation, and Test Split](#train-validation-and-test-split)
- [Training](#training)
  - [LSTM Training](#lstm-training)
  - [T5-small Fine-Tuning](#t5-small-fine-tuning)
  - [Hyperparameter Selection](#hyperparameter-selection)
  - [Training Curve](#training-curve)
- [Results](#results)
  - [Evaluation Metrics](#evaluation-metrics)
  - [Quantitative Evaluation](#quantitative-evaluation)
  - [Qualitative Evaluation](#qualitative-evaluation)
  - [Performance Analysis](#performance-analysis)
- [Ethical Considerations](#ethical-considerations)
- [Limitations](#limitations)
- [Potential Improvements](#potential-improvements)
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

### Model Architecture Diagram

The following diagram illustrates the overall workflow of our news headline generation system, including the LSTM encoder-decoder with Bahdanau attention and the pretrained T5-small Transformer. Both models receive the same input articles and generate headlines, which are evaluated against the reference headlines using ROUGE metrics.

![Model Architecture](results/figures/model-architecture.png)

**Figure 1.** Overall architecture of the news headline generation system, showing the two model pipelines and their evaluation.

### Parameter Count

The LSTM encoder-decoder model contains 52,979,749 trainable parameters.

These parameters come from the learnable components of the architecture:

- **Embedding layer**: Learns vector representations for words in the vocabulary.
- **Encoder LSTM**: Learns weights and biases for the input-to-hidden and hidden-to-hidden transformations used to process the article.
- **Attention mechanism**: Learns parameters used to calculate alignment scores between encoder hidden states and the decoder hidden state.
- **Decoder LSTMCell**: Learns weights and biases used to update the decoder's hidden and cell states.
- **Output projection layer**: Learns weights and biases that map decoder representations to vocabulary scores.

T5-small contains 60,506,624 parameters (about 60.5M), all of which are updated during fine-tuning. The LSTM count above does not include the pretrained T5-small model.

### Example Predictions

To evaluate the models qualitatively, we examine two examples from the test set: one successful prediction and one unsuccessful prediction. Each example compares the generated headlines from the Lead-10 baseline, LSTM with Bahdanau attention, and T5-small against the reference headline.

#### Successful Example

**Original Article:**

> India did a double in men's 10,000m race at ongoing 19th Asian Games, winning both silver and bronze medals. Kartik Kumar bagged silver medal by clocking 28:15.38, while Gulveer Singh won the bronze medal by clocking 28:17.21. Bahrain's Birhanu Balew bagged gold medal in the event, clocking 28:13.62.

**Reference Headline:**

India do a double in men's 10,000m race at Asian Games, bag silver & bronze

**Generated Headlines:**

| Model | Generated Headline |
|---|---|
| Lead-10 baseline | India did a double in men's 10,000m race at ongoing |
| LSTM + Attention | india bag silver medal in men ' s at 19th asian games |
| T5-small | India win both silver and bronze in men's 10,000m race at Asian Games |

**Analysis:**

T5-small captures the main event, including both medals, and reads like a natural headline. The LSTM identifies the topic and the silver medal but misses the bronze and drops the name of the event. The Lead-10 baseline shares many words with the reference but stops before mentioning any medals.

#### Unsuccessful Example

**Original Article:**

> Apple has announced its newest flagship smartwatch, Apple Watch Ultra 2. The watch has an upgraded display, rated for 3,000 nits, which Apple says is the brightest display an Apple Watch has ever had. It offers 36 hours on a single charge and up to 72 hours in low-power mode. The price of Apple Watch Ultra 2 starts at $799.

**Reference Headline:**

Apple Watch Ultra 2 with 'brightest display ever' launched at starting price of $799

**Generated Headlines:**

| Model | Generated Headline |
|---|---|
| Lead-10 baseline | Apple has announced its newest flagship smartwatch, Apple Watch Ultra |
| LSTM + Attention | apple launches its first - powered falcon , 000 - |
| T5-small | Apple announces its newest flagship smartwatch, Watch Ultra 2 |

**Analysis:**

The LSTM starts correctly with an Apple launch but then produces unrelated and incoherent words. T5-small is fluent and identifies the product, but leaves out the display and price, which are the main points of the reference headline.

These examples highlight the differences between the models and demonstrate why qualitative evaluation is important alongside ROUGE scores. While quantitative metrics measure lexical overlap with reference headlines, examining individual predictions provides additional insight into relevance, readability, and information preservation.

## Data

### Dataset Source and Description

We use the [Inshorts English News dataset from Kaggle](https://www.kaggle.com/datasets/shivamtaneja2304/inshorts-dataset-english), which was scraped from the Inshorts News app and contains news articles covering various topics, primarily related to India.

Each record consists of a short news article paired with its human-written headline. The article serves as the model input, while the headline is the target output. The dataset is distributed under the Apache 2.0 license.

The raw dataset contains 307,696 records with four fields: headline, content, news category, and date. We retain only the headline and content fields, as category and date information are not required for headline generation. No fields contain missing values.

However, 231,025 records (approximately 75%) contain an article that is duplicated elsewhere in the dataset. We remove these duplicates to prevent repeated examples from inflating evaluation results, leaving 76,671 unique pairs.

### Dataset Statistics

Articles are relatively short and uniform in length. They average 57 words (standard deviation 4.1; range 24–61), with a 95th percentile of 60 words. Headlines average 10.3 words (standard deviation 2.2; range 3–21), with a 95th percentile of 14 words.

These short inputs make training computationally manageable. However, because the articles contain relatively little information beyond what their headlines express, the task may be easier than generating headlines from full-length news articles. Furthermore, the dataset comes from a single news outlet and focuses primarily on Indian news, limiting the diversity of topics and headline styles represented.

### Dataset Preprocessing

After deduplication, we remove excess whitespace and exclude articles outside the 1st–99th percentile of article length. This produces 76,072 article-headline pairs before splitting. The data is shuffled using a fixed random seed before being divided into training, validation, and test sets.

For the **LSTM**, we construct a word-level vocabulary using the training set only. Words appearing fewer than three times are mapped to an unknown token. Each headline receives start-of-sequence and end-of-sequence tokens, and sequences are padded within batches to ensure consistent input dimensions. Articles are truncated to a maximum of 128 tokens and headlines to 30 tokens.

For **T5-small**, we use its pretrained tokenizer and prepend the task-specific `summarize:` prefix to each article. Inputs are truncated to 128 tokens and headlines to 48 tokens.

### Train, Validation, and Test Split

The dataset is divided using an 80/10/10 split for training, validation, and testing, respectively. The split files are not included in the repository, and running `prep_data.py` with seed 413 recreates them. They contain the following examples:

| Split | Number of pairs | Purpose |
|---|---:|---|
| Training | 60,858 | Model training |
| Validation | 7,607 | Model selection and checkpoint selection |
| Test | 7,607 | Final evaluation |
| **Total** | **76,072** | |

Both models should use identical training, validation, and test examples to ensure a fair comparison. The prediction files are checked to confirm that both models use the same test articles and reference headlines in the same order.

## Training

Both models are trained using their respective preprocessing pipelines and model architectures.

### LSTM Training

The LSTM encoder-decoder model with Bahdanau attention is trained from scratch using the Adam optimizer and cross-entropy loss. A teacher forcing ratio of 0.5 is used during training. The model is trained for 10 epochs, and the checkpoint with the lowest validation loss is selected for test-set prediction.

### T5-small Fine Tuning

T5-small was fine-tuned on a single T4 GPU in Google Colab using `train_t5.py`. We used AdamW with a learning rate of 3e-4, weight decay of 0.01, a batch size of 32, gradient clipping at a maximum norm of 1.0, and a random seed of 413. Training ran for six epochs, as two consecutive runs of three epochs, where the second run continued from the weights of the first. The checkpoint with the lowest validation loss (epoch 4, 1.6513) was used to generate the test headlines, with beam search (4 beams) and a maximum of 48 output tokens.

| Epoch | Training loss | Validation loss |
|---|---|---|
| 1 | 2.0973 | 1.7650 |
| 2 | 1.8477 | 1.6896 |
| 3 | 1.7260 | 1.6712 |
| 4 | 1.5064 | **1.6513** |
| 5 | 1.4488 | 1.6536 |
| 6 | 1.3969 | 1.6623 |

### Hyperparameter Selection

The LSTM configuration uses an embedding dimension of 256, hidden dimension of 256, batch size of 64, learning rate of 0.001, dropout of 0.3, and teacher forcing ratio of 0.5.

The configuration is evaluated using training and validation loss. The checkpoint with the lowest validation loss is selected to reduce the effect of overfitting and provide a better-performing model for test-set evaluation.

For T5-small we did not run a hyperparameter search. We used common T5 fine-tuning settings (AdamW, learning rate 3e-4, gradient clipping at 1.0) and the smallest T5 variant to fit our compute budget. The checkpoint was selected using the validation loss.

### Training Curve

The following figure illustrates the training and validation loss of the LSTM encoder-decoder model with Bahdanau attention over 10 epochs.

![LSTM Training and Validation Loss](results/figures/lstm_loss_curve.png)

The training loss decreases consistently throughout training, while the validation loss decreases initially and reaches its minimum of 6.0311 at epoch 4. After epoch 4, the validation loss begins to increase despite continued improvements in training loss. This divergence suggests that the model begins to overfit, as it continues to learn the training data without achieving further improvements on unseen validation data.

Based on validation performance, the checkpoint from epoch 4 was selected as the best-performing model and subsequently used to generate predictions on the test set.

The following figure shows the training and validation loss of T5-small over six epochs.
![T5-small Training and Validation Loss](results/figures/t5_loss_curve_6ep.png)
The training loss decreased in every epoch, from 2.0973 to 1.3969. The validation loss reached its minimum of 1.6513 at epoch 4 and then rose slightly, while the training loss kept falling. This is the same overfitting pattern as the LSTM, but much milder. T5 losses are measured over subword tokens, so they cannot be compared directly with the LSTM losses, and we compare the models with ROUGE instead.

## Results

The models are evaluated using both quantitative and qualitative approaches. The evaluation compares the Lead-10 baseline, LSTM with Bahdanau attention, and T5-small on the same test examples.

### Evaluation Metrics

We use ROUGE-1, ROUGE-2, and ROUGE-L to measure the overlap between generated headlines and reference headlines.

- **ROUGE-1**: Measures unigram overlap.
- **ROUGE-2**: Measures bigram overlap.
- **ROUGE-L**: Measures the longest common subsequence between generated and reference headlines.

We report the F1 scores for each ROUGE metric, expressed as percentages. These metrics provide an indication of lexical similarity between generated headlines and reference headlines, but do not directly measure factual accuracy, readability, or semantic correctness.

### Quantitative Evaluation

The following table presents the ROUGE F1 scores for each model on the 7,607 test examples.

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|
| Lead-10 baseline | 30.07 | 12.14 | 26.42 |
| LSTM + Attention | 21.71 | 5.81 | 19.94 |
| T5-small | **48.92** | **26.72** | **44.24** |

The following figure compares the ROUGE-1, ROUGE-2, and ROUGE-L scores across the three systems on the test set.

![ROUGE Score Comparison](results/metrics/rouge_comparison.png)

### Qualitative Evaluation

In addition to quantitative evaluation, we examine selected generated headlines to understand how each model performs on individual test examples.

The qualitative analysis considers:

- Whether the generated headline captures the article's main information.
- Whether important names, events, and numerical details are preserved.
- Whether the generated headline is grammatically readable.
- Whether the model produces repetitive or irrelevant content.
- Whether the generated headline contains information unsupported by the article.

The successful and unsuccessful examples presented in the Models section illustrate differences in the quality of generated headlines. Additional randomly selected examples can help show how the models perform beyond the highest- and lowest-scoring cases.

### Performance Analysis

T5-small performed best on all three metrics, beating the Lead-10 baseline by about 18 ROUGE-L points. It also scored higher than the LSTM in ROUGE-L on 84% of test articles. Pretraining likely explains much of this gap, since T5-small only had to learn the headline style, while the LSTM had to learn both English and headline writing from scratch.

The LSTM scored below the baseline on all three metrics. Its biggest problem was repetition, which affected 71.49% of its headlines compared to 1.77% for T5-small, and 8.77% of its headlines contained an unknown token.

T5-small's headlines were generally fluent, but some left out important details or added unsupported ones. Since ROUGE only measures word overlap, it cannot tell us whether a headline is factually correct, so generated headlines should be checked by a person.


## Ethical Considerations

There are several ethical considerations associated with this project, particularly regarding data collection, representation, factual accuracy, sensitive topics, and potential misuse.

### Data Collection

The Inshorts dataset is released on Kaggle under the Apache 2.0 license, which permits its use. However, the underlying articles were originally written by Inshorts and scraped by the dataset uploader, meaning the content may still be subject to Inshorts' copyright and terms of use. We use the dataset solely for a non-commercial course project. We do not include the dataset in this repository. It can be downloaded from Kaggle, and prep_data.py recreates our splits.

### Representation

All articles originate from a single news outlet and primarily cover Indian news. Consequently, the models' learning is limited to that outlet's headline style and framing of events, including which individuals, communities, and regions are represented. Their performance may not generalize to other news outlets, regions, or languages.

### Factual Accuracy

Abstractive models may generate fluent headlines containing details unsupported by the source article, such as incorrect names, numbers, or causal relationships. Such inaccuracies could contribute to misinformation. These errors may be harder to identify in fluent outputs from models such as T5. Furthermore, ROUGE measures lexical overlap rather than factual correctness, so it cannot independently establish whether a generated headline is accurate. Generated headlines should therefore be checked by a person for unsupported or misleading details.

### Sensitive Topics

The dataset includes articles covering sensitive topics such as violence, accidents, and suicide. News organizations generally follow reporting standards intended to avoid sensationalizing such events. However, models trained primarily to imitate existing headlines do not inherently understand or enforce these standards. A real system would need separate human review for headlines on these topics.

### Potential Misuse

A fast headline-generation system could potentially be misused to produce clickbait or attach misleading headlines to articles at scale. Our models are intended solely as research prototypes and should not be used to publish headlines without human editorial review.

## Limitations

### Model and Dataset Limitations

The LSTM with Bahdanau attention sometimes generated repetitive or irrelevant words, omitted key details, and produced grammatical errors or factual inconsistencies. It also overfit after epoch 4. Although T5-small generated more fluent headlines, it occasionally introduced unsupported details. Generalization is limited by the Inshorts dataset's reliance on a single news source, restricting topic, writing-style, and vocabulary diversity. Additionally, each article has only one reference headline, despite multiple valid ways to summarize its content.

### Evaluation Limitations

ROUGE measures word overlap with a single reference headline, potentially penalizing accurate headlines with different wording while rewarding incoherent outputs. For example, the LSTM's repetitive prediction "ipo ' s ipo to launch ipo" scored higher (28.6) than T5-small's more informative prediction "Telangana-based Azad Engineering to bring IPO this week" (11.8) in ROUGE-L F1. Without systematic human evaluation, readability and factual accuracy remain difficult to assess.

## Potential Improvements

Dropout, weight regularization, and hyperparameter tuning could reduce overfitting. More diverse training data, alternative decoding strategies, and human evaluation could improve generalization, reduce repetition, and provide a more comprehensive assessment of headline quality.

## Installation and Usage

### Environment

Model training and experimentation were conducted using Google Colab, which provided the Python environment and computational resources required to train and fine-tune the models. The project dependencies are listed in `requirements.txt`.

### Local Setup 

Clone the repository and install the required dependencies:

```
git clone <repository-url>
cd <repository-folder>

python -m venv venv
source venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

On Windows, activate the virtual environment using:
```
venv\Scripts\activate
```

### Getting the Data

The dataset is not included in this repository. Download the Inshorts English News CSV from [Kaggle](https://www.kaggle.com/datasets/shivamtaneja2304/inshorts-dataset-english), then create the splits (fixed seed 413):

```bash
mkdir data
python prep_data.py english_news_dataset.csv
mv train.csv val.csv test.csv data/
```

### Running Project

After preparing the dataset, run the individual scripts:

```
python train_lstm.py
python train_t5.py
python evaluate.py
python rouge_eval.py
```

**Note**: T5-small training is recommended in Google Colab with GPU acceleration. Local training may require substantial computational resources.

### Project Scripts

| Script | Description |
|---|---|
| `prep_data.py` | Cleans and splits the dataset. |
| `preprocess.py` | Handles text preprocessing and tokenization. |
| `train_lstm.py` | Trains the LSTM encoder-decoder model. |
| `train_t5.py` | Fine-tunes the T5-small model. |
| `evaluate.py` | Evaluates generated headlines. |
| `rouge_eval.py` | Computes ROUGE scores, the Lead-10 baseline and error checks. |
| `eda.py` | Performs exploratory data analysis. |

### Google Colab

To reproduce the experiments without setting up a local Python environment (recommended option): 

1. Open `notebooks/news_headline_generation.ipynb` in Google Colab.
2. Upload or mount the dataset files.
3. Install the required dependencies.
4. Run the preprocessing and training steps.
5. Generate predictions and evaluate the models using ROUGE.

## Repository Structure

```text
├── models/
│   ├── __init__.py
│   ├── lstm.py
│   └── t5.py
│
├── notebooks/
│   └── news_headline_generation.ipynb
|
├── results/
│   ├── figures/
│   │   └── lstm_loss_curve.png
│   │   └── model-architecture.png
│   │   └── t5_loss_curve.png
│   └── metrics/
│   │   └── results_table.csv
│   │   └── rouge_comparison.png
│   ├── predictions/
│   │   └── lstm_predictions.csv
│   │   └── t5_predictions.csv
│
├── rouge_eval.py
├── eda.py
├── prep_data.py
├── preprocess.py
├── train_lstm.py
├── train_t5.py
├── evaluate.py
├── requirements.txt
├── .gitignore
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
