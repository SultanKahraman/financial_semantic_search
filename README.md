# Financial Semantic Search System

A semantic search engine for financial news that uses **contrastive learning with triplet loss** to fine-tune transformer models. The system supports both historical data search and live news via the Finnhub API.

## 🎯 Key Finding

> **The fine-tuning approach (triplet loss) is the key driver of performance, not the base model.**
>
> Both Fine-Tuned SBERT and Fine-Tuned FinBERT achieve identical performance (p = 0.71), proving the training technique is robust across different model architectures.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Financial News Search                      │
├─────────────────────────────────────────────────────────────┤
│  Query: "Tesla earnings beat"                                 │
│                      ↓                                        │
│  ┌─────────────────────────────────────────────────────┐     │
│  │         Fine-Tuned Embedding Model                   │     │
│  │  (Sentence-BERT or FinBERT with Triplet Loss)       │     │
│  └─────────────────────────────────────────────────────┘     │
│                      ↓                                        │
│  ┌─────────────────────────────────────────────────────┐     │
│  │              FAISS Vector Index                      │     │
│  │      (Historical or Live News Headlines)            │     │
│  └─────────────────────────────────────────────────────┘     │
│                      ↓                                        │
│  Results: [Earnings-related headlines sorted by similarity]   │
└─────────────────────────────────────────────────────────────┘
```

## 📊 Performance Comparison

Results averaged across 5 random seeds with 95% confidence intervals:

| Model                    | P@5             | MRR             | nDCG@10         |
| ------------------------ | --------------- | --------------- | --------------- |
| Base Sentence-BERT       | 0.41 ± 0.03     | 0.62 ± 0.02     | 0.52 ± 0.02     |
| Base FinBERT             | 0.42 ± 0.02     | 0.62 ± 0.02     | 0.51 ± 0.01     |
| Fine-Tuned Sentence-BERT | 0.62 ± 0.02     | 0.74 ± 0.02     | 0.64 ± 0.02     |
| **Fine-Tuned FinBERT**   | **0.64 ± 0.01** | **0.74 ± 0.02** | **0.66 ± 0.01** |

> **Statistical Significance:** Fine-tuned vs Base models: p < 0.001. SBERT-FT vs FinBERT-FT: p = 0.71 (no significant difference).

## 🚀 Quick Start

### Installation

```bash
cd FinalYearProjectV2
pip install -r requirements.txt
```

### Training

```bash
# Fine-tune Sentence-BERT
python scripts/train_sbert.py --subset 4000 --epochs 3 --no_cuda

# Fine-tune FinBERT
python scripts/train_finbert.py --subset 4000 --epochs 3 --no_cuda
```

### Evaluation

```bash
# Run 5-seed evaluation with statistical analysis
python scripts/evaluate_all.py --seeds 42 123 456 789 1024 --num_queries 200 --no_cuda
```

### Historical Data Search

```bash
# Build index from HuggingFace dataset
python scripts/build_index.py --use_hf --model sbert-ft --sample_size 10000 --no_cuda --output indices/final_sbert_ft_10k --index_type flat

# Run search demo
python3 search/search_engine.py
```

### 🆕 Live News Search (Finnhub API)

Search through real-time financial news using your trained model:

```bash
# General market news
python3 search/live_news_search.py

# Company-specific news
python3 search/live_news_search.py --ticker TSLA
python3 search/live_news_search.py --ticker AAPL
```

## 📁 Project Structure

```
FinalYearProjectV2/
├── config/              # Hyperparameters
├── data/                # Dataset loaders (Twitter + HF News)
├── models/              # SBERT & FinBERT encoders
├── training/            # Triplet loss training loop
├── evaluation/          # IR metrics & statistical analysis
├── search/
│   ├── search_engine.py     # Historical data search
│   ├── live_news_search.py  # Live news via Finnhub API
│   └── vector_index.py      # FAISS wrapper
├── scripts/             # Training & evaluation scripts
├── plots/               # Training visualizations
└── saved_models/        # Fine-tuned model checkpoints
```

## 🔬 Methodology

### Dataset

- **Training**: [Twitter Financial News Topic](https://huggingface.co/datasets/zeroshot/twitter-financial-news-topic)
  - 16,990 training samples (21,107 total with validation)
  - 20 topic categories (Earnings, Fed/Central Banks, M&A, Crypto, etc.)
- **Historical Corpus**: [Brianferrell787/financial-news-multisource](https://huggingface.co/datasets/Brianferrell787/financial-news-multisource) (57M+ records)
- **Live News**: [Finnhub API](https://finnhub.io/) for real-time market news

### Triplet Loss Training

```python
# Triplet: (anchor, positive, negative)
# anchor + positive = same topic
# anchor + negative = different topic

loss = max(0, d(anchor, positive) - d(anchor, negative) + margin)
```
