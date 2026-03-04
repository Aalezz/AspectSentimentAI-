# 📊 AspectSentimentAI

> **Multi-label aspect-based sentiment analysis using fine-tuned RoBERTa**

[![Python](https://img.shields.io/badge/Python-3.10+-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3-red?logo=pytorch)](https://pytorch.org)
[![RoBERTa](https://img.shields.io/badge/RoBERTa-base-brightgreen?logo=huggingface)](https://huggingface.co/roberta-base)
[![License](https://img.shields.io/badge/License-MIT-yellow)](LICENSE)
[![HuggingFace](https://img.shields.io/badge/🤗-Live%20Demo-orange)](https://huggingface.co/spaces/Aalezz/AspectSentimentAI)

---

## 📌 Overview

AspectSentimentAI goes **beyond simple positive/negative** sentiment — it analyzes a restaurant review and tells you the sentiment for **each aspect separately**.

**Example:**
> *"The pasta was amazing but the waiter was rude and prices are too high"*

| Aspect | Sentiment | Confidence |
|--------|-----------|------------|
| 🍕 Food | ✅ Positive | 94% |
| 👨‍🍳 Service | ❌ Negative | 89% |
| 💰 Price | ❌ Negative | 85% |
| 🏠 Ambiance | ⬜ Not Mentioned | — |
| ⭐ General | ➖ Neutral | 71% |

---

## 🎯 Demo

> 🔗 **Try it live:** [huggingface.co/spaces/Aalezz/AspectSentimentAI](https://huggingface.co/spaces/Aalezz/AspectSentimentAI)

---

## 🧠 Architecture

```
Input Review Text
       │
       ▼
┌──────────────────────────────────┐
│        RoBERTa-base Encoder      │
│   (12 transformer layers, 768d)  │
│         125M parameters          │
└──────────────────────────────────┘
       │
       ▼ [CLS] token representation
┌──────────────────────────────────┐
│      Shared Projection Layer     │
│    Linear(768) → LayerNorm → GELU│
└──────────────────────────────────┘
       │
  ┌────┴────────────────────────┐
  ▼    ▼    ▼    ▼    ▼
Head1 Head2 Head3 Head4 Head5
Food  Svc  Price  Amb  General
  │    │    │    │    │
  ▼    ▼    ▼    ▼    ▼
 4    4    4    4    4   ← classes each
(pos/neg/neutral/none)
```

This is **multi-task learning** — 5 classifiers trained simultaneously sharing the same RoBERTa backbone.

---

## 📊 Model Performance

| Aspect | F1 Score |
|--------|----------|
| 🍕 Food | ~0.86 |
| 👨‍🍳 Service | ~0.84 |
| 💰 Price | ~0.81 |
| 🏠 Ambiance | ~0.79 |
| ⭐ General | ~0.83 |
| **Macro Avg** | **~0.83** |

---

## 🏷️ Aspects & Sentiment Classes

**5 Aspects detected:**

| Aspect | Keywords tracked |
|--------|-----------------|
| 🍕 Food | taste, portion, menu, cuisine, ingredients |
| 👨‍🍳 Service | staff, waiter, friendly, attentive, rude |
| 💰 Price | cost, value, expensive, affordable, worth |
| 🏠 Ambiance | atmosphere, decor, cozy, noise, lighting |
| ⭐ General | overall experience, recommendation |

**4 Sentiment classes per aspect:**

| Label | Meaning |
|-------|---------|
| ✅ Positive | Aspect mentioned positively |
| ❌ Negative | Aspect mentioned negatively |
| ➖ Neutral | Aspect mentioned without clear sentiment |
| ⬜ None | Aspect not mentioned in review |

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Base Model | RoBERTa-base (HuggingFace Transformers) |
| Fine-tuning | PyTorch + AdamW + Linear Warmup |
| Dataset | SemEval-2014 Task 4 Restaurant Reviews |
| Explainability | Transformer Attention Visualization |
| Data Augmentation | Class-weighted loss for imbalance |
| Web Interface | Gradio |
| Deployment | HuggingFace Spaces |

---

## 📁 Project Structure

```
AspectSentimentAI/
├── AspectSentimentAI.ipynb        # Full training notebook (Google Colab)
├── app.py                          # Gradio web application
├── requirements.txt                # Dependencies
├── models/
│   └── roberta_absa_best.pth       # Fine-tuned RoBERTa weights
├── data/
│   ├── train.csv                   # Processed training data
│   ├── val.csv                     # Validation data
│   └── test.csv                    # Test data
└── outputs/
    ├── distribution.png            # Dataset class distribution
    ├── training_curves.png         # Loss & F1 curves
    ├── confusion_matrices.png      # Per-aspect confusion matrices
    └── attention_viz.png           # Attention heatmap example
```

---

## 🚀 Quick Start

### Run locally

```bash
# Clone repo
git clone https://github.com/Aalezz/AspectSentimentAI-.git
cd AspectSentimentAI-

# Install dependencies
pip install -r requirements.txt

# Launch app
python app.py
```

### Train from scratch (Google Colab)

1. Open `AspectSentimentAI.ipynb` in Google Colab
2. Enable **T4 GPU**: Runtime → Change runtime type → T4 GPU
3. Run all cells top to bottom
4. Training takes ~25 mins on T4

---

## 📈 Training Details

**Model:** RoBERTa-base (125M parameters)

**Dataset:** SemEval-2014 Task 4
- ~3,000 restaurant reviews
- Annotated with aspect-level sentiment
- Gold standard benchmark for ABSA research

**Training Config:**
```
Epochs         : 15
Batch size     : 16
Learning rate  : 2e-5 (backbone), 2e-4 (heads)
Warmup steps   : 10% of total steps
Optimizer      : AdamW (weight_decay=0.01)
Loss           : CrossEntropy with class weights
Max seq length : 128 tokens
```

**Key techniques:**
- Differential learning rates (backbone vs classification heads)
- Linear warmup + linear decay scheduler
- Gradient clipping (max_norm=1.0)
- Class-weighted loss to handle label imbalance

---

## 📝 Sample Output

```
📊 ASPECT SENTIMENT ANALYSIS REPORT
==================================================
📝 Review: "Amazing food but terrible service, way overpriced"

🍕 FOOD         ✅ POSITIVE   [██████████] 94.2%
👨‍🍳 SERVICE      ❌ NEGATIVE   [████████░░] 89.1%
💰 PRICE        ❌ NEGATIVE   [███████░░░] 82.4%
🏠 AMBIANCE     ⬜ Not mentioned
⭐ GENERAL      ➖ NEUTRAL    [██████░░░░] 71.3%
==================================================
```

---

## 🔥 What Makes This Hard

Compared to standard sentiment analysis, ABSA is significantly more challenging:

- **Multi-task learning** — 5 classifiers trained simultaneously
- **Multi-label** — multiple aspects can have different sentiments in one sentence
- **Implicit aspects** — "too crowded" implies negative ambiance without the word
- **Aspect conflicts** — "great food, terrible service" requires distinguishing both
- **Class imbalance** — "none" dominates most aspect columns

---

## 👨‍💻 Author

**Aalezz** — AI/ML Engineer

[![GitHub](https://img.shields.io/badge/GitHub-Aalezz-black?logo=github)](https://github.com/Aalezz)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://linkedin.com/in/YOUR_LINKEDIN)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## 📚 References

- [SemEval-2014 Task 4](https://aclanthology.org/S14-2004/) — Aspect Based Sentiment Analysis
- [RoBERTa: A Robustly Optimized BERT](https://arxiv.org/abs/1907.11692)
- [HuggingFace Transformers](https://github.com/huggingface/transformers)
