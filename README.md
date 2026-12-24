# AspectSentimentAI

Reads a restaurant review and gives the sentiment for each aspect separately.

**[Try the model in your browser](https://aalezz.github.io/demos/sentiment/)**

> "The pasta was amazing but the waiter was rude and prices are too high."
> food: positive · service: negative · price: negative

## Results

Real reviews from SemEval-2014 Task 4. Both models are tested on the same 568 sentences, which neither saw in training.

| Macro F1 | Always guessing the most common class | TF-IDF + logistic regression | RoBERTa |
|---|---|---|---|
| Food | 0.187 | 0.584 | **0.692** |
| Service | 0.225 | 0.609 | **0.695** |
| Price | 0.235 | 0.523 | **0.637** |
| Ambience | 0.233 | 0.452 | **0.689** |
| General | 0.189 | 0.630 | **0.742** |
| **Average** | 0.214 | 0.560 | **0.691** |

Macro F1 gives the four classes (positive, negative, neutral, not mentioned) equal weight. Neutral is the hardest: ambience has only 23 neutral examples in the full data set.

- **RoBERTa** is the average of three training runs with different random starts, which scored 0.685, 0.693 and 0.695 ([`results_roberta.json`](results_roberta.json)).
- **TF-IDF with logistic regression** has a 95% confidence interval of 0.521 to 0.600 ([`results.json`](results.json)). It trains in minutes on a CPU and is small enough for the browser, so the live demo uses it.

**Correction.** Earlier versions of this page reported about 0.83 with RoBERTa. No saved run supported that figure: the data links had stopped working, and the only saved run had been trained on generated sentences. The table above replaces it.

## Run it

```bash
pip install -r requirements.txt
python train.py    # downloads the data, trains, writes results.json
python app.py      # opens a Gradio demo
python export_demo.py   # updates the browser demo in demo/ after training
```

### RoBERTa

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Aalezz/AspectSentimentAI-/blob/main/colab_roberta.ipynb) Takes about 15 minutes on a free GPU.

```bash
pip install -r requirements-roberta.txt
python train_roberta.py    # writes results_roberta.json
```

It fine-tunes `roberta-base` with one output per aspect. 284 of the training sentences decide which epoch is kept, so the test sentences are used only once per run.

## Data and limits

- The data is downloaded at a pinned commit and is not included here. Duplicates and sentences with a "conflict" label are removed.
- The official test labels are not in this copy, so scores are on a fixed 20% of the official training file and are not comparable with published SemEval results.
- English restaurant reviews only.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io) · MIT License
