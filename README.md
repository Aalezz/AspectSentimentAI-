# AspectSentimentAI

Reads a restaurant review and gives the sentiment for each aspect separately.

**[Try the model in your browser](https://aalezz.github.io/demos/sentiment/)**

> "The pasta was amazing but the waiter was rude and prices are too high."
> food: positive · service: negative · price: negative

## Results

Real reviews from SemEval-2014 Task 4: trained on 2,276 sentences, tested on 568 held-out sentences.

| Aspect | Macro F1 | Always guessing the most common class |
|---|---|---|
| Food | 0.584 | 0.187 |
| Service | 0.609 | 0.225 |
| Price | 0.523 | 0.235 |
| Ambience | 0.452 | 0.233 |
| General | 0.630 | 0.189 |
| **Average** | **0.560** (95% CI 0.521–0.600) | 0.214 |

Macro F1 gives the four classes (positive, negative, neutral, not mentioned) equal weight. Neutral is the hardest: ambience has only 23 neutral examples in the full data set.

The model is TF-IDF with logistic regression, one classifier per aspect. It trains in minutes on a CPU and is the baseline for the RoBERTa notebook.

**Correction.** Earlier versions of this page reported about 0.83 with RoBERTa. No saved run supports that figure: the data links had stopped working, and the only saved run had been trained on generated sentences. It has been withdrawn.

## Run it

```bash
pip install -r requirements.txt
python train.py    # downloads the data, trains, writes results.json
python app.py      # opens a Gradio demo
python export_demo.py   # updates the browser demo in demo/ after training
```

## RoBERTa

[`roberta_absa.ipynb`](roberta_absa.ipynb) fine-tunes RoBERTa with one head per aspect on the same data and the same test sentences. It needs a GPU, such as a free Colab T4. It now loads the real data but has not been run since that change, so there is no score to report yet.

## Data and limits

- The data is downloaded at a pinned commit and is not included here. Duplicates and sentences with a "conflict" label are removed.
- The official test labels are not in this copy, so scores are on a fixed 20% of the training file and are not comparable with published SemEval results.
- English restaurant reviews only.

## Author

Alezz Aldumaini · [Portfolio](https://aalezz.github.io) · MIT License
