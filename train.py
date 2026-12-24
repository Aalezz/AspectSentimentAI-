"""Train and evaluate one TF-IDF + logistic regression classifier per aspect. Runs on a CPU.

    python train.py
"""
import json
import random
import statistics
from pathlib import Path

import joblib
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline, make_union

from data import ASPECTS, SENTIMENTS, split

ROOT = Path(__file__).parent
MODEL = ROOT / "model.joblib"
RESULTS = ROOT / "results.json"


def classifier():
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=2),
    )
    model = LogisticRegression(class_weight="balanced", max_iter=3000)
    return make_pipeline(features, model)


def macro_f1(truth, predicted) -> float:
    return f1_score(truth, predicted, labels=SENTIMENTS, average="macro", zero_division=0)


def main() -> None:
    train, test = split()
    x_train, x_test = [t for t, _ in train], [t for t, _ in test]
    models, scores, truths, predictions = {}, {}, {}, {}
    for aspect in ASPECTS:
        y_train = [labels[aspect] for _, labels in train]
        # The regularisation strength is chosen by cross-validation inside the training part only.
        grid = {"logisticregression__alpha": [0.1, 0.3, 1, 3]}
        search = GridSearchCV(classifier(), grid, scoring="f1_macro", cv=5, n_jobs=2)
        models[aspect] = search.fit(x_train, y_train).best_estimator_
        truths[aspect] = [labels[aspect] for _, labels in test]
        predictions[aspect] = list(models[aspect].predict(x_test))
        majority = DummyClassifier().fit(x_train, y_train).predict(x_test)
        scores[aspect] = {
            "macro_f1": round(macro_f1(truths[aspect], predictions[aspect]), 3),
            "always_most_common": round(macro_f1(truths[aspect], majority), 3),
        }
        print(aspect, scores[aspect])

    rng, samples = random.Random(0), []
    for _ in range(500):
        rows = rng.choices(range(len(test)), k=len(test))
        samples.append(statistics.fmean(
            macro_f1([truths[a][i] for i in rows], [predictions[a][i] for i in rows]) for a in ASPECTS
        ))
    samples.sort()
    report = {
        "train_sentences": len(train),
        "test_sentences": len(test),
        "macro_f1": round(statistics.fmean(s["macro_f1"] for s in scores.values()), 3),
        "macro_f1_ci95": [round(samples[12], 3), round(samples[487], 3)],
        "always_most_common_macro_f1": round(statistics.fmean(s["always_most_common"] for s in scores.values()), 3),
        "aspects": scores,
    }
    RESULTS.write_text(json.dumps(report, indent=2) + "\n")
    joblib.dump(models, MODEL, compress=3)
    print(json.dumps({k: v for k, v in report.items() if k != "aspects"}, indent=2))


if __name__ == "__main__":
    main()
