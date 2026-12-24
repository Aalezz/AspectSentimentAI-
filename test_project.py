import json

import joblib
import pytest

from app import predict
from data import ASPECTS, SENTIMENTS, load, split
from train import MODEL, RESULTS


def test_data_is_the_real_set_without_duplicates_or_conflict_labels():
    examples = load()
    texts = [text.lower() for text, _ in examples]
    assert len(texts) == len(set(texts)) > 2500
    assert {s for _, labels in examples for s in labels.values()} == set(SENTIMENTS)


def test_train_and_test_do_not_overlap_and_the_split_is_stable():
    train, test = split()
    assert not {t for t, _ in train} & {t for t, _ in test}
    assert split() == (train, test)


@pytest.fixture(scope="module")
def models():
    if not MODEL.exists():
        pytest.skip("run train.py first")
    return joblib.load(MODEL)


def test_review_with_opposite_opinions(models):
    found = predict(models, "The food was delicious but the service was terrible.")
    assert found["food"][0] == "positive" and found["service"][0] == "negative"


def test_reported_score_beats_the_majority_baseline(models):
    report = json.loads(RESULTS.read_text())
    assert report["macro_f1_ci95"][0] > 2 * report["always_most_common_macro_f1"]
    assert set(report["aspects"]) == set(ASPECTS)
