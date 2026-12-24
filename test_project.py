import json
import shutil
import subprocess
from pathlib import Path

import joblib
import pytest

from app import predict
from data import ASPECTS, SENTIMENTS, load, split
from export_demo import export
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


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node.js")
def test_demo_page_gives_the_same_answers(models, tmp_path):
    texts = [text for text, _ in split()[1]] + ["Naïve café: crème brûlée, 10/10!!", "ok", "I", "!"]
    export(models, tmp_path)
    (tmp_path / "texts.json").write_text(json.dumps(texts))
    script = f"""
        import {{ readFileSync }} from 'node:fs';
        import {{ predict, prepare }} from '{(Path(__file__).parent / "demo" / "model.js").as_uri()}';
        const read = (name) => JSON.parse(readFileSync(name));
        const model = prepare(read('model.json'), new Uint8Array(readFileSync('model.bin')).buffer);
        console.log(JSON.stringify(read('texts.json').map((text) => predict(model, text))));
    """
    output = subprocess.run(["node", "--input-type=module", "-e", script], cwd=tmp_path, check=True, capture_output=True)
    answers = json.loads(output.stdout)
    for i, aspect in enumerate(ASPECTS):
        expected = models[aspect].predict_proba(texts)
        assert [a[i]["sentiment"] for a in answers] == models[aspect].classes_[expected.argmax(axis=1)].tolist()
        assert [a[i]["probability"] for a in answers] == pytest.approx(expected.max(axis=1).tolist(), abs=1e-3)
