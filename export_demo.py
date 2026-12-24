"""Export the trained model to demo/, so the demo page can run it in the browser.

    python train.py && python export_demo.py

model.json holds the vocabulary; model.bin holds the weights as 16-bit integers.
"""
import json
from pathlib import Path

import joblib
import numpy as np

from data import ASPECTS
from train import MODEL

FOLDER = Path(__file__).parent / "demo"


def export(models: dict, folder: Path) -> None:
    vectorizers = [v for _, v in models[ASPECTS[0]][0].transformer_list]  # the same for every aspect
    vocabulary = [sorted(v.vocabulary_, key=v.vocabulary_.get) for v in vectorizers]
    arrays = [np.concatenate([v.idf_ for v in vectorizers])]
    aspects = []
    for aspect in ASPECTS:
        classifier = models[aspect][-1]
        aspects.append({
            "name": aspect,
            "classes": classifier.classes_.tolist(),
            "intercepts": [round(float(i), 6) for i in classifier.intercept_],
        })
        arrays += list(classifier.coef_)
    scales = [float(np.abs(a).max()) / 32767 for a in arrays]
    weights = np.concatenate([np.round(a / s).astype("<i2") for a, s in zip(arrays, scales, strict=True)])
    folder.joinpath("model.bin").write_bytes(weights.tobytes())
    model = {"words": vocabulary[0], "characters": vocabulary[1], "aspects": aspects, "scales": scales}
    folder.joinpath("model.json").write_text(
        json.dumps(model, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    export(joblib.load(MODEL), FOLDER)
