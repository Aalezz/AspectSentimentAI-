"""Fine-tune RoBERTa with one output head per aspect, on the same data and test sentences as train.py.

    pip install -r requirements-roberta.txt
    python train_roberta.py

Takes a few minutes on a free Colab T4. Writes results_roberta.json.
"""
import argparse
import copy
import json
import random
import statistics
from pathlib import Path

import torch
from sklearn.metrics import f1_score
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from data import ASPECTS, SENTIMENTS, split

ROOT = Path(__file__).parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class AspectModel(nn.Module):
    def __init__(self, name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        size = self.encoder.config.hidden_size
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Dropout(0.1), nn.Linear(size, size), nn.Tanh(), nn.Dropout(0.1), nn.Linear(size, len(SENTIMENTS)))
            for _ in ASPECTS
        )

    def forward(self, **inputs):
        first_token = self.encoder(**inputs).last_hidden_state[:, 0]
        return torch.stack([head(first_token) for head in self.heads], dim=1)  # sentence, aspect, sentiment


def batches(examples, tokenizer, size, rng=None):
    order = list(range(len(examples)))
    if rng:
        rng.shuffle(order)
    for start in range(0, len(order), size):
        chosen = [examples[i] for i in order[start : start + size]]
        inputs = tokenizer([t for t, _ in chosen], truncation=True, max_length=128, padding=True, return_tensors="pt")
        labels = torch.tensor([[SENTIMENTS.index(labels[a]) for a in ASPECTS] for _, labels in chosen])
        yield {k: inputs[k].to(DEVICE) for k in ("input_ids", "attention_mask")}, labels.to(DEVICE)


@torch.no_grad()
def predict(model, tokenizer, examples) -> tuple[list, list]:
    """Return (true, predicted) label numbers, one row per sentence and one column per aspect."""
    model.eval()
    truths, predictions = [], []
    for inputs, labels in batches(examples, tokenizer, 64):
        truths += labels.tolist()
        predictions += model(**inputs).argmax(-1).tolist()
    return truths, predictions


def macro_f1(truths, predictions, aspect: int) -> float:
    return f1_score([t[aspect] for t in truths], [p[aspect] for p in predictions],
                    labels=range(len(SENTIMENTS)), average="macro", zero_division=0)


def average(truths, predictions) -> float:
    return statistics.fmean(macro_f1(truths, predictions, a) for a in range(len(ASPECTS)))


def train(train_set, validation_set, tokenizer, args, seed: int):
    torch.manual_seed(seed)
    rng = random.Random(seed)
    model = AspectModel(args.model).to(DEVICE)
    # Rare answers count more, but by the square root, so a handful of examples cannot dominate.
    counts = torch.ones(len(ASPECTS), len(SENTIMENTS))
    for _, labels in train_set:
        for a, aspect in enumerate(ASPECTS):
            counts[a, SENTIMENTS.index(labels[aspect])] += 1
    weights = (counts.sum(1, keepdim=True) / counts).sqrt().to(DEVICE)
    losses = [nn.CrossEntropyLoss(weight=w / w.mean()) for w in weights]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps = args.epochs * -(-len(train_set) // args.batch_size)
    schedule = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    best_score, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for inputs, labels in batches(train_set, tokenizer, args.batch_size, rng):
            scores = model(**inputs)
            loss = sum(f(scores[:, a], labels[:, a]) for a, f in enumerate(losses)) / len(ASPECTS)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
        score = average(*predict(model, tokenizer, validation_set))
        print(f"seed {seed}, epoch {epoch}: validation macro F1 {score:.3f}", flush=True)
        if score > best_score:
            best_score, best_epoch, best_state = score, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return model, best_epoch


def main(argv: list[str] | None = None) -> dict:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="roberta-base")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--limit", type=int, help="use only the first sentences, for a quick check")
    parser.add_argument("--results", type=Path, default=ROOT / "results_roberta.json")
    args = parser.parse_args(argv)

    train_set, test_set = split()
    train_set, test_set = train_set[: args.limit], test_set[: args.limit]
    random.Random(0).shuffle(train_set)
    cut = len(train_set) // 8
    validation_set, train_set = train_set[:cut], train_set[cut:]
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    runs = []
    for seed in range(args.seeds):
        model, epoch = train(train_set, validation_set, tokenizer, args, seed)
        truths, predictions = predict(model, tokenizer, test_set)
        runs.append({
            "seed": seed, "best_epoch": epoch, "macro_f1": round(average(truths, predictions), 3),
            "aspects": {a: round(macro_f1(truths, predictions, i), 3) for i, a in enumerate(ASPECTS)},
        })
        print(runs[-1], flush=True)

    report = {
        "model": args.model,
        "train_sentences": len(train_set), "validation_sentences": len(validation_set), "test_sentences": len(test_set),
        "macro_f1": round(statistics.fmean(r["macro_f1"] for r in runs), 3),
        "aspects": {a: round(statistics.fmean(r["aspects"][a] for r in runs), 3) for a in ASPECTS},
        "runs": runs,
    }
    args.results.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    main()
