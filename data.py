"""Load the SemEval-2014 Task 4 restaurant reviews (aspect categories and their polarity).

The file is downloaded at a pinned commit and is not redistributed here. The official
test labels are not public in this copy, so a fixed 20% of the training file is held out.
"""
import random
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

URL = (
    "https://raw.githubusercontent.com/davidsbatista/Aspect-Based-Sentiment-Analysis/"
    "1d9c8ec1131993d924e96676fa212db6b53cb870/datasets/ABSA-SemEval2014/Restaurants_Train_v2.xml"
)
CACHE = Path(__file__).parent / ".cache" / "restaurants.xml"
ASPECTS = ["food", "service", "price", "ambience", "general"]
SENTIMENTS = ["positive", "negative", "neutral", "none"]
_RENAME = {"anecdotes/miscellaneous": "general"}


def load() -> list[tuple[str, dict[str, str]]]:
    """Return (sentence, {aspect: sentiment}) pairs, without duplicates or "conflict" labels."""
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(URL, CACHE)
    examples = {}
    for sentence in ET.parse(CACHE).getroot().iter("sentence"):
        text = " ".join(sentence.findtext("text").split())
        labels = {
            _RENAME.get(c.get("category"), c.get("category")): c.get("polarity")
            for c in sentence.iter("aspectCategory")
        }
        if "conflict" not in labels.values():
            examples.setdefault(text.lower(), (text, {a: labels.get(a, "none") for a in ASPECTS}))
    return list(examples.values())


def split(test_share: float = 0.2, seed: int = 42):
    """Return (train, test). The same seed always gives the same split."""
    examples = sorted(load(), key=lambda example: example[0])
    random.Random(seed).shuffle(examples)
    cut = int(len(examples) * test_share)
    return examples[cut:], examples[:cut]
