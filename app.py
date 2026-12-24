"""Gradio demo. Run `python train.py` first."""
import joblib

from data import ASPECTS
from train import MODEL

EXAMPLES = [
    "The pasta was amazing but the waiter was rude and prices are too high.",
    "Lovely decor and quiet music, although the food was average.",
]


def predict(models: dict, text: str) -> dict[str, tuple[str, float]]:
    """Return {aspect: (sentiment, probability)} for the aspects the review mentions."""
    result = {}
    for aspect in ASPECTS:
        probabilities = models[aspect].predict_proba([text])[0]
        best = probabilities.argmax()
        sentiment = models[aspect].classes_[best]
        if sentiment != "none":
            result[aspect] = (str(sentiment), float(probabilities[best]))
    return result


def build():
    import gradio as gr

    models = joblib.load(MODEL)

    def table(text: str):
        found = predict(models, text) if text.strip() else {}
        rows = [[aspect, sentiment, f"{probability:.0%}"] for aspect, (sentiment, probability) in found.items()]
        return rows or [["No aspect found", "", ""]]

    return gr.Interface(
        fn=table,
        inputs=gr.Textbox(label="Restaurant review (English)", lines=3),
        outputs=gr.Dataframe(headers=["Aspect", "Sentiment", "Probability"], label="Result"),
        examples=EXAMPLES,
        title="AspectSentimentAI",
        description="Finds what a review says about food, service, price and ambience.",
        flagging_mode="never",
    )


if __name__ == "__main__":
    build().launch()
