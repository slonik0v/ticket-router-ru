"""Route short Russian support messages to one of four queues."""

import argparse
import csv
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TRAIN = Path(__file__).with_name("train.tsv")


def read_data(path):
    with path.open(encoding="utf-8", newline="") as f:
        return [(label, text) for label, text in csv.reader(f, delimiter="\t")]


def trigrams(text):
    for word in re.findall(r"\w+", text.lower().replace("ё", "е")):
        padded = f"^{word}$"
        for i in range(len(padded) - 2):
            yield padded[i : i + 3]


def vectorize(messages, vocab):
    x = np.zeros((len(messages), len(vocab)), dtype=np.float32)
    for row, message in enumerate(messages):
        for gram in trigrams(message):
            if gram in vocab:
                x[row, vocab[gram]] = 1
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1)


def softmax(scores):
    exp = np.exp(scores - scores.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass(frozen=True)
class Prediction:
    label: str
    score: float
    nearest: str
    similarity: float

    def route(self, threshold=0.7):
        if (
            self.score < threshold
            or self.similarity < 0.30
            or self.label != self.nearest
        ):
            return "review"
        return self.label


class Router:
    def __init__(self, rows, seed=42):
        labels, texts = zip(*rows)
        self.labels, ids = np.unique(labels, return_inverse=True)
        grams = {g for text in texts for g in trigrams(text)}
        self.vocab = {g: i for i, g in enumerate(sorted(grams))}
        x = vectorize(texts, self.vocab)
        self.examples = x
        self.example_labels = labels
        targets = np.eye(len(self.labels), dtype=x.dtype)[ids]

        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0, 0.1, (x.shape[1], 32)).astype(x.dtype)
        self.w2 = rng.normal(0, 0.1, (32, len(self.labels))).astype(x.dtype)
        # Full batches are cheap here. Both gradients use the same weights.
        for _ in range(160):
            hidden = np.tanh(x @ self.w1)
            error = (softmax(hidden @ self.w2) - targets) / len(rows)
            delta = (error @ self.w2.T) * (1 - hidden**2)
            self.w1 -= 2.0 * (x.T @ delta)
            self.w2 -= 2.0 * (hidden.T @ error)

    def predict(self, text):
        x = vectorize([text], self.vocab)
        scores = softmax(np.tanh(x @ self.w1) @ self.w2)[0]
        best = scores.argmax()
        similarities = self.examples @ x[0]
        neighbor = similarities.argmax()
        return Prediction(
            str(self.labels[best]),
            float(scores[best]),
            self.example_labels[neighbor],
            float(similarities[neighbor]),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text", help="Message in Russian")
    parser.add_argument("--threshold", type=float, default=0.7)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")

    model = Router(read_data(TRAIN))
    result = model.predict(args.text)
    print(result.route(args.threshold))
    print(f"  neural net  {result.label:9} {result.score:.3f}")
    print(f"  nearest     {result.nearest:9} {result.similarity:.3f}")


if __name__ == "__main__":
    main()
