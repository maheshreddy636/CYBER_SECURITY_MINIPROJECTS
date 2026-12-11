"""A small, reproducible text-classification experiment on labelled sample emails."""
import argparse
import csv
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

LABELS = ("safe", "phishing")
DATA = Path(__file__).with_name("emails.csv")


def load_samples(path):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    if not rows or any(not (row.get("text") or "").strip() or row.get("label") not in LABELS for row in rows):
        raise ValueError("Each row needs non-empty text and a safe or phishing label.")
    return [row["text"] for row in rows], [row["label"] for row in rows]


def train(texts, labels):
    classifier = make_pipeline(CountVectorizer(), MultinomialNB())
    return classifier.fit(texts, labels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--text", default="Click here to claim your free reward")
    parser.add_argument("--save-plot", type=Path, help="Write the held-out confusion matrix as a PNG")
    args = parser.parse_args()
    try:
        texts, labels = load_samples(args.data)
        train_x, test_x, train_y, test_y = train_test_split(
            texts, labels, test_size=0.25, random_state=42, stratify=labels
        )
        model = train(train_x, train_y)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    predictions = model.predict(test_x)
    matrix = confusion_matrix(test_y, predictions, labels=LABELS)
    print(f"Training examples: {len(train_x)} | Held-out examples: {len(test_x)}")
    print(f"Held-out accuracy: {accuracy_score(test_y, predictions):.1%}")
    print("Confusion matrix (rows: actual; columns: predicted; order: safe, phishing)")
    print(matrix)
    print("Prediction:", model.predict([args.text])[0])

    if args.save_plot:
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay

        plot = ConfusionMatrixDisplay(matrix, display_labels=LABELS).plot(colorbar=False)
        plot.ax_.set_title(f"Held-out sample ({len(test_y)} messages)")
        plot.figure_.tight_layout()
        plot.figure_.savefig(args.save_plot)
        plt.close(plot.figure_)


if __name__ == "__main__":
    main()
