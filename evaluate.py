"""Compare out-of-fold email predictions with a training-fold majority baseline."""
import argparse
import json
from collections import Counter
from pathlib import Path

from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold

from phishing_detector import DATA, LABELS, load_samples, train


def evaluate(texts, labels, folds=4):
    counts = Counter(labels)
    if len(texts) != len(labels) or set(counts) != set(LABELS):
        raise ValueError("Supply one label per message and examples of both classes.")
    if not 2 <= folds <= min(counts.values()):
        raise ValueError("Fold count must be between 2 and the smaller class size.")

    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    rows = []
    for fold, (training, held_out) in enumerate(splitter.split(texts, labels), 1):
        train_labels = [labels[i] for i in training]
        majority = max(LABELS, key=Counter(train_labels).__getitem__)
        model = train([texts[i] for i in training], train_labels)
        predictions = model.predict([texts[i] for i in held_out])
        for i, prediction in zip(held_out, predictions):
            rows.append(dict(row=int(i) + 1, fold=fold, actual=labels[i],
                             predicted=str(prediction), baseline=majority))
    rows.sort(key=lambda item: item["row"])
    return {
        "folds": folds, "labels": list(LABELS), "predictions": rows,
        "model_correct": sum(row["actual"] == row["predicted"] for row in rows),
        "baseline_correct": sum(row["actual"] == row["baseline"] for row in rows),
        "confusion_matrix": confusion_matrix(labels, [row["predicted"] for row in rows],
                                             labels=LABELS).tolist(),
    }


def markdown(report):
    rows = report["predictions"]
    n = len(rows)
    matrix = report["confusion_matrix"]
    lines = [
        "# Email classification results", "",
        f"Each of the {n} messages is held out once across {report['folds']} stratified folds. "
        "Each fold learns its vocabulary and class counts from its training messages.",
        "", "| Method | Correct predictions |", "| --- | ---: |",
        f"| Word counts + multinomial Naive Bayes | {report['model_correct']} / {n} |",
        f"| Training-fold majority (ties go to safe) | {report['baseline_correct']} / {n} |",
        "", "| Actual label | Predicted safe | Predicted phishing |", "| --- | ---: | ---: |",
        f"| Safe | {matrix[0][0]} | {matrix[0][1]} |",
        f"| Phishing | {matrix[1][0]} | {matrix[1][1]} |",
        "", "Row numbers refer to data rows in the input CSV, starting at 1 after the header.",
        "", "| CSV row | Fold | Actual | Model | Baseline |", "| ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        lines.append("| {row} | {fold} | {actual} | {predicted} | {baseline} |".format(**row))
    lines += ["", "The scores describe this labelled sample. A single changed prediction moves "
              f"the overall accuracy by {100/n:.1f} percentage points.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--folds", type=int, default=4)
    parser.add_argument("--json", action="store_true", help="Print machine-readable predictions")
    args = parser.parse_args()
    try:
        report = evaluate(*load_samples(args.data), folds=args.folds)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2) if args.json else markdown(report), end="\n" if args.json else "")


if __name__ == "__main__":
    main()
