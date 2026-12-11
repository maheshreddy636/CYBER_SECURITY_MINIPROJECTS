import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from evaluate import evaluate, markdown
from phishing_detector import DATA, LABELS, load_samples, train


class EvaluationTests(unittest.TestCase):
    def test_folds_exclude_each_held_out_message_and_align_predictions_with_csv(self):
        texts, labels = load_samples(DATA)
        with patch("evaluate.train", wraps=train) as fit:
            result = evaluate(texts, labels)
        rows = result["predictions"]
        self.assertEqual([r["row"] for r in rows], list(range(1, len(labels) + 1)))
        self.assertEqual([r["actual"] for r in rows], labels)
        for fold, call in enumerate(fit.call_args_list, 1):
            held = [r for r in rows if r["fold"] == fold]
            self.assertEqual({r["actual"] for r in held}, set(LABELS))
            self.assertEqual(set(call.args[0]), set(texts) - {texts[r["row"] - 1] for r in held})
            counts = Counter(call.args[1])
            self.assertTrue(all(counts[r["baseline"]] == max(counts.values()) for r in held))
        matrix = result["confusion_matrix"]
        self.assertEqual(sum(map(sum, matrix)), len(rows))
        self.assertEqual(matrix[0][0] + matrix[1][1], result["model_correct"])
        self.assertEqual(result["baseline_correct"], 4)
        self.assertEqual(markdown(result), (DATA.parent / "evaluation.md").read_text())

    def test_majority_uses_training_counts_for_unbalanced_data(self):
        result = evaluate(["project meeting"] * 2 + ["another message"] * 6,
                          ["safe"] * 2 + ["phishing"] * 6, folds=2)
        self.assertEqual({r["baseline"] for r in result["predictions"]}, {"phishing"})

    def test_unsupported_fold_count(self):
        for k in (1, 5):
            with self.subTest(k=k), self.assertRaises(ValueError):
                evaluate(*load_samples(DATA), folds=k)

    def test_short_csv_row_is_reported_as_bad_input(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerows([["label", "text"], ["safe"]])
            with self.assertRaisesRegex(ValueError, "non-empty text"):
                load_samples(path)
