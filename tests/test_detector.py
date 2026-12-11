import unittest

from phishing_detector import DATA, LABELS, load_samples, train


class DetectorTests(unittest.TestCase):
    def test_fixture_contains_both_labels(self):
        texts, labels = load_samples(DATA)
        self.assertEqual(len(texts), len(labels))
        self.assertEqual(set(labels), set(LABELS))

    def test_prediction_does_not_extend_training_vocabulary(self):
        model = train(["review project meeting", "claim reward prize"], LABELS)
        vocab = model.named_steps["countvectorizer"].vocabulary_
        prediction = model.predict(["unseenword meeting"])[0]
        self.assertEqual(prediction, "safe")
        self.assertNotIn("unseenword", vocab)
