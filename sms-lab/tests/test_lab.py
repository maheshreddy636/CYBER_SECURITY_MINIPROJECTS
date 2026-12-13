"""Test training isolation and real JS/Python parity without publishing the corpus."""
import json
import subprocess
import tempfile
from pathlib import Path
import unittest
import numpy as np

import train


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.texts, cls.y = train.dataset()
        cls.parts, cls.keys = train.split(cls.texts, cls.y)
        with tempfile.TemporaryDirectory() as tmp:
            site = Path(tmp) / 'site'
            cls.report, cls.state = train.run(output=site)
            cls.compiled = (site / 'model.js').read_text(encoding='utf8')
            cls.regenerated = json.loads((site.parent / 'metrics.json').read_text())

    def test_partition_covers_every_message_once(self):
        ids = np.concatenate(list(self.parts.values()))
        self.assertEqual(sorted(ids), list(range(5574)))
        self.assertEqual(self.y.sum(), 747)

    def test_duplicate_groups_are_disjoint(self):
        a, b, c = [set(self.keys[p]) for p in self.parts.values()]
        self.assertFalse(a & b or a & c or b & c)

    def test_privacy_features(self):
        tokens = train.tokenize('₹700 now!! Call 1234567890 www.example.org/t')
        self.assertEqual(tokens, ['<money>', '<number>', 'now', '<bang>', 'call', '<digits>', '<url>'])

    def test_train_only_vocabulary(self):
        vec = self.state[0]
        counts = train.Counter()
        for idx in self.parts['train']:
            counts.update(set(train.tokenize(self.texts[idx])))
        self.assertEqual(set(vec.vocabulary_), {k for k,n in counts.items() if n >= 5})

    def test_pairing_uses_the_same_rows(self):
        labels = np.array([1, 1, 0, 0, 0])
        comparison = train.paired_decisions(
            labels, np.array([1, 0, 1, 1, 0]), np.array([0, 1, 1, 0, 0]))
        self.assertEqual(comparison["spam"], {
            "both": 0, "logistic_only": 1, "naive_bayes_only": 1, "neither": 0})
        self.assertEqual(comparison["legitimate"], {
            "both": 1, "logistic_only": 0, "naive_bayes_only": 1, "neither": 1})

    def test_paired_margins_at_every_cutoff(self):
        payload = json.loads(self.compiled.split(" = ", 1)[1].strip().rstrip(";"))
        reference = self.report["test"]["naive_bayes_at_50"]
        self.assertEqual(len(payload["paired"]), 99)
        for comparison, counts in zip(payload["paired"], payload["sweep"]):
            for label, key, n in [("spam", "tp", 150), ("legitimate", "tn", 965)]:
                row = comparison[label]
                self.assertEqual(sum(row.values()), n)
                self.assertEqual(row["both"] + row["logistic_only"], counts[key])
                self.assertEqual(row["both"] + row["naive_bayes_only"], reference[key])
        i = self.report["threshold_percent"] - 1
        self.assertEqual(payload["paired"][i], self.report["paired_correct_at_selected_cutoff"])

    def test_no_candidates(self):
        with self.assertRaises(ValueError):
            train.select_threshold(np.array([0,0]), np.array([.95,.95]))

    def test_threshold_includes_equality(self):
        self.assertEqual(train.counts(np.array([1,0,0]),np.array([.56,.56,.55]),56),
                         dict(tp=1,fp=1,fn=0,tn=1))

    def test_report_reproducible(self):
        self.assertEqual(self.regenerated, json.loads((train.ROOT/'metrics.json').read_text()))
        self.assertEqual(self.compiled, (train.ROOT/'site'/'model.js').read_text(encoding='utf8'))

    def test_javascript_parity(self):
        _, _, texts, ids, expected = self.state
        sample = [texts[i] for i in ids]+['', '你好', '________', 'constructor __proto__']
        runner = """
        const fs = require('fs'), vm = require('vm');
        const {scoreMessage} = require('./site/score.js');
        const model = vm.runInNewContext(fs.readFileSync('./site/model.js','utf8')+'; SMS_MODEL');
        const data = JSON.parse(fs.readFileSync(0,'utf8'));
        const scores = data.map(x=>scoreMessage(x,model).score);
        console.log(JSON.stringify({scores,sweep:model.sweep}));
        """
        r = subprocess.run(['node','-e',runner], input=json.dumps(sample).encode(),
                           cwd=train.ROOT, capture_output=True, check=True)
        exported = json.loads(r.stdout)
        self.assertEqual(exported['scores'][-4:], [None]*4)
        scores = np.array([value or 0 for value in exported['scores'][:-4]])
        np.testing.assert_allclose(scores,expected,atol=1e-8,rtol=0)
        self.assertEqual(len(exported['sweep']),99)
        for t,counts in enumerate(exported['sweep'],1):
            self.assertEqual(train.counts(self.y[ids],scores,t),counts)


if __name__ == '__main__':
    unittest.main()
