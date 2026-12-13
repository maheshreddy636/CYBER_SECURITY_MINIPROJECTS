"""Train a local SMS review model and export a compact browser scorer."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import MultinomialNB

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sms.tsv"
URL = ("https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
       "5339710562cc46c4a32a369d63f1e8751a18a54e/data/sms.tsv")
DIGEST = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
SEED = 37


def tokenize(message):
    """Keep common English words and structural tokens. See site/score.js."""
    text = re.sub(r"(?:https?://|www\.)\S+", " <url> ", message.lower())
    text = re.sub(r"[0-9]{5,}", " <digits> ", text)
    text = re.sub(r"[0-9]+", " <number> ", text)
    text = re.sub(r"[$£€₹]", " <money> ", text)
    text = re.sub(r"!+", " <bang> ", text)
    return re.findall(r"<(?:url|digits|number|money|bang)>|[a-z]{2,}", text)


def dataset(download=False):
    if not DATA.exists() and download:
        with urlopen(URL, timeout=30) as response:
            raw = response.read(1_000_000)
        if sha256(raw).hexdigest() != DIGEST:
            raise ValueError("Unexpected data checksum. Nothing saved.")
        DATA.write_bytes(raw)
    if not DATA.exists():
        raise FileNotFoundError("Run python train.py --download to obtain the dataset.")
    raw = DATA.read_bytes()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Dataset checksum does not match the published experiment.")
    rows = [line.split("\t", 1) for line in raw.decode("utf-8").split("\n") if line]
    return [r[1] for r in rows], np.array([{"spam": 1, "ham": 0}[r[0]] for r in rows])


def split(texts, y):
    # Group by token counts instead of label or row, so even reordered copies stay together.
    keys = np.array([str(sorted(Counter(tokenize(t)).items())) for t in texts])
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = [idx for _, idx in splitter.split(texts, y, groups=keys)]
    parts = {"train": np.sort(np.concatenate(folds[2:])), "validation": folds[1], "test": folds[0]}
    sets = [set(keys[idx]) for idx in parts.values()]
    if sum(map(len, sets)) != len(set(keys)):
        raise RuntimeError("Message groups overlap.")
    return parts, keys


def counts(y, scores, threshold):
    flagged = scores >= threshold / 100
    return {k: int(v) for k, v in zip(("tp", "fp", "fn", "tn"), (
        (flagged & (y == 1)).sum(), (flagged & (y == 0)).sum(),
        (~flagged & (y == 1)).sum(), (~flagged & (y == 0)).sum()))}


def paired_decisions(y, candidate, reference):
    """Count correct calls on the same rows, keeping each true class separate."""
    first = candidate == y
    second = reference == y

    def tally(label):
        mask = y == label
        return {
            "both": int((mask & first & second).sum()),
            "logistic_only": int((mask & first & ~second).sum()),
            "naive_bayes_only": int((mask & ~first & second).sum()),
            "neither": int((mask & ~first & ~second).sum()),
        }

    return dict(spam=tally(1), legitimate=tally(0))


def metrics(c):
    tp, fp, fn = (c[key] for key in ("tp", "fp", "fn"))
    return dict(precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn))


def select_threshold(y_val, val_scores):
    # A pre-specified precision target applies only on validation.
    candidates = []
    for t in range(1, 100):
        m = metrics(counts(y_val, val_scores, t))
        if m["precision"] >= 0.95:
            candidates.append((m["f1"], m["precision"], t))
    if not candidates:
        raise ValueError("No cutoff met the validation target.")
    return max(candidates)[2]


def run(download=False, output=ROOT / "site"):
    texts, y = dataset(download)
    parts, keys = split(texts, y)
    train, val, test = (parts[k] for k in ("train", "validation", "test"))
    vec = TfidfVectorizer(analyzer=tokenize, min_df=5, sublinear_tf=True)
    X = vec.fit_transform([texts[i] for i in train])
    Xv = vec.transform([texts[i] for i in val])
    model = LogisticRegression(C=5, solver="liblinear", class_weight="balanced",
                               tol=1e-7, max_iter=1000, random_state=SEED).fit(X, y[train])
    nb = MultinomialNB(alpha=0.2).fit(X, y[train])
    def predict(matrix):
        prob = model.predict_proba(matrix)[:, 1]
        # Empty vectors get no flag, and are still included when counting misses.
        prob[matrix.getnnz(axis=1) == 0] = 0
        return prob
    dev_scores = predict(Xv)
    threshold = select_threshold(y[val], dev_scores)
    Xt = vec.transform([texts[i] for i in test])
    test_scores = predict(Xt)
    sweep = [counts(y[test], test_scores, cut) for cut in range(1, 100)]
    nb_scores = nb.predict_proba(Xt)[:, 1]
    paired = [
        paired_decisions(y[test], test_scores >= cut / 100, nb_scores >= 0.50)
        for cut in range(1, 100)
    ]
    benchmark = {
        "always_legitimate": counts(y[test], np.zeros(len(test)), 50),
        "naive_bayes_at_50": counts(y[test], nb_scores, 50),
        "logistic_at_50": sweep[49],
        "logistic_selected": sweep[threshold-1],
    }
    report = {
        "corpus_sha256": DIGEST, "seed": SEED, "groups": len(set(keys)),
        "split": {k: {"rows":len(v), "spam":int(y[v].sum()), "groups":len(set(keys[v]))}
                  for k,v in parts.items()},
        "terms":len(vec.vocabulary_), "threshold_percent":threshold,
        "paired_correct_at_selected_cutoff": paired[threshold - 1],
        "validation":counts(y[val], dev_scores, threshold),
        "unscored_test":int((Xt.getnnz(axis=1)==0).sum()), "test":benchmark,
    }
    vocab = {str(v): [round(float(idf), 10), round(float(w), 10)]
             for v,idf,w in zip(vec.get_feature_names_out(), vec.idf_, model.coef_[0])}
    bundle = {"bias":round(float(model.intercept_[0]), 10), "terms":vocab,
              "report":report, "sweep":sweep, "paired":paired}
    output.mkdir(parents=True, exist_ok=True)
    (output / "model.js").write_text(
        "const SMS_MODEL = " + json.dumps(bundle, separators=(",", ":")) + ";\n",
        encoding="utf-8")
    (output.parent / "metrics.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")
    return report, (vec, model, texts, test, test_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch the pinned TSV when missing")
    report, _ = run(parser.parse_args().download)
    print(json.dumps(report, indent=2))
    for label, numbers in report["test"].items():
        print(label, {k:round(v,4) for k,v in metrics(numbers).items()})
