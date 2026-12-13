# Defensive security projects

## SMS Triage Lab

[Open the live classifier](https://maheshreddy636.github.io/sms-lab/) · [Explore the training pipeline and tests](sms-lab/) · [Check the results](sms-lab/metrics.json)

At the selected cutoff, logistic regression and Naive Bayes disagree on 25 of 1,115 test messages. Logistic regression gets 15 of those right, Naive Bayes gets 10 right, and both miss the same 12 spam messages elsewhere in the set.

The demo shows which words affect each score and lets you inspect both classifiers at 99 logistic regression cutoffs. Text you enter stays in the browser. Ten tests check for data leakage, reconcile the paired counts and compare Python and JavaScript scores.

The SMS project has its own dependencies and setup. The exercises below run from the repository root.

## Email classification

Can a word-count model distinguish two labels in a tiny set of example messages? This experiment pairs a bag-of-words vectorizer with multinomial Naive Bayes. It splits the raw messages first, then learns the vocabulary on the training split. Both labels appear in the held-out sample.

```sh
python -m venv .venv
# Activate the environment, then run:
python -m pip install -r requirements.txt
python phishing_detector.py --text "Please review the project schedule"
python phishing_detector.py --save-plot confusion-matrix.png
python -m unittest discover -s tests -v
```

The included [dataset](emails.csv) has eight short messages, four per class. The fixed split leaves two for evaluation, so one different prediction changes the accuracy by 50 percentage points. Use the matrix to study the mechanics of evaluation. Real email filtering requires a larger, representative dataset.

## Evaluate every message

[Read the fold-by-fold results](evaluation.md). Four stratified folds give each of the eight messages one held-out prediction. The report shows the model, a majority-class baseline, the confusion matrix, and the CSV row behind each outcome. The baseline resolves training-count ties as `safe`.

```sh
python evaluate.py
python evaluate.py --json
```

Use `--data path/to/samples.csv --folds 3` for another labelled dataset with at least three examples of each class. For a new dataset, keep copies of the same message in a single split or deduplicate before using this row-based evaluation.

## Password composition

Run `python Password.py` and enter an invented sample to see which character categories it contains. The rule-based score measures composition only. The prompt hides the sample in an interactive terminal.
