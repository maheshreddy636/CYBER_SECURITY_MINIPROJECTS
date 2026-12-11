# Defensive security mini-projects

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

## Password composition

Run `python Password.py` and enter an invented sample to see which character categories it contains. The rule-based score measures composition only. The prompt hides the sample in an interactive terminal.
