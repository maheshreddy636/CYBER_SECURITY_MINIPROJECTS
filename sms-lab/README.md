# SMS Triage Lab

[Try the classifier](https://maheshreddy636.github.io/sms-lab/) · [Check the test counts](metrics.json) · [Read the training code](train.py)

How much spam would you miss to cut false alarms in half? In this experiment, moving the review cutoff from 56 to 80 reduced false alarms from 10 to 5. It also let five more spam messages through.

[Start at cutoff 80](https://maheshreddy636.github.io/sms-lab/?cutoff=80) to compare those decisions with the default. Each square in the comparison represents a test message where exactly one classifier was correct.

Open the **Voicemail** example, then move the cutoff from 56 to 66. The model score stays at 61.6 out of 100. The review decision changes. The bars show individual terms’ contributions to the log odds, including the effects of term frequency and document frequency. The intercept also contributes to the score.

## What runs locally

The [browser app](site/) runs inference in JavaScript using exported TF-IDF weights and logistic regression coefficients. It needs no inference server, cookies or API key. The page does not store or send the input. Its content security policy disables network connections from scripts. Use invented messages for demonstrations.

To run the committed demo after cloning the repository, open `sms-lab/site/index.html` or run the following from `sms-lab/` and visit [the local server](http://127.0.0.1:8000/).

```sh
python -m http.server 8000 --bind 127.0.0.1 --directory site
```

## Method

The training script groups messages by the counts of their normalized tokens. The tokenizer replaces web addresses, numbers, currency signs and exclamation marks with shared symbols. Identical token counts stay in the same partition. Slightly reworded campaigns can still cross partitions.

The split uses five stratified group folds with seed 37. Three folds train the classifiers, one selects the cutoff and one measures final performance.

| Split | Messages | Spam | Normalized groups |
| --- | ---: | ---: | ---: |
| Training | 3,344 | 447 | 3,052 |
| Validation | 1,115 | 150 | 1,019 |
| Test | 1,115 | 150 | 1,017 |

Only training messages determine the vocabulary and inverse document frequencies. The vocabulary contains 1,240 terms that appear in at least five training messages. The models share sublinear TF and L2 normalization. The experiment compares multinomial Naive Bayes with class-balanced logistic regression.

The script evaluates integer cutoffs from 1 to 99 on the validation set. It selects the highest F1 among cutoffs reaching at least 95% precision, breaking ties by precision and then by higher cutoff. **56** produced 144 true positives and 2 false positives on validation. The precision target did not hold on the test set.

## Held-out results

| Method | Spam caught | False alarms | Missed spam | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always unflagged | 0 | 0 | 150 | undefined | 0.0% | 0.000 |
| Naive Bayes at 50 | 129 | 8 | 21 | 94.2% | 86.0% | 0.899 |
| Logistic regression at 50 | 137 | 11 | 13 | 92.6% | 91.3% | 0.919 |
| **Logistic regression at 56** | **136** | **10** | **14** | **93.2%** | **90.7%** | **0.919** |

One held-out message had no known tokens. The browser abstains in that case. The evaluation counts an abstention as unflagged, including a miss if the label was spam. Moving the slider explores precomputed results on this fixed test set. Selecting a new cutoff from that display would require a new evaluation set.

## Which predictions changed?

The two classifiers disagree on 25 out of 1,115 texts at their reported cutoffs. Comparing only the totals hides some useful cases. Logistic regression catches nine spam messages that Naive Bayes misses, but misses two that Naive Bayes catches.

| Actual label | Both right | Only logistic regression right | Only Naive Bayes right | Both wrong |
| --- | ---: | ---: | ---: | ---: |
| Spam | 127 | 9 | 2 | 12 |
| Legitimate | 949 | 6 | 8 | 2 |

The browser recomputes the display from aggregate counts for each cutoff. Naive Bayes stays at 50. The shared errors include 12 missed spam messages and two false alarms at the validation-selected cutoff. This is a descriptive comparison on one historical split.

## Reproduce the run

Tested with Python 3.12, scikit-learn 1.8.0 and Node.js 24. Create a virtual environment and activate it. On Windows use `.venv\Scripts\activate` in Command Prompt. On macOS or Linux use `source .venv/bin/activate`. Run these commands from `sms-lab/`.

```sh
python -m venv .venv
# Activate the environment before continuing.
python -m pip install -r requirements.txt
python train.py --download
python -m unittest discover -s tests -v
```

The first run fetches the [pinned TSV mirror](https://github.com/justmarkham/pycon-2016-tutorial/blob/5339710562cc46c4a32a369d63f1e8751a18a54e/data/sms.tsv). The trainer verifies its SHA-256 digest before writing. Run `python train.py` for subsequent offline training. The generated files are [model.js](site/model.js) and [metrics.json](metrics.json). No raw messages are checked into this project.

Ten tests check data isolation, tokenization, threshold behavior, reproducible outputs and browser scoring. The parity check runs the JavaScript scorer with Node on every held-out message and compares against Python within 1e-8, then checks the counts at all 99 cutoffs. Two more checks in that suite verify row alignment and recover both models’ totals from the paired counts across all 99 cutoffs. Exact coefficient serialization can vary across numerical libraries.

## Scope and data credit

The score is uncalibrated. The model recognizes patterns from historical, largely English SMS messages. It cannot authenticate a sender, determine if a link is safe or distinguish every scam from a legitimate text. This is a review aid for learning. No messages are blocked or deleted.

Data derived from T. Almeida and J. Hidalgo, [SMS Spam Collection](https://doi.org/10.24432/C5CC84), UCI Machine Learning Repository (2011), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Transformations include token normalization, grouped splitting, TF-IDF fitting, model training and aggregate error counts. The examples in the demo are illustrative.

