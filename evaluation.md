# Email classification results

Each of the 8 messages is held out once across 4 stratified folds. Each fold learns its vocabulary and class counts from its training messages.

| Method | Correct predictions |
| --- | ---: |
| Word counts + multinomial Naive Bayes | 3 / 8 |
| Training-fold majority (ties go to safe) | 4 / 8 |

| Actual label | Predicted safe | Predicted phishing |
| --- | ---: | ---: |
| Safe | 1 | 3 |
| Phishing | 2 | 2 |

Row numbers refer to data rows in the input CSV, starting at 1 after the header.

| CSV row | Fold | Actual | Model | Baseline |
| ---: | ---: | --- | --- | --- |
| 1 | 2 | phishing | safe | safe |
| 2 | 4 | phishing | safe | safe |
| 3 | 1 | phishing | phishing | safe |
| 4 | 3 | phishing | phishing | safe |
| 5 | 2 | safe | safe | safe |
| 6 | 4 | safe | phishing | safe |
| 7 | 1 | safe | phishing | safe |
| 8 | 3 | safe | phishing | safe |

The scores describe this labelled sample. A single changed prediction moves the overall accuracy by 12.5 percentage points.
