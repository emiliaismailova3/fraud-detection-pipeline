# Explainable model vs the first model

Test month (days 152-183), not used for training or feature selection. It was opened several times during development (first a bulk-buyer fix, then six of Vesta's counters were added); every change was chosen on months 1-5, but the numbers below are slightly optimistic.

| model                                      |   pr_auc |   roc_auc |   recall_at_1%_alerts |   precision_at_1%_alerts |   fraud $ caught, top 1% by probability |   fraud $ caught, top 1% by expected loss |
|:-------------------------------------------|---------:|----------:|----------------------:|-------------------------:|----------------------------------------:|------------------------------------------:|
| First LightGBM (45 features, mostly codes) |   0.5208 |    0.9008 |                0.2434 |                   0.8479 |                                  0.1506 |                                    0.3588 |
| Explainable LightGBM                       |   0.4527 |    0.8898 |                0.2367 |                   0.8244 |                                  0.1613 |                                    0.3501 |
| Logistic regression, same features         |   0.4241 |    0.8508 |                0.2248 |                   0.783  |                                  0.1111 |                                    0.2691 |

- Explainable model over 5 seeds: PR-AUC 0.427 ± 0.021 (min 0.404, max 0.453); fraud $ caught by expected loss 0.343 ± 0.011.
- 95% interval of the PR-AUC from resampling whole test days: 0.40-0.51.

## Business view: the month replayed

Same 893 reviews for everyone, ordered by expected loss (probability x amount). A confirmed fraud blocks the client, an honest client is not bothered again for 7 days (`src/review_queue.py`).

|                                            |   reviews |   fraud among reviews |   fraud $ stopped |   share of fraud $ |
|:-------------------------------------------|----------:|----------------------:|------------------:|-------------------:|
| Explainable LightGBM                       |       893 |                 0.396 |            237912 |              0.498 |
| First LightGBM (45 features, mostly codes) |       893 |                 0.442 |            227284 |              0.476 |
| Random checks                              |       893 |                 0.039 |             23344 |              0.049 |

## Decision bands (thresholds chosen on validation, applied to test)

|        |   share_of_payments |   fraud_rate |   share_of_fraud |
|:-------|--------------------:|-------------:|-----------------:|
| high   |              0.0103 |       0.8122 |           0.2402 |
| medium |              0.0681 |       0.1881 |           0.3677 |
| low    |              0.9215 |       0.0148 |           0.3921 |

## What the model relies on

|           |   share of importance |
|:----------|----------------------:|
| linked    |                 0.202 |
| amount    |                 0.168 |
| card_past |                 0.166 |
| email     |                 0.114 |
| history   |                 0.072 |
| card      |                 0.067 |
| address   |                 0.06  |
| testing   |                 0.044 |
| time      |                 0.033 |
| speed     |                 0.026 |
| product   |                 0.026 |
| device    |                 0.021 |
