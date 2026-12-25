# Fraud Detection: which payment should the bank check first?

A bank sees tens of thousands of online card payments a month, and its fraud team can check only about 1% of them.
This project finds payments made with **stolen cards**, moves them to the top of the queue, explains why they look
suspicious and says what to do: release, ask for confirmation, or hold and call the client.

**▶ Live demo: [fraud-risk-demo.onrender.com](https://fraud-risk-demo.onrender.com)** (Azerbaijani / Russian / English; free hosting, the first request may take a minute)

<p align="center"><img src="reports/figures/demo_page.png" width="860" alt="Demo: one real day of payments sorted live by the model, and stolen money by day"></p>

The demo replays one real day: 2,845 payments pass the model, which releases them, asks for confirmation or holds them, and at the end it says how many frauds it missed.
With the same 893 checks a month, checking simply the largest payments would have saved $76k, the model $238k: three times more.
You can also change any value of a payment and watch the risk and the reasons move, decide on 10 real payments like a fraud analyst, see which signs give a thief away, and move a slider to see how much money more checks save.

**AI assistant for the analyst.** The model decides, an LLM (gpt-oss-120b on Groq) only words it: why the payment is suspicious and what to tell the client on the phone, in Azerbaijani, Russian or English.
It receives facts computed by the server, never free text from the visitor, and its answer is shown only if it passes checks: no numbers that are not in the facts, no guess told as a fact, right language, no invented people, nothing about PIN or SMS codes. The greeting and the next steps of the bank are fixed text.
Otherwise the analyst gets a template built from the same facts, and the page says so ([`src/assistant.py`](src/assistant.py), [tests](tests/test_assistant.py)).

**The model runs in the browser.** [`model.js`](src/api/static/model.js) is a 50-line LightGBM + TreeSHAP engine; [a test](tests/test_browser_model.py) checks that scores and reasons match Python. So the demo can be a static page that answers at once and never sleeps ([`scripts/build_site.py`](scripts/build_site.py)).

Data: **590,540 real card payments** (IEEE-CIS / Vesta), foreign, published in 2019.

| Same 893 checks in the test month | Fraud money stopped |
|---|---|
| Random checks (average of 5 tries) | $18k (4%) |
| **Explainable model (the demo)** | **$238k (50%)** |
| First model, cannot explain itself | $227k (48%) |

Ordering by money (risk x amount) means that 354 of the 893 checks are fraud. Ordering by risk alone gives 82 of 100, but saves less money.

## Why there are two models

The first model ranks cases slightly better (PR-AUC 0.52), but about 78% of its importance sits in coded
columns such as `c1`, `c14`, `card1`. In its demo an honest payment changed to $5,000 at 3 a.m.
with 20 payments a day still scored 0.1%, because the hidden codes did not move. A fraud
analyst cannot work with that.

The **explainable model** ([`src/explainable.py`](src/explainable.py)) uses 41 features: 35 with a plain meaning
and six counters of the data owner, whose meaning we can only guess (see below):

| Question an analyst asks | Features |
|---|---|
| Is the amount unusual for this client? | ratio to the average and largest past payment, spent in 24 h |
| Is someone testing cards? | same amount from the same kind of device, small payments first, new clients on similar cards |
| Is it too fast? | payments in 1 h / 24 h, time since the last one |
| Is something hidden or missing? | anonymous proxy, no billing address, mismatches in card data |
| Is this kind of card risky? | fraud confirmed on similar cards at least 30 days ago |
| Is the card linked to too many details? * | `c1`, `c2`, `c6`, `c11` |
| Does the card have a past? * | `c13`, `c14` |

\* **A hypothesis, not a fact.** Vesta says only that C1-C14 count things "such as how many addresses are
associated with the payment card". `c1`, `c2`, `c11` are usually 1; at 10-50 the fraud rate rises from 2.4%
to 14-18%. `c13` grows by one with almost every second payment of a client, so it looks like past payments; `c1`, `c2`, `c11`
stay the same in about 8 of 10 payments of a client, so they look like addresses or contacts; `c6` and `c14` are weaker guesses.
The demo says "most likely" next to these reasons. They carry 37% of the
importance (coded columns carried 78% in the first model). Without them PR-AUC is 0.21 and $204k is stopped.

| Test month | PR-AUC | ROC-AUC | Fraud among the top 1% by score |
|---|---|---|---|
| First model | 0.521 | 0.901 | 85% |
| **Explainable model** | **0.453** (0.427 ± 0.021 over 5 seeds) | **0.890** | **82%** |
| Logistic regression, same features | 0.424 | 0.851 | 78% |

**The honest trade-off:** somewhat weaker at ranking single cases, about the same in money (50% vs 48% is
within the noise of one month), and every decision has reasons. Full numbers: [`reports/explainable.md`](reports/explainable.md).

**What I learned on the way**
- **One honest bulk buyer broke the first version.** 1,414 payments, no fraud, 614 of 709 false
  alarms. "More repeats = more risk" is only true up to a point: 3-5 equal payments mean ~12%
  fraud, 50+ mean ~0.4%. Counters are now capped and bulk buying is its own feature.
- **A feature I left out on purpose.** "This client had confirmed fraud before" lifted PR-AUC
  from 0.30 to 0.47 on the training months, but the dataset also labels later payments linked to a fraud case as fraud, so the model
  would learn the labelling rule.
- **A large amount alone is not a sign of fraud here:** 3.9% fraud when the amount is 10x the
  client's usual one, 4.2% when it is normal.
- **Suspicious values can never lower the risk** (monotone constraints), and
  [`tests/test_explain.py`](tests/test_explain.py) checks that every switch in the demo works.

**Limits**
- 39% of fraud cases still land in the low-risk group. The score is a ranking, not a calibrated
  probability: in the red band 81 of 100 payments are fraud, 19 are honest clients, so the action is "call", not "block".
- The money figures replay past data and assume instant, correct checks ([`src/review_queue.py`](src/review_queue.py)).
- The test month was opened more than once (the bulk-buyer fix, then the counters), so its numbers are slightly optimistic.
- **Clients tricked into sending money themselves** are not visible: the card and the phone are their own.
  That needs a check of the recipient's account. A bank would add: new recipient, new device, one device shared by many clients, a recently changed password.
- The data is foreign. A bank in Azerbaijan would have to retrain on its own payments.

---

# The first model in detail

End-to-end pipeline: raw data in PostgreSQL, leakage-free behaviour features in SQL, gradient
boosting vs a hand-written PyTorch network, numbers stress-tested, served as a Docker API
(`POST /predict`, demo at `/first-model`).

## Results

Trained on months 1–4, early-stopped on month 5 (validation), reported on month 6 (test).

| Model | PR-AUC | 95% interval | Fraud caught @ 1% alerts | Alerts that are fraud |
|---|---|---|---|---|
| **LightGBM** | **0.521** | 0.48–0.56 | **24.3%** | **84.8%** |
| XGBoost | 0.500 | 0.46–0.54 | 24.3% | 84.5% |
| PyTorch MLP (embeddings) | 0.485 | 0.44–0.53 | 23.5% | 81.9% |
| Logistic regression (baseline) | 0.418 | 0.38–0.46 | 23.2% | 80.7% |
| Isolation Forest (no labels) | 0.043 | 0.04–0.05 | 0.4% | 1.2% |

Random guessing gives PR-AUC ≈ 0.035. The interval comes from resampling whole test days.

<details>
<summary><b>Full table</b>: ROC-AUC, and precision / recall / F1 at each model's max-F1 threshold</summary>

| Model | PR-AUC | ROC-AUC | Recall @ 1% alerts | Precision @ 1% alerts | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| Logistic regression (baseline) | 0.4179 | 0.8499 | 23.15% | 80.65% | 50.36% | 37.99% | 0.4331 |
| XGBoost | 0.5004 | 0.8815 | 24.25% | 84.45% | 57.28% | 46.34% | 0.5123 |
| **LightGBM** | **0.5208** | **0.9008** | **24.34%** | **84.79%** | 56.33% | **49.58%** | **0.5274** |
| PyTorch MLP (embeddings) | 0.4847 | 0.8820 | 23.51% | 81.88% | 56.77% | 43.22% | 0.4908 |
| Isolation Forest (unsupervised) | 0.0433 | 0.5988 | 0.35% | 1.21% | 4.47% | 13.94% | 0.0677 |

The max-F1 threshold of each model is chosen on the validation month
([`reports/model_comparison.md`](reports/model_comparison.md)).

</details>

<p align="center"><img src="reports/figures/pr_curves.png" width="560" alt="Precision-recall curves"></p>

**Takeaways**
- **Gradient boosting wins on tabular data:** trees handle missing values, skewed amounts and
  high-cardinality IDs natively; the neural net needs log transforms, scaling and embeddings
  to get close.
- **One month cannot rank the top three precisely.** Their 95% intervals overlap; the gap to
  the logistic-regression baseline is real. Across 5 seeds LightGBM scores 0.515 ± 0.003, so
  the honest headline is 0.515, not the 0.521 of the best seed.
- **Case counts hide the money.** The riskiest 1% are mostly small frauds; see below.
- **Why PR-AUC, not accuracy:** with 3.5% fraud, "never fraud" is 96.5% accurate. PR-AUC
  rewards finding fraud without flooding analysts with false alarms.
- **Why a time split:** fraud drifts (weekly rate 1.9%–5.1%). A random split would let the
  model learn from the future.

### What the model catches in dollars

There is **$477k** of fraud in the test month. Same budget (review 1% of payments), two ways
to choose which ones ([`reports/alert_ranking.md`](reports/alert_ranking.md)):

| Review the top 1% by | Fraud cases caught | Reviewed cases that are fraud | Fraud dollars caught |
|---|---|---|---|
| fraud probability (API alert rule) | 24.3% | 84.8% | 15.1% ($71.9k) |
| **expected loss = probability × amount** | 14.6% | 50.9% | **35.9% ($171.3k)** |

Ranking by expected loss **more than doubles the money caught**, on the validation month too
(41.5% vs 17.7%). The cost: half of the reviewed payments are legitimate large purchases.
Which rule is right depends on the cost of a review, so the API returns both
`fraud_probability` and `expected_loss_usd`.

<details>
<summary><b>How much can the numbers be trusted?</b> Seeds, bootstrap, ensemble</summary>

[`src/robustness.py`](src/robustness.py) checks the headline instead of taking one run at face value.

- **Random seed.** LightGBM retrained with 5 seeds: test PR-AUC **0.5149 ± 0.0031**
  (0.5124–0.5189). Seed 42, used in the tables, happens to be the best run (0.5208).
- **Day-level bootstrap.** Resampling whole test days (fraud comes in campaigns, so single
  rows are not independent) gives 0.48–0.56 for LightGBM. Differences of 0.01–0.02 between
  the top models are within this noise.
- **Ensemble, decided on validation.** A rank average of LightGBM, XGBoost and the MLP is
  slightly better on validation (0.5924 vs 0.5868) and slightly worse on test (0.5190 vs
  0.5208). Both gaps are about the size of the seed noise, so the API keeps the single
  LightGBM: simpler to serve, no measurable loss.

Full table with dollar metrics per model: [`reports/robustness.md`](reports/robustness.md).

</details>

<details>
<summary><b>Which features are worth serving?</b> 45 served features vs ~430 raw columns</summary>

[`src/feature_ablation.py`](src/feature_ablation.py) retrains LightGBM with growing feature sets on the same split:

| Feature set | Features | PR-AUC | ROC-AUC | Recall @ 1% | Precision @ 1% |
|---|---|---|---|---|---|
| **base (served model)** | 45 | 0.5208 | 0.9008 | 24.34% | 84.79% |
| + C/D/M counters, time deltas, match flags | 66 | 0.5248 | 0.9013 | 24.28% | 84.56% |
| + V1–V339 (Vesta's anonymised features) | 405 | **0.5458** | **0.9038** | **25.50%** | **88.81%** |
| + identity (device, browser, network) | 445 | 0.5410 | 0.9033 | 25.27% | 88.03% |

- The V columns add **+0.025 PR-AUC**, about 8× the seed noise: a real gain. Identity adds nothing.
- The API stays on 45 features: an endpoint that needs 339 anonymised columns per request is
  hard to integrate and cannot be explained to analysts. If Vesta's feature service is
  available in production, the V set is the first upgrade.

</details>

<details>
<summary><b>Decision threshold</b>: why 0.748, chosen by alert budget</summary>

The threshold is **always chosen on the validation month** and applied unchanged to the test month.

- **API threshold: 0.748 (LightGBM)**, the score above which the top **1%** of validation
  payments fall. A fraud team can only review so many cases a day, so the threshold is set by
  capacity, not by a default like 0.5. On the test month it flags 0.99% of payments, catches
  24.18% of fraud, and 84.89% of alerts are real fraud (F1 0.3764). Stored in
  `models/api_config.json`; test results in `reports/api_threshold_test.json`.
- **Max-F1 threshold per model** flags more payments (higher recall, lower precision); it is the
  right choice when automatic actions (e.g. 3-D Secure step-up) are cheap.

</details>

<details>
<summary><b>Unsupervised baseline</b>: Isolation Forest</summary>

`src/train_iforest.py` fits an Isolation Forest **without labels** (`contamination` = fraud
rate in train). Random trees isolate outliers in few splits, so a short average path means an
anomaly. It shows how far "unusual" gets us when labels are late (chargebacks arrive weeks
later). Fraud that imitates normal behaviour is not an outlier, so it trails the supervised
models: PR-AUC 0.043, barely above random (0.035).

</details>

![Feature importance](reports/figures/feature_importance.png)

---

## Pipeline

```
Kaggle CSVs ──COPY──> PostgreSQL raw.*  ──SQL window functions──> features.transactions
                                                                           │
                                                           Parquet export  │
                                                                           ▼
                       ┌───────────── time split: train | valid | test ─────────────┐
                       │  LogReg baseline · XGBoost · LightGBM · PyTorch MLP        │
                       │  Isolation Forest (no labels) · feature-set ablation        │
                       └────────────────────────────┬───────────────────────────────┘
                                                    │ seeds · day bootstrap · $ metrics
                                                    │ best model
                                                    ▼
                                  FastAPI /predict  ──>  Docker image
```

### Feature engineering (`sql/04_features.sql`)
Every behavioural feature uses **only transactions before the current one**, exactly what a
real-time system knows when a payment arrives, so there is no target leakage.

| Feature | Fraud pattern it captures |
|---|---|
| `uid` = card1 + addr1 + card start day (`day − D1`) | Proxy customer ID (the dataset has none). The idea comes from the competition's 1st-place solution (Chris Deotte and Konstantin Yakovlev); this project computes the history features from it **from past transactions only**, in SQL |
| `uid_tx_last_1h`, `uid_tx_last_24h`, `card1_tx_last_24h` | **Velocity**: stolen cards are used fast, before they are blocked. 0 prior tx in 24 h → 2.4% fraud; 4+ → 7.7% |
| `amt_to_uid_mean`, `uid_prev_std_amt` | Amount unusual **for this customer** (raw amount barely separates classes) |
| `secs_since_prev_tx` | Bursts of rapid payments |
| `uid_same_amt_prev` | Repeated amounts look like subscriptions, i.e. legitimate |
| `amt_cents` | Odd cents (e.g. 49.817) mean currency conversion, i.e. a foreign merchant |
| `hour` | Night-time activity while the owner sleeps |
| `email_mismatch`, `has_identity` | Payer/recipient domain differ; device data present (7.9% vs 2.1% fraud) |

<details>
<summary><b>Data, models and serving in detail</b></summary>

**Data in PostgreSQL (`sql/`)**
- `01_create_raw_tables.sql`: 394 + 41 column raw tables, generated from the CSV headers by `src/generate_raw_ddl.py`
- `02_load_raw.sql`: bulk load with `COPY` (735k rows in ~70 s)
- `03_data_quality.sql`: class balance, duplicates, missing values, fraud rate over time and by segment ([output](reports/data_quality.txt))

**Models (`src/`)**
- `preprocess.py`: time split; category vocabulary and scaling fitted on train only
- `train_gbm.py`: logistic regression baseline, XGBoost and LightGBM with native categorical support and early stopping
- `nn_model.py` / `train_nn.py`: **PyTorch from scratch**: custom `Dataset`, `nn.Module` with one embedding table per categorical column, hand-written training loop, `BCEWithLogitsLoss` with `pos_weight` for class imbalance, AdamW, early stopping on validation PR-AUC
- `train_iforest.py`: unsupervised Isolation Forest baseline
- `evaluate.py`: PR-AUC, ROC-AUC, alert-budget metrics, threshold metrics, dollar metrics, day-level bootstrap
- `compare.py`, `robustness.py`, `feature_ablation.py`: comparison table, trust checks, feature-set ablation

**Serving (`src/api/`, `docker/`)**
- FastAPI: `POST /predict` returns the fraud probability, the expected loss and an alert flag; `GET /health`
- `POST /explain` returns the risk band and the reasons (explainable model)
- First demo page at `/first-model` (plain HTML + JavaScript) with three real test-month transactions: legitimate, borderline and fraud
- Slim Docker image with only inference dependencies, running as a non-root user
- Deployed on Render from `render.yaml`: Render builds `docker/Dockerfile` straight from this repo
- `tests/test_parity.py` checks that the API reproduces offline model scores on real transactions, guarding against training/serving skew

</details>

<details>
<summary><b>Run it yourself</b></summary>

Requires Linux or WSL2, Docker and Python 3.12.

```bash
# 1. Data: accept the competition rules on Kaggle, then put the files in data/raw/
#    https://www.kaggle.com/competitions/ieee-fraud-detection/data

# 2. Database
cp .env.example .env
docker compose up -d
docker compose exec -T db psql -U fraud -d fraud -f /sql/01_create_raw_tables.sql
docker compose exec -T db psql -U fraud -d fraud -f /sql/02_load_raw.sql
docker compose exec -T db psql -U fraud -d fraud -f /sql/03_data_quality.sql
docker compose exec -T db psql -U fraud -d fraud -f /sql/04_features.sql
docker compose exec -T db psql -U fraud -d fraud -f /sql/05_explainable_features.sql

# 3. Python environment and training
bash scripts/setup_env.sh && source ~/.venvs/fraud/bin/activate
python -m src.build_dataset
python -m src.train_gbm
python -m src.train_nn
python -m src.train_iforest
python -m src.compare
python -m src.explainable        # the explainable model and its report
python -m scripts.build_demo_cases
python -m scripts.build_dashboard_data
python -m src.robustness        # seeds, bootstrap intervals, dollars, ensemble, alert ranking
python -m src.feature_ablation  # what the unused raw columns would add
python -m pytest tests

# 4. API in Docker
docker build -f docker/Dockerfile -t fraud-api .
docker run -p 8080:8080 fraud-api
# demo page: http://localhost:8080/   ·   API docs: http://localhost:8080/docs
```

Example request:

```bash
curl -X POST http://localhost:8080/predict -H "Content-Type: application/json" \
  -d '{"amt": 117.0, "hour": 3, "product_cd": "C", "card4": "visa", "card6": "credit", "uid_tx_last_24h": 6}'
```

</details>

## Limitations and next steps
- **One test month:** the PR-AUC interval is about ±0.04, so small gaps between the top models
  are not conclusive; the dataset covers only six months.
- **Customer history comes in the request;** in production it would come from a feature store
  or the PostgreSQL feature layer.
- **The model is trained to find cases, not money;** ranking by expected loss is a post-hoc fix.
  Next: amount-weighted training and choosing the rule with the fraud team's real review cost.
- Next: probability calibration, and monitoring of drift and alert volume after deployment.

## Project structure

```
├── sql/                  # schema, bulk load, data-quality checks, feature layer
├── src/                  # dataset export, preprocessing, models, evaluation
│   └── api/              # FastAPI inference service
├── docker/Dockerfile     # inference image
├── docker-compose.yml    # PostgreSQL for local development
├── tests/                # metric, API and training/serving parity tests
├── models/               # serving artifacts (LightGBM, preprocessor, threshold)
├── reports/              # metrics, robustness, alert ranking, feature ablation, figures
└── scripts/setup_env.sh  # Python environment setup
```

Data: [IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection) (Vesta Corporation), used under the competition rules; raw data is not redistributed.
