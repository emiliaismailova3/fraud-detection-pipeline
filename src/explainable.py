"""Train and evaluate the explainable model that the demo page uses.

Why a second model? In the first one (45 features) about 78% of the importance sits in
coded columns (c1, c14, card1 ...) that nobody can explain, so the demo could say
"95% fraud" but not why. This model only sees features with a plain meaning.

Same time split as every other model: train < day 122, valid < day 152, test after.
Features and constraints were chosen on time windows inside days 1-151. The test month was
opened several times: the first run showed that one honest bulk buyer (1,414 payments, no fraud)
caused 614 of 709 false alarms, which led to COUNT_CAP and `repeat_volume`. Vesta's counters
were added later. Both changes were chosen on months 1-5, but the final test numbers are
therefore slightly optimistic.

Run:  python -m src.explainable        (needs sql/05_explainable_features.sql)
"""
import json

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (
    ALERT_RATE, FEATURES_PARQUET, MIN_CATEGORY_COUNT, MODELS, PROCESSED, RANDOM_SEED, REPORTS,
    TRAIN_END_DAY, VALID_END_DAY,
)
from src.evaluate import bootstrap_ci, evaluate, money_at_alert_budget
from src.explain import to_matrix
from src.explainable_config import EXPLAINABLE_CATEGORICAL, EXPLAINABLE_FEATURES, NEVER_LOWERS_RISK, NEVER_RAISES_RISK, REASON_GROUPS

from src.review_queue import MUTE_DAYS, at_budget

EXPLAINABLE_PARQUET = PROCESSED / "explainable.parquet"
SEEDS = [42, 1, 2, 3, 4]
PARAMS = dict(
    n_estimators=3000, learning_rate=0.05, num_leaves=63, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10, cat_smooth=20,
    monotone_constraints=[int(f in NEVER_LOWERS_RISK) - int(f in NEVER_RAISES_RISK) for f in EXPLAINABLE_FEATURES],
    monotone_constraints_method="intermediate", n_jobs=-1, verbose=-1,
)
# Value ranges used to show real fraud rates next to a reason in the demo
EVIDENCE_BINS = {
    "amt_to_uid_mean": [0, 0.5, 1.5, 3, 10, np.inf],
    "uid_tx_last_1h": [0, 1, 2, 3, 5, np.inf],
    "uid_tx_last_24h": [0, 1, 2, 3, 5, np.inf],
    "card_small_tx_24h": [0, 1, 2, 3, 5, np.inf],
    "device_same_amt_24h": [0, 1, 2, 3, 5, 10, 50, np.inf],
    "ip_hidden": [0, 1, np.inf],
    "address_missing": [0, 1, np.inf],
    "card_risk": [0, 0.02, 0.035, 0.06, 0.1, np.inf],
    "uid_prev_tx": [0, 1, 3, 10, 30, np.inf],
    "c1": [0, 2, 3, 6, 11, 51, np.inf],
    "c13": [0, 1, 2, 6, 11, np.inf],
    "c14": [0, 1, 2, 6, np.inf],
}


def load() -> pd.DataFrame:
    if not EXPLAINABLE_PARQUET.exists():
        from src.db import get_engine
        pd.read_sql("SELECT * FROM features.explainable", get_engine()).to_parquet(EXPLAINABLE_PARQUET, index=False)
    df = pd.read_parquet(FEATURES_PARQUET).merge(pd.read_parquet(EXPLAINABLE_PARQUET), on="transaction_id")
    return df.sort_values(["transaction_dt", "transaction_id"]).reset_index(drop=True)


def learn_categories(train: pd.DataFrame) -> dict[str, list[str]]:
    out = {}
    for col in EXPLAINABLE_CATEGORICAL:
        counts = train[col].value_counts()
        out[col] = sorted(counts[counts >= MIN_CATEGORY_COUNT].index) + ["rare"]
    return out


def fit(x_tr, y_tr, x_va, y_va, seed: int) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**PARAMS, random_state=seed)
    model.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(80, verbose=False)])
    return model


def fraud_rate_by_value(train: pd.DataFrame) -> dict[str, list[dict]]:
    """Real fraud rate for each value range, on the TRAIN months: the evidence behind a reason."""
    out = {}
    for f, edges in EVIDENCE_BINS.items():
        g = train.groupby(pd.cut(train[f], edges, right=False), observed=True).is_fraud.agg(["size", "mean"])
        out[f] = [{"from": float(i.left), "to": None if np.isinf(i.right) else float(i.right),
                   "n": int(r["size"]), "fraud_rate": round(float(r["mean"]), 4)}
                  for i, r in g.iterrows() if r["size"] >= 200]
    return out


def main() -> None:
    df = load()
    train = df[df.day < TRAIN_END_DAY]
    valid = df[(df.day >= TRAIN_END_DAY) & (df.day < VALID_END_DAY)]
    test = df[df.day >= VALID_END_DAY]
    y_tr, y_va, y_te = (d.is_fraud.to_numpy() for d in (train, valid, test))
    amt = test.amt.to_numpy()

    categories = learn_categories(train)
    x_tr, x_va, x_te = (to_matrix(d, categories) for d in (train, valid, test))

    # Fair baseline: logistic regression on the SAME understandable features
    def dense(x):
        num = x.drop(columns=EXPLAINABLE_CATEGORICAL)
        num = np.sign(num) * np.log1p(num.abs())
        return pd.concat([num.fillna(0), num.isna().astype("float32").add_suffix("_missing"),
                          pd.get_dummies(x[EXPLAINABLE_CATEGORICAL]).astype("float32")], axis=1)
    logreg = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(dense(x_tr), y_tr)

    models = {s: fit(x_tr, y_tr, x_va, y_va, s) for s in SEEDS}
    model = models[RANDOM_SEED]
    scores = {"Explainable LightGBM": model.predict_proba(x_te)[:, 1],
              "Logistic regression, same features": logreg.predict_proba(dense(x_te))[:, 1]}
    # The first model, scored again on exactly the same rows
    from src.preprocess import as_category
    pre, first = joblib.load(MODELS / "preprocessor.joblib"), lgb.Booster(model_file=str(MODELS / "lightgbm.txt"))
    scores = {"First LightGBM (45 features, mostly codes)": first.predict(as_category(pre.transform_tree(test), pre)), **scores}

    rows = []
    for name, s in scores.items():
        m = evaluate(y_te, s)
        rows.append({"model": name, **m,
                     "fraud $ caught, top 1% by probability": money_at_alert_budget(y_te, s, amt)["usd_recall"],
                     "fraud $ caught, top 1% by expected loss": money_at_alert_budget(y_te, s * amt, amt)["usd_recall"]})
    table = pd.DataFrame(rows).set_index("model")
    seeds = [evaluate(y_te, m.predict_proba(x_te)[:, 1])["pr_auc"] for m in models.values()]
    seed_usd = [money_at_alert_budget(y_te, m.predict_proba(x_te)[:, 1] * amt, amt)["usd_recall"] for m in models.values()]

    # Decision bands, chosen on VALIDATION scores: red = top 1%, yellow = next 4%
    s_va, s_te = model.predict_proba(x_va)[:, 1], scores["Explainable LightGBM"]
    red, yellow = (float(np.quantile(s_va, q)) for q in (1 - ALERT_RATE, 0.95))
    bands = {}
    for band, mask in {"high": s_te >= red, "medium": (s_te >= yellow) & (s_te < red), "low": s_te < yellow}.items():
        bands[band] = {"share_of_payments": round(float(mask.mean()), 4), "fraud_rate": round(float(y_te[mask].mean()), 4),
                       "share_of_fraud": round(float(y_te[mask].sum() / y_te.sum()), 4)}
    # Business value: replay the month as a fraud team with 1% review capacity would live it
    budget, usd_total = int(len(test) * ALERT_RATE), float(amt[y_te == 1].sum())
    order = {"Explainable LightGBM": s_te * amt, "First LightGBM (45 features, mostly codes)": scores["First LightGBM (45 features, mostly codes)"] * amt,
             "Random checks": np.random.default_rng(0).random(len(test))}
    queue = {n: at_budget(test.transaction_dt.to_numpy(), test.client_id.to_numpy(), y_te, amt, p, budget) for n, p in order.items()}
    replay = pd.DataFrame({n: {"reviews": q["reviews"], "fraud among reviews": round(q["precision"], 3),
                               "fraud $ stopped": round(q["stopped_usd"]), "share of fraud $": round(q["stopped_usd"] / usd_total, 3)}
                           for n, q in queue.items()}).T

    MODELS.mkdir(exist_ok=True)
    model.booster_.save_model(MODELS / "explainable.txt")
    config = {
        "features": EXPLAINABLE_FEATURES, "categories": categories, "threshold_high": red, "threshold_medium": yellow,
        "base_rate": round(float(y_tr.mean()), 4), "bands": bands, "evidence": fraud_rate_by_value(train),
        "evidence_product": {k: round(float(v), 4) for k, v in train.groupby("product_cd").is_fraud.mean().items()},
        "evidence_recipient_email": {k: round(float(v), 4) for k, v in train.groupby("r_emaildomain").is_fraud.agg(["size", "mean"]).query("size >= 500")["mean"].items()},
        "metrics": {n: {"pr_auc": table.loc[n, "pr_auc"], "roc_auc": table.loc[n, "roc_auc"], "precision_top1": table.loc[n, "precision_at_1%_alerts"], "stopped": round(queue[n]["stopped_usd"] / usd_total, 3)} for n in table.index[:2]},
        "business": {"payments": int(len(test)), "reviews": queue["Explainable LightGBM"]["reviews"], "fraud_usd": round(usd_total),
                     "stopped_usd": round(queue["Explainable LightGBM"]["stopped_usd"]), "random_usd": round(queue["Random checks"]["stopped_usd"])},
    }
    (MODELS / "explainable.json").write_text(json.dumps(config, indent=1))

    gain = pd.Series(model.booster_.feature_importance("gain"), EXPLAINABLE_FEATURES)
    groups = pd.Series({g: gain[f].sum() for g, f in REASON_GROUPS.items()}) / gain.sum()
    ci = bootstrap_ci(y_te, s_te, test.day.to_numpy())
    REPORTS.joinpath("explainable.md").write_text(
        "# Explainable model vs the first model\n\nTest month (days 152-183), not used for training or feature selection. It was opened several times "
        "during development (first a bulk-buyer fix, then six of Vesta's counters were added); every change was "
        "chosen on months 1-5, but the numbers below are slightly optimistic.\n\n"
        + table.to_markdown() + "\n\n"
        + f"- Explainable model over {len(SEEDS)} seeds: PR-AUC {np.mean(seeds):.3f} ± {np.std(seeds, ddof=1):.3f} "
          f"(min {min(seeds):.3f}, max {max(seeds):.3f}); fraud $ caught by expected loss {np.mean(seed_usd):.3f} ± {np.std(seed_usd, ddof=1):.3f}.\n"
        + f"- 95% interval of the PR-AUC from resampling whole test days: {ci[0]:.2f}-{ci[1]:.2f}.\n\n"
        + f"## Business view: the month replayed\n\nSame {budget} reviews for everyone, ordered by expected loss (probability x amount). A confirmed "
          f"fraud blocks the client, an honest client is not bothered again for {MUTE_DAYS} days (`src/review_queue.py`).\n\n" + replay.to_markdown()
        + "\n\n## Decision bands (thresholds chosen on validation, applied to test)\n\n" + pd.DataFrame(bands).T.to_markdown()
        + "\n\n## What the model relies on\n\n" + groups.sort_values(ascending=False).round(3).rename("share of importance").to_markdown() + "\n")
    print(REPORTS.joinpath("explainable.md").read_text(), "best iteration", model.best_iteration_, config["business"])
    np.save(MODELS / "test_scores_explainable.npy", s_te)


if __name__ == "__main__":
    main()
