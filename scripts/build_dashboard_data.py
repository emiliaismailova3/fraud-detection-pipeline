"""Numbers and real payments for the dashboard page (src/api/static/dashboard.json).

1. curve: how much stolen money the team stops for different review capacities. Every point
   is the whole test month replayed with src/review_queue.py, model vs random checks.
2. queue: one real day of the test month as a fraud analyst would see it, sorted by
   risk x amount. The day is not hand-picked: it is the day whose share of fraud among the
   first ten payments is the median of all full days (first such day).

3. live: the same day as a stream: time, band, label and a rounded amount of every payment the
   model marked, and only hourly counts for the rest. days: totals of each day of the month.

Run after `python -m src.explainable`:  python -m scripts.build_dashboard_data
"""
import json

import numpy as np

from scripts.build_demo_cases import FIELDS, clean
from src.config import MODELS, ROOT, VALID_END_DAY
from src.explainable import load
from src.review_queue import at_budget

SHARES = [0.001, 0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05]
QUEUE = 10


def main() -> None:
    df = load()
    test = df[df.day >= VALID_END_DAY].copy()
    test["score"] = np.load(MODELS / "test_scores_explainable.npy")
    test["priority"] = test.score * test.amt
    cols = [test[c].to_numpy() for c in ("transaction_dt", "client_id", "is_fraud", "amt")]

    curve = []
    for share in SHARES:
        budget = int(len(test) * share)
        m = at_budget(*cols, test.priority.to_numpy(), budget)
        rnd = [at_budget(*cols, np.random.default_rng(s).random(len(test)), budget)["stopped_usd"] for s in range(5)]
        curve.append({"share": share, "reviews": m["reviews"], "stopped_usd": round(m["stopped_usd"]), "fraud_found": round(m["precision"] * m["reviews"]),
                      "stopped_cases": m["stopped_cases"], "honest_checked": m["reviews"] - round(m["precision"] * m["reviews"]), "random_usd": round(float(np.mean(rnd)))})
        print(curve[-1])

    # what a team without a model could do with the same number of checks: look at the largest payments
    largest = round(at_budget(*cols, test.amt.to_numpy(), int(len(test) * 0.01))["stopped_usd"])

    days = test.groupby("day").filter(lambda g: len(g) > 1500).groupby("day")
    hits = days.apply(lambda g: g.nlargest(QUEUE, "priority").is_fraud.sum(), include_groups=False)
    day = int(hits[hits == int(hits.median())].index[0])
    print("fraud among the first ten, by day:", hits.to_dict(), "-> day", day)
    today = test[test.day == day]
    queue = []
    for _, row in today.nlargest(QUEUE, "priority").iterrows():
        tx = {f: clean(row[f]) for f in FIELDS}
        tx["uid_prev_max_amt"] = clean(row.amt / row.amt_to_uid_max) if row.amt_to_uid_max == row.amt_to_uid_max else None
        queue.append({"is_fraud": int(row.is_fraud), "tx": tx})
    bands = json.loads((MODELS / "explainable.json").read_text())
    band = lambda d: np.where(d.score >= bands["threshold_high"], 2, np.where(d.score >= bands["threshold_medium"], 1, 0))
    b, minute = band(today), (today.transaction_dt % 86400 // 60).to_numpy()
    live = {"released_per_hour": np.bincount(minute[b == 0] // 60, minlength=24).tolist(),
            "marked": [[int(m), int(k), int(f), int(round(a))] for m, k, f, a in zip(minute, b, today.is_fraud, today.amt) if k]}
    month = []
    for number, (d, g) in enumerate(test.groupby("day"), 1):
        fraud, noticed = (g.is_fraud == 1).to_numpy(), band(g) > 0
        month.append({"day": number, "payments": len(g), "fraud_cases": int(fraud.sum()), "fraud_usd": round(float(g.amt[fraud].sum())),
                      "noticed_usd": round(float(g.amt[fraud & noticed].sum())), "live": bool(d == day)})
    out = {"largest_usd": largest, "live": live, "days": month, "payments": len(test), "fraud_cases": int(test.is_fraud.sum()), "fraud_usd": round(float(test.amt[test.is_fraud == 1].sum())), "curve": curve,
           "day": {"payments": len(today), "fraud_cases": int(today.is_fraud.sum()), "fraud_usd": round(float(today.amt[today.is_fraud == 1].sum()))}, "queue": queue}
    (ROOT / "src" / "api" / "static" / "dashboard.json").write_text(json.dumps(out, separators=(",", ":")))
    print(out["day"], [(q["tx"]["amt"], q["is_fraud"]) for q in queue])


if __name__ == "__main__":
    main()
