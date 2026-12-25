"""How would a real fraud team use the model? A day-by-day replay of the test month.

Ranking all payments and taking the top 1% ignores what happens AFTER a review:
  - fraud confirmed  -> the card is blocked, later payments of that client are stopped too;
  - client is honest -> no more alerts about this client for 7 days.
The budget stays the same: reviews = 1% of all payments. The alert threshold is set so
that the budget is met; both models are replayed under the same rules.

Assumption: reviews are instant and always right. Labels show payments that really went
through, so "stopped" is money that WOULD have been stopped, not a proven saving.
"""
import numpy as np

MUTE_DAYS = 7


def replay(ts, client, is_fraud, amount, priority, threshold: float) -> dict:
    muted_until, blocked = {}, set()
    reviews = hits = stopped_cases = honest_stopped = 0
    stopped_usd = 0.0
    for t, c, y, a, p in zip(ts, client, is_fraud, amount, priority):
        if c in blocked:
            if y:
                stopped_cases += 1
                stopped_usd += a
            else:
                honest_stopped += 1
            continue
        if p < threshold or muted_until.get(c, -1) > t:
            continue
        reviews += 1
        if y:
            hits += 1
            stopped_cases += 1
            stopped_usd += a
            blocked.add(c)
        else:
            muted_until[c] = t + MUTE_DAYS * 86400
    return {"reviews": reviews, "precision": hits / max(reviews, 1), "stopped_cases": stopped_cases,
            "stopped_usd": stopped_usd, "honest_payments_stopped": honest_stopped}


def at_budget(ts, client, is_fraud, amount, priority, budget: int) -> dict:
    """Find the threshold whose replay uses about `budget` reviews (bisection on the quantile)."""
    low, high = 0.5, 1.0
    for _ in range(25):
        mid = (low + high) / 2
        r = replay(ts, client, is_fraud, amount, priority, float(np.quantile(priority, mid)))
        low, high = (mid, high) if r["reviews"] > budget else (low, mid)
    return replay(ts, client, is_fraud, amount, priority, float(np.quantile(priority, high)))
