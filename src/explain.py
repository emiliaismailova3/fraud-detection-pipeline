"""Turn one payment into a decision a person can read: risk band + reasons.

Used by the API and by scripts/build_demo_cases.py. No training libraries needed.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.config import MODELS
from src.explainable_config import CAPPED, COUNT_CAP, EXPLAINABLE_FEATURES, LINKED, LINKED_CAP, REASON_GROUPS, REPEAT_SOURCES


def to_matrix(df: pd.DataFrame, categories: dict[str, list[str]]) -> pd.DataFrame:
    """Raw feature columns -> model input. Shared by training and serving, so they cannot differ."""
    x = pd.DataFrame(index=df.index)
    for f in EXPLAINABLE_FEATURES:
        if f == "repeat_volume":
            x[f] = df[REPEAT_SOURCES].apply(pd.to_numeric).max(axis=1).clip(lower=COUNT_CAP).astype("float32")
        elif f in CAPPED:
            x[f] = pd.to_numeric(df[f]).clip(upper=COUNT_CAP).astype("float32")
        elif f in LINKED:
            x[f] = pd.to_numeric(df[f]).clip(upper=LINKED_CAP).astype("float32")
        elif f in categories:
            known = set(categories[f])
            values = df[f].astype(object).where(df[f].notna(), None)
            values = values.map(lambda v: v if v is None or v in known else "rare")
            x[f] = pd.Categorical(values, categories=categories[f])
        else:
            x[f] = pd.to_numeric(df[f]).astype("float32")
    return x


class Explainer:
    def __init__(self, model_dir: Path = MODELS):
        self.booster = lgb.Booster(model_file=str(model_dir / "explainable.txt"))
        self.config = json.loads((model_dir / "explainable.json").read_text())

    def explain(self, row: dict) -> dict:
        x = to_matrix(pd.DataFrame([row]), self.config["categories"])
        contrib = self.booster.predict(x, pred_contrib=True)[0]
        # Contributions are additive in log-odds: base + sum(contributions) = the model's score
        by_feature = dict(zip(EXPLAINABLE_FEATURES, contrib[:-1]))
        probability = float(1 / (1 + np.exp(-contrib.sum())))
        groups = {g: float(sum(by_feature[f] for f in fs)) for g, fs in REASON_GROUPS.items()}
        band = ("high" if probability >= self.config["threshold_high"]
                else "medium" if probability >= self.config["threshold_medium"] else "low")
        return {
            # Ranks payments well, but is NOT a calibrated probability: in the red band
            # about 81% of test payments are fraud, in the yellow one 19%. Show it as a score.
            "risk_score": round(probability, 5),
            "band": band,
            "review_priority": round(probability * float(row["amt"]), 2),
            # + raises the risk, - lowers it; sorted by strength
            "reasons": [{"group": g, "contribution": round(v, 3), "main_feature": max(REASON_GROUPS[g], key=lambda f: abs(by_feature[f]))}
                        for g, v in sorted(groups.items(), key=lambda kv: -kv[1])],
        }
