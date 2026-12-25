"""The demo must make sense to a person.

The first demo failed exactly here: an honest payment changed to $5,000, 3 a.m., 20 payments
a day still scored 0.1%, because hidden coded columns decided everything.
"""
import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.main import ExplainRequest, app, demo_cases, explain_fields, explainer, to_explainable
from src.config import FEATURES_PARQUET, ROOT, VALID_END_DAY
from src.explainable_config import EXPLAINABLE_FEATURES, REASON_GROUPS

client = TestClient(app)
# The starting point of the "try it yourself" block: a client with five ordinary earlier payments
CALM = {"amt": 41.2, "uid_prev_tx": 5, "uid_prev_mean_amt": 41.2, "uid_prev_max_amt": 60, "secs_since_prev_tx": 604800, "new_device": 0, "hour": 23, "card_new_clients_24h": 1, "c1": 1, "c2": 1, "c6": 1, "c11": 1, "c13": 0, "c14": 0,
        "has_device": 1, "device_type": "desktop", "device_same_amt_24h": 0, "device_new_cards_24h": 0, "d1": 0,
        "p_emaildomain": "gmail.com", "r_emaildomain": "gmail.com", "card6": "debit", "product_cd": "C", "card_risk": 0.02}
SIGNS = [{"device_same_amt_24h": 5, "card_same_amt_7d": 5}, {"uid_tx_last_1h": 5, "uid_tx_last_24h": 5, "secs_since_prev_tx": 120, "uid_spent_24h": 206, "uid_prev_tx": 10},
         {"ip_hidden": 1}, {"address_missing": 1}, {"card_risk": 0.2}, {"amt": 412.0}, {"c1": 20, "c2": 20, "c6": 15, "c11": 15}]


def score(tx):
    return client.post("/explain", json=tx).json()


def test_every_suspicious_sign_raises_the_risk_and_together_they_reach_red():
    tx, last = dict(CALM), score(CALM)
    assert last["band"] == "low"
    for sign in SIGNS:
        assert score({**CALM, **sign})["risk_score"] > score(CALM)["risk_score"], sign
        tx.update(sign)
        now = score(tx)
        assert now["risk_score"] > last["risk_score"], sign
        last = now
    assert last["band"] == "high"


def test_clear_signs_matter_without_the_hidden_counters():
    """The first demo failed because hidden columns decided everything."""
    tx = {k: v for sign in SIGNS[:-1] for k, v in sign.items()}
    assert score({**CALM, **tx})["risk_score"] > 5 * score(CALM)["risk_score"]
    assert score({**CALM, **tx})["band"] != "low"


def test_only_the_documented_counters_and_every_feature_belongs_to_one_reason():
    coded = {f"{p}{i}" for p in "cmv" for i in range(1, 340)} - {"c1", "c2", "c6", "c11", "c13", "c14"} | {"card1", "card2", "card3", "card5", "addr1", "addr2"}
    assert not coded & set(EXPLAINABLE_FEATURES)
    assert len(EXPLAINABLE_FEATURES) == len(set(EXPLAINABLE_FEATURES)) == sum(map(len, REASON_GROUPS.values()))


def test_reasons_add_up_to_the_score():
    row = to_explainable(ExplainRequest(**CALM))
    result = explainer.explain(row)
    base = np.log(result["risk_score"] / (1 - result["risk_score"])) - sum(r["contribution"] for r in result["reasons"])
    other = explainer.explain({**row, "ip_hidden": 1})
    base2 = np.log(other["risk_score"] / (1 - other["risk_score"])) - sum(r["contribution"] for r in other["reasons"])
    assert base == pytest.approx(base2, abs=0.02)


def test_each_story_matches_what_the_model_really_used():
    """The title of a demo case may only name something that is among the reasons shown."""
    told = {"small_then_big": ["amount"], "new_card": ["card_past", "amount"], "many_details": ["linked"], "false_alarm": ["card_past", "amount"]}
    cases = {c["key"]: {"result": explain_fields(c["tx"])} for c in demo_cases}
    for key, groups in told.items():
        shown = [r["group"] for r in cases[key]["result"]["reasons"] if r["contribution"] > 0.1][:4]
        assert set(groups) <= set(shown), (key, shown)
    assert [cases[k]["result"]["band"] for k in ("big_but_fine", "regular", "missed")] == ["low"] * 3


@pytest.mark.skipif(not (FEATURES_PARQUET.exists() and (FEATURES_PARQUET.parent / "explainable.parquet").exists()), reason="needs the feature tables")
def test_api_matches_offline_scores():
    from src.explain import to_matrix
    from src.explainable import load
    df = load()
    sample = df[df.day >= VALID_END_DAY].sample(150, random_state=0)
    offline = explainer.booster.predict(to_matrix(sample, explainer.config["categories"]))
    online = []
    for row in sample.to_dict("records"):
        tx = {k: v for k, v in row.items() if k in ExplainRequest.model_fields and v == v and v is not None}
        if row["amt_to_uid_max"] == row["amt_to_uid_max"]:
            tx["uid_prev_max_amt"] = row["amt"] / row["amt_to_uid_max"]
        online.append(score(tx)["risk_score"])
    np.testing.assert_allclose(online, offline, atol=2e-3)
