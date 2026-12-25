"""Smoke tests for the scoring API. Requires trained models in models/."""
from fastapi.testclient import TestClient

from src.api.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_demo_page_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Oğurlanmış kartla ödəyən oğrunu necə tutmaq olar?" in response.text
    assert "Card Fraud Risk Scoring" in client.get("/first-model").text


def test_predict_returns_probability():
    payload = {"amt": 117.0, "hour": 3, "product_cd": "C", "card4": "visa",
               "card6": "credit", "p_emaildomain": "gmail.com", "uid_tx_last_24h": 6}
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert body["expected_loss_usd"] == round(body["fraud_probability"] * 117.0, 2)
    assert isinstance(body["alert"], bool)


def test_minimal_payload_is_accepted():
    # Only the amount is required; everything else may be missing
    response = client.post("/predict", json={"amt": 25.0})
    assert response.status_code == 200


def test_invalid_amount_is_rejected():
    response = client.post("/predict", json={"amt": -10})
    assert response.status_code == 422


def test_dashboard_numbers_are_consistent():
    d = client.get("/dashboard-data.json").json()
    stopped = [c["stopped_usd"] for c in d["curve"]]
    assert stopped == sorted(stopped) and stopped[-1] < d["fraud_usd"]                   # more checks stop more money
    assert all(c["stopped_usd"] > 5 * c["random_usd"] for c in d["curve"])
    assert all(c["fraud_found"] + c["honest_checked"] == c["reviews"] for c in d["curve"])
    one_percent = next(c for c in d["curve"] if c["share"] == 0.01)
    assert abs(one_percent["stopped_usd"] / d["fraud_usd"] - d["metrics"]["Explainable LightGBM"]["stopped"]) < 0.001


def test_the_queue_is_sorted_and_scored_live():
    d = client.get("/dashboard-data.json").json()
    priority = [p["result"]["review_priority"] for p in d["queue"]]
    assert priority == sorted(priority, reverse=True) and len(priority) == 10
    assert 0 < sum(p["is_fraud"] for p in d["queue"]) < 10


def test_fonts_are_served():
    assert client.get("/fonts/onest-cyrillic-wght-normal.woff2").status_code == 200
