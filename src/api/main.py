"""FastAPI service: which payment should the bank check first?


/explain  the explainable model: risk band + reasons. The demo page uses this one.
/assistant  words the decision for the analyst with an LLM (src/assistant.py).
/predict  the first model (45 features, mostly coded columns): higher PR-AUC, no reasons.

The request carries the transaction fields plus the customer-history features
(uid_prev_tx, uid_tx_last_24h, ...). In production those history features
would come from a feature store or the PostgreSQL feature layer; here the
caller sends them, which keeps the service stateless and easy to deploy.

Run locally:  uvicorn src.api.main:app --reload
Demo page:    http://localhost:8000/
Docs:         http://localhost:8000/docs
"""
import json
import math
from pathlib import Path
from typing import Literal

import joblib
import lightgbm as lgb
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.assistant import Assistant
from src.config import CATEGORICAL, MODELS, NUMERIC
from src.explain import Explainer
from src.preprocess import as_category

MODEL_DIR = Path(MODELS)
STATIC_DIR = Path(__file__).parent / "static"
preprocessor = joblib.load(MODEL_DIR / "preprocessor.joblib")
booster = lgb.Booster(model_file=str(MODEL_DIR / "lightgbm.txt"))
api_config = json.loads((MODEL_DIR / "api_config.json").read_text())
explainer = Explainer(MODEL_DIR)
assistant = Assistant()
dashboard = json.loads((STATIC_DIR / "dashboard.json").read_text())
demo_cases = json.loads((STATIC_DIR / "cases.json").read_text())


class Transaction(BaseModel):
    """Any field may be omitted; the model treats missing values natively."""

    amt: float = Field(..., gt=0, description="Transaction amount, USD")
    hour: int | None = Field(None, ge=0, le=23)
    product_cd: str | None = Field(None, examples=["W"])
    card1: str | None = None
    card2: str | None = None
    card3: str | None = None
    card4: str | None = Field(None, examples=["visa"])
    card5: str | None = None
    card6: str | None = Field(None, examples=["debit"])
    addr1: str | None = None
    addr2: str | None = None
    dist1: float | None = None
    p_emaildomain: str | None = Field(None, examples=["gmail.com"])
    r_emaildomain: str | None = None
    c1: float | None = None
    c2: float | None = None
    c5: float | None = None
    c6: float | None = None
    c9: float | None = None
    c11: float | None = None
    c13: float | None = None
    c14: float | None = None
    d1: float | None = None
    d2: float | None = None
    d3: float | None = None
    d4: float | None = None
    d10: float | None = None
    d15: float | None = None
    m4: str | None = None
    m5: str | None = None
    m6: str | None = None
    device_type: str | None = Field(None, examples=["mobile"])
    has_identity: int = 0
    # Customer-history features (computed from previous transactions only)
    uid_prev_tx: float = 0
    uid_prev_mean_amt: float | None = None
    uid_prev_std_amt: float | None = None
    uid_tx_last_1h: float = 0
    uid_tx_last_24h: float = 0
    card1_tx_last_24h: float = 0
    secs_since_prev_tx: float | None = None
    uid_same_amt_prev: float = 0


class ExplainRequest(BaseModel):
    """Fields with a plain meaning only. Any field except the amount may be omitted."""

    amt: float = Field(..., gt=0, description="Transaction amount, USD")
    uid_prev_mean_amt: float | None = Field(None, description="Client's average past payment")
    uid_prev_max_amt: float | None = Field(None, gt=0, description="Client's largest past payment")
    uid_spent_24h: float = 0
    uid_tx_last_1h: float = Field(0, description="Client's payments in the last hour")
    uid_tx_last_24h: float = 0
    secs_since_prev_tx: float | None = None
    card_small_tx_24h: float = Field(0, description="Payments under $15 with similar cards, 24 h")
    card_same_amt_7d: float = 0
    device_same_amt_24h: float | None = Field(None, description="Same amount from the same kind of device, 24 h")
    card_new_clients_24h: float | None = None
    device_new_cards_24h: float | None = None
    uid_prev_tx: float = Field(0, description="Client's payments so far")
    d1: float | None = Field(None, description="Days since the card was first used")
    hour: int | None = Field(None, ge=0, le=23)
    usual_hour_share: float | None = Field(None, ge=0, le=1)
    has_device: int = 0
    device_type: str | None = None
    ip_hidden: int = Field(0, description="1 = the IP address is behind an anonymous proxy")
    new_device: int | None = None
    p_emaildomain: str | None = None
    r_emaildomain: str | None = None
    new_recipient_email: int | None = None
    address_missing: int = 0
    new_region_for_card: int | None = None
    match_fails: int = 0
    dist1: float | None = None
    card6: str | None = Field(None, examples=["debit"])
    card_risk: float = Field(0.035, ge=0, le=1, description="Confirmed fraud rate of similar cards, 30 days ago or older")
    product_cd: str | None = None
    c1: float | None = Field(None, description="Vesta counter; we read it as details linked to the card")
    c2: float | None = None
    c6: float | None = None
    c11: float | None = None
    c13: float | None = Field(None, description="Vesta counter; we read it as the card's past payments")
    c14: float | None = None


def to_explainable(tx: ExplainRequest) -> dict:
    """Derived fields are computed here, so a caller cannot send an inconsistent request."""
    row = tx.model_dump()
    amt, mean, largest = row["amt"], row["uid_prev_mean_amt"], row.pop("uid_prev_max_amt")
    row["amt_cents"] = round(amt - math.floor(amt), 3)
    row["amt_to_uid_mean"] = amt / mean if mean else None
    row["amt_to_uid_max"] = amt / largest if largest else None
    row["payer_email_missing"] = int(row["p_emaildomain"] is None)
    row["email_mismatch"] = int(row["r_emaildomain"] is not None and row["p_emaildomain"] != row["r_emaildomain"])
    return row


class Score(BaseModel):
    fraud_probability: float
    expected_loss_usd: float = Field(..., description="probability x amount: sort the review queue by this to target the money")
    alert: bool
    threshold: float
    model: str


def to_features(tx: Transaction) -> pd.DataFrame:
    """Recreate the derived columns exactly as sql/04_features.sql does."""
    row = tx.model_dump()
    row["log_amt"] = math.log1p(row["amt"])
    row["amt_cents"] = round(row["amt"] - math.floor(row["amt"]), 3)
    row["email_mismatch"] = int(
        row["r_emaildomain"] is not None and row["p_emaildomain"] != row["r_emaildomain"]
    )
    mean = row["uid_prev_mean_amt"]
    row["amt_to_uid_mean"] = row["amt"] / mean if mean else None
    df = pd.DataFrame([row])[NUMERIC + CATEGORICAL]
    df[NUMERIC] = df[NUMERIC].astype("float64")
    return df


app = FastAPI(
    title="Fraud Detection API",
    description="Scores a card transaction with a LightGBM model trained on IEEE-CIS data.",
    version="1.0.0",
)


app.add_middleware(GZipMiddleware, minimum_size=2000)
# The static copy of the demo (GitHub Pages) calls only the assistant here
app.add_middleware(CORSMiddleware, allow_origins=["https://emiliaismailova3.github.io"], allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
app.mount("/fonts", StaticFiles(directory=STATIC_DIR / "fonts"), name="fonts")


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
def dashboard_page() -> FileResponse:
    """The dashboard: review capacity, a real queue of payments, the signs of fraud, a payment to try."""
    return FileResponse(STATIC_DIR / "index.html", headers={"Cache-Control": "no-cache"})


@app.get("/preview.png", include_in_schema=False)
def preview() -> FileResponse:
    """The picture shown when someone shares the link."""
    return FileResponse(STATIC_DIR / "preview.png")


@app.get("/first-model", include_in_schema=False)
def first_demo_page() -> FileResponse:
    """The original demo of the first model, kept for comparison."""
    return FileResponse(STATIC_DIR / "first_model.html", headers={"Cache-Control": "no-cache"})


def explain_fields(tx: dict) -> dict:
    return explainer.explain(to_explainable(ExplainRequest(**{k: v for k, v in tx.items() if k in ExplainRequest.model_fields})))


@app.get("/dashboard-data.json", include_in_schema=False)
def dashboard_data() -> dict:
    """Test-month numbers and one real day of payments, explained live by the model."""
    c = explainer.config
    return {**dashboard, "queue": [{**p, "result": explain_fields(p["tx"])} for p in dashboard["queue"]],
            "high_risk": round(c["bands"]["high"]["share_of_payments"] * dashboard["payments"]), "try_base": next(p["tx"] for p in demo_cases if p["key"] == "many_details"),
            **{k: c[k] for k in ("metrics", "bands", "base_rate", "evidence", "evidence_product", "evidence_recipient_email")}}


@app.post("/explain")
def explain(tx: ExplainRequest) -> dict:
    """Risk band, risk score and the reasons behind them, strongest first."""
    return explainer.explain(to_explainable(tx))


class AssistRequest(BaseModel):
    tx: ExplainRequest
    lang: Literal["az", "ru", "en"] = "az"


@app.post("/assistant")
def assist(q: AssistRequest) -> dict:
    """Why the payment is suspicious and what to tell the client, in plain words. `source` says who wrote it."""
    row = to_explainable(q.tx)
    return assistant.advise(row, explainer.explain(row), q.lang)


@app.get("/model.json", include_in_schema=False)
def browser_model() -> FileResponse:
    """The explainable model for src/api/static/model.js, which scores payments in the browser."""
    return FileResponse(STATIC_DIR / "model.json")


@app.get("/model.js", include_in_schema=False)
def browser_engine() -> FileResponse:
    return FileResponse(STATIC_DIR / "model.js", headers={"Cache-Control": "no-cache"})


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": api_config["model"]}


@app.post("/predict", response_model=Score)
def predict(tx: Transaction) -> Score:
    """The first model: stronger ranking, but its main inputs are coded columns nobody can explain."""
    x = as_category(preprocessor.transform_tree(to_features(tx)), preprocessor)
    probability = float(booster.predict(x)[0])
    threshold = api_config["alert_threshold"]
    return Score(
        fraud_probability=round(probability, 5),
        expected_loss_usd=round(probability * tx.amt, 2),
        alert=probability >= threshold,
        threshold=round(threshold, 5),
        model=api_config["model"],
    )
