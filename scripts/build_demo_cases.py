"""Pick real test-month payments for the demo and save the fields the explainer needs.

The set is chosen to be honest: caught fraud, honest payments that look strange, and two
mistakes of the model (a false alarm and a missed fraud).

Run:  python -m scripts.build_demo_cases
"""
import json

from src.config import ROOT
from src.explainable import load
from src.explainable_config import EXPLAINABLE_FEATURES

CASES = {3499623: "small_then_big", 3555910: "new_card", 3542884: "many_details", 3535938: "big_but_fine",
         3506347: "regular", 3537316: "false_alarm", 3573267: "missed"}
FIELDS = [f for f in EXPLAINABLE_FEATURES if f != "repeat_volume"]


def clean(v):
    if v is None or v != v:
        return None
    return v if isinstance(v, str) else (int(v) if float(v).is_integer() else round(float(v), 6))


def main() -> None:
    df = load().set_index("transaction_id")
    out = []
    for tx_id, key in CASES.items():
        row = df.loc[tx_id]
        tx = {f: clean(row[f]) for f in FIELDS}
        tx["uid_prev_max_amt"] = clean(row.amt / row.amt_to_uid_max) if row.amt_to_uid_max == row.amt_to_uid_max else None
        out.append({"id": int(tx_id), "key": key, "is_fraud": int(row.is_fraud), "tx": tx})
    path = ROOT / "src" / "api" / "static" / "cases.json"
    path.write_text(json.dumps(out, indent=1))
    print(f"{len(out)} cases -> {path}")


if __name__ == "__main__":
    main()
