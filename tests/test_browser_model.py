"""The model that runs in the browser must give the same answers as the Python one."""
import json
import random
import shutil
import subprocess

import pytest

from src.api.main import STATIC_DIR, ExplainRequest, dashboard, demo_cases, explain

RUN = """
import {readFileSync} from "node:fs"; import {pathToFileURL} from "node:url";
const [dir, file] = process.argv.slice(2), {engine} = await import(pathToFileURL(dir + "/model.js"));
const run = engine(JSON.parse(readFileSync(dir + "/model.json"))), rows = JSON.parse(readFileSync(file)); console.log(JSON.stringify(rows.map(run)));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_browser_model_matches_python(tmp_path):
    rng = random.Random(0)
    base = [p["tx"] for p in dashboard["queue"]] + [c["tx"] for c in demo_cases]
    rows = []
    for tx in base * 12:
        tx = {k: v for k, v in tx.items() if k in ExplainRequest.model_fields}
        for k in rng.sample(sorted(tx), 6):
            if k in ("amt", "hour", "card_risk"):
                continue
            other = rng.choice(base).get(k)
            tx[k] = other if other is not None or ExplainRequest.model_fields[k].default is None else ExplainRequest.model_fields[k].default
        tx["amt"] = round(rng.choice([0.5, 41, 412.37, 950, 5000, 31937]) * rng.random() + 0.3, 2)
        rows.append(tx)
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    (tmp_path / "run.mjs").write_text(RUN)
    out = subprocess.run(["node", str(tmp_path / "run.mjs"), str(STATIC_DIR), str(tmp_path / "rows.json")], capture_output=True, text=True, check=True)
    for tx, js in zip(rows, json.loads(out.stdout)):
        py = explain(ExplainRequest(**tx))
        assert js["band"] == py["band"] and abs(js["risk_score"] - py["risk_score"]) <= 2e-5
        want = {r["group"]: r["contribution"] for r in py["reasons"]}
        assert all(abs(r["contribution"] - want[r["group"]]) <= 0.002 for r in js["reasons"])
