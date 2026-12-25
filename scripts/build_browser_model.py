"""models/explainable.txt -> src/api/static/model.json, a compact copy the browser can run (model.js).

Thresholds are rounded down to float32: the inputs are float32, so every comparison stays the same.
Run after `python -m src.explainable`:  python -m scripts.build_browser_model
"""
import json

import lightgbm as lgb
import numpy as np

from src.config import MODELS, ROOT
from src.explainable_config import CAPPED, COUNT_CAP, EXPLAINABLE_FEATURES, LINKED, LINKED_CAP, REASON_GROUPS, REPEAT_SOURCES


def short(x) -> float:
    return float(np.format_float_positional(np.float32(x), unique=True, trim="-"))


def down(x: float) -> float:
    f = np.float32(x)
    return short(np.nextafter(f, np.float32(-np.inf)) if float(f) > x else f)


def main() -> None:
    trees = []
    for block in (MODELS / "explainable.txt").read_text().split("\nTree=")[1:]:
        kv = dict(line.split("=", 1) for line in block.split("\n\n")[0].splitlines() if "=" in line)
        n = lambda k, t=int: [t(v) for v in kv[k].split()] if kv.get(k) else []
        kinds, thresholds, bounds, bits = n("decision_type"), n("threshold", float), n("cat_boundaries"), n("cat_threshold")
        cut = []
        for kind, t in zip(kinds, thresholds):
            if kind & 1:   # categorical: the list of categories that go left
                words = bits[bounds[int(t)]:bounds[int(t) + 1]]
                cut.append([32 * i + b for i, w in enumerate(words) for b in range(32) if w >> b & 1])
            else:
                cut.append(None if np.isinf(t) else down(t))
        trees.append([n("split_feature"), kinds, cut, n("left_child"), n("right_child"), [float(f"{v:.8g}") for v in n("leaf_value", float)], n("leaf_count"), n("internal_count")])
    c = json.loads((MODELS / "explainable.json").read_text())
    assert lgb.Booster(model_file=str(MODELS / "explainable.txt")).num_trees() == len(trees)
    out = {"features": EXPLAINABLE_FEATURES, "categories": c["categories"], "groups": REASON_GROUPS, "capped": CAPPED, "cap": COUNT_CAP, "linked": LINKED, "linked_cap": LINKED_CAP,
           "repeat": REPEAT_SOURCES, "high": c["threshold_high"], "medium": c["threshold_medium"], "trees": trees}
    path = ROOT / "src/api/static/model.json"
    path.write_text(json.dumps(out, separators=(",", ":")))
    print(path, round(path.stat().st_size / 1e6, 2), "MB")


if __name__ == "__main__":
    main()
