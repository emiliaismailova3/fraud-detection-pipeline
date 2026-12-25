"""The demo as a static site for GitHub Pages: the page, the model and one real day of payments.

A static site never sleeps, and the model runs in the browser (src/api/static/model.js).
Only the AI assistant still needs the server.   python -m scripts.build_site <folder>
"""
import json
import shutil
import sys
from pathlib import Path

from src.api.main import STATIC_DIR, dashboard_data


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name in ("index.html", "model.js", "model.json", "preview.png"):
        shutil.copy(STATIC_DIR / name, out / name)
    shutil.copytree(STATIC_DIR / "fonts", out / "fonts", dirs_exist_ok=True)
    (out / "dashboard-data.json").write_text(json.dumps(dashboard_data(), separators=(",", ":")))
    (out / ".nojekyll").touch()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
