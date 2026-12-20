"""Package the trusted, repository-owned website for a Streamlit iframe.

No build server, external asset server, or execution of user-supplied code is needed.
"""
from base64 import b64encode
import json
from pathlib import Path

WEB_ROOT = Path(__file__).resolve().parent


def _data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{b64encode(path.read_bytes()).decode('ascii')}"


def build_html(app_url: str = "", animal_id: str = "") -> str:
    """Inline local assets and pass data as safely serialized JSON, never HTML."""
    template = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
    style = (WEB_ROOT / "styles.css").read_text(encoding="utf-8")
    script = (WEB_ROOT / "app.js").read_text(encoding="utf-8")
    model_module = _data_uri(WEB_ROOT / "model.js", "text/javascript")
    script = script.replace("from './model.js'", f"from '{model_module}'", 1)
    animals = json.loads((WEB_ROOT / "data/animals.json").read_text(encoding="utf-8"))
    ids = {row["animal_id"] for row in animals}
    payload = {
        "model": json.loads((WEB_ROOT / "data/model.json").read_text(encoding="utf-8")),
        "animals": animals,
        "assets": {
            f"assets/{path.name}": _data_uri(path, "image/jpeg")
            for path in sorted((WEB_ROOT / "assets").glob("*.jpg"))
        },
        "appUrl": app_url,
        "initialRoute": f"animals/{animal_id}" if animal_id in ids else "home",
    }
    summary_path = WEB_ROOT / "data/lifecycle_summary.json"
    if summary_path.exists():
        payload["lifecycleSummary"] = json.loads(summary_path.read_text(encoding="utf-8"))
    v2_path = WEB_ROOT / "data/v2_summary.json"
    if v2_path.exists():
        payload["v2Summary"] = json.loads(v2_path.read_text(encoding="utf-8"))
    serialized = json.dumps(payload, ensure_ascii=True).replace("<", "\\u003c")
    bootstrap = f"<script>globalThis.__GYEOT_EMBED__={serialized};</script>"
    template = template.replace('href="assets/favicon.svg"', f'href="{_data_uri(WEB_ROOT / "assets/favicon.svg", "image/svg+xml")}"')
    template = template.replace('<link rel="stylesheet" href="styles.css">', f"<style>{style}</style>")
    template = template.replace('<script type="module" src="app.js"></script>', "")
    return template.replace("</body>", f'{bootstrap}<script type="module">{script}</script></body>')
