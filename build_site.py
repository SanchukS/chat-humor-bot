"""Build a self-contained viewer of model predictions on dialogue excerpts."""

import json
import os
from html import escape
from pathlib import Path

from demo import fictional_chat

ROOT = Path(__file__).parent


def render():
    messages = [
        {key: row[key] for key in ("author", "time", "text")} for row in fictional_chat()
    ]
    predictions = json.loads((ROOT / "synthetic_predictions.json").read_text("utf-8"))
    if set(predictions) != {str(i) for i in range(len(messages))}:
        raise ValueError("A model result is required for every synthetic anchor")
    for result in predictions.values():
        if len(result["scores"]) != len(messages):
            raise ValueError("Prediction length differs from dialogue length")

    data = json.dumps({"messages": messages, "results": predictions}, ensure_ascii=False)
    template = (ROOT / "web/index.html").read_text("utf-8")
    return (
        template.replace("{{CSS}}", (ROOT / "web/styles.css").read_text("utf-8"))
        .replace("{{PARSER}}", (ROOT / "web/parser.js").read_text("utf-8"))
        .replace("{{SCRIPT}}", (ROOT / "web/demo.js").read_text("utf-8"))
        .replace("{{API}}", escape(os.environ.get("DEMO_API_URL", ""), quote=True))
        .replace("{{DATA}}", data.replace("<", "\\u003c"))
    )


if __name__ == "__main__":
    target = ROOT / "dist/index.html"
    target.parent.mkdir(exist_ok=True)
    target.write_text(render(), encoding="utf-8")
