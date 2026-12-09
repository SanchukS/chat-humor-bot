"""Regenerate the public fixture using the trained models and fictional input only."""

import json
from pathlib import Path

from demo import fictional_chat
from model_inference import predict


def main():
    messages = [
        {key: turn[key] for key in ("author", "text", "time")}
        for turn in fictional_chat()
    ]
    outputs = {str(i): predict(messages, i) for i in range(len(messages))}
    Path("synthetic_predictions.json").write_text(
        json.dumps(outputs, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
