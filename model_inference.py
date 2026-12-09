"""Run the frozen situation selector and humor classifier with local model files."""

import hashlib
import json
import os
import sys
from functools import lru_cache
from pathlib import Path


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _checkpoint(torch, root, filename, digest):
    path = root / filename
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != digest.lower():
            raise ValueError("Unexpected checkpoint checksum")
    return torch.load(path, map_location="cpu", weights_only=True)


@lru_cache(maxsize=1)
def _load():
    import torch
    from transformers import AutoModel, AutoTokenizer

    root = Path(os.environ["CHAT_HUMOR_MODEL_ROOT"]).resolve(strict=True)
    sys.path.insert(0, str(root))
    from situation_study.multichat_encoders import Selector, records
    from situation_study.multichat_humor_data import render_case
    from situation_study.multichat_humor_fit import (
        Classifier,
        encode,
    )
    from situation_study.multichat_humor_fit import (
        predict as classify,
    )

    torch.set_num_threads(min(4, torch.get_num_threads()))
    manifest = _read(root / "research/FROZEN_MODELS_2026-12-04.json")
    membership, humor = manifest["membership"], manifest["humor"]

    def backbone(path, revision):
        if (path / "revision.txt").read_text().strip() != revision:
            raise ValueError("Unexpected encoder revision")
        return (
            AutoTokenizer.from_pretrained(path, local_files_only=True),
            AutoModel.from_pretrained(path, local_files_only=True).eval(),
        )

    tokens, body = backbone(
        root / "work/encoder_selection/models/e5", membership["revision"]
    )
    selector = Selector(body.config.hidden_size, membership["mode"], 0).eval()
    selector.load_state_dict(
        _checkpoint(torch, root, membership["head"], membership["sha256"])
    )
    humor_tokens, humor_body = backbone(root / humor["base_local"], humor["revision"])
    classifier = Classifier(humor_body)
    weights = _checkpoint(torch, root, humor["model"], humor["sha256"])
    classifier.body.encoder.layer[-1].load_state_dict(weights["block"])
    classifier.head.load_state_dict(weights["head"])
    classifier.eval()

    @torch.inference_mode()
    def run(window):
        texts = list(dict.fromkeys(m["text"].strip() for m in window["messages"]))
        embeddings = []
        for start in range(0, len(texts), 12):
            batch = tokens(
                ["query: " + s for s in texts[start : start + 12]],
                padding=True,
                truncation=True,
                max_length=96,
                return_tensors="pt",
            )
            mask = batch.attention_mask.unsqueeze(-1)
            hidden = body(**batch).last_hidden_state.float()
            embeddings.append(((hidden * mask).sum(1) / mask.sum(1)).half())
        packed = records(
            [window], {s: i for i, s in enumerate(texts)}, torch.cat(embeddings)
        )
        logits, _, _ = selector(packed, "cpu")
        scores = logits[0, : len(window["messages"])].sigmoid().tolist()
        scores[window["anchor"]] = 1.0
        selected = [i for i, p in enumerate(scores) if p >= membership["threshold"]]
        # Telegram clipboard text omits machine-readable reaction and reply metadata.
        case = render_case(window, selected, {}, "demo", 0)
        probability = classify(
            classifier,
            encode(humor_tokens, [case], "reactions"),
            "cpu",
            humor_tokens.pad_token_id,
        )
        return {
            "scores": scores,
            "selected": selected,
            "humor_probability": float(probability[0]),
            "humor_threshold": humor["default_threshold"],
            "membership_threshold": membership["threshold"],
        }

    return run


def predict(messages, anchor):
    """Classify a supplied window. Anchor and selected message indices are zero-based."""
    if type(anchor) is not int or not 0 <= anchor < len(messages):
        raise ValueError("Anchor outside the supplied dialog")
    speakers = {}
    rows = []
    for msg in messages:
        speaker = speakers.setdefault(msg["author"], f"S{len(speakers) + 1}")
        rows.append(
            {
                "text": msg["text"],
                "speaker": speaker,
                "reply": None,
                "reply_outside": False,
                "media": False,
                "reactions": {},
            }
        )
    window = {
        "messages": rows,
        "anchor": anchor,
        "related": [],
        "id": "demo",
        "marker": "",
        "kind": "text",
    }
    return _load()(window)
