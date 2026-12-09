"""Loopback HTTP demo: uv run python service.py --port 8765

POST /suggest with a JSON object:
{"query":"Снова забыли вёсла?", "episodes":[{"id":1,"text":"Вёсла? Запасная ложка!"}],
 "method":"bm25","threshold":0.0,"variant":"situation"}

The caller supplies anonymized, already eligible episodes from the same chat and
strictly before the query. threshold is method-specific; default 0 retains
any positive lexical hit for exploration. This stateless server does not read
archives, send messages to Telegram or persist requests.
"""

from __future__ import annotations

import argparse
import json
from urllib.error import URLError
from wsgiref.simple_server import WSGIRequestHandler, make_server

from generation import VARIANTS, generate
from local_llm import COMPOSE, complete_local
from local_llm import payload as model_payload
from retrieval import METHODS, rank

MAX_BYTES = 2 * 1024 * 1024


def suggest(payload: dict) -> dict:

    if not isinstance(payload, dict):
        raise TypeError("JSON object required")
    query = payload.get("query")
    cards = payload.get("episodes")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be nonempty text")
    if not isinstance(cards, list) or len(cards) > 5000:
        raise ValueError("episodes must be an array of at most 5000 eligible cards")
    by_id = {}
    for card in cards:
        if not isinstance(card, dict) or type(card.get("id")) not in (int, str):
            raise ValueError("episode id must be a string or integer")
        if not isinstance(card.get("text"), str) or card["id"] in by_id:
            raise ValueError("each episode needs text and a unique id")
        by_id[card["id"]] = card
    method = payload.get("method", "bm25")
    variant = payload.get("variant", "situation")
    threshold = payload.get("threshold", 0.0)
    backend = payload.get("backend", "template")
    if backend not in ("template", "local_llm"):
        raise ValueError("unknown backend")
    if method not in METHODS or variant not in VARIANTS:
        raise ValueError("unknown retrieval method or generation variant")
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be a number in [0,1]")
    ranking = rank(query, cards, method) if cards else []
    score = ranking[0][1] if ranking else 0.0
    selected = (
        by_id[ranking[0][0]] if ranking and score > 0 and score >= threshold else None
    )
    result = generate(query, selected, variant)
    if (
        backend == "local_llm"
        and selected
        and result["reason"] not in ("tone_guard", "already_in_context")
    ):
        completion = complete_local(model_payload(query, selected, COMPOSE))
        text = completion["reply"].strip()
        send = (
            bool(text)
            and not completion["abstained"]
            and completion["finish"] == "stop"
        )
        result = {
            "action": "reply" if send else "skip",
            "reason": "local_llm" if send else "model_abstained_or_incomplete",
            "text": text if send else None,
            "episode_id": selected["id"],
            "cue": None,
        }
    return {
        **result,
        "retrieval_score": score,
        "method": method,
    }


def application(environ, start_response):
    def respond(status, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        start_response(
            status,
            [
                ("Content-Type", "application/json; charset=utf-8"),
                ("Content-Length", str(len(body))),
            ],
        )
        return [body]

    if environ["PATH_INFO"] != "/suggest":
        return respond("404 Not Found", {"error": "unknown endpoint"})
    if environ["REQUEST_METHOD"] != "POST":
        return respond("405 Method Not Allowed", {"error": "POST required"})
    try:
        size = int(environ.get("CONTENT_LENGTH") or "0")
        if size > MAX_BYTES:
            return respond("413 Payload Too Large", {"error": "request too large"})
        if size <= 0:
            raise ValueError("positive Content-Length required")
        data = json.loads(environ["wsgi.input"].read(size).decode("utf-8"))
        return respond("200 OK", suggest(data))
    except (TypeError, ValueError, RecursionError):
        return respond("400 Bad Request", {"error": "invalid request"})
    except (URLError, TimeoutError, ConnectionError):
        return respond("503 Service Unavailable", {"error": "local model unavailable"})


class QuietHandler(WSGIRequestHandler):
    def log_message(self, fmt, *args):
        pass


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with make_server(
        "127.0.0.1", args.port, application, handler_class=QuietHandler
    ) as server:
        server.serve_forever()
