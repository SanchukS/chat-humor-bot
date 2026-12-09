"""Serve the built portfolio demo and a bounded, in-memory model API."""

import json
import os
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from model_inference import predict

INDEX = Path(__file__).resolve().parent / "dist/index.html"
BUSY = Lock()


def validate(payload):
    if not isinstance(payload, dict):
        raise TypeError
    messages = payload.get("messages")
    anchor = payload.get("anchor")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 100:
        raise ValueError
    if type(anchor) is not int or not 0 <= anchor < len(messages):
        raise ValueError
    clean = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise TypeError
        author, text, stamp = msg.get("author"), msg.get("text"), msg.get("time")
        if not isinstance(author, str) or not 0 < len(author.strip()) <= 255:
            raise ValueError
        if not isinstance(text, str) or not 0 < len(text.strip()) <= 4096:
            raise ValueError
        if stamp is not None:
            if not isinstance(stamp, str):
                raise ValueError
            datetime.fromisoformat(stamp)
        clean.append({"author": author, "text": text, "time": stamp})
    return clean, anchor


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def send(self, code, body=b"", content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        allowed = os.getenv("DEMO_ALLOWED_ORIGIN")
        if allowed and self.headers.get("Origin") == allowed:
            self.send_header("Access-Control-Allow-Origin", allowed)
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "POST, OPTIONS")
        self.end_headers()
        if body:
            self.wfile.write(body)

    def do_GET(self):
        if urlsplit(self.path).path in ("/", "/index.html") and INDEX.is_file():
            self.send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
        else:
            self.send(404)

    def do_OPTIONS(self):
        self.send(204)

    def do_POST(self):
        if self.path != "/predict":
            return self.send(404)
        if self.headers.get_content_type() != "application/json":
            return self.send(415)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 256 * 1024:
                return self.send(413)
            messages, anchor = validate(json.loads(self.rfile.read(length)))
        except (TypeError, ValueError, RecursionError):
            return self.send(400)
        if not BUSY.acquire(blocking=False):
            return self.send(429)
        try:
            result = predict(messages, anchor)
            body = json.dumps(result, allow_nan=False).encode()
        except (RuntimeError, ValueError, OSError, ImportError, KeyError) as exc:
            print("Inference failed:", type(exc).__name__, flush=True)
            return self.send(503)
        finally:
            BUSY.release()
        self.send(200, body)


if __name__ == "__main__":
    host = os.getenv("DEMO_HOST", "127.0.0.1")
    port = int(os.getenv("DEMO_PORT", "8767"))
    with ThreadingHTTPServer((host, port), Handler) as server:
        print(f"Serving model demo on {host}:{port}", flush=True)
        server.serve_forever()
