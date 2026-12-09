"""Contract checks use synthetic source text, no Telegram session or network."""

import io
import json
import unittest

from generation import VARIANTS, diagnostic, generate
from service import application


def request(data, method="POST"):
    body = json.dumps(data, ensure_ascii=False).encode("utf-8")
    statuses = []
    response = application(
        {
            "PATH_INFO": "/suggest",
            "REQUEST_METHOD": method,
            "CONTENT_LENGTH": str(len(body)),
            "wsgi.input": io.BytesIO(body),
        },
        lambda status, headers: statuses.append(status),
    )
    return statuses[0], json.loads(b"".join(response))


class CallbackTests(unittest.TestCase):
    def test_variants(self):
        card = {"id": 0, "text": "Рукавички — это «запасные тормоза»."}
        texts = set()
        for variant in VARIANTS:
            result = generate("Проверили самокат?", card, variant)
            self.assertEqual(result["cue"], "запасные тормоза")
            self.assertEqual(result["episode_id"], 0)
            texts.add(result["text"])
        self.assertEqual(len(texts), 3)

    def test_skip(self):
        card = {"id": 1, "text": "запасная ложка"}
        for query in ("запасная ложка!", "Вызовите скорую!", "Давай без шуток"):
            self.assertEqual(generate(query, card)["action"], "skip")
        self.assertEqual(generate("Есть идея?", None)["action"], "skip")

    def test_evidence(self):
        card = {
            "id": 0,
            "cue": "придуманная цитата",
            "text": "участник N1: запасной тормоз",
        }
        self.assertEqual(generate("Что взяли?", card)["cue"], "запасной тормоз")
        card["text"] = "🤣\nахаха\nага\n[photo]\n---"
        self.assertEqual(generate("Что?", card)["reason"], "no_short_source_phrase")

    def test_synthetic_diagnostic(self):
        for result in diagnostic().values():
            self.assertEqual(result["total"], 10)
            self.assertEqual(result["replies"], result["traceable_cues"])

    def test_route(self):
        data = {
            "query": "Самокат сломан?",
            "episodes": [
                {
                    "id": 7,
                    "start": 2,
                    "end": 4,
                    "anchors": [3],
                    "text": "Самокат: «запасные тормоза»",
                }
            ],
        }
        status, result = request(data)
        self.assertEqual(status, "200 OK")
        self.assertEqual(result["episode_id"], 7)
        data["episodes"] = []
        self.assertEqual(request(data)[1]["action"], "skip")
        self.assertEqual(request(data, "GET")[0], "405 Method Not Allowed")
        self.assertEqual(request({**data, "threshold": True})[0], "400 Bad Request")

    def test_accepts_no_query_text_in_error_response(self):
        status, result = request(
            {"query": "секретная тестовая фраза", "episodes": "invalid"}
        )
        self.assertEqual(status, "400 Bad Request")
        self.assertNotIn("секретная", json.dumps(result, ensure_ascii=False))
