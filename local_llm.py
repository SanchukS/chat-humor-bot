"""Optional client for a loopback inference server."""

import json
from urllib.request import ProxyHandler, Request, build_opener

SYSTEM = (
    "Ты участник дружеского чата. Ответь одной короткой репликой по-русски. "
    "Когда уместно, пошути. Если лучше промолчать, напиши только ПРОПУСК. "
    "Прошлые события можно упоминать лишь из предоставленной памяти."
)
COMPOSE = (
    "Придумай короткую смешную реплику для этого диалога друзей. "
    "Если в памяти есть внутренняя шутка, используй её узнаваемую фразу. "
    "Пиши по-русски, только одну реплику."
)
def payload(context, card, system=SYSTEM):
    memory = card["text"] if card else "нет"
    return {
        "model": "qwen-local",
        "seed": 42,
        "temperature": 0.0,
        "max_tokens": 40,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": f"Память чата: {memory}\nПереписка:\n{context}",
            },
        ],
    }


def complete_local(body, *, port=8766, timeout=30):
    """Request a local model. Hosts, proxy or remote URLs cannot be supplied."""
    request = Request(
        f"http://127.0.0.1:{port:d}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with build_opener(ProxyHandler({})).open(request, timeout=timeout) as response:
        output = json.load(response)
    choice = output["choices"][0]
    reply = choice["message"]["content"]
    return {
        "reply": reply,
        "abstained": reply.strip().rstrip(".").upper() == "ПРОПУСК",
        "finish": choice["finish_reason"],
        "tokens": output["usage"]["completion_tokens"],
    }


