"""Build the portfolio page from the same replay as the command-line demo."""

from html import escape
from pathlib import Path

from demo import fictional_chat, replay


def render():
    messages = fictional_chat()
    turns = []
    for msg, event in zip(messages, replay(messages), strict=True):
        if event["action"] == "reply":
            decision = "Ответ бота"
            detail = escape(event["text"])
        else:
            decision = "Пропуск"
            detail = f"Причина в журнале демо: <code>{escape(event['reason'])}</code>"
        turns.append(
            f"<li><small>{escape(msg['author'])}</small><p>{escape(msg['text'])}</p>"
            f"<details><summary>{decision}</summary><p>{detail}</p></details></li>"
        )
    return (
        """<!doctype html>
<html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Как бот вспоминает шутку чата</title>
<style>
body{max-width:44rem;margin:3rem auto;padding:0 1rem;font:1.05rem/1.5 system-ui;color:#172734;background:#faf9f5}
ol{padding-left:2rem}li{padding:.8rem;border-bottom:1px solid #cad4d5}p{margin:.35rem 0}
summary{cursor:pointer;color:#125860}small{color:#53636b}
</style><main><h1>Как бот вспоминает шутку чата</h1>
<p>Друзья обсуждают в чате, что взять на сплав. Откройте решение под каждой репликой, чтобы увидеть,
когда бот подхватил знакомую фразу. Диалог вымышленный.</p><ol>"""
        + "".join(turns)
        + "</ol></main></html>"
    )


if __name__ == "__main__":
    target = Path("dist/index.html")
    target.parent.mkdir(exist_ok=True)
    target.write_text(render(), encoding="utf-8")
