from __future__ import annotations

from typing import Any


SYSTEM_PROMPT = (
    "You are a careful reasoning assistant. Respond with your full reasoning inside "
    "<think>...</think> and then provide a concise final answer after the closing tag."
)


def build_messages(question: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]


def render_prompt(tokenizer: Any, question: str) -> str:
    messages = build_messages(question)
    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return f"{SYSTEM_PROMPT}\n\nQuestion: {question}\n"
