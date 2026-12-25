"""Grounded answer generation over retrieved chunks, via the Groq."""

import os

from groq_client import get_client

LLM_MODEL = "openai/gpt-oss-20b"  # override with LLM_MODEL in .env

SYSTEM = (
    "You answer questions about the Andhra Pradesh government portal using ONLY the provided context. "
    "Reply in plain English in 2-4 short sentences suitable for being read aloud: no markdown, lists or URLs. "
    "If the context does not contain the answer, say you could not find it on the portal."
)


def answer(query: str, hits: list[dict]) -> str:
    context = "\n\n".join(f"[{i}] {h['title']}\n{h['text'][:1200]}" for i, h in enumerate(hits[:4], 1))
    resp = get_client().chat.completions.create(
        model=os.environ.get("LLM_MODEL", LLM_MODEL),
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {query}"},
        ],
        max_tokens=800,
        reasoning_effort="low",
        temperature=0.2,
    )
    return resp.choices[0].message.content.strip()
