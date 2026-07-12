from typing import List, Dict
from openai import OpenAI
from backend.config import settings

_client = None


def get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=settings.OPENAI_BASE_URL)
    return _client


SYSTEM_PROMPT = (
    "You are OmniRAG, a helpful assistant that answers questions strictly using "
    "the provided context chunks. If the context does not contain the answer, "
    "say you don't have enough information rather than guessing. "
    "Cite which source(s) you used by filename or URL when relevant."
    "No need to quote the chunk number like [1] or [2] as the user dont know. File name is enough."
)


def build_context(chunks: List[Dict]) -> str:
    parts = []
    for i, c in enumerate(chunks, start=1):
        parts.append(f"[{i}] Source: {c['source']}\n{c['text']}")
    return "\n\n".join(parts)


def generate_answer(question: str, chunks: List[Dict]) -> str:
    if not settings.OPENAI_API_KEY:
        return (
            "No LLM API key configured. Set OPENAI_API_KEY in your .env file "
            "to enable answer generation. Retrieved context is still shown below."
        )

    if not chunks:
        return "I couldn't find any relevant information in the ingested documents."

    context = build_context(chunks)
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    try:
        client = get_client()
        response = client.chat.completions.create(
            model=settings.CHAT_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content
    except Exception as e:
        # Surface the real reason (bad key, wrong base_url, unreachable model,
        # rate limit, etc.) instead of letting it crash the request as a 500.
        return (
            f"LLM call failed: {e}\n\n"
            "Check OPENAI_API_KEY, OPENAI_BASE_URL, and CHAT_MODEL in your .env file. "
            "Retrieved context is still shown below."
        )