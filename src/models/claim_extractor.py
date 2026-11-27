import re
from typing import Any


def extract_claims(answer: Any) -> list[str]:
    if isinstance(answer, dict):
        answer = answer.get("answer", "")
    text = str(answer or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    claims = []
    seen = set()
    for part in parts:
        clean = re.sub(r"^\s*[-*\d.)\]]+\s*", "", part).strip()
        if len(clean) < 18:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        claims.append(clean)
    return claims[:8]


def extract_claims_llm(question: str, answer: str, model: str = "gpt") -> list[str]:
    from .adapters import ask_model

    prompt = (
        "Extract the atomic factual claims from the answer below. "
        "Return only JSON with keys answer and claims.\n\n"
        f"Question: {question}\nAnswer: {answer}"
    )
    result = ask_model(model, prompt, [])
    claims = [str(c).strip() for c in result.get("claims", []) if str(c).strip()]
    return claims[:8] or extract_claims(answer)
