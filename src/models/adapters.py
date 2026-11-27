import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from dotenv import load_dotenv

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None

load_dotenv()

BASE_URL = "https://openrouter.ai/api/v1"
MODELS = {
    "gemini": "google/gemini-2.0-flash-001",
    "grok": "x-ai/grok-3-mini",
    "gpt": "openai/gpt-4o-mini",
}
MODEL_CANDIDATES = {
    "gemini": [
        "google/gemini-2.0-flash-001",
        "google/gemini-2.5-flash",
        "google/gemini-1.5-flash",
    ],
    "grok": [
        "x-ai/grok-3-mini",
        "x-ai/grok-2-1212",
        "x-ai/grok-beta",
    ],
    "gpt": [
        "openai/gpt-4o-mini",
        "openai/gpt-4.1-mini",
        "openai/gpt-3.5-turbo",
    ],
}
FALLBACK_MODELS = [
    "openai/gpt-4o-mini",
    "meta-llama/llama-3.1-8b-instruct",
]
COST_PER_1M = {
    "gemini": 0.15,
    "grok": 0.30,
    "gpt": 0.30,
}
MAX_TOKENS = int(os.getenv("VERA_MAX_TOKENS", "350"))
TIMEOUT_S = float(os.getenv("VERA_REQUEST_TIMEOUT", "20"))
SAMPLE_TEMPERATURE = float(os.getenv("VERA_TEMPERATURE", "0.2"))


def api_key() -> str:
    return (os.getenv("OPENROUTER_API_KEY") or "").strip()


def live_mode() -> bool:
    key = api_key()
    return bool(key) and not key.startswith("sk-or-replace") and OpenAI is not None


def _client() -> Any:
    if not live_mode():
        return None
    return OpenAI(
        api_key=api_key(),
        base_url=BASE_URL,
        timeout=TIMEOUT_S,
        max_retries=1,
        default_headers={
            "HTTP-Referer": "http://localhost:8000",
            "X-Title": "VERA",
        },
    )


def _evidence_texts(evidence: Any) -> list[str]:
    if isinstance(evidence, str):
        return [evidence]
    texts = []
    for item in evidence or []:
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict):
            text = item.get("text") or item.get("content") or ""
            if text:
                source = item.get("source") or item.get("id") or ""
                texts.append(f"{text} [{source}]" if source else text)
    return texts


def _split_claims(answer: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", answer.strip())
    claims = []
    seen = set()
    for part in parts:
        clean = part.strip(" -\t")
        if len(clean) < 18:
            continue
        key = clean.lower()
        if key in seen:
            continue
        seen.add(key)
        claims.append(clean)
    return claims[:6]


def _parse_json(text: str) -> dict:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    try:
        data = json.loads(cleaned)
    except (ValueError, TypeError):
        data = {}
    answer = data.get("answer") if isinstance(data, dict) else None
    claims = data.get("claims") if isinstance(data, dict) else None
    if not isinstance(answer, str) or not answer.strip():
        answer = text.strip()
    if not isinstance(claims, list) or not claims:
        claims = _split_claims(answer)
    claims = [str(c).strip() for c in claims if str(c).strip()][:8]
    return {"answer": answer.strip(), "claims": claims}


def _messages(question: str, evidence: Any) -> list[dict]:
    context = "\n".join(f"- {t}" for t in _evidence_texts(evidence)[:6])
    system = (
        "You answer strictly from the supplied evidence. "
        "Return only JSON with keys answer and claims. "
        "claims must be a list of short atomic statements."
    )
    user = (
        f"Question: {question}\n\n"
        f"Evidence:\n{context or 'No evidence supplied.'}\n\n"
        "If the evidence is insufficient, say so explicitly. "
        "Do not invent citations."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]


def _discover_models(client: Any, name: str) -> list[str]:
    prefixes = {
        "gemini": ("google/", "google"),
        "grok": ("x-ai/", "grok"),
        "gpt": ("openai/", "gpt"),
    }
    prefix, needle = prefixes.get(name, ("", name.lower()))
    try:
        ids = [m.id for m in client.models.list().data]
    except Exception:
        return []
    matches = [i for i in ids if needle in i.lower()]
    return matches[:3] or [i for i in ids if i.startswith(prefix)][:3]


def _cost(model_key: str, usage: Any) -> float:
    tokens = 0
    if usage is not None:
        tokens = getattr(usage, "total_tokens", 0) or 0
        if not tokens:
            tokens = (getattr(usage, "prompt_tokens", 0) or 0) + (
                getattr(usage, "completion_tokens", 0) or 0
            )
    return round((tokens / 1_000_000) * COST_PER_1M.get(model_key, 0.25), 6)


def _offline_answer(name: str, question: str, evidence: Any) -> dict:
    texts = _evidence_texts(evidence)
    context = " ".join(t[:240] for t in texts[:2]).strip()
    lowered = question.lower()
    if "knuckle" in lowered or "arthritis" in lowered:
        stances = {
            "gemini": "No, cracking your knuckles has not been shown to cause arthritis.",
            "grok": "Current evidence does not establish that knuckle cracking causes arthritis, although habitual cracking may be linked to minor hand complaints.",
            "gpt": "The best available evidence does not support a causal link between knuckle cracking and arthritis.",
        }
        answer = stances.get(name, stances["gpt"])
    elif "coimbatore" in lowered:
        answer = "Coimbatore is a city in Tamil Nadu, India, known for its textile industry and its location near the Western Ghats."
    elif "gemini" in lowered or "grok" in lowered:
        answer = "Gemini is developed by Google DeepMind, while Grok is developed by xAI; both are served through model routers using configurable identifiers."
    elif context:
        answer = f"Based on the retrieved evidence, {context}"
    else:
        answer = f"I do not have enough verified evidence to answer: {question}"
    return {"answer": answer, "claims": _split_claims(answer)}


def ask_model(name: str, question: str, evidence: Any = None, samples: int = 1) -> dict:
    model_key = name.lower()
    started = time.perf_counter()
    result = {"answer": "", "claims": [], "model": model_key, "used_model": None}
    if samples > 1:
        outputs = [ask_model(name, question, evidence) for _ in range(samples)]
        merged = [c for item in outputs for c in item["claims"]]
        return {
            "answer": outputs[0]["answer"],
            "claims": outputs[0]["claims"],
            "samples": [item["answer"] for item in outputs],
            "model": model_key,
            "used_model": outputs[0].get("used_model"),
            "latency_ms": sum(item.get("latency_ms", 0) for item in outputs),
            "cost_usd": round(sum(item.get("cost_usd", 0) for item in outputs), 6),
            "offline": all(item.get("offline", False) for item in outputs),
            "error": outputs[0].get("error"),
            "all_claims": merged,
        }

    if not live_mode():
        fallback = _offline_answer(model_key, question, evidence)
        result.update(fallback)
        result.update(
            {
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "cost_usd": 0.0,
                "offline": True,
                "error": "offline mode: set a valid OPENROUTER_API_KEY to call models",
            }
        )
        return result

    client = _client()
    candidates = list(MODEL_CANDIDATES.get(model_key, [MODELS.get(model_key, name)]))
    errors = []
    for model_id in candidates + FALLBACK_MODELS:
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=_messages(question, evidence),
                max_tokens=MAX_TOKENS,
                temperature=SAMPLE_TEMPERATURE,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content or ""
            parsed = _parse_json(text)
            result.update(parsed)
            result.update(
                {
                    "used_model": model_id,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "cost_usd": _cost(model_key, getattr(response, "usage", None)),
                    "offline": False,
                    "error": None,
                }
            )
            return result
        except Exception as exc:
            errors.append(f"{model_id}: {type(exc).__name__}: {str(exc)[:120]}")
    discovered = _discover_models(client, model_key)
    for model_id in discovered:
        try:
            response = client.chat.completions.create(
                model=model_id,
                messages=_messages(question, evidence),
                max_tokens=MAX_TOKENS,
                temperature=SAMPLE_TEMPERATURE,
            )
            parsed = _parse_json(response.choices[0].message.content or "")
            result.update(parsed)
            result.update(
                {
                    "used_model": model_id,
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                    "cost_usd": _cost(model_key, getattr(response, "usage", None)),
                    "offline": False,
                    "error": None,
                }
            )
            return result
        except Exception as exc:
            errors.append(f"{model_id}: {type(exc).__name__}: {str(exc)[:120]}")

    fallback = _offline_answer(model_key, question, evidence)
    result.update(fallback)
    result.update(
        {
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "cost_usd": 0.0,
            "offline": True,
            "error": " | ".join(errors[-3:]) or "model request failed",
        }
    )
    return result


def ask_many(names: list[str], question: str, evidence: Any = None, samples: int = 1) -> dict:
    with ThreadPoolExecutor(max_workers=max(1, len(names))) as pool:
        futures = {
            name: pool.submit(ask_model, name, question, evidence, samples) for name in names
        }
        return {name: future.result() for name, future in futures.items()}
