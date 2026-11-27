import os
import re
from functools import lru_cache
from typing import Any

NLI_MODEL = os.getenv("VERA_NLI_MODEL", "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
LABEL_MAP = {
    "entailment": "entailment",
    "label_0": "entailment",
    "0": "entailment",
    "neutral": "neutral",
    "label_1": "neutral",
    "1": "neutral",
    "contradiction": "contradiction",
    "contradictory": "contradiction",
    "label_2": "contradiction",
    "2": "contradiction",
}
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of", "in",
    "on", "for", "and", "or", "that", "this", "it", "as", "by", "with", "from",
}
NEGATIONS = {"no", "not", "never", "none", "cannot", "cant", "doesnt", "isnt", "arent"}


@lru_cache(maxsize=1)
def get_classifier() -> Any:
    try:
        from transformers import pipeline

        return pipeline("text-classification", model=NLI_MODEL, device=-1, top_k=None)
    except Exception:
        return None


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z]+", str(text).lower()) if t not in STOPWORDS and len(t) > 2}


def _normalize_label(raw: Any, id2label: dict | None = None) -> str:
    key = str(raw).lower().strip()
    if id2label:
        for numeric, label in id2label.items():
            if str(raw) == str(numeric) or key == str(numeric).lower():
                key = str(label).lower().strip()
                break
    if key in LABEL_MAP:
        return LABEL_MAP[key]
    if "contrad" in key:
        return "contradiction"
    if "neutr" in key:
        return "neutral"
    if "entail" in key or "support" in key:
        return "entailment"
    return "neutral"


def _lexical_nli(claim: str, evidence: str) -> tuple[str, float]:
    claim_tokens = _tokens(claim)
    evidence_tokens = _tokens(evidence)
    if not claim_tokens or not evidence_tokens:
        return "neutral", 0.5
    overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
    claim_neg = bool(_tokens(claim) & NEGATIONS)
    evidence_neg = bool(_tokens(evidence) & NEGATIONS)
    if claim_neg != evidence_neg and overlap > 0.15:
        return "contradiction", round(min(0.9, 0.5 + overlap), 4)
    if overlap >= 0.45:
        return "entailment", round(min(0.95, 0.45 + overlap), 4)
    if overlap >= 0.2:
        return "neutral", round(0.45 + overlap * 0.4, 4)
    return "neutral", 0.35


@lru_cache(maxsize=512)
def _predict(claim: str, evidence: str) -> tuple[str, float]:
    classifier = get_classifier()
    if classifier is None:
        return _lexical_nli(claim, evidence)
    try:
        outputs = classifier(premise=evidence, hypothesis=claim, top_k=None)
        if outputs and isinstance(outputs[0], list):
            outputs = outputs[0]
        if not outputs:
            return _lexical_nli(claim, evidence)
        best = max(outputs, key=lambda item: float(item.get("score", 0.0)))
        config = getattr(getattr(classifier, "model", None), "config", None)
        id2label = getattr(config, "id2label", None)
        return _normalize_label(best.get("label"), id2label), round(float(best.get("score", 0.0)), 4)
    except Exception:
        try:
            outputs = classifier(f"{evidence} </s></s> {claim}")
            if outputs and isinstance(outputs[0], list):
                outputs = outputs[0]
            best = max(outputs, key=lambda item: float(item.get("score", 0.0)))
            return _normalize_label(best.get("label")), round(float(best.get("score", 0.0)), 4)
        except Exception:
            return _lexical_nli(claim, evidence)


def _evidence_items(evidence: Any) -> list[tuple[str, str]]:
    if isinstance(evidence, str):
        return [(evidence, "text")]
    items = []
    for doc in evidence or []:
        if isinstance(doc, str):
            items.append((doc, "text"))
        elif isinstance(doc, dict):
            text = doc.get("text") or doc.get("content") or ""
            if text:
                items.append((str(text), str(doc.get("id") or doc.get("source") or "text")))
    return items


def verify_claim(claim: str, evidence: Any) -> dict:
    items = _evidence_items(evidence)
    if not items:
        return {"label": "neutral", "score": 0.0, "evidence_id": None}
    best = {"entailment": (0.0, None), "contradiction": (0.0, None), "neutral": (0.0, None)}
    for text, evidence_id in items[:8]:
        label, score = _predict(claim, text)
        if score > best[label][0]:
            best[label] = (score, evidence_id)
    entail_score, entail_id = best["entailment"]
    contra_score, contra_id = best["contradiction"]
    if contra_score >= 0.7 and contra_score >= entail_score:
        return {"label": "contradiction", "score": contra_score, "evidence_id": contra_id}
    if entail_score >= 0.45 and entail_score >= contra_score:
        return {"label": "entailment", "score": entail_score, "evidence_id": entail_id}
    neutral_score, neutral_id = best["neutral"]
    if neutral_score >= max(entail_score, contra_score):
        return {"label": "neutral", "score": neutral_score, "evidence_id": neutral_id}
    label = "entailment" if entail_score >= contra_score else "contradiction"
    return {
        "label": label,
        "score": max(entail_score, contra_score),
        "evidence_id": entail_id if label == "entailment" else contra_id,
    }


def verify_claims(claims: list[str], evidence: Any) -> list[dict]:
    return [verify_claim(claim, evidence) for claim in claims or []]
