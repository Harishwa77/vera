import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = ROOT / "data" / "corpus.json"
OUTPUT_PATH = ROOT / "data" / "processed" / "synthetic_claims.jsonl"


def load_docs() -> list[dict]:
    with CORPUS_PATH.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    docs = payload.get("docs", []) if isinstance(payload, dict) else payload
    return [doc for doc in docs if isinstance(doc, dict) and doc.get("text")]


def sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", str(text))
    return [part.strip() for part in parts if len(part.strip()) > 40]


def negate(claim: str) -> str:
    lowered = claim.lower()
    replacements = {
        " is ": " is not ",
        " are ": " are not ",
        " has ": " does not have ",
        " have ": " do not have ",
        " was ": " was not ",
        " were ": " were not ",
        " can ": " cannot ",
        " will ": " will not ",
        " shows ": " does not show ",
        " report ": " do not report ",
    }
    for source, target in replacements.items():
        if source in lowered:
            return lowered.replace(source, target, 1)
    return f"it is not true that {lowered}"


def build_rows() -> list[dict]:
    docs = load_docs()
    rng = random.Random(42)
    rows = []
    for doc in docs:
        choices = sentences(doc.get("text", ""))
        if not choices:
            continue
        claim = choices[0]
        rows.append(
            {
                "question": f"What does the evidence say about {doc.get('title', 'this topic')}?",
                "answer": claim,
                "claims": [claim],
                "evidence": [doc],
                "label": 1,
                "label_name": "entailment",
                "score": 1.0,
                "domain": "general",
            }
        )
        rows.append(
            {
                "question": f"Is the following claim supported: {negate(claim)}?",
                "answer": negate(claim),
                "claims": [negate(claim)],
                "evidence": [doc],
                "label": 0,
                "label_name": "contradiction",
                "score": 0.0,
                "domain": "general",
            }
        )
        other = rng.choice([item for item in docs if item.get("id") != doc.get("id")] or docs)
        if other and other.get("id") != doc.get("id"):
            unrelated = sentences(other.get("text", ""))
            if unrelated:
                rows.append(
                    {
                        "question": f"Is this claim supported by the source: {claim}?",
                        "answer": claim,
                        "claims": [claim],
                        "evidence": [other],
                        "label": 0,
                        "label_name": "neutral",
                        "score": 0.0,
                        "domain": "general",
                    }
                )
    return rows


def main() -> None:
    rows = build_rows()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
