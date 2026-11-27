import json
import os
import re
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from .vector_store import VectorStore

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_CORPUS = BASE_DIR / "data" / "corpus.json"


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", str(text).lower())


def load_corpus(path: str | Path | None = None) -> list[dict]:
    target = Path(path or os.getenv("VERA_CORPUS_PATH") or DEFAULT_CORPUS)
    try:
        with target.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return []
    docs = payload.get("docs", []) if isinstance(payload, dict) else payload
    if not isinstance(docs, list):
        return []
    cleaned = []
    for index, doc in enumerate(docs):
        if not isinstance(doc, dict):
            continue
        cleaned.append(
            {
                "id": str(doc.get("id") or f"doc-{index + 1}"),
                "title": str(doc.get("title") or ""),
                "text": str(doc.get("text") or ""),
                "source": str(doc.get("source") or "corpus"),
            }
        )
    return cleaned


class HybridRetriever:
    def __init__(
        self,
        corpus_path: str | Path | None = None,
        dense: bool = True,
        reranker: Any = None,
    ):
        self.docs = load_corpus(corpus_path)
        self.tokenized = [tokenize(f"{d['title']} {d['text']}") for d in self.docs]
        self.bm25 = BM25Okapi(self.tokenized) if self.tokenized else None
        self.vector_store = None
        self.dense_enabled = False
        self.reranker = reranker
        if dense:
            try:
                store = VectorStore()
                self.dense_enabled = store.build(self.docs)
                if self.dense_enabled:
                    self.vector_store = store
            except Exception:
                self.dense_enabled = False
                self.vector_store = None

    def _bm25_rank(self, query: str, limit: int) -> list[tuple[int, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        ordered = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [(i, float(scores[i])) for i in ordered[:limit] if scores[i] > 0]

    def _dense_rank(self, query: str, limit: int) -> list[tuple[int, float]]:
        if not self.dense_enabled or self.vector_store is None:
            return []
        return [
            (self.docs.index(doc), score)
            for doc, score in self.vector_store.search(query, limit)
            if doc in self.docs
        ]

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        if not self.docs:
            return []
        pool = max(top_k * 4, 10)
        bm25_rank = self._bm25_rank(query, pool)
        dense_rank = self._dense_rank(query, pool)
        fused: dict[int, dict] = {}
        for rank, (idx, score) in enumerate(bm25_rank):
            fused.setdefault(idx, {"bm25_score": 0.0, "dense_score": 0.0, "rrf": 0.0})
            fused[idx]["bm25_score"] = score
            fused[idx]["rrf"] += 1.0 / (60 + rank + 1)
        for rank, (idx, score) in enumerate(dense_rank):
            fused.setdefault(idx, {"bm25_score": 0.0, "dense_score": 0.0, "rrf": 0.0})
            fused[idx]["dense_score"] = score
            fused[idx]["rrf"] += 1.0 / (60 + rank + 1)
        if not fused:
            fused = {i: {"bm25_score": 0.0, "dense_score": 0.0, "rrf": 0.0} for i in range(min(pool, len(self.docs)))}
        results = []
        for idx, values in fused.items():
            doc = self.docs[idx]
            result = dict(doc)
            result.update(values)
            result["score"] = values["rrf"]
            results.append(result)
        results.sort(key=lambda item: item["score"], reverse=True)
        results = results[:pool]
        if self.reranker is not None:
            try:
                results = self.reranker.rerank(query, results, top_k=top_k)
            except Exception:
                results = results[:top_k]
        return results[:top_k]

    def as_context(self, docs: list[dict]) -> str:
        lines = []
        for index, doc in enumerate(docs or [], start=1):
            source = doc.get("source") or doc.get("id") or "corpus"
            lines.append(f"[{index}] {doc.get('title', '')} ({source}): {doc.get('text', '')}")
        return "\n".join(lines)
