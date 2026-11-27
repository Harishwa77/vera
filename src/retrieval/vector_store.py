import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

try:
    import faiss
except ImportError:
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None


DEFAULT_MODEL = os.getenv("VERA_EMBEDDING_MODEL", "intfloat/e5-small-v2")


@lru_cache(maxsize=4)
def get_embedding_model(model_name: str = DEFAULT_MODEL) -> Any:
    if SentenceTransformer is None:
        return None
    try:
        return SentenceTransformer(model_name)
    except Exception:
        return None


def _prefix(text: str, model_name: str, is_query: bool) -> str:
    lowered = model_name.lower()
    if "e5" in lowered:
        return ("query: " if is_query else "passage: ") + text
    if "bge" in lowered and is_query:
        return "Represent this sentence for searching relevant passages: " + text
    return text


def embed_texts(texts: list[str], is_query: bool = False, model_name: str = DEFAULT_MODEL):
    model = get_embedding_model(model_name)
    if model is None or not texts:
        return None
    try:
        prepared = [_prefix(t, model_name, is_query) for t in texts]
        vectors = model.encode(
            prepared,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype="float32")
    except Exception:
        return None


def cosine_similarity(left: str, right: str, model_name: str = DEFAULT_MODEL) -> float:
    vectors = embed_texts([left, right], is_query=False, model_name=model_name)
    if vectors is None or len(vectors) != 2:
        return lexical_similarity(left, right)
    return float(np.dot(vectors[0], vectors[1]))


def lexical_similarity(left: str, right: str) -> float:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as sk_cosine

    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform([left, right])
        return float(sk_cosine(matrix[0:1], matrix[1:2])[0][0])
    except ValueError:
        return 0.0


class VectorStore:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self.docs: list[dict] = []
        self.index = None
        self.embeddings = None
        self.available = False

    def build(self, docs: list[dict]) -> bool:
        self.docs = list(docs)
        texts = [f"{d.get('title', '')}. {d.get('text', '')}" for d in self.docs]
        vectors = embed_texts(texts, is_query=False, model_name=self.model_name)
        if vectors is None or faiss is None:
            self.available = False
            return False
        self.embeddings = vectors
        self.index = faiss.IndexFlatIP(int(vectors.shape[1]))
        self.index.add(vectors)
        self.available = True
        return True

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict, float]]:
        if not self.available or self.index is None:
            return []
        vector = embed_texts([query], is_query=True, model_name=self.model_name)
        if vector is None:
            return []
        scores, indices = self.index.search(vector, min(top_k, len(self.docs)))
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.docs):
                results.append((self.docs[idx], float(score)))
        return results

    def save(self, directory: str) -> bool:
        if not self.available or faiss is None:
            return False
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "faiss.index"))
        np.save(str(path / "embeddings.npy"), self.embeddings)
        return True

    def load(self, directory: str) -> bool:
        if faiss is None:
            return False
        path = Path(directory)
        try:
            self.index = faiss.read_index(str(path / "faiss.index"))
            self.embeddings = np.load(str(path / "embeddings.npy"))
            self.available = True
            return True
        except Exception:
            self.available = False
            return False
