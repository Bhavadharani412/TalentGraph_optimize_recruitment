"""Dense 384-dimensional vector embeddings (all-MiniLM-L6-v2) and FAISS cosine similarity index."""

import logging
import os
import re
from typing import Any

import faiss
import numpy as np

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 384
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

DEFAULT_JD_QUERY = (
    "Senior AI Engineer building production dense embeddings retrieval, vector databases, "
    "hybrid search, recommendation systems, information retrieval, ranking evaluation frameworks "
    "with NDCG, MRR, MAP and A/B testing, deep learning frameworks PyTorch and TensorFlow, "
    "and LLM fine-tuning in Python."
)

# Domain concept expansion bridges short lexical tokens (e.g. "React, Vue" -> "Frontend")
# before encoding with all-MiniLM-L6-v2 so short skill lists map to their semantic domain.
_DOMAIN_EXPANSIONS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(r"(?<!\w)(?:react|vue|vue\.js|angular|next\.js|tailwind|css|html|redux|webpack|frontend)(?!\w)", re.IGNORECASE),
        "frontend web UI development user interface engineering",
    ),
    (
        re.compile(r"(?<!\w)(?:pytorch|tensorflow|keras|deep learning|neural network|cnn|gans)(?!\w)", re.IGNORECASE),
        "deep learning frameworks neural networks machine learning models",
    ),
    (
        re.compile(r"(?<!\w)(?:faiss|pinecone|weaviate|milvus|qdrant|pgvector|opensearch|elasticsearch|vector database|vector search)(?!\w)", re.IGNORECASE),
        "vector database dense retrieval similarity search indexing",
    ),
    (
        re.compile(r"(?<!\w)(?:sentence transformers|embeddings|semantic search|information retrieval|recommendation systems|bm25|haystack|rag)(?!\w)", re.IGNORECASE),
        "dense embeddings semantic search information retrieval recommendation ranking systems",
    ),
    (
        re.compile(r"(?<!\w)(?:lora|qlora|peft|fine-tuning llms|hugging face transformers|llm)(?!\w)", re.IGNORECASE),
        "large language model fine-tuning transformer adaptation",
    ),
    (
        re.compile(r"(?<!\w)(?:ndcg|mrr|map|a/b test|ab test|offline evaluation|evaluation framework)(?!\w)", re.IGNORECASE),
        "ranking evaluation metrics offline benchmark A/B testing",
    ),
    (
        re.compile(r"(?<!\w)(?:kubeflow|mlops|bentoml|mlflow|weights & biases)(?!\w)", re.IGNORECASE),
        "MLOps machine learning model deployment production serving",
    ),
]

_MODEL_INSTANCE = None
_EMBEDDING_CACHE: dict[str, np.ndarray] = {}


def get_embedding_model():
    """Lazily load and cache the SentenceTransformer model (offline-first)."""
    global _MODEL_INSTANCE
    if _MODEL_INSTANCE is not None:
        return _MODEL_INSTANCE

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer

    try:
        _MODEL_INSTANCE = SentenceTransformer(MODEL_NAME, local_files_only=True)
    except Exception:
        os.environ["HF_HUB_OFFLINE"] = "0"
        os.environ["TRANSFORMERS_OFFLINE"] = "0"
        _MODEL_INSTANCE = SentenceTransformer(MODEL_NAME)
    return _MODEL_INSTANCE


def enrich_technical_text(text: str) -> str:
    """Augment short technical text with canonical domain descriptions prior to embedding."""
    if not text:
        return ""
    expansions = [desc for pattern, desc in _DOMAIN_EXPANSIONS if pattern.search(text)]
    if not expansions:
        return text
    return f"{text}. Domain concepts: {'; '.join(expansions)}."


def build_candidate_text(cand: dict[str, Any]) -> str:
    """Consolidate candidate title, skills, and technical experience summary into semantic text."""
    profile = cand.get("profile", {})
    skills = cand.get("skills", [])
    history = cand.get("career_history", [])

    skill_names = ", ".join(s.get("name", "") for s in skills if s.get("name"))
    role_titles = ", ".join(h.get("title", "") for h in history if h.get("title"))

    consolidated = (
        f"Title: {profile.get('current_title') or ''}. "
        f"Past roles: {role_titles}. "
        f"Skills: {skill_names}."
    )
    return enrich_technical_text(consolidated)


def embed_texts(
    texts: list[str],
    batch_size: int = 256,
    enrich: bool = True,
    use_cache: bool = True,
) -> np.ndarray:
    """Generate L2-normalized 384-d float32 embeddings for a batch of texts."""
    if not texts:
        return np.zeros((0, EMBEDDING_DIM), dtype=np.float32)
    processed = [enrich_technical_text(t) if enrich else t for t in texts]
    model = get_embedding_model()

    if not use_cache:
        vecs = model.encode(
            processed,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.asarray(vecs, dtype=np.float32)

    missing_unique: list[str] = []
    missing_set: set[str] = set()
    for p in processed:
        if p not in _EMBEDDING_CACHE and p not in missing_set:
            missing_set.add(p)
            missing_unique.append(p)

    if missing_unique:
        encoded = model.encode(
            missing_unique,
            batch_size=batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        encoded_arr = np.asarray(encoded, dtype=np.float32)
        for text_key, vec in zip(missing_unique, encoded_arr):
            _EMBEDDING_CACHE[text_key] = vec

    out = np.empty((len(processed), EMBEDDING_DIM), dtype=np.float32)
    for idx, p in enumerate(processed):
        out[idx] = _EMBEDDING_CACHE[p]
    return out


def embed_text(text: str, enrich: bool = True, use_cache: bool = True) -> np.ndarray:
    """Generate a single L2-normalized 384-d float32 embedding vector."""
    return embed_texts([text], batch_size=1, enrich=enrich, use_cache=use_cache)[0]


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 384-d vectors."""
    a = np.asarray(vec_a, dtype=np.float32).ravel()
    b = np.asarray(vec_b, dtype=np.float32).ravel()
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return float(np.dot(a / norm_a, b / norm_b))


def semantic_similarity_texts(query_text: str, candidate_text: str) -> float:
    """Embed a query and candidate text and return their cosine similarity in [0.0, 1.0]."""
    vecs = embed_texts([query_text, candidate_text], batch_size=2, enrich=True)
    sim = float(np.dot(vecs[0], vecs[1]))
    return max(0.0, min(1.0, sim))


def serialize_embedding(vec: np.ndarray) -> bytes:
    """Serialize a 384-d float32 vector to a 1,536-byte raw binary blob for SQLite."""
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if arr.shape[0] != EMBEDDING_DIM:
        raise ValueError(f"Expected {EMBEDDING_DIM}-d vector, got {arr.shape[0]}")
    return arr.tobytes()


def deserialize_embedding(blob: bytes | None) -> np.ndarray | None:
    """Deserialize a 1,536-byte SQLite BLOB back into a 384-d float32 numpy array."""
    if not blob:
        return None
    arr = np.frombuffer(blob, dtype=np.float32)
    if arr.shape[0] != EMBEDDING_DIM:
        return None
    return arr.copy()


class FaissCandidateIndex:
    """In-memory FAISS IndexFlatIP (cosine similarity on L2-normalized 384-d vectors)."""

    def __init__(self, dim: int = EMBEDDING_DIM) -> None:
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.vectors: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self.candidate_ids: list[str] = []

    @property
    def size(self) -> int:
        return int(self.index.ntotal)

    def build(self, candidate_ids: list[str], matrix: np.ndarray) -> None:
        """Populate the FAISS index from an (N, 384) float32 L2-normalized matrix."""
        self.index.reset()
        self.candidate_ids = list(candidate_ids)
        if len(candidate_ids) == 0:
            self.vectors = np.zeros((0, self.dim), dtype=np.float32)
            return
        mat = np.ascontiguousarray(matrix, dtype=np.float32)
        faiss.normalize_L2(mat)
        self.vectors = mat
        self.index.add(mat)

    def score_all(self, query_vec: np.ndarray) -> np.ndarray:
        """Compute cosine similarity in [0, 1] for all N indexed candidates against `query_vec`."""
        if self.size == 0:
            return np.zeros((0,), dtype=np.float32)
        q = np.ascontiguousarray(query_vec.reshape(1, self.dim), dtype=np.float32)
        faiss.normalize_L2(q)
        scores = (self.vectors @ q.T).ravel()
        return np.clip(scores, 0.0, 1.0)

    def search_top_k(self, query_vec: np.ndarray, k: int = 100) -> list[tuple[str, float]]:
        """Use FAISS IndexFlatIP.search to retrieve top-k (candidate_id, cosine_similarity)."""
        if self.size == 0 or k <= 0:
            return []
        top_k = min(k, self.size)
        q = np.ascontiguousarray(query_vec.reshape(1, self.dim), dtype=np.float32)
        faiss.normalize_L2(q)
        distances, indices = self.index.search(q, top_k)
        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self.candidate_ids):
                results.append((self.candidate_ids[idx], float(max(0.0, min(1.0, dist)))))
        return results
