import json
import os
import sys
import time

import numpy as np

BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_DIR = os.path.dirname(BACKEND_DIR)
SAMPLE_PATH = os.path.join(
    REPO_DIR,
    "[PUB] India_runs_data_and_ai_challenge",
    "India_runs_data_and_ai_challenge",
    "sample_candidates.json",
)

if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

from eval.evaluate import evaluate_current_ranker
from scoring.embeddings import (
    DEFAULT_JD_QUERY,
    EMBEDDING_DIM,
    FaissCandidateIndex,
    build_candidate_text,
    deserialize_embedding,
    embed_text,
    embed_texts,
    semantic_similarity_texts,
    serialize_embedding,
)


def test_synonym_pairs_exceed_baseline_threshold():
    sim_frontend = semantic_similarity_texts("Frontend", "React, Vue")
    sim_dl = semantic_similarity_texts("Deep Learning frameworks", "PyTorch, TensorFlow")
    sim_vdb = semantic_similarity_texts("Vector database retrieval", "FAISS, Pinecone, Milvus")
    sim_unrelated = semantic_similarity_texts("Frontend", "Tally, Accounting, Six Sigma")

    assert sim_frontend > 0.65, f"Expected > 0.65 for Frontend vs React, Vue; got {sim_frontend:.4f}"
    assert sim_dl > 0.65, f"Expected > 0.65 for Deep Learning frameworks vs PyTorch, TensorFlow; got {sim_dl:.4f}"
    assert sim_vdb > 0.65, f"Expected > 0.65 for Vector database vs FAISS, Pinecone; got {sim_vdb:.4f}"
    assert sim_unrelated < 0.45


def test_384d_embedding_serialization_roundtrip():
    vec = embed_text("Senior AI Engineer with PyTorch and FAISS")
    assert vec.shape == (EMBEDDING_DIM,)
    blob = serialize_embedding(vec)
    assert len(blob) == EMBEDDING_DIM * 4  # 1,536 bytes
    restored = deserialize_embedding(blob)
    assert restored is not None
    assert np.allclose(vec, restored, atol=1e-6)


def test_hybrid_semantic_improves_ndcg_at_10():
    lexical_res = evaluate_current_ranker(use_semantic=False)
    hybrid_res = evaluate_current_ranker(use_semantic=True)

    assert lexical_res["ndcg_at_10"] == 0.9409
    assert hybrid_res["ndcg_at_10"] > 0.96, (
        f"Expected hybrid NDCG@10 > 0.96, got {hybrid_res['ndcg_at_10']}"
    )
    assert hybrid_res["ndcg_at_10"] > lexical_res["ndcg_at_10"]


def test_benchmark_embedding_generation_and_100k_faiss_query():
    with open(SAMPLE_PATH, "r", encoding="utf-8") as f:
        samples = json.load(f)

    texts = [build_candidate_text(c) for c in samples]

    # Warm up model once, then benchmark uncached neural encoding time per candidate
    _ = embed_text("warmup query")
    t_enc0 = time.perf_counter()
    vecs_50 = embed_texts(texts, batch_size=32, enrich=False, use_cache=False)
    enc_total_ms = (time.perf_counter() - t_enc0) * 1000.0
    ms_per_candidate = enc_total_ms / len(samples)

    assert vecs_50.shape == (50, EMBEDDING_DIM)

    # Build a 100,000-vector (100000 x 384) FAISS IndexFlatIP
    repeats = 100000 // len(samples)
    mat_100k = np.tile(vecs_50, (repeats, 1)).astype(np.float32)
    cids_100k = [f"cand_{i:06d}" for i in range(100000)]

    index = FaissCandidateIndex(EMBEDDING_DIM)
    t_build0 = time.perf_counter()
    index.build(cids_100k, mat_100k)
    build_ms = (time.perf_counter() - t_build0) * 1000.0
    assert index.size == 100000

    q_vec = embed_text(DEFAULT_JD_QUERY)

    # Benchmark 100k FAISS top-100 search & 100k full cosine similarity scoring
    t_search0 = time.perf_counter()
    top_100 = index.search_top_k(q_vec, k=100)
    faiss_top100_ms = (time.perf_counter() - t_search0) * 1000.0

    t_all0 = time.perf_counter()
    all_sims = index.score_all(q_vec)
    faiss_all_ms = (time.perf_counter() - t_all0) * 1000.0

    assert len(top_100) == 100
    assert all_sims.shape == (100000,)
    assert faiss_top100_ms < 250.0
    print(
        f"Embedding gen: {ms_per_candidate:.2f} ms/candidate | "
        f"100k FAISS build: {build_ms:.2f} ms | "
        f"100k FAISS top-100 search: {faiss_top100_ms:.2f} ms | "
        f"100k cosine score_all: {faiss_all_ms:.2f} ms"
    )
