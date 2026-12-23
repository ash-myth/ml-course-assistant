import os
import re
from collections import defaultdict
from functools import lru_cache

import faiss
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

try:
    from rank_bm25 import BM25Okapi
except ImportError:
    BM25Okapi = None

EMBED_MODEL = os.environ.get("EMBED_MODEL", "ash-myth/multilingual-e5-small-ml-lecture-rag")
QUERY_PREFIX = os.environ.get("EMBED_QUERY_PREFIX", "query: " if "e5" in EMBED_MODEL.lower() else "")
EMBED_DEVICE = os.environ.get("EMBED_DEVICE", "cpu")

_embed_model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
_index = faiss.read_index("faiss.index")


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text.lower())


@lru_cache(maxsize=1)
def _get_df() -> pd.DataFrame:
    return pd.read_pickle("chunks.pkl")


@lru_cache(maxsize=1)
def _get_bm25():
    if BM25Okapi is None:
        return None
    df = _get_df()
    return BM25Okapi([_tokenize(str(t)) for t in df["text"].tolist()])


def retrieve(query: str, k: int = 10) -> pd.DataFrame:
    """Multilingual dense retrieval + script-gated BM25 RRF.

    Uses BM25 + dense Reciprocal Rank Fusion (RRF) for Latin-script queries
    (English / Romanized Hinglish), and pure dense retrieval for Devanagari Hindi
    where lexical overlap against English-translated transcripts is zero
    (Phase 6 proof: uniform BM25 dropped overall H@3 by -7.9 pts, p=3.3e-7).
    """
    df = _get_df()
    dense_k = max(k * 2, 20)
    embedding = _embed_model.encode(
        [QUERY_PREFIX + query], normalize_embeddings=True
    ).astype(np.float32)
    scores, indices = _index.search(embedding, dense_k)
    dense_hits = [(int(i), float(s)) for i, s in zip(indices[0], scores[0])]

    use_bm25 = (BM25Okapi is not None) and (not _has_devanagari(query)) and (
        os.environ.get("ENABLE_BM25_RRF", "true").lower() == "true"
    )
    if use_bm25:
        bm25 = _get_bm25()
        bm_scores = bm25.get_scores(_tokenize(query))
        top_n = min(dense_k, len(bm_scores))
        bm_idx = np.argpartition(bm_scores, -top_n)[-top_n:]
        bm_idx = bm_idx[np.argsort(bm_scores[bm_idx])[::-1]]
        bm_hits = [(int(i), float(bm_scores[i])) for i in bm_idx if bm_scores[i] > 0]

        if bm_hits:
            k_rrf = 60
            rrf: dict[int, float] = defaultdict(float)
            dense_score_map = dict(dense_hits)
            for rank, (doc_id, _) in enumerate(dense_hits, 1):
                rrf[doc_id] += 1.0 / (k_rrf + rank)
            for rank, (doc_id, _) in enumerate(bm_hits, 1):
                rrf[doc_id] += 1.0 / (k_rrf + rank)
            fused_ids = [
                doc_id for doc_id, _ in sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:k]
            ]
            results = df.iloc[fused_ids].copy().reset_index(drop=True)
            results["score"] = [dense_score_map.get(i, 0.0) for i in fused_ids]
            return results[["chunk_id", "title", "number", "start", "end", "text", "score"]]

    top_hits = dense_hits[:k]
    top_ids = [i for i, _ in top_hits]
    results = df.iloc[top_ids].copy().reset_index(drop=True)
    results["score"] = [s for _, s in top_hits]
    return results[["chunk_id", "title", "number", "start", "end", "text", "score"]]


if __name__ == "__main__":
    from rerank import rerank

    query = input("Ask a question: ")
    res = retrieve(query, k=10)
    reranked = rerank(query, res)
    for _, row in reranked.iterrows():
        print(f"\n[{row['title']} | {row['start']:.0f}s]  rerank={row['rerank_score']:.3f}")
        print(row["text"])
