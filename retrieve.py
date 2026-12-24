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
CORPUS_DATASET_REPO = os.environ.get("CORPUS_DATASET_REPO", "").strip()
CORPUS_CHUNKS_FILE = os.environ.get("CORPUS_CHUNKS_FILE", "chunks_v2.pkl")
CORPUS_INDEX_FILE = os.environ.get("CORPUS_INDEX_FILE", "faiss_v2.index")


def _resolve_corpus_paths() -> tuple[str, str]:
    """Load private 107-lecture corpus from HF Hub when CORPUS_DATASET_REPO is set,
    otherwise fall back to local chunks.pkl + faiss.index (used by CI & local offline dev).
    """
    if CORPUS_DATASET_REPO:
        from huggingface_hub import hf_hub_download

        token = os.environ.get("HF_TOKEN") or None
        print(f"[retrieve] Downloading corpus from private HF dataset: {CORPUS_DATASET_REPO}", flush=True)
        chunks_path = hf_hub_download(
            repo_id=CORPUS_DATASET_REPO,
            filename=CORPUS_CHUNKS_FILE,
            repo_type="dataset",
            token=token,
        )
        index_path = hf_hub_download(
            repo_id=CORPUS_DATASET_REPO,
            filename=CORPUS_INDEX_FILE,
            repo_type="dataset",
            token=token,
        )
        return chunks_path, index_path

    if os.path.exists("data/v2/chunks_v2.pkl") and os.path.exists("data/v2/faiss_v2.index"):
        if os.environ.get("USE_LOCAL_V2", "false").lower() == "true":
            return "data/v2/chunks_v2.pkl", "data/v2/faiss_v2.index"

    return "chunks.pkl", "faiss.index"


_CHUNKS_PATH, _INDEX_PATH = _resolve_corpus_paths()
_embed_model = SentenceTransformer(EMBED_MODEL, device=EMBED_DEVICE)
_index = faiss.read_index(_INDEX_PATH)
print(f"[retrieve] Loaded index={_INDEX_PATH} ({_index.ntotal} vectors) chunks={_CHUNKS_PATH}", flush=True)


def _has_devanagari(text: str) -> bool:
    return bool(re.search(r"[\u0900-\u097F]", text))


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text.lower())


@lru_cache(maxsize=1)
def _get_df() -> pd.DataFrame:
    return pd.read_pickle(_CHUNKS_PATH)


@lru_cache(maxsize=1)
def _get_bm25():
    if BM25Okapi is None:
        return None
    df = _get_df()
    return BM25Okapi([_tokenize(str(t)) for t in df["text"].tolist()])


def corpus_summary() -> dict:
    df = _get_df()
    has_lec = "lecture_id" in df.columns
    has_inst = "instructor" in df.columns
    total_lectures = int(df["lecture_id"].nunique()) if has_lec else int(df["number"].nunique())
    instructors = []
    if has_inst:
        grp = df.groupby("instructor")
        for name, sub in grp:
            n_lec = int(sub["lecture_id"].nunique()) if has_lec else int(sub["number"].nunique())
            instructors.append({"name": str(name), "lectures": n_lec, "chunks": int(len(sub))})
        instructors.sort(key=lambda x: x["lectures"], reverse=True)
    else:
        instructors.append({"name": "Krish Naik", "lectures": total_lectures, "chunks": int(len(df))})
    return {
        "total_lectures": total_lectures,
        "total_chunks": int(len(df)),
        "instructors": instructors,
    }


def _output_cols(df: pd.DataFrame) -> list[str]:
    cols = ["chunk_id", "title", "number", "start", "end", "text", "score"]
    for extra in ("instructor", "lecture_id", "url"):
        if extra in df.columns:
            cols.append(extra)
    return cols


def retrieve(query: str, k: int = 10, instructor: str | None = None) -> pd.DataFrame:
    """Multilingual dense retrieval + script-gated BM25 RRF.

    Uses BM25 + dense Reciprocal Rank Fusion (RRF) for Latin-script queries
    (English / Romanized Hinglish), and pure dense retrieval for Devanagari Hindi
    where lexical overlap against English-translated transcripts is zero
    (Phase 6 proof: uniform BM25 dropped overall H@3 by -7.9 pts, p=3.3e-7).
    """
    df = _get_df()
    inst_filter = instructor.strip() if instructor else ""
    use_inst = bool(inst_filter) and inst_filter.lower() != "all" and ("instructor" in df.columns)
    allowed_mask = (df["instructor"].fillna("").str.lower() == inst_filter.lower()).to_numpy() if use_inst else None
    if use_inst and not allowed_mask.any():
        return df.iloc[0:0].assign(score=[]).reset_index(drop=True)[_output_cols(df)]

    search_k = max(k * 2, 20)
    dense_pool = min(_index.ntotal, max(search_k * 8, 250)) if use_inst else search_k
    embedding = _embed_model.encode(
        [QUERY_PREFIX + query], normalize_embeddings=True
    ).astype(np.float32)
    scores, indices = _index.search(embedding, dense_pool)
    dense_hits = [
        (int(i), float(s))
        for i, s in zip(indices[0], scores[0])
        if i >= 0 and (allowed_mask is None or allowed_mask[int(i)])
    ][:search_k]

    use_bm25 = (BM25Okapi is not None) and (not _has_devanagari(query)) and (
        os.environ.get("ENABLE_BM25_RRF", "true").lower() == "true"
    )
    if use_bm25:
        bm25 = _get_bm25()
        bm_scores = bm25.get_scores(_tokenize(query))
        if allowed_mask is not None:
            bm_scores = np.where(allowed_mask, bm_scores, -1.0)
        top_n = min(search_k, len(bm_scores))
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
            return results[_output_cols(df)]

    top_hits = dense_hits[:k]
    top_ids = [i for i, _ in top_hits]
    results = df.iloc[top_ids].copy().reset_index(drop=True)
    results["score"] = [s for _, s in top_hits]
    return results[_output_cols(df)]


if __name__ == "__main__":
    from rerank import rerank

    query = input("Ask a question: ")
    res = retrieve(query, k=10)
    reranked = rerank(query, res)
    for _, row in reranked.iterrows():
        inst = row.get("instructor", "")
        prefix = f"{inst} · " if inst else ""
        print(f"\n[{prefix}{row['title']} | {row['start']:.0f}s]  rerank={row['rerank_score']:.3f}")
        print(row["text"])
