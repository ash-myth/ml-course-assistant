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


@lru_cache(maxsize=1)
def _list_lectures_cached() -> tuple[dict, ...]:
    df = _get_df()
    has_lec = "lecture_id" in df.columns
    group_col = "lecture_id" if has_lec else "number"
    rows = []
    for gid, sub in df.groupby(group_col, sort=False):
        first = sub.iloc[0]
        raw_url = str(first["url"]) if "url" in df.columns and pd.notna(first["url"]) else ""
        vid = str(first["video_id"]) if "video_id" in df.columns and pd.notna(first["video_id"]) else ""
        if not vid and raw_url:
            m = re.search(r"(?:v=|youtu\.be/)([A-Za-z0-9_-]{11})", raw_url)
            if m:
                vid = m.group(1)
        rows.append(
            {
                "lecture_id": str(gid),
                "number": str(first["number"]),
                "video_id": vid,
                "instructor": str(first["instructor"]) if "instructor" in df.columns else "Krish Naik",
                "course": str(first["course"]) if "course" in df.columns else "Krish Naik Hindi ML",
                "subject": str(first["subject"]) if "subject" in df.columns else "Classical ML",
                "title": str(first["title"]),
                "url": raw_url or None,
                "source_language": str(first["source_language"]) if "source_language" in df.columns else "hi",
                "duration_s": int(round(float(first["lec_duration_s"]))) if "lec_duration_s" in df.columns else (int(round(float(sub["end"].max()))) if "end" in df.columns else 0),
                "chunks": int(len(sub)),
            }
        )
    inst_order = {"Krish Naik": 0, "StatQuest": 1, "3Blue1Brown": 2, "CampusX": 3, "MIT OCW": 4}
    rows.sort(key=lambda r: (inst_order.get(r["instructor"], 99), r["instructor"], r["lecture_id"]))
    return tuple(rows)


def list_lectures() -> list[dict]:
    return [dict(r) for r in _list_lectures_cached()]


def clear_caches() -> None:
    _get_df.cache_clear()
    _get_bm25.cache_clear()
    _list_lectures_cached.cache_clear()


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
    for extra in ("instructor", "lecture_id", "url", "video_id", "subject", "source_language", "parent_text"):
        if extra in df.columns:
            cols.append(extra)
    return cols


def retrieve(
    query: str,
    k: int = 10,
    instructor: str | None = None,
    instructors: list[str] | None = None,
    lecture_ids: list[str] | None = None,
    source_language: str | None = None,
) -> pd.DataFrame:
    """Multilingual dense retrieval + script-gated BM25 RRF with flexible scoping.

    Supports filtering by single instructor, multiple instructors, pinned lecture_ids,
    and/or source_language. For narrow filtered slices (<= 2,500 rows), computes exact
    inner-product scores directly over the masked FAISS vectors so pinned-lecture
    queries never miss a relevant segment.
    """
    df = _get_df()
    allowed_mask = np.ones(len(df), dtype=bool)
    has_filter = False

    inst_set = set()
    if instructor and instructor.strip() and instructor.strip().lower() != "all":
        inst_set.add(instructor.strip().lower())
    if instructors:
        inst_set.update(x.strip().lower() for x in instructors if x and x.strip() and x.strip().lower() != "all")
    if inst_set and "instructor" in df.columns:
        allowed_mask &= df["instructor"].fillna("").str.lower().isin(inst_set).to_numpy()
        has_filter = True

    if lecture_ids:
        lid_set = {x.strip() for x in lecture_ids if x and x.strip()}
        if lid_set:
            if "lecture_id" in df.columns:
                allowed_mask &= (
                    df["lecture_id"].astype(str).isin(lid_set)
                    | df["number"].astype(str).isin(lid_set)
                ).to_numpy()
            else:
                allowed_mask &= df["number"].astype(str).isin(lid_set).to_numpy()
            has_filter = True

    if source_language and source_language.strip() and source_language.strip().lower() != "all":
        if "source_language" in df.columns:
            allowed_mask &= (df["source_language"].fillna("").str.lower() == source_language.strip().lower()).to_numpy()
            has_filter = True

    if has_filter and not allowed_mask.any():
        return df.iloc[0:0].assign(score=[]).reset_index(drop=True)[_output_cols(df)]

    search_k = max(k * 2, 20)
    embedding = _embed_model.encode(
        [QUERY_PREFIX + query], normalize_embeddings=True
    ).astype(np.float32)

    allowed_count = int(allowed_mask.sum())
    if has_filter and allowed_count <= 2500:
        # Exact inner-product search over the pinned subset
        allowed_idx = np.flatnonzero(allowed_mask)
        sub_vecs = np.vstack([_index.reconstruct(int(i)) for i in allowed_idx]).astype(np.float32)
        sub_scores = sub_vecs @ embedding[0]
        order = np.argsort(sub_scores)[::-1][:search_k]
        dense_hits = [(int(allowed_idx[pos]), float(sub_scores[pos])) for pos in order]
    else:
        dense_pool = min(_index.ntotal, max(search_k * 10, 400)) if has_filter else search_k
        scores, indices = _index.search(embedding, dense_pool)
        dense_hits = [
            (int(i), float(s))
            for i, s in zip(indices[0], scores[0])
            if i >= 0 and (not has_filter or allowed_mask[int(i)])
        ][:search_k]

    use_bm25 = (BM25Okapi is not None) and (not _has_devanagari(query)) and (
        os.environ.get("ENABLE_BM25_RRF", "true").lower() == "true"
    )
    if use_bm25:
        bm25 = _get_bm25()
        bm_scores = bm25.get_scores(_tokenize(query))
        if has_filter:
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
