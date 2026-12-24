import os
import pandas as pd
from sentence_transformers import CrossEncoder

RERANK_MODEL = os.environ.get("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
RERANK_DEVICE = os.environ.get("RERANK_DEVICE", "cpu")

reranker = CrossEncoder(RERANK_MODEL, device=RERANK_DEVICE)


def _expand_for_rerank(results: pd.DataFrame, context_df: pd.DataFrame, win_back: float, win_fwd: float) -> list[str]:
    use_lec = "lecture_id" in context_df.columns and "lecture_id" in results.columns
    texts = []
    for _, row in results.iterrows():
        s = float(row["start"])
        if use_lec:
            w = context_df[
                (context_df["lecture_id"] == row["lecture_id"])
                & (context_df["start"] >= s - win_back)
                & (context_df["start"] <= s + win_fwd)
            ].sort_values("start")
        else:
            w = context_df[
                (context_df["number"] == row["number"])
                & (context_df["start"] >= s - win_back)
                & (context_df["start"] <= s + win_fwd)
            ].sort_values("start")
        texts.append(" ".join(w["text"].astype(str).tolist())[:700] if not w.empty else str(row["text"]))
    return texts


def rerank(
    query,
    results,
    top_k=3,
    context_df=None,
    win_back: float = 10,
    win_fwd: float = 35,
    dedup_gap_s: float = 45,
):
    results = results.copy()
    if results.empty:
        return results
    if context_df is not None:
        passages = _expand_for_rerank(results, context_df, win_back, win_fwd)
        pairs = [[query, p] for p in passages]
        scores = reranker.predict(pairs)
        results = results.assign(rerank_score=scores).sort_values("rerank_score", ascending=False)
        # Temporal deduplication within the same lecture so top-k aren't overlapping 2s slices
        kept = []
        seen_windows = []  # (lecture_key, start_sec)
        for _, row in results.iterrows():
            lkey = str(row["lecture_id"]) if "lecture_id" in results.columns else str(row["number"])
            st = float(row["start"])
            if any(lk == lkey and abs(st - prev_s) < dedup_gap_s for lk, prev_s in seen_windows):
                continue
            kept.append(row)
            seen_windows.append((lkey, st))
            if len(kept) >= top_k:
                break
        return pd.DataFrame(kept).reset_index(drop=True)

    pairs = [[query, text] for text in results["text"].tolist()]
    scores = reranker.predict(pairs)
    results = results.assign(rerank_score=scores)
    # small penalty for late timestamps, prefer earlier explanations (legacy CI path)
    max_start = results["start"].max() if results["start"].max() > 0 else 1
    position_penalty = results["start"] / max_start * 0.3
    results = results.assign(rerank_score=results["rerank_score"] - position_penalty)
    results = results.sort_values("rerank_score", ascending=False)
    results = results.drop_duplicates(subset=["text"])
    return results.head(top_k).reset_index(drop=True)
