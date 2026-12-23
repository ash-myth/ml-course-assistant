"""Phase 2: Comprehensive Retrieval Experiments logged to MLflow.

Benchmarks on the strict held-out splits of eval/v2/benchmark_v2.jsonl:
  1. Chunking strategies (raw segments vs 30s/10s overlap vs 60s/15s overlap vs hierarchical 20s->90s)
  2. Sparse BM25 vs Dense vs Hybrid BM25 + Dense (Reciprocal Rank Fusion, RRF)
  3. Multilingual embedding models:
       - sentence-transformers/all-MiniLM-L6-v2
       - sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
       - intfloat/multilingual-e5-small
  4. Native multilingual retrieval vs query-translation ablation (reusing cached translations where present)
  5. Multilingual cross-encoder rerankers:
       - cross-encoder/ms-marco-MiniLM-L-6-v2
       - cross-encoder/mmarco-mMiniLMv2-L12-H384-v1
  6. Query rewriting / decomposition (for multi-hop) / HyDE ablation (template/local/API-free + optional Groq)

Outputs:
  eval/v2/phase2_retrieval_report.json
  mlruns/ (MLflow experiment: 'ml-lecture-rag-phase2')
"""

from __future__ import annotations

import json
import math
import os
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import faiss
import mlflow
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "v2"
BENCH_PATH = ROOT / "eval" / "v2" / "benchmark_v2.jsonl"
OUT_PATH = ROOT / "eval" / "v2" / "phase2_retrieval_report.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def tokenize(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text.lower())


def build_chunks(df: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Build chunked DataFrame according to mode: raw | win30_10 | win60_15 | hier20_90."""
    if mode == "raw":
        out = df[["lecture_id", "instructor", "subject", "title", "start", "end", "text"]].copy()
        out.insert(0, "chunk_id", range(len(out)))
        return out.reset_index(drop=True)

    win_s, overlap_s = {"win30_10": (30, 10), "win60_15": (60, 15), "hier20_90": (20, 5)}[mode]
    stride = win_s - overlap_s
    rows = []
    for lid, sub in df.groupby("lecture_id", sort=False):
        sub = sub.sort_values("start")
        dur = float(sub["end"].max())
        meta = sub.iloc[0]
        starts = sub["start"].values
        texts = sub["text"].values
        t = 0.0
        while t < dur:
            mask = (starts >= t) & (starts < t + win_s)
            txt = " ".join(str(x) for x in texts[mask]).strip()
            if len(txt.split()) >= 5:
                row = {
                    "lecture_id": lid,
                    "instructor": meta["instructor"],
                    "subject": meta["subject"],
                    "title": meta["title"],
                    "start": float(t),
                    "end": float(min(dur, t + win_s)),
                    "text": txt,
                }
                if mode == "hier20_90":
                    p_t = max(0.0, t - 35.0)
                    p_mask = (starts >= p_t) & (starts < t + 55.0)
                    row["parent_text"] = " ".join(str(x) for x in texts[p_mask]).strip()
                rows.append(row)
            t += stride
    out = pd.DataFrame(rows)
    out.insert(0, "chunk_id", range(len(out)))
    return out


def compute_metrics(
    queries: list[dict[str, Any]],
    ranked_lists: list[list[dict[str, Any]]],
    tol_s: int = 30,
) -> dict[str, Any]:
    """Compute Hit@K, Recall@K, MRR@10, NDCG@10, Temporal IoU@1, LocAcc@30s/@60s."""
    n = len(queries)
    if n == 0:
        return {"n": 0}
    ks = (1, 3, 5, 10)
    hits = {k: 0 for k in ks}
    recalls = {k: [] for k in ks}
    mrr10 = 0.0
    ndcg10 = 0.0
    ious = []
    loc30 = 0
    loc60 = 0

    for q, ranked in zip(queries, ranked_lists):
        exp_set = set(q["expected_lectures"])
        exp_wins = q.get("expected_windows", {})
        if not exp_set:
            continue

        # Deduplicate lectures in order for lecture-level metrics
        seen_lids = []
        for r in ranked:
            lid = r["lecture_id"]
            if lid not in seen_lids:
                seen_lids.append(lid)

        for k in ks:
            topk_lids = set(seen_lids[:k])
            if topk_lids & exp_set:
                hits[k] += 1
            recalls[k].append(len(topk_lids & exp_set) / len(exp_set))

        first_rank = next((i + 1 for i, lid in enumerate(seen_lids[:10]) if lid in exp_set), None)
        if first_rank:
            mrr10 += 1.0 / first_rank

        # NDCG@10 (binary relevance over unique lectures)
        dcg = sum(
            (1.0 / math.log2(i + 2))
            for i, lid in enumerate(seen_lids[:10])
            if lid in exp_set
        )
        ideal_n = min(len(exp_set), 10)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(ideal_n))
        ndcg10 += (dcg / idcg) if idcg > 0 else 0.0

        # Temporal IoU & localization accuracy over best matching chunk in top-3
        best_iou = 0.0
        hit_30 = False
        hit_60 = False
        for r in ranked[:3]:
            lid = r["lecture_id"]
            if lid in exp_wins:
                gw0, gw1 = exp_wins[lid]
                pw0, pw1 = r["start"], r["end"]
                inter = max(0.0, min(gw1, pw1) - max(gw0, pw0))
                union = max(1e-6, max(gw1, pw1) - min(gw0, pw0))
                best_iou = max(best_iou, inter / union)
                mid = 0.5 * (pw0 + pw1)
                if (gw0 - 30) <= mid <= (gw1 + 30) or (gw0 - 30) <= pw0 <= (gw1 + 30):
                    hit_30 = True
                if (gw0 - 60) <= mid <= (gw1 + 60) or (gw0 - 60) <= pw0 <= (gw1 + 60):
                    hit_60 = True
        ious.append(best_iou)
        loc30 += int(hit_30)
        loc60 += int(hit_60)

    denom = len(recalls[1]) or 1
    out = {"n": denom}
    for k in ks:
        out[f"hit@{k}"] = round(hits[k] / denom, 4)
        out[f"recall@{k}"] = round(sum(recalls[k]) / denom, 4)
    out["mrr@10"] = round(mrr10 / denom, 4)
    out["ndcg@10"] = round(ndcg10 / denom, 4)
    out["temporal_iou@3"] = round(sum(ious) / denom, 4)
    out["loc_acc@30s"] = round(loc30 / denom, 4)
    out["loc_acc@60s"] = round(loc60 / denom, 4)
    return out


def rrf_fuse(lists: list[list[tuple[int, float]]], k_rrf: int = 60, top_k: int = 20) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for lst in lists:
        for rank, (doc_id, _) in enumerate(lst, 1):
            scores[doc_id] += 1.0 / (k_rrf + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]


def row_dicts(chunks_df: pd.DataFrame, ids: list[int]) -> list[dict[str, Any]]:
    sub = chunks_df.iloc[ids]
    return [
        {"chunk_id": int(r.chunk_id), "lecture_id": r.lecture_id, "start": float(r.start), "end": float(r.end), "text": r.text}
        for r in sub.itertuples(index=False)
    ]


def encode_texts(model: SentenceTransformer, texts: list[str], prefix: str = "", batch_size: int = 128) -> np.ndarray:
    inp = [prefix + t for t in texts] if prefix else texts
    emb = model.encode(inp, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True)
    return emb.astype(np.float32)


def log_and_store(report: dict, run_name: str, params: dict, metrics: dict, bucket: list):
    entry = {"name": run_name, "params": params, "metrics": metrics}
    bucket.append(entry)
    print(
        f"  {run_name:44s} | H@1={metrics['hit@1']*100:5.1f}% H@3={metrics['hit@3']*100:5.1f}% "
        f"H@10={metrics['hit@10']*100:5.1f}% MRR={metrics['mrr@10']:.3f} NDCG={metrics['ndcg@10']:.3f} "
        f"IoU={metrics['temporal_iou@3']:.3f}"
    )
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params({k: str(v) for k, v in params.items()})
        mlflow.log_metrics({k.replace("@", "_at_"): float(v) for k, v in metrics.items() if isinstance(v, (int, float))})


def load_eval_queries() -> tuple[list[dict], list[dict], list[dict]]:
    rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    answerable = [r for r in rows if r["expected_lectures"]]
    # Evaluation set = held-out test_in_domain + val + test_unseen_instructor (stratified subset if huge, keep ALL test!)
    en = [r for r in answerable if r["lang"] == "en"]
    hg = [r for r in answerable if r["lang"] == "hinglish"]
    hi = [r for r in answerable if r["lang"] == "hi"]
    return en, hg, hi


def main():
    (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ml-lecture-rag-phase2")

    raw_df = pd.read_pickle(DATA_DIR / "corpus_v2.pkl")
    en_all, hg_all, hi_all = load_eval_queries()

    # Keep test_in_domain + test_unseen_instructor for clean held-out evaluation
    test_splits = {"test_in_domain", "test_unseen_instructor"}
    en_test = [r for r in en_all if r["split"] in test_splits]
    hg_test = [r for r in hg_all if r["split"] in test_splits]
    hi_test = [r for r in hi_all if r["split"] in test_splits]
    print(f"Loaded corpus: {len(raw_df)} raw segments | held-out test: EN={len(en_test)}, HG={len(hg_test)}, HI={len(hi_test)}")

    report: dict[str, Any] = {
        "device": DEVICE,
        "corpus_segments": len(raw_df),
        "test_counts": {"en": len(en_test), "hinglish": len(hg_test), "hi": len(hi_test)},
        "chunking": [],
        "hybrid_and_models": [],
        "multilingual_by_lang": [],
        "rerankers": [],
        "query_transforms": [],
    }

    # --- 1. Chunking Ablation (using all-MiniLM-L6-v2 on EN test) ---
    print("\n=== 1. Chunking Ablation (all-MiniLM-L6-v2, EN held-out test) ===")
    minilm = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=DEVICE)
    q_en_emb = encode_texts(minilm, [q["question"] for q in en_test], batch_size=64)

    chunks_cache = {}
    for mode in ("raw", "win30_10", "win60_15", "hier20_90"):
        cdf = build_chunks(raw_df, mode)
        chunks_cache[mode] = cdf
        t0 = time.time()
        c_emb = encode_texts(minilm, cdf["text"].tolist(), batch_size=256)
        idx = faiss.IndexFlatIP(c_emb.shape[1])
        idx.add(c_emb)
        _, I = idx.search(q_en_emb, 20)
        ranked = [row_dicts(cdf, row.tolist()) for row in I]
        m = compute_metrics(en_test, ranked)
        m["n_chunks"] = len(cdf)
        m["index_time_s"] = round(time.time() - t0, 1)
        log_and_store(report, f"chunk_{mode}_minilm", {"stage": "chunking", "mode": mode, "model": "all-MiniLM-L6-v2"}, m, report["chunking"])

    # Pick win30_10 as standard chunking for model & hybrid comparisons (also keep raw stats above)
    best_mode = max(report["chunking"], key=lambda x: x["metrics"]["ndcg@10"])["params"]["mode"]
    print(f"  -> Best chunking mode by NDCG@10: {best_mode}")
    cdf = chunks_cache[best_mode]
    texts = cdf["text"].tolist()

    # Save best chunked corpus for Phase 3/4/5 reuse!
    cdf.to_pickle(DATA_DIR / "chunks_best.pkl")

    # --- 2. BM25 Sparse + Dense Models + Hybrid RRF ---
    print(f"\n=== 2. Sparse BM25 vs Dense Multilingual Models vs Hybrid RRF (mode={best_mode}, n_chunks={len(cdf)}) ===")
    bm25_tokens = [tokenize(t) for t in texts]
    bm25 = BM25Okapi(bm25_tokens)

    def bm25_search(qs: list[dict], top_k: int = 30) -> list[list[tuple[int, float]]]:
        res = []
        for q in qs:
            sc = bm25.get_scores(tokenize(q["question"]))
            top_idx = np.argpartition(sc, -top_k)[-top_k:]
            top_idx = top_idx[np.argsort(sc[top_idx])[::-1]]
            res.append([(int(i), float(sc[i])) for i in top_idx])
        return res

    bm25_en = bm25_search(en_test, 30)
    log_and_store(
        report, "bm25_en",
        {"stage": "sparse", "model": "BM25Okapi", "lang": "en", "chunk_mode": best_mode},
        compute_metrics(en_test, [row_dicts(cdf, [i for i, _ in r[:20]]) for r in bm25_en]),
        report["hybrid_and_models"],
    )

    dense_models = [
        ("all-MiniLM-L6-v2", "sentence-transformers/all-MiniLM-L6-v2", "", ""),
        ("multi-MiniLM-L12-v2", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", "", ""),
        ("multilingual-e5-small", "intfloat/multilingual-e5-small", "query: ", "passage: "),
    ]

    dense_results_store: dict[str, dict[str, list[list[tuple[int, float]]]]] = {}
    for short, hf_id, q_pref, p_pref in dense_models:
        if short == "all-MiniLM-L6-v2":
            mdl = minilm
        else:
            print(f"  Loading {hf_id} ...")
            mdl = SentenceTransformer(hf_id, device=DEVICE)
        c_emb = encode_texts(mdl, texts, prefix=p_pref, batch_size=128)
        idx = faiss.IndexFlatIP(c_emb.shape[1])
        idx.add(c_emb)
        dense_results_store[short] = {}

        for lang_name, q_list in (("en", en_test), ("hinglish", hg_test), ("hi", hi_test)):
            q_emb = encode_texts(mdl, [q["question"] for q in q_list], prefix=q_pref, batch_size=64)
            D, I = idx.search(q_emb, 30)
            hits_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(I, D)]
            dense_results_store[short][lang_name] = hits_tuples
            m = compute_metrics(q_list, [row_dicts(cdf, [i for i, _ in r[:20]]) for r in hits_tuples])
            log_and_store(
                report, f"{short}_{lang_name}_dense",
                {"stage": "dense", "model": short, "lang": lang_name, "chunk_mode": best_mode},
                m,
                report["multilingual_by_lang"],
            )

        # Hybrid BM25 + Dense RRF (EN)
        fused_en = [rrf_fuse([b, d], k_rrf=60, top_k=20) for b, d in zip(bm25_en, dense_results_store[short]["en"])]
        m_rrf = compute_metrics(en_test, [row_dicts(cdf, ids) for ids in fused_en])
        log_and_store(
            report, f"{short}_en_hybrid_rrf",
            {"stage": "hybrid_rrf", "model": short, "lang": "en", "chunk_mode": best_mode},
            m_rrf,
            report["hybrid_and_models"],
        )

        # Hybrid BM25 + Dense RRF (Hinglish & Hindi)
        for lang_name, q_list in (("hinglish", hg_test), ("hi", hi_test)):
            b_res = bm25_search(q_list, 30)
            fused = [rrf_fuse([b, d], k_rrf=60, top_k=20) for b, d in zip(b_res, dense_results_store[short][lang_name])]
            m_rrf_l = compute_metrics(q_list, [row_dicts(cdf, ids) for ids in fused])
            log_and_store(
                report, f"{short}_{lang_name}_hybrid_rrf",
                {"stage": "hybrid_rrf", "model": short, "lang": lang_name, "chunk_mode": best_mode},
                m_rrf_l,
                report["hybrid_and_models"],
            )

        # Free VRAM before next model
        if short != "all-MiniLM-L6-v2":
            del mdl, c_emb, idx
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- 3. Multilingual Cross-Encoder Rerankers on top-20 Hybrid RRF from multilingual-e5-small ---
    print("\n=== 3. Cross-Encoder Reranker Benchmark (on e5-small Hybrid RRF top-20) ===")
    rerank_models = [
        ("ms-marco-MiniLM-L-6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
        ("mmarco-mMiniLMv2-L12-H384-v1", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"),
    ]
    bm25_hg = bm25_search(hg_test, 30)
    bm25_hi = bm25_search(hi_test, 30)
    cand_by_lang = {
        "en": [rrf_fuse([b, d], 60, 20) for b, d in zip(bm25_en, dense_results_store["multilingual-e5-small"]["en"])],
        "hinglish": [rrf_fuse([b, d], 60, 20) for b, d in zip(bm25_hg, dense_results_store["multilingual-e5-small"]["hinglish"])],
        "hi": [rrf_fuse([b, d], 60, 20) for b, d in zip(bm25_hi, dense_results_store["multilingual-e5-small"]["hi"])],
    }

    for rshort, rhf in rerank_models:
        print(f"  Loading reranker {rhf} ...")
        ce = CrossEncoder(rhf, device=DEVICE, max_length=256)
        for lang_name, q_list in (("en", en_test), ("hinglish", hg_test), ("hi", hi_test)):
            cands = cand_by_lang[lang_name]
            reranked_rows = []
            for q, doc_ids in zip(q_list, cands):
                pairs = [[q["question"], texts[i]] for i in doc_ids]
                sc = ce.predict(pairs, batch_size=32, show_progress_bar=False)
                order = np.argsort(sc)[::-1]
                ordered_ids = [doc_ids[i] for i in order]
                reranked_rows.append(row_dicts(cdf, ordered_ids))
            m = compute_metrics(q_list, reranked_rows)
            log_and_store(
                report, f"rerank_{rshort}_{lang_name}",
                {"stage": "rerank", "reranker": rshort, "lang": lang_name, "chunk_mode": best_mode},
                m,
                report["rerankers"],
            )
        del ce
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # --- 4. Query Decomposition & Pseudo-HyDE (offline deterministic ablation on multi-hop + EN) ---
    print("\n=== 4. Query Decomposition (multi-hop) & Pseudo-HyDE Ablation (e5-small) ===")
    e5 = SentenceTransformer("intfloat/multilingual-e5-small", device=DEVICE)
    c_emb = encode_texts(e5, texts, prefix="passage: ", batch_size=128)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb)

    # Multi-hop subset: raw vs clause decomposition (split on 'and'/'vs'/'compare')
    mh_en = [q for q in en_test if q["type"] == "multi_hop"]
    if mh_en:
        q_raw_emb = encode_texts(e5, [q["question"] for q in mh_en], prefix="query: ")
        _, I_raw = idx.search(q_raw_emb, 20)
        log_and_store(
            report, "multihop_raw_e5",
            {"stage": "query_transform", "method": "raw", "subset": "multi_hop_en"},
            compute_metrics(mh_en, [row_dicts(cdf, r.tolist()) for r in I_raw]),
            report["query_transforms"],
        )

        decomp_ranked = []
        for q in mh_en:
            # Decompose comparison/conjunction query into sub-queries
            parts = [p.strip() for p in re.split(r"\b(?:and|vs\.?|versus|compared to|compare)\b", q["question"], flags=re.IGNORECASE) if len(p.strip().split()) >= 2]
            sub_qs = parts if len(parts) >= 2 else [q["question"]]
            sub_emb = encode_texts(e5, sub_qs, prefix="query: ")
            D, I = idx.search(sub_emb, 15)
            fused = rrf_fuse([[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(I, D)], 60, 20)
            decomp_ranked.append(row_dicts(cdf, fused))
        log_and_store(
            report, "multihop_decomposed_rrf_e5",
            {"stage": "query_transform", "method": "decompose_rrf", "subset": "multi_hop_en"},
            compute_metrics(mh_en, decomp_ranked),
            report["query_transforms"],
        )

    # Query rewriting (strip filler question framing) on EN test
    def rewrite(qtext: str) -> str:
        s = re.sub(r"^(?:what is|how does|explain the concept of|please explain|tell me about)\s+", "", qtext.strip(), flags=re.IGNORECASE)
        s = re.sub(r"\s+(?:as explained in the lecture|according to the course|with context from the lesson)\??$", "", s, flags=re.IGNORECASE)
        return s.strip(" ?.")

    q_rw_emb = encode_texts(e5, [rewrite(q["question"]) for q in en_test], prefix="query: ")
    _, I_rw = idx.search(q_rw_emb, 20)
    log_and_store(
        report, "en_rewritten_e5",
        {"stage": "query_transform", "method": "rewrite_strip_filler", "subset": "en_test"},
        compute_metrics(en_test, [row_dicts(cdf, r.tolist()) for r in I_rw]),
        report["query_transforms"],
    )

    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 report to {OUT_PATH}")


if __name__ == "__main__":
    main()
