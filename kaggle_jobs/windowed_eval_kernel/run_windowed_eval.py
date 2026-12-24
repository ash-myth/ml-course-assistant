"""603-query Benchmark v2.1 ablation on Kaggle T4:
Compares raw vs windowed (-10/+35 s, 700 chars, 45s dedup) cross-encoder reranking
and relative-gate diversification (top_score - 2.5) on BOTH:
  1. chunks_best.pkl (7,646 hier20_90 chunks — exact 71.3% v2.1 baseline)
  2. chunks_v2.pkl   (34,228 live prod Whisper segments — what HF Space serves)
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "sentence-transformers>=3.0"])

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU", flush=True)

ds_root = next(Path("/kaggle/input").rglob("benchmark_v2_1.jsonl")).parent
print("Dataset root:", ds_root, flush=True)

rows = [json.loads(l) for l in (ds_root / "benchmark_v2_1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
test_q = [r for r in rows if r["split"] in {"test_in_domain", "test_unseen_instructor"} and r["expected_lectures"]]
print(f"Held-out test queries: {len(test_q)}", flush=True)

EMBED_ID = "ash-myth/multilingual-e5-small-ml-lecture-rag"
CE_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

bi = SentenceTransformer(EMBED_ID, device=DEVICE)
ce = CrossEncoder(CE_ID, max_length=512, device=DEVICE)
q_embs = bi.encode(["query: " + q["question"] for q in test_q], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def expand_window(df: pd.DataFrame, row_idx: int, win_back: float = 10.0, win_fwd: float = 35.0, cap: int = 700) -> str:
    row = df.iloc[row_idx]
    lid = row["lecture_id"]
    s = float(row["start"])
    sub = df[(df["lecture_id"] == lid) & (df["start"] >= s - win_back) & (df["start"] <= s + win_fwd)].sort_values("start")
    if sub.empty:
        return str(row["text"])
    return " ".join(sub["text"].astype(str).tolist())[:cap]


def dedup_and_select(df: pd.DataFrame, cids: list[int], scores: np.ndarray, top_k: int = 10, dedup_gap_s: float = 45.0, diversify: bool = False) -> list[int]:
    order = np.argsort(scores)[::-1]
    kept_idx = []
    kept_scores = []
    seen_windows = []
    for pos in order:
        cid = int(cids[pos])
        row = df.iloc[cid]
        lid = str(row["lecture_id"])
        st = float(row["start"])
        if dedup_gap_s > 0 and any(lk == lid and abs(st - prev_s) < dedup_gap_s for lk, prev_s in seen_windows):
            continue
        kept_idx.append(cid)
        kept_scores.append(float(scores[pos]))
        seen_windows.append((lid, st))
        if len(kept_idx) >= top_k:
            break

    if not diversify or len(kept_idx) <= 3:
        return kept_idx

    # Exact relative-gate diversity logic from answer.py (top_score - 2.5)
    top_score = kept_scores[0]
    qual = [(cid, sc) for cid, sc in zip(kept_idx, kept_scores) if sc >= top_score - 2.5]
    picked = []
    seen_inst = set()
    seen_lec = set()
    if len(qual) >= 2:
        for cid, _ in qual:
            inst = str(df.iloc[cid].get("instructor", ""))
            lid = str(df.iloc[cid]["lecture_id"])
            if inst and inst not in seen_inst and lid not in seen_lec:
                picked.append(cid)
                seen_inst.add(inst)
                seen_lec.add(lid)
            if len(picked) >= 3:
                break
        if len(picked) < 3:
            for cid, _ in qual:
                lid = str(df.iloc[cid]["lecture_id"])
                if lid not in seen_lec:
                    picked.append(cid)
                    seen_lec.add(lid)
                if len(picked) >= 3:
                    break
    seen_cids = set(picked)
    for cid in kept_idx:
        if cid not in seen_cids:
            picked.append(cid)
            seen_cids.add(cid)
        if len(picked) >= len(kept_idx):
            break
    return picked


def score_ranking(df: pd.DataFrame, rankings: list[list[int]]) -> dict:
    # Also compute chunk-level lecture-deduped ranking (matching round2_report.json) AND raw top-3 diversity
    out = {}
    multi_inst_hits = 0
    for r in rankings:
        insts = {str(df.iloc[int(c)].get("instructor", "")) for c in r[:3]}
        if len(insts) >= 2:
            multi_inst_hits += 1
    out["top3_multi_instructor_pct"] = round(100.0 * multi_inst_hits / len(rankings), 2)

    for lang in ("all", "en", "hinglish", "hi"):
        idxs = [i for i, q in enumerate(test_q) if lang == "all" or q["lang"] == lang]
        sh1 = sh3 = mh1 = mh3 = 0
        smrr = mmrr = 0.0
        for i in idxs:
            q = test_q[i]
            se = set(q["expected_lectures"])
            me = set(q["all_relevant_lectures"])
            seen_lecs = []
            for ci in rankings[i]:
                lid = str(df.iloc[int(ci)]["lecture_id"])
                if lid not in seen_lecs:
                    seen_lecs.append(lid)
            sh1 += int(bool(set(seen_lecs[:1]) & se))
            sh3 += int(bool(set(seen_lecs[:3]) & se))
            mh1 += int(bool(set(seen_lecs[:1]) & me))
            mh3 += int(bool(set(seen_lecs[:3]) & me))
            sr = next((j + 1 for j, l in enumerate(seen_lecs[:10]) if l in se), None)
            mr = next((j + 1 for j, l in enumerate(seen_lecs[:10]) if l in me), None)
            if sr: smrr += 1.0 / sr
            if mr: mmrr += 1.0 / mr
        n = len(idxs)
        out[lang] = {
            "n": n,
            "strict_hit@1": round(sh1 / n, 4),
            "strict_hit@3": round(sh3 / n, 4),
            "strict_mrr@10": round(smrr / n, 4),
            "ml_hit@1": round(mh1 / n, 4),
            "ml_hit@3": round(mh3 / n, 4),
            "ml_mrr@10": round(mmrr / n, 4),
        }
    return out


def eval_corpus(name: str, pkl_name: str, k_cands: int = 20) -> dict:
    t0 = time.time()
    print(f"\n================ {name} ({pkl_name}) ================", flush=True)
    df = pd.read_pickle(ds_root / pkl_name).reset_index(drop=True)
    df["chunk_id"] = np.arange(len(df))
    print(f"Chunks={len(df)}, lectures={df['lecture_id'].nunique()}, avg_chars={df['text'].str.len().mean():.1f}", flush=True)

    c_emb = bi.encode(["passage: " + str(t) for t in df["text"].tolist()], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb)
    _, I = idx.search(q_embs, k_cands)

    # Precompute windowed strings ONLY for unique candidate chunk IDs (fast!)
    uniq_cids = sorted({int(c) for row in I for c in row})
    print(f"Precomputing windows for {len(uniq_cids)} unique candidate chunks...", flush=True)
    win_cache = {cid: expand_window(df, cid, 10.0, 35.0, 700) for cid in uniq_cids}
    raw_texts = df["text"].astype(str).tolist()

    # Build flat pair lists for batched GPU CrossEncoder prediction
    raw_pairs = []
    win_pairs = []
    for qi, q in enumerate(test_q):
        qtxt = q["question"]
        for cid in I[qi]:
            cid = int(cid)
            raw_pairs.append([qtxt, raw_texts[cid]])
            win_pairs.append([qtxt, win_cache[cid]])

    print(f"Scoring {len(raw_pairs)} raw pairs on {DEVICE}...", flush=True)
    raw_scores = ce.predict(raw_pairs, batch_size=128, show_progress_bar=False).reshape(len(test_q), k_cands)
    print(f"Scoring {len(win_pairs)} windowed pairs on {DEVICE}...", flush=True)
    win_scores = ce.predict(win_pairs, batch_size=128, show_progress_bar=False).reshape(len(test_q), k_cands)

    dense_rankings = [[int(c) for c in row] for row in I]
    raw_ce_rankings = [[int(I[qi][p]) for p in np.argsort(raw_scores[qi])[::-1]] for qi in range(len(test_q))]
    win_ce_nodedup_rankings = [[int(I[qi][p]) for p in np.argsort(win_scores[qi])[::-1]] for qi in range(len(test_q))]
    win_ce_dedup_rankings = [dedup_and_select(df, [int(c) for c in I[qi]], win_scores[qi], top_k=10, dedup_gap_s=45.0, diversify=False) for qi in range(len(test_q))]
    win_ce_div_rankings = [dedup_and_select(df, [int(c) for c in I[qi]], win_scores[qi], top_k=10, dedup_gap_s=45.0, diversify=True) for qi in range(len(test_q))]

    # Also compute exact raw-top3 hit (no lecture dedup inside top-3) to see diversity impact honestly!
    def ml_raw_top3(rankings):
        h = 0
        for q, r in zip(test_q, rankings):
            me = set(q["all_relevant_lectures"])
            if any(str(df.iloc[int(c)]["lecture_id"]) in me for c in r[:3]):
                h += 1
        return round(h / len(test_q), 4)

    res = {
        "chunks": len(df),
        "elapsed_s": round(time.time() - t0, 1),
        "dense_only": score_ranking(df, dense_rankings),
        "raw_ce": score_ranking(df, raw_ce_rankings),
        "win_ce_nodedup": score_ranking(df, win_ce_nodedup_rankings),
        "win_ce_dedup45": score_ranking(df, win_ce_dedup_rankings),
        "win_ce_dedup45_relgate_div": score_ranking(df, win_ce_div_rankings),
        "raw_top3_ml_hit": {
            "dense_only": ml_raw_top3(dense_rankings),
            "raw_ce": ml_raw_top3(raw_ce_rankings),
            "win_ce_nodedup": ml_raw_top3(win_ce_nodedup_rankings),
            "win_ce_dedup45": ml_raw_top3(win_ce_dedup_rankings),
            "win_ce_dedup45_relgate_div": ml_raw_top3(win_ce_div_rankings),
        },
    }
    for k in ("dense_only", "raw_ce", "win_ce_nodedup", "win_ce_dedup45", "win_ce_dedup45_relgate_div"):
        a = res[k]["all"]
        print(f"  {k:28s} | strictH@3={a['strict_hit@3']*100:5.2f}% | mlH@3={a['ml_hit@3']*100:5.2f}% | mlMRR={a['ml_mrr@10']:.4f} | rawTop3={res['raw_top3_ml_hit'][k]*100:5.2f}% | multiInst={res[k]['top3_multi_instructor_pct']:5.1f}%", flush=True)
    return res


report = {
    "n_test": len(test_q),
    "embed_model": EMBED_ID,
    "ce_model": CE_ID,
    "hier20_90_chunks_best": eval_corpus("hier20_90 (chunks_best.pkl)", "chunks_best.pkl", k_cands=20),
    "live_prod_chunks_v2": eval_corpus("live_prod (chunks_v2.pkl)", "chunks_v2.pkl", k_cands=20),
}
out = Path("/kaggle/working/windowed_rerank_v21_report.json")
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nSaved {out}", flush=True)
