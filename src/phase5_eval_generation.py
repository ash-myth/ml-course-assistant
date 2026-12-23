"""Phase 5 Evaluation: Compare upgraded answer generation (fixing empty responses, adding abstention gate, adaptive routing, inline citation verification, multilingual answers).

Runs a balanced subset of held-out queries across:
  - English simple, multi-hop, numerical
  - Hindi (Devanagari) & Hinglish
  - Unanswerable uncovered ML & off-topic
Uses calibrated abstention thresholds learned from validation scores (zero test leakage!).
Saves `eval/v2/phase5_generation_report.json`.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import torch
from dotenv import load_dotenv
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from phase5_generation import (
    REFUSAL_OFF_TOPIC,
    REFUSAL_UNCOVERED,
    check_abstention,
    diversify_sources,
    generate_grounded_answer,
    route_query,
)

DATA_DIR = ROOT / "data" / "v2"
BENCH_PATH = ROOT / "eval" / "v2" / "benchmark_v2.jsonl"
MODELS_DIR = ROOT / "models"
OUT_PATH = ROOT / "eval" / "v2" / "phase5_generation_report.json"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    cdf = pd.read_pickle(DATA_DIR / "chunks_best.pkl")
    texts = cdf["text"].tolist()
    bi_path = str(MODELS_DIR / "multilingual-e5-small-ft") if (MODELS_DIR / "multilingual-e5-small-ft").exists() else "intfloat/multilingual-e5-small"
    ce_path = str(MODELS_DIR / "mmarco-reranker-ft") if (MODELS_DIR / "mmarco-reranker-ft").exists() else "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"

    bi = SentenceTransformer(bi_path, device=DEVICE)
    ce = CrossEncoder(ce_path, max_length=256, device=DEVICE)
    c_emb = bi.encode(["passage: " + t for t in texts], batch_size=128, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb)

    rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]

    # Calibrate abstention thresholds strictly on `val` split!
    val_ans = [r for r in rows if r["split"] == "val" and r["expected_lectures"] and r["lang"] == "en"][:25]
    val_un = [r for r in rows if r["split"] == "val" and not r["expected_lectures"] and r["lang"] == "en"]
    def top_scores(q_text: str, k: int = 10):
        qe = bi.encode(["query: " + q_text], normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        D, I = idx.search(qe, k)
        cids = I[0].tolist()
        max_d = float(D[0][0])
        rsc = ce.predict([[q_text, texts[i]] for i in cids], show_progress_bar=False)
        order = np.argsort(rsc)[::-1]
        max_r = float(rsc[order[0]])
        ordered = [cids[i] for i in order]
        return max_d, max_r, ordered

    val_pos_d, val_pos_r = [], []
    for q in val_ans:
        d, r, _ = top_scores(q["question"], 10)
        val_pos_d.append(d); val_pos_r.append(r)
    val_neg_d, val_neg_r = [], []
    for q in val_un:
        d, r, _ = top_scores(q["question"], 10)
        val_neg_d.append(d); val_neg_r.append(r)

    # Pick conservative threshold (5th percentile of answerable) to minimize false refusals
    dense_thresh = round(float(np.percentile(val_pos_d, 5)) - 0.02, 3) if val_pos_d else 0.28
    rerank_thresh = round(float(np.percentile(val_pos_r, 5)) - 0.5, 3) if val_pos_r else -7.5
    print(f"Calibrated abstention thresholds on val: dense<{dense_thresh}, rerank<{rerank_thresh}")
    print(f"  val_pos dense median={np.median(val_pos_d):.3f}, rerank median={np.median(val_pos_r):.3f}")
    print(f"  val_neg dense median={np.median(val_neg_d):.3f}, rerank median={np.median(val_neg_r):.3f}")

    # Evaluate balanced held-out test sample across EN / HI / Hinglish / Multi-hop / Unanswerable
    test_en = [r for r in rows if r["split"] == "test_in_domain" and r["lang"] == "en" and r["expected_lectures"]][:8]
    test_mh = [r for r in rows if r["split"] in {"test_in_domain", "test_unseen_instructor"} and r["type"] == "multi_hop" and r["lang"] == "en"][:4]
    test_hg = [r for r in rows if r["split"] == "test_in_domain" and r["lang"] == "hinglish" and r["expected_lectures"]][:4]
    test_hi = [r for r in rows if r["split"] == "test_in_domain" and r["lang"] == "hi" and r["expected_lectures"]][:4]
    test_un = [r for r in rows if r["split"] == "test_in_domain" and not r["expected_lectures"] and r["lang"] == "en"]
    sample = test_en + test_mh + test_hg + test_hi + test_un
    print(f"Evaluating Phase 5 generation on {len(sample)} held-out queries (model={os.environ.get('GROQ_MODEL', 'openai/gpt-oss-20b')}) ...")

    model_id = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
    # Use separate model if configured
    ans_model = os.environ.get("PHASE5_MODEL", model_id)
    details = []
    empty_count = 0
    total_cites = grounded_cites = 0
    ans_pos = ans_refused = 0
    un_total = un_refused = un_gate = 0

    for idx_q, q in enumerate(sample, 1):
        route = route_query(q["question"])
        # Adaptive retrieval: multi_hop runs sub-queries and merges!
        if route.complexity == "multi_hop" and len(route.sub_queries) >= 2:
            pool_ids = []
            best_d, best_r = -1.0, -99.0
            for sq in route.sub_queries:
                d, r, ordered = top_scores(sq, k=10)
                best_d = max(best_d, d); best_r = max(best_r, r)
                pool_ids.extend(ordered[:4])
            # preserve unique order
            uniq_ids = list(dict.fromkeys(pool_ids))
        else:
            best_d, best_r, uniq_ids = top_scores(q["question"], k=route.recommended_k)

        abstain, conf = check_abstention(best_d, best_r, dense_thresh, rerank_thresh)
        is_un = len(q["expected_lectures"]) == 0
        if is_un:
            un_total += 1

        if abstain and q["type"] in ("unanswerable_uncovered", "unanswerable_off_topic"):
            un_gate += 1

        raw_srcs = []
        for ci in uniq_ids[:8]:
            row = cdf.iloc[int(ci)]
            raw_srcs.append({
                "number": str(row["lecture_id"]),
                "lecture_id": str(row["lecture_id"]),
                "title": str(row["title"]),
                "timestamp": f"{int(row['start']//60)}m{int(row['start']%60):02d}s",
                "text": str(row["text"]),
            })
        max_per = 2 if route.complexity == "multi_hop" else 3
        ctx = diversify_sources(raw_srcs, max_per_lecture=max_per, top_k=4)

        if abstain:
            gen = {
                "answer": REFUSAL_UNCOVERED,
                "is_refusal": True,
                "citation_check": {"total_citations": 0, "grounded_citations": 0, "hallucinated_citations": [], "citation_precision": None},
                "llm_ms": 0,
            }
        else:
            gen = generate_grounded_answer(q["question"], ctx, response_lang=route.target_lang, max_tokens=1200, model=ans_model)

        if not gen["answer"].strip():
            empty_count += 1
        if is_un:
            un_refused += int(gen["is_refusal"])
        else:
            ans_pos += 1
            ans_refused += int(gen["is_refusal"])
            total_cites += gen["citation_check"]["total_citations"]
            grounded_cites += gen["citation_check"]["grounded_citations"]

        details.append({
            "id": q["id"],
            "lang": q["lang"],
            "type": q["type"],
            "route": {"complexity": route.complexity, "k": route.recommended_k, "target_lang": route.target_lang},
            "confidence": conf,
            "abstained_by_gate": abstain,
            "is_refusal": gen["is_refusal"],
            "citation_check": gen["citation_check"],
            "llm_ms": gen["llm_ms"],
        })
        print(
            f"  [{idx_q:2d}/{len(sample)}] {q['id']} ({q['lang']:8s} {q['type']:14s}) | "
            f"route={route.complexity:9s} conf={conf:.2f} gate={abstain} ref={gen['is_refusal']} "
            f"cites={gen['citation_check']['grounded_citations']}/{gen['citation_check']['total_citations']} {gen['llm_ms']}ms"
        )
        time.sleep(6.0)

    report = {
        "answer_model": ans_model,
        "biencoder": bi_path,
        "reranker": ce_path,
        "calibrated_thresholds": {"dense": dense_thresh, "rerank": rerank_thresh},
        "n_evaluated": len(sample),
        "empty_responses": empty_count,
        "empty_response_rate_pct": round(empty_count / len(sample) * 100, 1),
        "answerable_n": ans_pos,
        "false_refusal_count": ans_refused,
        "false_refusal_rate_pct": round(ans_refused / max(ans_pos, 1) * 100, 1),
        "unanswerable_n": un_total,
        "unanswerable_refused_count": un_refused,
        "unanswerable_refusal_rate_pct": round(un_refused / max(un_total, 1) * 100, 1),
        "abstained_by_gate_count": un_gate,
        "citations_total": total_cites,
        "citations_grounded": grounded_cites,
        "citation_precision_pct": round(grounded_cites / max(total_cites, 1) * 100, 1) if total_cites else None,
        "details": details,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 5 report to {OUT_PATH}")


if __name__ == "__main__":
    main()
