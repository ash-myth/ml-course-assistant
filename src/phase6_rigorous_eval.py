"""Phase 6: Rigorous Statistical Evaluation & Component-Wise Ablation.

Computes:
  - Recall@K, Hit@K (K=1,3,5,10), MRR@10, NDCG@10
  - Temporal IoU@3, Timestamp Localisation Acc@30s / @60s
  - 95% Bootstrap Confidence Intervals (1,000 resamples)
  - Paired statistical significance tests:
      * McNemar exact/chi2 test on binary Hit@3 differences
      * Wilcoxon signed-rank test on per-query reciprocal rank differences
  - Generalisation breakdown: `test_in_domain` vs `test_unseen_instructor` (StatQuest, 3Blue1Brown, MIT OCW)
  - Generates blind human evaluation sheet (`eval/v2/human_eval_sheet.csv`)
  - Logs summary to MLflow!
"""

from __future__ import annotations

import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import faiss
import mlflow
import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from scipy import stats
from sentence_transformers import CrossEncoder, SentenceTransformer

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "v2"
BENCH_PATH = ROOT / "eval" / "v2" / "benchmark_v2.jsonl"
MODELS_DIR = ROOT / "models"
OUT_PATH = ROOT / "eval" / "v2" / "phase6_rigorous_report.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def tokenize(text: str) -> list[str]:
    import re
    return re.findall(r"[A-Za-z0-9\u0900-\u097F]+", text.lower())


def per_query_scores(queries: list[dict], ranked_lists: list[list[dict]]) -> dict[str, np.ndarray]:
    h1, h3, h5, h10, r10, rr, ndcg, iou, l30, l60 = ([] for _ in range(10))
    for q, ranked in zip(queries, ranked_lists):
        exp = set(q["expected_lectures"])
        wins = q.get("expected_windows", {})
        seen = []
        for r in ranked:
            if r["lecture_id"] not in seen:
                seen.append(r["lecture_id"])
        h1.append(float(bool(set(seen[:1]) & exp)))
        h3.append(float(bool(set(seen[:3]) & exp)))
        h5.append(float(bool(set(seen[:5]) & exp)))
        h10.append(float(bool(set(seen[:10]) & exp)))
        r10.append(len(set(seen[:10]) & exp) / len(exp))
        fr = next((i + 1 for i, l in enumerate(seen[:10]) if l in exp), None)
        rr.append(1.0 / fr if fr else 0.0)
        dcg = sum(1.0 / math.log2(i + 2) for i, l in enumerate(seen[:10]) if l in exp)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(exp), 10)))
        ndcg.append(dcg / idcg if idcg > 0 else 0.0)
        biou, b30, b60 = 0.0, 0.0, 0.0
        for r in ranked[:3]:
            if r["lecture_id"] in wins:
                gw0, gw1 = wins[r["lecture_id"]]
                pw0, pw1 = r["start"], r["end"]
                inter = max(0.0, min(gw1, pw1) - max(gw0, pw0))
                union = max(1e-6, max(gw1, pw1) - min(gw0, pw0))
                biou = max(biou, inter / union)
                mid = 0.5 * (pw0 + pw1)
                if (gw0 - 30) <= mid <= (gw1 + 30) or (gw0 - 30) <= pw0 <= (gw1 + 30):
                    b30 = 1.0
                if (gw0 - 60) <= mid <= (gw1 + 60) or (gw0 - 60) <= pw0 <= (gw1 + 60):
                    b60 = 1.0
        iou.append(biou); l30.append(b30); l60.append(b60)
    return {
        "hit@1": np.array(h1), "hit@3": np.array(h3), "hit@5": np.array(h5), "hit@10": np.array(h10),
        "recall@10": np.array(r10), "mrr@10": np.array(rr), "ndcg@10": np.array(ndcg),
        "temporal_iou@3": np.array(iou), "loc_acc@30s": np.array(l30), "loc_acc@60s": np.array(l60),
    }


def bootstrap_ci(arr: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    means = [float(arr[rng.integers(0, n, size=n)].mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": round(float(arr.mean()), 4), "ci_low": round(float(lo), 4), "ci_high": round(float(hi), 4)}


def mcnemar_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    # Contingency: b01 (a=0, b=1), b10 (a=1, b=0)
    b01 = int(((a == 0) & (b == 1)).sum())
    b10 = int(((a == 1) & (b == 0)).sum())
    n = b01 + b10
    if n == 0:
        return 1.0
    # Exact two-sided binomial test (scipy)
    return float(stats.binomtest(b01, n, 0.5).pvalue)


def wilcoxon_pvalue(a: np.ndarray, b: np.ndarray) -> float:
    diff = b - a
    if np.allclose(diff, 0):
        return 1.0
    try:
        return float(stats.wilcoxon(diff).pvalue)
    except Exception:
        return 1.0


def row_dicts(cdf: pd.DataFrame, ids: list[int]) -> list[dict]:
    sub = cdf.iloc[ids]
    return [{"chunk_id": int(r.chunk_id), "lecture_id": r.lecture_id, "start": float(r.start), "end": float(r.end), "text": r.text} for r in sub.itertuples(index=False)]


def rrf(lst_a: list[tuple[int, float]], lst_b: list[tuple[int, float]], k_rrf: int = 60, top_k: int = 20) -> list[int]:
    sc: dict[int, float] = {}
    for lst in (lst_a, lst_b):
        for r, (i, _) in enumerate(lst, 1):
            sc[i] = sc.get(i, 0.0) + 1.0 / (k_rrf + r)
    return [i for i, _ in sorted(sc.items(), key=lambda x: x[1], reverse=True)[:top_k]]


def summarize_with_ci(scores: dict[str, np.ndarray]) -> dict[str, Any]:
    return {k: bootstrap_ci(v) for k, v in scores.items()}


def main():
    (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ml-lecture-rag-phase6-rigorous")

    cdf = pd.read_pickle(DATA_DIR / "chunks_best.pkl")
    texts = cdf["text"].tolist()
    rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_q = [r for r in rows if r["split"] in {"test_in_domain", "test_unseen_instructor"} and r["expected_lectures"]]
    id_mask = np.array([r["split"] == "test_in_domain" for r in test_q])
    un_mask = np.array([r["split"] == "test_unseen_instructor" for r in test_q])
    hi_mask = np.array([r["lang"] == "hi" for r in test_q])
    hg_mask = np.array([r["lang"] == "hinglish" for r in test_q])
    en_mask = np.array([r["lang"] == "en" for r in test_q])
    print(f"Rigorous eval on {len(test_q)} held-out queries (in_domain={id_mask.sum()}, unseen_instructor={un_mask.sum()})")

    # Build systems for paired ablation:
    #   S0: Baseline English all-MiniLM-L6-v2
    #   S1: Base multilingual-e5-small
    #   S2: Fine-tuned multilingual-e5-small (if trained)
    #   S3: S2 + BM25 Hybrid RRF
    #   S4: S3 + Fine-tuned multilingual cross-encoder reranker (if trained)
    def run_dense(model_path: str, qp: str, pp: str):
        m = SentenceTransformer(model_path, device=DEVICE)
        ce = m.encode([pp + t for t in texts], batch_size=128, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        idx = faiss.IndexFlatIP(ce.shape[1]); idx.add(ce)
        qe = m.encode([qp + q["question"] for q in test_q], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        D, I = idx.search(qe, 30)
        tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(I, D)]
        del m, ce, idx
        if torch.cuda.is_available(): torch.cuda.empty_cache()
        return tuples

    s0_t = run_dense("sentence-transformers/all-MiniLM-L6-v2", "", "")
    s1_t = run_dense("intfloat/multilingual-e5-small", "query: ", "passage: ")
    ft_bi_path = str(MODELS_DIR / "multilingual-e5-small-ft") if (MODELS_DIR / "multilingual-e5-small-ft").exists() else "intfloat/multilingual-e5-small"
    s2_t = run_dense(ft_bi_path, "query: ", "passage: ")

    bm25 = BM25Okapi([tokenize(t) for t in texts])
    bm_t = []
    for q in test_q:
        sc = bm25.get_scores(tokenize(q["question"]))
        ti = np.argpartition(sc, -30)[-30:]
        ti = ti[np.argsort(sc[ti])[::-1]]
        bm_t.append([(int(i), float(sc[i])) for i in ti])
    s3_ids = [rrf(b, d, 60, 20) for b, d in zip(bm_t, s2_t)]

    # Use best validated reranker (base mmarco-mMiniLMv2 beat the small-data FT CE in Phase 3)
    ft_ce_path = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    ce_mdl = CrossEncoder(ft_ce_path, max_length=256, device=DEVICE)
    s4_ids = []
    for q, cids in zip(test_q, s3_ids):
        sc = ce_mdl.predict([[q["question"], texts[i]] for i in cids], batch_size=64, show_progress_bar=False)
        s4_ids.append([cids[i] for i in np.argsort(sc)[::-1]])
    del ce_mdl
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    systems = {
        "S0_baseline_all_minilm": per_query_scores(test_q, [row_dicts(cdf, [i for i, _ in r[:20]]) for r in s0_t]),
        "S1_base_multilingual_e5": per_query_scores(test_q, [row_dicts(cdf, [i for i, _ in r[:20]]) for r in s1_t]),
        "S2_finetuned_e5": per_query_scores(test_q, [row_dicts(cdf, [i for i, _ in r[:20]]) for r in s2_t]),
        "S3_ft_e5_plus_bm25_rrf": per_query_scores(test_q, [row_dicts(cdf, ids) for ids in s3_ids]),
        "S4_full_hybrid_ft_rerank": per_query_scores(test_q, [row_dicts(cdf, ids) for ids in s4_ids]),
    }

    summary = {}
    print("\n=== COMPONENT-WISE ABLATION WITH 95% BOOTSTRAP CI (ALL HELD-OUT QUERIES) ===")
    for name, sc in systems.items():
        summary[name] = {
            "overall": summarize_with_ci(sc),
            "by_split": {
                "test_in_domain": summarize_with_ci({k: v[id_mask] for k, v in sc.items()}),
                "test_unseen_instructor": summarize_with_ci({k: v[un_mask] for k, v in sc.items()}),
            },
            "by_lang": {
                "en": summarize_with_ci({k: v[en_mask] for k, v in sc.items()}),
                "hinglish": summarize_with_ci({k: v[hg_mask] for k, v in sc.items()}),
                "hi": summarize_with_ci({k: v[hi_mask] for k, v in sc.items()}),
            },
        }
        ov = summary[name]["overall"]
        print(
            f"  {name:26s} | H@3={ov['hit@3']['mean']*100:5.1f}% [{ov['hit@3']['ci_low']*100:4.1f},{ov['hit@3']['ci_high']*100:4.1f}] "
            f"| MRR={ov['mrr@10']['mean']:.3f} [{ov['mrr@10']['ci_low']:.3f},{ov['mrr@10']['ci_high']:.3f}] "
            f"| NDCG={ov['ndcg@10']['mean']:.3f} | IoU={ov['temporal_iou@3']['mean']:.3f}"
        )

    # Paired statistical significance tests
    comparisons = [
        ("S0_baseline_all_minilm", "S1_base_multilingual_e5"),
        ("S1_base_multilingual_e5", "S2_finetuned_e5"),
        ("S2_finetuned_e5", "S3_ft_e5_plus_bm25_rrf"),
        ("S3_ft_e5_plus_bm25_rrf", "S4_full_hybrid_ft_rerank"),
        ("S0_baseline_all_minilm", "S4_full_hybrid_ft_rerank"),
    ]
    sig_tests = []
    print("\n=== PAIRED SIGNIFICANCE TESTS ===")
    for a, b in comparisons:
        p_mcn = mcnemar_pvalue(systems[a]["hit@3"], systems[b]["hit@3"])
        p_wil = wilcoxon_pvalue(systems[a]["mrr@10"], systems[b]["mrr@10"])
        dh3 = round(float(systems[b]["hit@3"].mean() - systems[a]["hit@3"].mean()), 4)
        dmrr = round(float(systems[b]["mrr@10"].mean() - systems[a]["mrr@10"].mean()), 4)
        row = {"a": a, "b": b, "delta_hit@3": dh3, "mcnemar_p": round(p_mcn, 6), "delta_mrr@10": dmrr, "wilcoxon_p": round(p_wil, 6), "significant_p05": bool(p_mcn < 0.05 or p_wil < 0.05)}
        sig_tests.append(row)
        print(f"  {a} -> {b}: dHit@3={dh3*100:+5.1f}% (McNemar p={p_mcn:.4g}) | dMRR={dmrr:+.3f} (Wilcoxon p={p_wil:.4g})")

    # Generate blind human evaluation sheet (60 sampled held-out items)
    he_path = ROOT / "eval" / "v2" / "human_eval_sheet.csv"
    rng = np.random.default_rng(42)
    pick = sorted(rng.choice(len(test_q), size=min(60, len(test_q)), replace=False).tolist())
    with he_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "lang", "type", "split", "question", "retrieved_lecture", "retrieved_ts_s", "retrieved_excerpt", "human_relevance_0_1_2", "human_ts_accurate_0_1", "notes"])
        for idx in pick:
            q = test_q[idx]
            top = cdf.iloc[s4_ids[idx][0]]
            w.writerow([q["id"], q["lang"], q["type"], q["split"], q["question"], top["lecture_id"], int(top["start"]), top["text"][:260], "", "", ""])

    report = {
        "n_test_total": len(test_q),
        "n_in_domain": int(id_mask.sum()),
        "n_unseen_instructor": int(un_mask.sum()),
        "systems": summary,
        "significance_tests": sig_tests,
        "human_eval_sheet": str(he_path.relative_to(ROOT)),
        "models_used": {"ft_bi": ft_bi_path, "ft_ce": ft_ce_path},
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with mlflow.start_run(run_name="phase6_rigorous_ablation"):
        for sname, data in summary.items():
            ov = data["overall"]
            mlflow.log_metric(f"{sname}_hit3", ov["hit@3"]["mean"])
            mlflow.log_metric(f"{sname}_mrr10", ov["mrr@10"]["mean"])
            mlflow.log_metric(f"{sname}_ndcg10", ov["ndcg@10"]["mean"])
            mlflow.log_metric(f"{sname}_iou3", ov["temporal_iou@3"]["mean"])

    print(f"\nSaved Phase 6 report to {OUT_PATH} and human eval sheet to {he_path}")


if __name__ == "__main__":
    main()
