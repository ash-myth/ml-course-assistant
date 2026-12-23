"""Kaggle T4 GPU Benchmark: BAAI/bge-m3, intfloat/multilingual-e5-large, and BAAI/bge-reranker-v2-m3."""

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "sentence-transformers>=3.0"])

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU")

# Locate dataset files
ds_root = Path("/kaggle/input/ml-lecture-rag-private-corpus-v2")
if not ds_root.exists():
    # Fallback scan
    ds_root = next(Path("/kaggle/input").rglob("chunks_best.pkl")).parent
print("Dataset path:", ds_root)

cdf = pd.read_pickle(ds_root / "chunks_best.pkl")
texts = cdf["text"].tolist()
rows = [json.loads(line) for line in (ds_root / "benchmark_v2.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
test_splits = {"test_in_domain", "test_unseen_instructor"}
test_by_lang = {
    lang: [r for r in rows if r["split"] in test_splits and r["expected_lectures"] and r["lang"] == lang]
    for lang in ("en", "hinglish", "hi")
}
print(f"Chunks: {len(cdf)} | Test queries per lang: { {k: len(v) for k, v in test_by_lang.items()} }")


def compute_metrics(queries, ranked_ids_list):
    n = len(queries)
    h1 = h3 = h5 = h10 = 0
    mrr = ndcg = iou_sum = l30 = 0.0
    by_split = {"test_in_domain": {"h3": 0, "mrr": 0.0, "n": 0}, "test_unseen_instructor": {"h3": 0, "mrr": 0.0, "n": 0}}
    for q, ids in zip(queries, ranked_ids_list):
        exp = set(q["expected_lectures"])
        wins = q.get("expected_windows", {})
        seen = []
        for ci in ids:
            lid = cdf.iloc[int(ci)]["lecture_id"]
            if lid not in seen:
                seen.append(lid)
        hit3 = bool(set(seen[:3]) & exp)
        h1 += int(bool(set(seen[:1]) & exp))
        h3 += int(hit3)
        h5 += int(bool(set(seen[:5]) & exp))
        h10 += int(bool(set(seen[:10]) & exp))
        fr = next((i + 1 for i, l in enumerate(seen[:10]) if l in exp), None)
        rr = 1.0 / fr if fr else 0.0
        mrr += rr
        dcg = sum(1.0 / math.log2(i + 2) for i, l in enumerate(seen[:10]) if l in exp)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(exp), 10)))
        ndcg += (dcg / idcg) if idcg > 0 else 0.0
        biou = 0.0; hit30 = 0
        for ci in ids[:3]:
            r = cdf.iloc[int(ci)]
            if r["lecture_id"] in wins:
                gw0, gw1 = wins[r["lecture_id"]]
                pw0, pw1 = float(r["start"]), float(r["end"])
                inter = max(0.0, min(gw1, pw1) - max(gw0, pw0))
                union = max(1e-6, max(gw1, pw1) - min(gw0, pw0))
                biou = max(biou, inter / union)
                mid = 0.5 * (pw0 + pw1)
                if (gw0 - 30) <= mid <= (gw1 + 30) or (gw0 - 30) <= pw0 <= (gw1 + 30):
                    hit30 = 1
        iou_sum += biou; l30 += hit30
        sp = q["split"]
        if sp in by_split:
            by_split[sp]["n"] += 1
            by_split[sp]["h3"] += int(hit3)
            by_split[sp]["mrr"] += rr
    return {
        "n": n,
        "hit@1": round(h1 / n, 4),
        "hit@3": round(h3 / n, 4),
        "hit@5": round(h5 / n, 4),
        "hit@10": round(h10 / n, 4),
        "mrr@10": round(mrr / n, 4),
        "ndcg@10": round(ndcg / n, 4),
        "temporal_iou@3": round(iou_sum / n, 4),
        "loc_acc@30s": round(l30 / n, 4),
        "in_domain_h3": round(by_split["test_in_domain"]["h3"] / max(1, by_split["test_in_domain"]["n"]), 4),
        "in_domain_mrr": round(by_split["test_in_domain"]["mrr"] / max(1, by_split["test_in_domain"]["n"]), 4),
        "unseen_h3": round(by_split["test_unseen_instructor"]["h3"] / max(1, by_split["test_unseen_instructor"]["n"]), 4),
        "unseen_mrr": round(by_split["test_unseen_instructor"]["mrr"] / max(1, by_split["test_unseen_instructor"]["n"]), 4),
    }


def eval_dense(short_name, hf_id, q_pref="", p_pref="", batch_size=128):
    print(f"\n=== Dense: {short_name} ({hf_id}) ===")
    t0 = time.time()
    m = SentenceTransformer(hf_id, device=DEVICE, model_kwargs={"torch_dtype": torch.float16} if DEVICE == "cuda" else {})
    c_emb = m.encode([p_pref + t for t in texts], batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb)
    enc_s = round(time.time() - t0, 1)

    res = {}
    cands = {}
    for lang, qs in test_by_lang.items():
        q_emb = m.encode([q_pref + q["question"] for q in qs], batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
        _, I = idx.search(q_emb, 20)
        cands[lang] = [r.tolist() for r in I]
        met = compute_metrics(qs, cands[lang])
        met["encode_corpus_s"] = enc_s
        res[lang] = met
        print(f"  {short_name} [{lang:8s}] | H@3={met['hit@3']*100:5.1f}% H@10={met['hit@10']*100:5.1f}% MRR={met['mrr@10']:.3f} NDCG={met['ndcg@10']:.3f} | ID={met['in_domain_h3']*100:5.1f}% Unseen={met['unseen_h3']*100:5.1f}%")
    del m, c_emb, idx
    torch.cuda.empty_cache()
    return res, cands


report = {"device": DEVICE, "dense": {}, "reranked": {}}

# 1. BAAI/bge-m3 (flagship multilingual dense model!)
bge_res, bge_cands = eval_dense("bge-m3", "BAAI/bge-m3", "", "", batch_size=64)
report["dense"]["bge-m3"] = bge_res

# 2. intfloat/multilingual-e5-large
e5l_res, _ = eval_dense("multilingual-e5-large", "intfloat/multilingual-e5-large", "query: ", "passage: ", batch_size=64)
report["dense"]["multilingual-e5-large"] = e5l_res

# 3. Our fine-tuned Phase 3 model (ash-myth/multilingual-e5-small-ml-lecture-rag)
ft_res, ft_cands = eval_dense("ft-e5-small-ours", "ash-myth/multilingual-e5-small-ml-lecture-rag", "query: ", "passage: ", batch_size=128)
report["dense"]["ft-e5-small-ours"] = ft_res

# 4. BAAI/bge-reranker-v2-m3 over top-20 bge-m3 AND over our ft-e5-small!
print("\n=== Reranker: BAAI/bge-reranker-v2-m3 ===")
rr = CrossEncoder("BAAI/bge-reranker-v2-m3", max_length=256, device=DEVICE, model_kwargs={"torch_dtype": torch.float16} if DEVICE == "cuda" else {})
for base_name, cand_map in (("bge-m3", bge_cands), ("ft-e5-small-ours", ft_cands)):
    report["reranked"][f"{base_name}+bge-reranker-v2-m3"] = {}
    for lang, qs in test_by_lang.items():
        new_ids = []
        for q, ids in zip(qs, cand_map[lang]):
            sc = rr.predict([[q["question"], texts[i]] for i in ids], batch_size=32, show_progress_bar=False)
            new_ids.append([ids[i] for i in np.argsort(sc)[::-1]])
        met = compute_metrics(qs, new_ids)
        report["reranked"][f"{base_name}+bge-reranker-v2-m3"][lang] = met
        print(f"  {base_name}+bge-rr [{lang:8s}] | H@3={met['hit@3']*100:5.1f}% MRR={met['mrr@10']:.3f} NDCG={met['ndcg@10']:.3f} | ID={met['in_domain_h3']*100:5.1f}% Unseen={met['unseen_h3']*100:5.1f}%")

out = Path("/kaggle/working/kaggle_bge_m3_report.json")
out.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nSaved {out}")
