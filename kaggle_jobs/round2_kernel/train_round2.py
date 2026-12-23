"""Kaggle T4 Round 2 Training:
  1. Scaled Hard-Negative Cross-Encoder Reranker (mmarco-mMiniLMv2-L12-H384-v1)
     - 4 hard negatives per query mined from train split (Benchmark v2.1)
     - Low LR (1e-5), val-split checkpoint selection (prevents overfitting!)
  2. Same-Architecture 6-Layer Student Distillation (pruned from our fine-tuned 12L e5-small!)
     - Exact same tokenizer & embedding space -> zero space-mismatch collapse!
     - Trained with MSE + Cosine alignment on 4,000+ corpus chunks & train queries
  3. Evaluates ALL models on cleaned multi-label Benchmark v2.1 (strict + multi-label H@3/MRR)
  4. Saves JSON report + winning checkpoints to /kaggle/working/
"""

import copy
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

# Prevent DataParallel bug in CrossEncoder.fit on Kaggle T4x2
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "faiss-cpu", "sentence-transformers>=3.0"])

import faiss
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, InputExample, SentenceTransformer
from torch.utils.data import DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Device:", DEVICE, torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU", flush=True)

ds_root = Path("/kaggle/input/ml-lecture-rag-private-corpus-v21")
if not ds_root.exists():
    ds_root = next(Path("/kaggle/input").rglob("benchmark_v2_1.jsonl")).parent
print("Dataset root:", ds_root, flush=True)

cdf = pd.read_pickle(ds_root / "chunks_best.pkl")
texts = cdf["text"].tolist()
rows = [json.loads(l) for l in (ds_root / "benchmark_v2_1.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

train_q = [r for r in rows if r["split"] == "train" and r["expected_lectures"]]
val_q = [r for r in rows if r["split"] == "val" and r["expected_lectures"]]
test_q = [r for r in rows if r["split"] in {"test_in_domain", "test_unseen_instructor"} and r["expected_lectures"]]
train_lids = sorted({q["expected_lectures"][0] for q in train_q})
train_cdf = cdf[cdf["lecture_id"].isin(train_lids)].reset_index(drop=True)
print(f"Chunks={len(cdf)} | TrainQ={len(train_q)} | ValQ={len(val_q)} | TestQ={len(test_q)} | TrainChunks={len(train_cdf)}", flush=True)

TEACHER_ID = "ash-myth/multilingual-e5-small-ml-lecture-rag"
BASE_CE_ID = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


def find_pos_chunk(q: dict) -> int | None:
    lid = q["expected_lectures"][0]
    w0, w1 = q["expected_windows"].get(lid, [0, 99999])
    sub = cdf[cdf["lecture_id"] == lid]
    if sub.empty:
        return None
    mid = 0.5 * (w0 + w1)
    dists = np.abs(0.5 * (sub["start"].values + sub["end"].values) - mid)
    return int(sub.iloc[int(np.argmin(dists))]["chunk_id"])


def eval_biencoder(model: SentenceTransformer, qs: list[dict], qp: str = "query: ", pp: str = "passage: ") -> dict:
    t0 = time.time()
    c_emb = model.encode([pp + t for t in texts], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    enc_s = round(time.time() - t0, 1)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb)
    q_emb = model.encode([qp + q["question"] for q in qs], batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    _, I = idx.search(q_emb, 20)

    out = {"enc_corpus_s": enc_s}
    for lang in ("all", "en", "hinglish", "hi"):
        idxs = [i for i, q in enumerate(qs) if lang == "all" or q["lang"] == lang]
        sh1 = sh3 = mh1 = mh3 = 0
        smrr = mmrr = 0.0
        for i in idxs:
            q = qs[i]
            se = set(q["expected_lectures"])
            me = set(q["all_relevant_lectures"])
            seen = []
            for ci in I[i]:
                lid = cdf.iloc[int(ci)]["lecture_id"]
                if lid not in seen:
                    seen.append(lid)
            sh1 += int(bool(set(seen[:1]) & se)); sh3 += int(bool(set(seen[:3]) & se))
            mh1 += int(bool(set(seen[:1]) & me)); mh3 += int(bool(set(seen[:3]) & me))
            sr = next((j + 1 for j, l in enumerate(seen[:10]) if l in se), None)
            mr = next((j + 1 for j, l in enumerate(seen[:10]) if l in me), None)
            if sr: smrr += 1.0 / sr
            if mr: mmrr += 1.0 / mr
        n = len(idxs)
        out[lang] = {
            "n": n,
            "strict_hit@3": round(sh3 / n, 4),
            "strict_mrr@10": round(smrr / n, 4),
            "ml_hit@1": round(mh1 / n, 4),
            "ml_hit@3": round(mh3 / n, 4),
            "ml_mrr@10": round(mmrr / n, 4),
        }
    return out, I


def eval_ce(ce: CrossEncoder, qs: list[dict], cands: list[list[int]]) -> dict:
    by_lang = {"all": [], "en": [], "hinglish": [], "hi": []}
    for q, ids in zip(qs, cands):
        sc = ce.predict([[q["question"], texts[i]] for i in ids], batch_size=64, show_progress_bar=False)
        ordered = [ids[i] for i in np.argsort(sc)[::-1]]
        by_lang["all"].append((q, ordered))
        by_lang[q["lang"]].append((q, ordered))
    out = {}
    for lang, items in by_lang.items():
        if not items:
            continue
        sh3 = mh3 = 0
        smrr = mmrr = 0.0
        for q, ordered in items:
            se = set(q["expected_lectures"])
            me = set(q["all_relevant_lectures"])
            seen = []
            for ci in ordered:
                lid = cdf.iloc[int(ci)]["lecture_id"]
                if lid not in seen:
                    seen.append(lid)
            sh3 += int(bool(set(seen[:3]) & se))
            mh3 += int(bool(set(seen[:3]) & me))
            sr = next((j + 1 for j, l in enumerate(seen[:10]) if l in se), None)
            mr = next((j + 1 for j, l in enumerate(seen[:10]) if l in me), None)
            if sr: smrr += 1.0 / sr
            if mr: mmrr += 1.0 / mr
        n = len(items)
        out[lang] = {
            "n": n,
            "strict_hit@3": round(sh3 / n, 4),
            "strict_mrr@10": round(smrr / n, 4),
            "ml_hit@3": round(mh3 / n, 4),
            "ml_mrr@10": round(mmrr / n, 4),
        }
    return out


# ============================================================
# 1. Teacher evaluation + hard-negative mining (train ONLY!)
# ============================================================
print("\n=== 1. Loading Teacher (ash-myth/multilingual-e5-small-ml-lecture-rag) ===", flush=True)
teacher = SentenceTransformer(TEACHER_ID, device=DEVICE)
teacher_test_metrics, test_I = eval_biencoder(teacher, test_q)
test_cands = [r.tolist() for r in test_I]
print("Teacher 12L (test v2.1):", teacher_test_metrics["all"], flush=True)

# Precompute val candidates for best-checkpoint selection
_, val_I = eval_biencoder(teacher, val_q)
val_cands = [r.tolist() for r in val_I]

# Mine 4 diverse hard negatives per train query strictly from train_cdf!
tc_emb = teacher.encode(["passage: " + t for t in train_cdf["text"].tolist()], batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
t_idx = faiss.IndexFlatIP(tc_emb.shape[1])
t_idx.add(tc_emb)
tq_emb = teacher.encode(["query: " + q["question"] for q in train_q], batch_size=64, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
_, tI = t_idx.search(tq_emb, 40)

ce_pairs = []
for q, row in zip(train_q, tI):
    exp_set = set(q["all_relevant_lectures"])
    pos_cid = find_pos_chunk(q)
    if pos_cid is None:
        continue
    pos_txt = cdf.iloc[pos_cid]["text"]
    negs = []
    seen_lids = set()
    for ti in row:
        r = train_cdf.iloc[int(ti)]
        if r["lecture_id"] not in exp_set and r["lecture_id"] not in seen_lids:
            negs.append(r["text"])
            seen_lids.add(r["lecture_id"])
        if len(negs) >= 4:
            break
    if not negs:
        continue
    # Positive + 4 hard negatives (ratio 1:4 balanced via weight or duplicate pos once for 2:4!)
    ce_pairs.append(InputExample(texts=[q["question"], pos_txt], label=1.0))
    ce_pairs.append(InputExample(texts=[q["question"], pos_txt], label=1.0))
    for nt in negs:
        ce_pairs.append(InputExample(texts=[q["question"], nt], label=0.0))

# Add cross-lingual positive pairs (query <-> top in-lecture chunk) for extra diversity!
for q in train_q:
    lid = q["expected_lectures"][0]
    w0, w1 = q["expected_windows"].get(lid, [0, 99999])
    sub = cdf[(cdf["lecture_id"] == lid) & (cdf["start"] >= w0 - 20) & (cdf["start"] <= w1 + 20)]
    if len(sub) >= 2:
        ce_pairs.append(InputExample(texts=[q["question"], sub.iloc[0]["text"]], label=1.0))
        ce_pairs.append(InputExample(texts=[q["question"], sub.iloc[-1]["text"]], label=1.0))

print(f"Mined {len(ce_pairs)} hard-negative CE pairs strictly from train split (v2.1).", flush=True)


# ============================================================
# 2. Same-Architecture 6-Layer Student Distillation!
# ============================================================
print("\n=== 2. Same-Architecture 6-Layer Student Distillation (from Teacher 12L!) ===", flush=True)
student = copy.deepcopy(teacher)
# Keep alternating layers [0, 2, 4, 6, 8, 10] from teacher's 12-layer BERT encoder!
enc_layers = student[0].auto_model.encoder.layer
keep_indices = [0, 2, 4, 6, 8, 10]
student[0].auto_model.encoder.layer = nn.ModuleList([enc_layers[i] for i in keep_indices])
student[0].auto_model.config.num_hidden_layers = len(keep_indices)
student.to(DEVICE)

stu_init_params = sum(p.numel() for p in student.parameters()) / 1e6
tea_params = sum(p.numel() for p in teacher.parameters()) / 1e6
print(f"Teacher params: {tea_params:.1f}M (12L) -> Student params: {stu_init_params:.1f}M (6L)", flush=True)

# Distill on 4,000+ diverse corpus passages + ALL train queries (NO test queries used!)
rng = random.Random(SEED)
pool_passages = texts[:]
rng.shuffle(pool_passages)
distill_inps = ["query: " + q["question"] for q in train_q] + ["passage: " + t for t in pool_passages[:4500]]
teacher.eval()
with torch.no_grad():
    t_targets = teacher.encode(distill_inps, batch_size=128, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)

# Clean PyTorch loop: 0.5 * MSE + 0.5 * (1 - cosine_similarity) with AMP!
opt = torch.optim.AdamW(student.parameters(), lr=1e-4, weight_decay=0.01)
bs = 64
epochs = 4
total_steps = (len(distill_inps) // bs + 1) * epochs
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps)
scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))

tok = student.tokenizer
student.train()
for ep in range(1, epochs + 1):
    order = list(range(len(distill_inps)))
    rng.shuffle(order)
    ep_loss = 0.0
    n_b = 0
    for i in range(0, len(order), bs):
        b_idx = order[i : i + bs]
        b_txt = [distill_inps[j] for j in b_idx]
        b_tgt = torch.tensor(t_targets[b_idx], device=DEVICE)
        enc = tok(b_txt, padding=True, truncation=True, max_length=128, return_tensors="pt").to(DEVICE)
        opt.zero_grad()
        with torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            out_s = student(enc)["sentence_embedding"]
            out_s = F.normalize(out_s, p=2, dim=1)
            cos_loss = (1.0 - (out_s * b_tgt).sum(dim=1)).mean()
            mse_loss = F.mse_loss(out_s, b_tgt)
            loss = 0.7 * cos_loss + 0.3 * mse_loss
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        ep_loss += float(loss.item())
        n_b += 1
    print(f"  Distill epoch {ep}/{epochs} | loss={ep_loss/max(n_b,1):.4f}", flush=True)

student.eval()
stu_test_metrics, _ = eval_biencoder(student, test_q)
print("Student 6L distilled (test v2.1):", stu_test_metrics["all"], flush=True)
stu_out = Path("/kaggle/working/e5-small-6l-student")
student.save(str(stu_out))

del teacher, student
torch.cuda.empty_cache()


# ============================================================
# 3. Scaled Hard-Negative Cross-Encoder Reranker (Val-Selected!)
# ============================================================
print("\n=== 3. Scaled Cross-Encoder Reranker Fine-Tuning (val-checkpoint selection) ===", flush=True)
ce_base = CrossEncoder(BASE_CE_ID, num_labels=1, max_length=256, device=DEVICE)
ce_base_val = eval_ce(ce_base, val_q, val_cands)
ce_base_test = eval_ce(ce_base, test_q, test_cands)
print("Base mmarco CE (val):", ce_base_val["all"], "| (test):", ce_base_test["all"], flush=True)

best_val_mrr = ce_base_val["all"]["ml_mrr@10"]
best_ep = 0
best_dir = Path("/kaggle/working/mmarco-reranker-v2-best")
ce_base.save(str(best_dir))

ce_loader = DataLoader(ce_pairs, shuffle=True, batch_size=24)
for ep in range(1, 4):
    ce_base.fit(
        train_dataloader=ce_loader,
        epochs=1,
        warmup_steps=int(0.1 * len(ce_loader)),
        optimizer_params={"lr": 1e-5},
        use_amp=(DEVICE == "cuda"),
        show_progress_bar=False,
    )
    vm = eval_ce(ce_base, val_q, val_cands)
    print(f"  CE epoch {ep}/3 val -> strict_H@3={vm['all']['strict_hit@3']*100:.1f}% ml_H@3={vm['all']['ml_hit@3']*100:.1f}% ml_MRR={vm['all']['ml_mrr@10']:.4f}", flush=True)
    if vm["all"]["ml_mrr@10"] > best_val_mrr:
        best_val_mrr = vm["all"]["ml_mrr@10"]
        best_ep = ep
        ce_base.save(str(best_dir))

# Evaluate best val-selected checkpoint on held-out test set!
ce_best = CrossEncoder(str(best_dir), max_length=256, device=DEVICE)
ce_ft_test = eval_ce(ce_best, test_q, test_cands)
print(f"Best CE (epoch {best_ep}, selected on val) test:", ce_ft_test["all"], flush=True)

report = {
    "device": DEVICE,
    "teacher_params_m": round(tea_params, 2),
    "student_params_m": round(stu_init_params, 2),
    "ce_train_pairs": len(ce_pairs),
    "distill_texts": len(distill_inps),
    "best_ce_epoch_on_val": best_ep,
    "teacher_12l_test_v21": teacher_test_metrics,
    "student_6l_distilled_test_v21": stu_test_metrics,
    "ce_base_test_v21": ce_base_test,
    "ce_ft_v2_test_v21": ce_ft_test,
}
out_json = Path("/kaggle/working/round2_report.json")
out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
print(f"\nSaved {out_json}", flush=True)
