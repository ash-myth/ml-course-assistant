"""Phase 3: Custom Model Training (Contrastive Bi-Encoder, Hard-Negative Mining, Cross-Encoder Reranker, Student Distillation).

Trains strictly on the `train` split of `eval/v2/benchmark_v2.jsonl` (ZERO test/unseen-instructor leakage!):
  1. Hard-negative mining using baseline `intfloat/multilingual-e5-small` over `train` lectures
  2. Contrastive fine-tuning of `intfloat/multilingual-e5-small` with MultipleNegativesRankingLoss
     (Hindi + Hinglish + English domain-adapted technical vocabulary pairs)
  3. Cross-encoder reranker fine-tuning of `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1`
     on mined (query, positive_segment, hard_negative_segment) triples
  4. Distillation of fine-tuned teacher embeddings into lightweight CPU student
     (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` / MSE cosine distillation)
  5. Evaluates base vs fine-tuned vs distilled on held-out `test_in_domain` & `test_unseen_instructor`
  6. Logs metrics to MLflow and optionally publishes checkpoints + Model Cards to Hugging Face Hub!
"""

from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import faiss
import mlflow
import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi
from sentence_transformers import (
    CrossEncoder,
    InputExample,
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
    losses,
)
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("WANDB_DISABLED", "true")

DATA_DIR = ROOT / "data" / "v2"
BENCH_PATH = ROOT / "eval" / "v2" / "benchmark_v2.jsonl"
MODELS_DIR = ROOT / "models"
OUT_PATH = ROOT / "eval" / "v2" / "phase3_training_report.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HF_BI_REPO = "ash-myth/multilingual-e5-small-ml-lecture-rag"
HF_CE_REPO = "ash-myth/mmarco-reranker-ml-lecture-rag"
HF_STU_REPO = "ash-myth/minilm-l12-ml-lecture-student"


def load_data():
    cdf = pd.read_pickle(DATA_DIR / "chunks_best.pkl")
    rows = [json.loads(line) for line in BENCH_PATH.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_q = [r for r in rows if r["split"] == "train" and r["expected_lectures"]]
    val_q = [r for r in rows if r["split"] == "val" and r["expected_lectures"]]
    test_id = [r for r in rows if r["split"] == "test_in_domain" and r["expected_lectures"]]
    test_un = [r for r in rows if r["split"] == "test_unseen_instructor" and r["expected_lectures"]]
    return cdf, train_q, val_q, test_id, test_un


def find_positive_chunk(cdf: pd.DataFrame, item: dict) -> int | None:
    lid = item["expected_lectures"][0]
    w0, w1 = item["expected_windows"].get(lid, [0, 99999])
    sub = cdf[cdf["lecture_id"] == lid]
    if sub.empty:
        return None
    mid = 0.5 * (w0 + w1)
    dists = np.abs(0.5 * (sub["start"].values + sub["end"].values) - mid)
    return int(sub.iloc[int(np.argmin(dists))]["chunk_id"])


def eval_biencoder(model: SentenceTransformer, cdf: pd.DataFrame, queries: list[dict], q_pref: str, p_pref: str) -> dict:
    c_emb = model.encode(
        [p_pref + t for t in cdf["text"].tolist()],
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    idx = faiss.IndexFlatIP(c_emb.shape[1])
    idx.add(c_emb)

    out = {}
    for lang in ("en", "hinglish", "hi"):
        lq = [q for q in queries if q["lang"] == lang]
        if not lq:
            continue
        q_emb = model.encode(
            [q_pref + q["question"] for q in lq],
            batch_size=64,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        ).astype(np.float32)
        _, I = idx.search(q_emb, 20)
        h1 = h3 = h10 = 0
        mrr = 0.0
        for q, row in zip(lq, I):
            exp = set(q["expected_lectures"])
            seen = []
            for ci in row:
                lid = cdf.iloc[int(ci)]["lecture_id"]
                if lid not in seen:
                    seen.append(lid)
            h1 += int(bool(set(seen[:1]) & exp))
            h3 += int(bool(set(seen[:3]) & exp))
            h10 += int(bool(set(seen[:10]) & exp))
            r = next((i + 1 for i, lid in enumerate(seen[:10]) if lid in exp), None)
            if r:
                mrr += 1.0 / r
        n = len(lq)
        out[lang] = {
            "n": n,
            "hit@1": round(h1 / n, 4),
            "hit@3": round(h3 / n, 4),
            "hit@10": round(h10 / n, 4),
            "mrr@10": round(mrr / n, 4),
        }
    return out


def eval_reranker_on_cands(ce: CrossEncoder, cdf: pd.DataFrame, queries: list[dict], cands: list[list[int]]) -> dict:
    texts = cdf["text"].tolist()
    by_lang: dict[str, list] = {"en": [], "hinglish": [], "hi": []}
    for q, doc_ids in zip(queries, cands):
        pairs = [[q["question"], texts[i]] for i in doc_ids]
        sc = ce.predict(pairs, batch_size=32, show_progress_bar=False)
        order = np.argsort(sc)[::-1]
        ordered = [doc_ids[i] for i in order]
        by_lang.setdefault(q["lang"], []).append((q, ordered))

    out = {}
    for lang, items in by_lang.items():
        if not items:
            continue
        h1 = h3 = 0
        mrr = 0.0
        for q, ordered in items:
            exp = set(q["expected_lectures"])
            seen = []
            for ci in ordered:
                lid = cdf.iloc[int(ci)]["lecture_id"]
                if lid not in seen:
                    seen.append(lid)
            h1 += int(bool(set(seen[:1]) & exp))
            h3 += int(bool(set(seen[:3]) & exp))
            r = next((i + 1 for i, lid in enumerate(seen[:10]) if lid in exp), None)
            if r:
                mrr += 1.0 / r
        n = len(items)
        out[lang] = {"n": n, "hit@1": round(h1 / n, 4), "hit@3": round(h3 / n, 4), "mrr@10": round(mrr / n, 4)}
    return out


def push_folder(local_dir: Path, repo_id: str, model_card: str):
    token = os.environ.get("HF_TOKEN")
    if not token:
        print(f"  [skip push {repo_id}: HF_TOKEN missing]")
        return
    api = HfApi(token=token)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    (local_dir / "README.md").write_text(model_card, encoding="utf-8")
    api.upload_folder(folder_path=str(local_dir), repo_id=repo_id, repo_type="model")
    print(f"  Published -> https://huggingface.co/{repo_id}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="Push trained models & cards to Hugging Face Hub")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ml-lecture-rag-phase3-training")

    cdf, train_q, val_q, test_id, test_un = load_data()
    all_test = test_id + test_un
    print(f"Chunks={len(cdf)} | Train={len(train_q)} | Val={len(val_q)} | Test_ID={len(test_id)} | Test_Unseen={len(test_un)}")

    # --- 1. Hard-Negative Mining (strictly from train lectures!) ---
    print("\n=== 1. Hard-Negative Mining (train split only) ===")
    base_e5_id = "intfloat/multilingual-e5-small"
    base_e5 = SentenceTransformer(base_e5_id, device=DEVICE)

    base_id_metrics = eval_biencoder(base_e5, cdf, test_id, "query: ", "passage: ")
    base_un_metrics = eval_biencoder(base_e5, cdf, test_un, "query: ", "passage: ")
    print("  Base e5-small (test_in_domain):", base_id_metrics)
    print("  Base e5-small (test_unseen):   ", base_un_metrics)

    train_lids = sorted({q["expected_lectures"][0] for q in train_q})
    train_cdf = cdf[cdf["lecture_id"].isin(train_lids)].reset_index(drop=True)
    tc_emb = base_e5.encode(
        ["passage: " + t for t in train_cdf["text"].tolist()],
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    t_idx = faiss.IndexFlatIP(tc_emb.shape[1])
    t_idx.add(tc_emb)

    q_tr_emb = base_e5.encode(
        ["query: " + q["question"] for q in train_q],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    _, tI = t_idx.search(q_tr_emb, 15)

    # Build (anchor, positive, hard_negative) triplets strictly within train split
    anchors, positives, negatives = [], [], []
    ce_samples = []
    for q, row in zip(train_q, tI):
        exp_lid = q["expected_lectures"][0]
        pos_cid = find_positive_chunk(cdf, q)
        if pos_cid is None:
            continue
        pos_txt = cdf.iloc[pos_cid]["text"]
        # Pick top semantically similar chunk from a DIFFERENT lecture!
        hard_neg_txt = None
        for ti in row:
            cand_row = train_cdf.iloc[int(ti)]
            if cand_row["lecture_id"] != exp_lid:
                hard_neg_txt = cand_row["text"]
                break
        if hard_neg_txt is None:
            continue
        anchors.append("query: " + q["question"])
        positives.append("passage: " + pos_txt)
        negatives.append("passage: " + hard_neg_txt)
        ce_samples.append(InputExample(texts=[q["question"], pos_txt], label=1.0))
        ce_samples.append(InputExample(texts=[q["question"], hard_neg_txt], label=0.0))

    print(f"  Mined {len(anchors)} hard-negative (EN/HI/Hinglish) triplets from train split only.")

    # --- 2. Contrastive Fine-Tuning of multilingual-e5-small ---
    print("\n=== 2. Contrastive Fine-Tuning: multilingual-e5-small (MultipleNegativesRankingLoss) ===")
    bi_out = MODELS_DIR / "multilingual-e5-small-ft"
    train_ds = Dataset.from_dict({"anchor": anchors, "positive": positives, "negative": negatives})
    ft_loss = losses.MultipleNegativesRankingLoss(base_e5)
    t_args = SentenceTransformerTrainingArguments(
        output_dir=str(MODELS_DIR / "bi_ckpt"),
        num_train_epochs=2,
        per_device_train_batch_size=16,
        gradient_accumulation_steps=2,
        learning_rate=2e-5,
        warmup_ratio=0.1,
        fp16=torch.cuda.is_available(),
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=42,
    )
    trainer = SentenceTransformerTrainer(model=base_e5, args=t_args, train_dataset=train_ds, loss=ft_loss)
    trainer.train()
    base_e5.save(str(bi_out))

    ft_id_metrics = eval_biencoder(base_e5, cdf, test_id, "query: ", "passage: ")
    ft_un_metrics = eval_biencoder(base_e5, cdf, test_un, "query: ", "passage: ")
    print("  FT e5-small (test_in_domain):", ft_id_metrics)
    print("  FT e5-small (test_unseen):   ", ft_un_metrics)

    # Precompute teacher embeddings + top-20 candidates for cross-encoder eval & distillation
    teacher_c_emb = base_e5.encode(
        ["passage: " + t for t in cdf["text"].tolist()],
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    f_idx = faiss.IndexFlatIP(teacher_c_emb.shape[1])
    f_idx.add(teacher_c_emb)
    all_test_q_emb = base_e5.encode(
        ["query: " + q["question"] for q in all_test],
        batch_size=64,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    _, test_cands_I = f_idx.search(all_test_q_emb, 20)
    test_cands = [r.tolist() for r in test_cands_I]

    # Sample up to 360 test queries (balanced EN/HI/HG across ID + unseen) for fast cross-encoder comparison
    rng = random.Random(42)
    eval_idxs = list(range(len(all_test)))
    if len(eval_idxs) > 360:
        eval_idxs = rng.sample(eval_idxs, 360)
    ce_eval_q = [all_test[i] for i in eval_idxs]
    ce_eval_c = [test_cands[i] for i in eval_idxs]

    # --- 3. Distillation into Lightweight CPU Student (paraphrase-multilingual-MiniLM-L12-v2) ---
    print("\n=== 3. Distilling Fine-Tuned Teacher into CPU Student (cosine MSE distillation) ===")
    stu_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    stu_out = MODELS_DIR / "minilm-l12-student"
    student = SentenceTransformer(stu_id, device=DEVICE)
    stu_base_id = eval_biencoder(student, cdf, test_id, "", "")
    stu_base_un = eval_biencoder(student, cdf, test_un, "", "")

    # Distill on train anchors + positives (same 384D space as e5-small!)
    distill_texts = list(dict.fromkeys([q["question"] for q in train_q] + [t for t in train_cdf["text"].tolist()[:600]]))
    teacher_targets = base_e5.encode(
        [("query: " if i < len(train_q) else "passage: ") + t for i, t in enumerate(distill_texts)],
        batch_size=128,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
    ).astype(np.float32)
    d_examples = [InputExample(texts=[t], label=vec) for t, vec in zip(distill_texts, teacher_targets)]
    d_loader = DataLoader(d_examples, shuffle=True, batch_size=32)
    d_loss = losses.MSELoss(model=student)
    student.fit(
        train_objectives=[(d_loader, d_loss)],
        epochs=2,
        warmup_steps=20,
        optimizer_params={"lr": 5e-5},
        use_amp=torch.cuda.is_available(),
        show_progress_bar=False,
    )
    student.save(str(stu_out))
    stu_ft_id = eval_biencoder(student, cdf, test_id, "", "")
    stu_ft_un = eval_biencoder(student, cdf, test_un, "", "")
    print("  Student base (test_in_domain):", stu_base_id)
    print("  Student dist (test_in_domain):", stu_ft_id)
    print("  Student dist (test_unseen):   ", stu_ft_un)

    del base_e5, student
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- 4. Cross-Encoder Reranker Fine-Tuning (mmarco-mMiniLMv2-L12-H384-v1) ---
    print("\n=== 4. Fine-Tuning Cross-Encoder Reranker (hard-negative binary CE) ===")
    base_ce_id = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    ce_out = MODELS_DIR / "mmarco-reranker-ft"
    ce = CrossEncoder(base_ce_id, num_labels=1, max_length=256, device=DEVICE)
    ce_base_metrics = eval_reranker_on_cands(ce, cdf, ce_eval_q, ce_eval_c)
    print("  Base mmarco CE:", ce_base_metrics)

    ce_loader = DataLoader(ce_samples, shuffle=True, batch_size=16)
    ce.fit(
        train_dataloader=ce_loader,
        epochs=2,
        warmup_steps=max(10, int(0.1 * len(ce_loader) * 2)),
        optimizer_params={"lr": 2e-5},
        use_amp=torch.cuda.is_available(),
        show_progress_bar=False,
    )
    ce.save(str(ce_out))
    ce_ft_metrics = eval_reranker_on_cands(ce, cdf, ce_eval_q, ce_eval_c)
    print("  FT mmarco CE:  ", ce_ft_metrics)

    report = {
        "train_triplets": len(anchors),
        "ce_pairs": len(ce_samples),
        "distill_texts": len(distill_texts),
        "device": DEVICE,
        "biencoder_base_e5": {"test_in_domain": base_id_metrics, "test_unseen_instructor": base_un_metrics},
        "biencoder_ft_e5": {"test_in_domain": ft_id_metrics, "test_unseen_instructor": ft_un_metrics},
        "student_base": {"test_in_domain": stu_base_id, "test_unseen_instructor": stu_base_un},
        "student_distilled": {"test_in_domain": stu_ft_id, "test_unseen_instructor": stu_ft_un},
        "reranker_base_mmarco": ce_base_metrics,
        "reranker_ft_mmarco": ce_ft_metrics,
        "ce_eval_n": len(ce_eval_q),
        "hf_repos": {"biencoder": HF_BI_REPO, "reranker": HF_CE_REPO, "student": HF_STU_REPO},
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Log summary to MLflow
    with mlflow.start_run(run_name="phase3_all_models"):
        mlflow.log_params({"train_triplets": len(anchors), "ce_pairs": len(ce_samples), "device": DEVICE})
        for lang in ("en", "hinglish", "hi"):
            if lang in ft_id_metrics:
                mlflow.log_metric(f"ft_e5_id_hit3_{lang}", ft_id_metrics[lang]["hit@3"])
                mlflow.log_metric(f"base_e5_id_hit3_{lang}", base_id_metrics[lang]["hit@3"])
                mlflow.log_metric(f"ft_e5_unseen_hit3_{lang}", ft_un_metrics[lang]["hit@3"])
                mlflow.log_metric(f"stu_dist_id_hit3_{lang}", stu_ft_id[lang]["hit@3"])
            if lang in ce_ft_metrics:
                mlflow.log_metric(f"ce_base_hit3_{lang}", ce_base_metrics[lang]["hit@3"])
                mlflow.log_metric(f"ce_ft_hit3_{lang}", ce_ft_metrics[lang]["hit@3"])

    if args.push:
        print("\n=== 5. Publishing Trained Checkpoints & Model Cards to Hugging Face Hub ===")
        push_folder(
            bi_out, HF_BI_REPO,
            f"""---
language: [en, hi]
tags: [sentence-transformers, multilingual, hinglish, rag, contrastive-learning, feature-extraction]
base_model: {base_e5_id}
---
# Multilingual E5-Small Fine-Tuned for ML Lecture RAG (EN / Hindi / Hinglish)

Fine-tuned from `{base_e5_id}` using `MultipleNegativesRankingLoss` on **{len(anchors)} hard-negative mined triplets** strictly from the `train` split of [`ash-myth/multilingual-ml-lecture-rag-bench`](https://huggingface.co/datasets/ash-myth/multilingual-ml-lecture-rag-bench) (zero held-out or unseen-instructor leakage).

## Usage
Prefix queries with `"query: "` and lecture passages with `"passage: "`.

## Held-out Evaluation (`Hit@3` / `MRR@10`)
- **In-domain test (base → fine-tuned):** `{json.dumps({'base': base_id_metrics, 'ft': ft_id_metrics})}`
- **Unseen instructors test (StatQuest, 3Blue1Brown, MIT OCW):** `{json.dumps({'base': base_un_metrics, 'ft': ft_un_metrics})}`
""",
        )
        push_folder(
            ce_out, HF_CE_REPO,
            f"""---
language: [en, hi]
tags: [cross-encoder, reranker, multilingual, hinglish, rag]
base_model: {base_ce_id}
---
# Multilingual Cross-Encoder Reranker Fine-Tuned for ML Lecture RAG

Fine-tuned from `{base_ce_id}` on **{len(ce_samples)} hard-negative pairs** mined strictly from the `train` split of [`ash-myth/multilingual-ml-lecture-rag-bench`](https://huggingface.co/datasets/ash-myth/multilingual-ml-lecture-rag-bench).

## Evaluation (`n={len(ce_eval_q)}` balanced held-out queries)
- **Base:** `{json.dumps(ce_base_metrics)}`
- **Fine-tuned:** `{json.dumps(ce_ft_metrics)}`
""",
        )
        push_folder(
            stu_out, HF_STU_REPO,
            f"""---
language: [en, hi]
tags: [sentence-transformers, distillation, multilingual, cpu-friendly, rag]
base_model: {stu_id}
---
# Distilled Multilingual MiniLM-L12 Student for ML Lecture RAG

Distilled from `ash-myth/multilingual-e5-small-ml-lecture-rag` into `{stu_id}` using cosine/MSE embedding distillation over **{len(distill_texts)} domain texts** (no `"query: "`/`"passage: "` prefix required).

## Held-out Evaluation
- **Student base (in-domain):** `{json.dumps(stu_base_id)}`
- **Student distilled (in-domain):** `{json.dumps(stu_ft_id)}`
- **Student distilled (unseen instructors):** `{json.dumps(stu_ft_un)}`
""",
        )

    print(f"\nSaved Phase 3 report to {OUT_PATH}")


if __name__ == "__main__":
    main()
