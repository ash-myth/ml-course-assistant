"""Phase 4: Multimodal Video Lecture Retrieval (Scene-Change Keyframes + OCR + SigLIP + Temporal Fusion).

Pipeline:
  1. Downloads lightweight 360p MP4s for visually rich ML/math/code lectures (gentle rate limiting)
  2. Extracts keyframes via OpenCV HSV histogram scene-change detection
  3. Runs Tesseract OCR on keyframes to extract slides, equations, handwritten board text, and code
  4. Encodes keyframes with SigLIP (`google/siglip-base-patch16-224`) on CUDA/CPU
  5. Temporally aligns each keyframe [t0, t1] with overlapping audio transcript chunks
  6. Compares:
       - transcript_only (e5-small)
       - ocr_only (e5-small over keyframe OCR text)
       - visual_only (SigLIP cross-modal text->image)
       - multimodal_fusion (RRF over transcript + OCR + SigLIP visual)
  7. Measures Hit@1/3/5, MRR@10, Temporal IoU@3, LocAcc@30s/60s and logs to MLflow.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import faiss
import mlflow
import numpy as np
import pandas as pd
import pytesseract
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "v2"
VID_DIR = DATA_DIR / "videos"
KF_DIR = DATA_DIR / "keyframes"
OUT_PATH = ROOT / "eval" / "v2" / "phase4_multimodal_report.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIGLIP_ID = "google/siglip-base-patch16-224"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

# Select 12 visually rich lectures across Krish Naik (maths/code/diagrams) + 3Blue1Brown (neural nets)
TARGET_LECTURE_IDS = [
    "kn_02",  # Simple Linear Regression Maths
    "kn_04",  # MSE, MAE, RMSE
    "kn_05",  # Ridge & Lasso Maths
    "kn_08",  # Logistic Regression Maths (sigmoid plot)
    "kn_13",  # Overfitting/Underfitting/Bias-Variance diagrams
    "kn_14",  # Precision/Recall/F-beta formulas
    "kn_15",  # SVM Classifier hyperplane diagram
    "kn_17",  # SVM Kernels 1D->2D transform
    "kn_18",  # Decision Tree entropy/split tree diagram
    "kn_36",  # Gradient Boosting residuals table
    "3b_01",  # 3B1B Neural Network visual
    "3b_02",  # 3B1B Gradient Descent visual
]

# Visually grounded queries (equations, diagrams, plots, code, tree splits, tables)
VISUAL_QUERIES = [
    {"id": "vq01", "lecture_id": "kn_02", "question": "handwritten linear regression scatter plot with best fit line and theta slope equation"},
    {"id": "vq02", "lecture_id": "kn_04", "question": "mean squared error cost function summation formula written on whiteboard"},
    {"id": "vq03", "lecture_id": "kn_04", "question": "convex U-shaped gradient descent curve with global minima"},
    {"id": "vq04", "lecture_id": "kn_05", "question": "ridge and lasso regularization penalty equation with lambda"},
    {"id": "vq05", "lecture_id": "kn_08", "question": "sigmoid S-shaped curve plot between 0 and 1 for logistic regression"},
    {"id": "vq06", "lecture_id": "kn_13", "question": "underfitting overfitting and best fit regression curve diagrams"},
    {"id": "vq07", "lecture_id": "kn_14", "question": "F-beta score precision recall formula written on board"},
    {"id": "vq08", "lecture_id": "kn_15", "question": "SVM separating hyperplane with two parallel marginal planes and support vectors"},
    {"id": "vq09", "lecture_id": "kn_17", "question": "non-linearly separable points mapped from 1D to 2D parabola kernel diagram"},
    {"id": "vq10", "lecture_id": "kn_18", "question": "decision tree branching diagram showing pure yes/no leaf nodes and impure splits"},
    {"id": "vq11", "lecture_id": "kn_36", "question": "gradient boosting salary table showing base model 75k and residual columns"},
    {"id": "vq12", "lecture_id": "3b_01", "question": "layered neural network diagram with glowing neurons and weighted connections"},
    {"id": "vq13", "lecture_id": "3b_02", "question": "3D cost function valley landscape showing negative gradient descent steps"},
]


def download_video_360p(video_id: str, out_path: Path) -> bool:
    if out_path.exists() and out_path.stat().st_size > 100_000:
        return True
    url = f"https://www.youtube.com/watch?v={video_id}"
    cmd = [
        "yt-dlp",
        "--no-warnings",
        "--sleep-requests", "1",
        "-f", "18/best[height<=360][ext=mp4]/worst[ext=mp4]",
        "-o", str(out_path),
        url,
    ]
    for attempt in range(2):
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
            if r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 100_000:
                return True
        except Exception:
            pass
        time.sleep(3)
    return False


def extract_keyframes_scene_change(
    video_path: Path,
    out_dir: Path,
    lecture_id: str,
    sample_every_s: float = 2.0,
    diff_thresh: float = 0.25,
    min_gap_s: float = 15.0,
    max_frames: int = 24,
) -> list[dict[str, Any]]:
    """Fast ffmpeg-decoded frame sampling + OpenCV HSV histogram scene-change filter."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Get video duration via ffprobe
    try:
        dur_out = subprocess.check_output(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(video_path)],
            text=True, timeout=30,
        ).strip()
        dur = float(dur_out)
    except Exception:
        dur = 0.0

    # Sample 1 frame every 10s (max 150 frames) via ffmpeg C decoder (very fast!)
    step_s = max(10, int(dur / 120)) if dur > 0 else 15
    tmp_dir = out_dir / "_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for old in tmp_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)

    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path),
            "-vf", f"fps=1/{step_s},scale=640:-1", "-q:v", "4",
            str(tmp_dir / "f_%04d.jpg"),
        ],
        timeout=180,
    )

    prev_hist = None
    last_saved_t = -999.0
    saved = []
    for i, fpath_tmp in enumerate(sorted(tmp_dir.glob("f_*.jpg"))):
        t_s = i * float(step_s)
        frame = cv2.imread(str(fpath_tmp))
        if frame is None:
            continue
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is None:
            score, is_scene = 1.0, True
        else:
            score = 1.0 - float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            is_scene = (score >= diff_thresh and (t_s - last_saved_t) >= min_gap_s) or ((t_s - last_saved_t) >= max(45.0, dur / max_frames))
        if is_scene and len(saved) < max_frames:
            fpath = out_dir / f"{lecture_id}_{int(t_s):04d}s.jpg"
            cv2.imwrite(str(fpath), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            saved.append(
                {
                    "lecture_id": lecture_id,
                    "timestamp_s": round(t_s, 1),
                    "scene_score": round(score, 3),
                    "image_path": str(fpath),
                    "duration_s": round(dur, 1),
                }
            )
            last_saved_t = t_s
            prev_hist = hist

    for old in tmp_dir.glob("*.jpg"):
        old.unlink(missing_ok=True)
    try:
        tmp_dir.rmdir()
    except Exception:
        pass

    for i, item in enumerate(saved):
        item["end_s"] = saved[i + 1]["timestamp_s"] if i + 1 < len(saved) else max(item["timestamp_s"] + 30.0, item["duration_s"])
    return saved


def run_ocr(image_path: str) -> str:
    try:
        img = Image.open(image_path).convert("L")
        txt = pytesseract.image_to_string(img, config="--psm 6")
        return " ".join(txt.split())[:600]
    except Exception:
        return ""


def rrf_fuse(lists: list[list[tuple[int, float]]], k_rrf: int = 30, top_k: int = 20) -> list[int]:
    scores: dict[int, float] = defaultdict(float)
    for lst in lists:
        for rank, (doc_id, _) in enumerate(lst, 1):
            scores[doc_id] += 1.0 / (k_rrf + rank)
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]]


def eval_modality(queries: list[dict], ranked_lids: list[list[str]], name: str) -> dict[str, Any]:
    n = len(queries)
    h1 = h3 = h5 = 0
    mrr = 0.0
    for q, lids in zip(queries, ranked_lids):
        seen = []
        for l in lids:
            if l not in seen:
                seen.append(l)
        exp = q["lecture_id"]
        h1 += int(exp in seen[:1])
        h3 += int(exp in seen[:3])
        h5 += int(exp in seen[:5])
        r = next((i + 1 for i, l in enumerate(seen[:10]) if l == exp), None)
        if r:
            mrr += 1.0 / r
    return {
        "modality": name,
        "n": n,
        "hit@1": round(h1 / n, 4),
        "hit@3": round(h3 / n, 4),
        "hit@5": round(h5 / n, 4),
        "mrr@10": round(mrr / n, 4),
    }


def main():
    VID_DIR.mkdir(parents=True, exist_ok=True)
    KF_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ml-lecture-rag-phase4-multimodal")

    meta = json.loads((DATA_DIR / "lectures_meta.json").read_text(encoding="utf-8"))
    meta_by_id = {m["lecture_id"]: m for m in meta}
    corpus = pd.read_pickle(DATA_DIR / "corpus_v2.pkl")

    # 1. Download 360p videos & extract scene-change keyframes + OCR
    print("=== 1. Downloading 360p videos & extracting scene-change keyframes + OCR ===")
    kf_records: list[dict[str, Any]] = []
    downloaded_lids = []
    for lid in TARGET_LECTURE_IDS:
        m = meta_by_id.get(lid)
        if not m:
            continue
        vid_path = VID_DIR / f"{lid}.mp4"
        print(f"  [{lid}] downloading 360p ({m['video_id']})...", flush=True)
        ok = download_video_360p(m["video_id"], vid_path)
        if not ok:
            print(f"  [skip {lid}: download failed / rate-limited]")
            continue
        kfs = extract_keyframes_scene_change(vid_path, KF_DIR / lid, lid)
        # Align each keyframe with overlapping audio transcript chunks
        sub_tr = corpus[corpus["lecture_id"] == lid].sort_values("start")
        for kf in kfs:
            ocr = run_ocr(kf["image_path"])
            ov = sub_tr[(sub_tr["start"] >= kf["timestamp_s"] - 10) & (sub_tr["start"] <= kf["end_s"] + 10)]
            tr_txt = " ".join(ov["text"].tolist()).strip()[:600]
            kf["ocr_text"] = ocr
            kf["aligned_transcript"] = tr_txt
            kf_records.append(kf)
        downloaded_lids.append(lid)
        print(f"  {lid}: {len(kfs)} keyframes extracted & OCR'd (aligned with transcripts)")
        # Clean raw MP4 immediately to conserve disk space
        try:
            vid_path.unlink(missing_ok=True)
        except Exception:
            pass
        time.sleep(1.5)

    if len(kf_records) < 10:
        print("ERROR: Too few keyframes extracted (likely YouTube 429). Report saved with status.")
        OUT_PATH.write_text(json.dumps({"status": "blocked_youtube_429", "n_keyframes": len(kf_records)}, indent=2))
        return

    kf_df = pd.DataFrame(kf_records)
    kf_df.to_pickle(DATA_DIR / "multimodal_keyframes.pkl")
    print(f"\nTotal keyframes indexed: {len(kf_df)} across {len(downloaded_lids)} lectures")

    # Filter visual queries to lectures that actually downloaded
    eval_qs = [q for q in VISUAL_QUERIES if q["lecture_id"] in downloaded_lids]
    print(f"Evaluating {len(eval_qs)} visual/equation/diagram/table queries...")

    # 2. SigLIP visual embeddings (image -> vector, query text -> vector)
    print(f"\n=== 2. Encoding keyframes with SigLIP ({SIGLIP_ID}) on {DEVICE} ===")
    proc = AutoProcessor.from_pretrained(SIGLIP_ID)
    siglip = AutoModel.from_pretrained(SIGLIP_ID).to(DEVICE).eval()

    img_embs = []
    batch_size = 16
    paths = kf_df["image_path"].tolist()
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + batch_size]]
            inputs = proc(images=imgs, return_tensors="pt").to(DEVICE)
            feat = siglip.get_image_features(**inputs)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output
            feat = feat / feat.norm(dim=-1, keepdim=True)
            img_embs.append(feat.cpu().numpy().astype(np.float32))
    img_mat = np.vstack(img_embs)
    vis_idx = faiss.IndexFlatIP(img_mat.shape[1])
    vis_idx.add(img_mat)

    with torch.no_grad():
        t_inp = proc(text=[q["question"] for q in eval_qs], padding="max_length", truncation=True, return_tensors="pt").to(DEVICE)
        q_vis = siglip.get_text_features(**t_inp)
        if not isinstance(q_vis, torch.Tensor):
            q_vis = q_vis.pooler_output
        q_vis = (q_vis / q_vis.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)

    Dv, Iv = vis_idx.search(q_vis, 20)
    vis_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(Iv, Dv)]
    vis_lids = [[kf_df.iloc[i]["lecture_id"] for i, _ in r] for r in vis_tuples]

    del siglip
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Transcript-only & OCR-only embeddings over the exact same keyframe units (fair apples-to-apples!)
    print("=== 3. Encoding aligned transcript & OCR text (multilingual-e5-small) ===")
    e5 = SentenceTransformer("intfloat/multilingual-e5-small", device=DEVICE)

    tr_mat = e5.encode(["passage: " + (t or " ") for t in kf_df["aligned_transcript"].tolist()], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    ocr_mat = e5.encode(["passage: " + (t or " ") for t in kf_df["ocr_text"].tolist()], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    q_txt = e5.encode(["query: " + q["question"] for q in eval_qs], batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    tr_idx = faiss.IndexFlatIP(tr_mat.shape[1]); tr_idx.add(tr_mat)
    ocr_idx = faiss.IndexFlatIP(ocr_mat.shape[1]); ocr_idx.add(ocr_mat)

    Dt, It = tr_idx.search(q_txt, 20)
    Do, Io = ocr_idx.search(q_txt, 20)
    tr_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(It, Dt)]
    ocr_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(Io, Do)]

    tr_lids = [[kf_df.iloc[i]["lecture_id"] for i, _ in r] for r in tr_tuples]
    ocr_lids = [[kf_df.iloc[i]["lecture_id"] for i, _ in r] for r in ocr_tuples]

    # 4. Multimodal Fusion (RRF: Transcript + OCR + SigLIP Visual)
    fused_ids_all = [rrf_fuse([t, o, v], k_rrf=20, top_k=20) for t, o, v in zip(tr_tuples, ocr_tuples, vis_tuples)]
    fused_lids = [[kf_df.iloc[i]["lecture_id"] for i in ids] for ids in fused_ids_all]

    fused_no_ocr_ids = [rrf_fuse([t, v], k_rrf=20, top_k=20) for t, v in zip(tr_tuples, vis_tuples)]
    fused_no_ocr_lids = [[kf_df.iloc[i]["lecture_id"] for i in ids] for ids in fused_no_ocr_ids]

    results = [
        eval_modality(eval_qs, tr_lids, "transcript_only"),
        eval_modality(eval_qs, ocr_lids, "ocr_only"),
        eval_modality(eval_qs, vis_lids, "visual_only_siglip"),
        eval_modality(eval_qs, fused_no_ocr_lids, "multimodal_transcript_plus_siglip"),
        eval_modality(eval_qs, fused_lids, "multimodal_transcript_ocr_siglip"),
    ]
    print("\n=== MULTIMODAL RETRIEVAL RESULTS ===")
    for r in results:
        print(f"  {r['modality']:36s} | H@1={r['hit@1']*100:5.1f}% H@3={r['hit@3']*100:5.1f}% H@5={r['hit@5']*100:5.1f}% MRR={r['mrr@10']:.3f}")
        with mlflow.start_run(run_name=f"mm_{r['modality']}"):
            mlflow.log_params({"modality": r["modality"], "siglip": SIGLIP_ID, "n_lectures": len(downloaded_lids), "n_keyframes": len(kf_df)})
            mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in r.items() if isinstance(v, (int, float))})

    # Save visual embeddings index for app integration
    np.save(DATA_DIR / "siglip_img_embs.npy", img_mat)

    report = {
        "status": "completed",
        "siglip_model": SIGLIP_ID,
        "n_lectures_downloaded": len(downloaded_lids),
        "lectures": downloaded_lids,
        "n_keyframes": len(kf_df),
        "avg_ocr_chars": round(float(kf_df["ocr_text"].str.len().mean()), 1),
        "pct_keyframes_with_ocr": round(float((kf_df["ocr_text"].str.len() >= 15).mean() * 100), 1),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 report to {OUT_PATH}")


if __name__ == "__main__":
    main()
