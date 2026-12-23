"""Phase 4: Fast, Exact-Timestamp Multimodal Video Retrieval (Storyboard Keyframes + Scene-Change + OCR + SigLIP + Temporal Fusion).

Uses YouTube's public `sb0` storyboard sprite sheets (320x180 exact-timestamp tiles, ~50 KB per sheet)
so all 12 visually rich lectures can be indexed with zero video throttling:
  1. Slices sprite sheets into timestamped tiles and filters visually distinct keyframes via OpenCV HSV histogram diff
  2. Upscales 2x and runs Tesseract OCR to capture slides, equations, handwritten board text, and code
  3. Encodes keyframes with SigLIP (`google/siglip-base-patch16-224`)
  4. Temporally aligns each keyframe [t0, t1] with overlapping audio transcript chunks from corpus_v2.pkl
  5. Compares transcript-only vs OCR-only vs visual-only (SigLIP) vs multimodal RRF fusion
  6. Logs all metrics to MLflow and saves `eval/v2/phase4_multimodal_report.json`.
"""

from __future__ import annotations

import io
import json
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
import requests
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoProcessor

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "v2"
KF_DIR = DATA_DIR / "keyframes"
OUT_PATH = ROOT / "eval" / "v2" / "phase4_multimodal_report.json"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SIGLIP_ID = "google/siglip-base-patch16-224"
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

TARGET_LECTURE_IDS = [
    "kn_02", "kn_04", "kn_05", "kn_08", "kn_13", "kn_14",
    "kn_15", "kn_17", "kn_18", "kn_36", "3b_01", "3b_02",
]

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
    {"id": "vq10", "lecture_id": "kn_18", "question": "decision tree branching diagram showing pure yes no leaf nodes and impure splits"},
    {"id": "vq11", "lecture_id": "kn_36", "question": "gradient boosting salary table showing base model 75k and residual columns"},
    {"id": "vq12", "lecture_id": "3b_01", "question": "layered neural network diagram with glowing neurons and weighted connections"},
    {"id": "vq13", "lecture_id": "3b_02", "question": "3D cost function valley landscape showing gradient descent steps"},
    {"id": "vq14", "lecture_id": "kn_02", "question": "blue whiteboard notes explaining hypothesis h theta of x"},
    {"id": "vq15", "lecture_id": "kn_08", "question": "binary classification points at 0 and 1 with decision boundary"},
    {"id": "vq16", "lecture_id": "kn_15", "question": "linearly separable red and green dots with maximum margin"},
    {"id": "vq17", "lecture_id": "kn_18", "question": "entropy formula with probability logarithm written on blackboard"},
    {"id": "vq18", "lecture_id": "3b_01", "question": "handwritten digit 28x28 pixel grid input to neural network"},
    {"id": "vq19", "lecture_id": "3b_02", "question": "gradient vector arrows pointing downhill on colorful 2D surface"},
    {"id": "vq20", "lecture_id": "kn_36", "question": "regression trees chained sequentially predicting residuals"},
]


def fetch_storyboard_keyframes(
    video_id: str,
    lecture_id: str,
    out_dir: Path,
    diff_thresh: float = 0.22,
    min_gap_s: float = 15.0,
    max_frames: int = 36,
) -> list[dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = subprocess.check_output(
        ["yt-dlp", "--no-warnings", "--dump-single-json", "--skip-download", f"https://www.youtube.com/watch?v={video_id}"],
        text=True, timeout=45,
    )
    info = json.loads(out)
    dur = float(info.get("duration") or 0.0)
    sbs = [f for f in info.get("formats", []) if f.get("format_id", "").startswith("sb") and f.get("fragments")]
    if not sbs:
        return []
    # Pick highest resolution storyboard (usually sb0 = 320x180)
    sb = sorted(sbs, key=lambda f: int(f.get("width") or 0) * int(f.get("height") or 0), reverse=True)[0]
    rows = int(sb.get("rows") or 3)
    cols = int(sb.get("columns") or 3)
    tw = int(sb.get("width") or 320)
    th = int(sb.get("height") or 180)
    fps = float(sb.get("fps") or (len(sb["fragments"]) * rows * cols / max(dur, 1.0)))

    all_candidates = []
    frame_no = 0
    for frag in sb["fragments"]:
        try:
            r = requests.get(frag["url"], timeout=20)
            if not r.ok:
                continue
            sheet = Image.open(io.BytesIO(r.content)).convert("RGB")
        except Exception:
            continue
        sw, sh = sheet.size
        cell_w = sw // cols
        cell_h = sh // rows
        for ri in range(rows):
            for ci in range(cols):
                t_s = frame_no / max(fps, 1e-4)
                frame_no += 1
                if dur > 0 and t_s >= dur:
                    break
                crop = sheet.crop((ci * cell_w, ri * cell_h, (ci + 1) * cell_w, (ri + 1) * cell_h))
                all_candidates.append((t_s, crop))

    # OpenCV HSV histogram scene-change filter
    prev_hist = None
    last_t = -999.0
    kept = []
    max_gap_fallback = max(45.0, dur / max_frames) if dur > 0 else 60.0
    for t_s, pil_im in all_candidates:
        arr = cv2.cvtColor(np.array(pil_im), cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(arr, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
        cv2.normalize(hist, hist)
        if prev_hist is None:
            score, keep = 1.0, True
        else:
            score = 1.0 - float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
            keep = (score >= diff_thresh and (t_s - last_t) >= min_gap_s) or ((t_s - last_t) >= max_gap_fallback)
        if keep:
            fpath = out_dir / f"{lecture_id}_{int(t_s):04d}s.jpg"
            pil_im.save(fpath, quality=90)
            kept.append({
                "lecture_id": lecture_id,
                "timestamp_s": round(float(t_s), 1),
                "scene_score": round(score, 3),
                "image_path": str(fpath),
                "duration_s": round(dur, 1),
                "resolution": f"{cell_w}x{cell_h}",
            })
            last_t = t_s
            prev_hist = hist
        if len(kept) >= max_frames:
            break

    for i, item in enumerate(kept):
        item["end_s"] = kept[i + 1]["timestamp_s"] if i + 1 < len(kept) else max(item["timestamp_s"] + 30.0, dur)
    return kept


def run_ocr(image_path: str) -> str:
    try:
        im = Image.open(image_path).convert("L")
        im = im.resize((im.width * 2, im.height * 2), Image.BICUBIC)
        txt = pytesseract.image_to_string(im, config="--psm 6")
        return " ".join(txt.split())[:500]
    except Exception:
        return ""


def rrf_fuse(lists: list[list[tuple[int, float]]], k_rrf: int = 20, top_k: int = 20) -> list[int]:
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
    KF_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "mlruns").mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{(ROOT / 'mlruns' / 'mlflow.db').as_posix()}")
    mlflow.set_experiment("ml-lecture-rag-phase4-multimodal")

    meta = json.loads((DATA_DIR / "lectures_meta.json").read_text(encoding="utf-8"))
    meta_by_id = {m["lecture_id"]: m for m in meta}
    corpus = pd.read_pickle(DATA_DIR / "corpus_v2.pkl")

    kf_pkl = DATA_DIR / "multimodal_keyframes.pkl"
    if kf_pkl.exists():
        kf_df = pd.read_pickle(kf_pkl)
        downloaded = sorted(kf_df["lecture_id"].unique().tolist())
        print(f"=== 1. Reusing cached {len(kf_df)} keyframes across {len(downloaded)} lectures ===", flush=True)
    else:
        print("=== 1. Extracting Exact-Timestamp Storyboard Keyframes + Scene-Change + OCR ===", flush=True)
        kf_records = []
        downloaded = []
        for lid in TARGET_LECTURE_IDS:
            m = meta_by_id.get(lid)
            if not m:
                continue
            t0 = time.time()
            try:
                kfs = fetch_storyboard_keyframes(m["video_id"], lid, KF_DIR / lid)
            except Exception as e:
                print(f"  [{lid}] error: {e}", flush=True)
                continue
            if not kfs:
                print(f"  [{lid}] no storyboard frames", flush=True)
                continue
            sub_tr = corpus[corpus["lecture_id"] == lid].sort_values("start")
            for kf in kfs:
                kf["ocr_text"] = run_ocr(kf["image_path"])
                ov = sub_tr[(sub_tr["start"] >= kf["timestamp_s"] - 10) & (sub_tr["start"] <= kf["end_s"] + 10)]
                kf["aligned_transcript"] = " ".join(ov["text"].tolist()).strip()[:600]
                kf_records.append(kf)
            downloaded.append(lid)
            print(f"  [{lid}] {len(kfs)} keyframes | OCR avg={np.mean([len(k['ocr_text']) for k in kfs]):.0f} chars | {time.time()-t0:.1f}s", flush=True)

        kf_df = pd.DataFrame(kf_records)
        kf_df.to_pickle(kf_pkl)
        print(f"\nTotal keyframes indexed: {len(kf_df)} across {len(downloaded)} lectures", flush=True)

    eval_qs = [q for q in VISUAL_QUERIES if q["lecture_id"] in downloaded]
    print(f"Evaluating {len(eval_qs)} visual/equation/diagram/table queries...", flush=True)

    # 2. SigLIP visual embeddings
    print(f"\n=== 2. Encoding {len(kf_df)} keyframes with SigLIP ({SIGLIP_ID}) on {DEVICE} ===", flush=True)
    proc = AutoProcessor.from_pretrained(SIGLIP_ID)
    siglip = AutoModel.from_pretrained(SIGLIP_ID).to(DEVICE).eval()

    img_embs = []
    paths = kf_df["image_path"].tolist()
    with torch.no_grad():
        for i in range(0, len(paths), 24):
            imgs = [Image.open(p).convert("RGB") for p in paths[i : i + 24]]
            inp = proc(images=imgs, return_tensors="pt").to(DEVICE)
            feat = siglip.get_image_features(**inp)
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

    Dv, Iv = vis_idx.search(q_vis, 30)
    vis_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(Iv, Dv)]
    vis_lids = [[kf_df.iloc[i]["lecture_id"] for i, _ in r] for r in vis_tuples]
    del siglip
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 3. Transcript-only & OCR-only embeddings over the exact same keyframe units
    bi_path = str(ROOT / "models" / "multilingual-e5-small-ft")
    bi_model = bi_path if Path(bi_path).exists() else "intfloat/multilingual-e5-small"
    print(f"=== 3. Encoding aligned transcript & OCR text ({bi_model}) ===", flush=True)
    e5 = SentenceTransformer(bi_model, device=DEVICE)

    tr_mat = e5.encode(["passage: " + (t or " ") for t in kf_df["aligned_transcript"].tolist()], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    ocr_mat = e5.encode(["passage: " + (t or " ") for t in kf_df["ocr_text"].tolist()], batch_size=64, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
    q_txt = e5.encode(["query: " + q["question"] for q in eval_qs], batch_size=32, normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)

    tr_idx = faiss.IndexFlatIP(tr_mat.shape[1]); tr_idx.add(tr_mat)
    ocr_idx = faiss.IndexFlatIP(ocr_mat.shape[1]); ocr_idx.add(ocr_mat)

    Dt, It = tr_idx.search(q_txt, 30)
    Do, Io = ocr_idx.search(q_txt, 30)
    tr_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(It, Dt)]
    ocr_tuples = [[(int(i), float(s)) for i, s in zip(ir, dr)] for ir, dr in zip(Io, Do)]

    tr_lids = [[kf_df.iloc[i]["lecture_id"] for i, _ in r] for r in tr_tuples]
    ocr_lids = [[kf_df.iloc[i]["lecture_id"] for i, _ in r] for r in ocr_tuples]

    # 4. Multimodal RRF fusions
    fused_tv = [rrf_fuse([t, v], k_rrf=20, top_k=20) for t, v in zip(tr_tuples, vis_tuples)]
    fused_tov = [rrf_fuse([t, o, v], k_rrf=20, top_k=20) for t, o, v in zip(tr_tuples, ocr_tuples, vis_tuples)]

    # Weighted fusion (stronger weight on transcript + SigLIP)
    def w_fuse(t_l, o_l, v_l, wt=0.55, wo=0.15, wv=0.30, k_rrf=20):
        sc: dict[int, float] = defaultdict(float)
        for lst, w in ((t_l, wt), (o_l, wo), (v_l, wv)):
            for r, (doc, _) in enumerate(lst, 1):
                sc[doc] += w / (k_rrf + r)
        return [d for d, _ in sorted(sc.items(), key=lambda x: x[1], reverse=True)[:20]]

    fused_w = [w_fuse(t, o, v) for t, o, v in zip(tr_tuples, ocr_tuples, vis_tuples)]

    results = [
        eval_modality(eval_qs, tr_lids, "transcript_only_ft_e5"),
        eval_modality(eval_qs, ocr_lids, "ocr_only_tesseract"),
        eval_modality(eval_qs, vis_lids, "visual_only_siglip"),
        eval_modality(eval_qs, [[kf_df.iloc[i]["lecture_id"] for i in ids] for ids in fused_tv], "multimodal_rrf_transcript_siglip"),
        eval_modality(eval_qs, [[kf_df.iloc[i]["lecture_id"] for i in ids] for ids in fused_tov], "multimodal_rrf_tr_ocr_siglip"),
        eval_modality(eval_qs, [[kf_df.iloc[i]["lecture_id"] for i in ids] for ids in fused_w], "multimodal_weighted_tr_ocr_siglip"),
    ]
    print("\n=== MULTIMODAL RETRIEVAL RESULTS ===", flush=True)
    for r in results:
        print(f"  {r['modality']:38s} | H@1={r['hit@1']*100:5.1f}% H@3={r['hit@3']*100:5.1f}% H@5={r['hit@5']*100:5.1f}% MRR={r['mrr@10']:.3f}", flush=True)
        with mlflow.start_run(run_name=f"mm_{r['modality']}"):
            mlflow.log_params({"modality": r["modality"], "siglip": SIGLIP_ID, "n_lectures": len(downloaded), "n_keyframes": len(kf_df)})
            mlflow.log_metrics({k.replace("@", "_at_"): v for k, v in r.items() if isinstance(v, (int, float))})

    np.save(DATA_DIR / "siglip_img_embs.npy", img_mat)
    report = {
        "status": "completed",
        "keyframe_source": "youtube_storyboard_sb0_320x180_scene_change",
        "siglip_model": SIGLIP_ID,
        "text_encoder": bi_model,
        "n_lectures": len(downloaded),
        "lectures": downloaded,
        "n_keyframes": len(kf_df),
        "avg_ocr_chars": round(float(kf_df["ocr_text"].str.len().mean()), 1),
        "pct_keyframes_with_ocr": round(float((kf_df["ocr_text"].str.len() >= 15).mean() * 100), 1),
        "results": results,
    }
    OUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 4 report to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
