"""Build cleaned, multi-label Benchmark v2.1 using findings from human manual validation (n=120) & blind eval (n=60).

Improvements over v2:
  1. Removes all exact rows marked invalid (human_label_valid == 0) in manual_validation_sample.csv
  2. Applies targeted polysemous / ASR-collision filters discovered by human review
     (e.g., 'performance matrix' -> 'matrix algebra', polarizability -> 'alpha hyperparameter',
     StatQuest outcome 'gene' -> 'gene expression', unrelated MIT OCW keyword hits)
  3. Attaches `human_validated` and `human_ts_correct` provenance tags from the 120-row audit
  4. Adds `all_relevant_lectures` (multi-label concept-level relevance) to reduce single-lecture
     false negatives (39/60 discovered in blind human grading)
  5. Adds `timing_type` ('whisper_exact' | 'youtube_exact' | 'mit_ocw_estimated')
  6. Publishes updated v2.1 metadata (no raw copyrighted transcripts) to Hugging Face Hub when --push is passed.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data" / "v2"
V2_PATH = ROOT / "eval" / "v2" / "benchmark_v2.jsonl"
MV_PATH = ROOT / "eval" / "v2" / "manual_validation_sample.csv"
OUT_DIR = ROOT / "eval" / "v2_1"
REPO_ID = "ash-myth/multilingual-ml-lecture-rag-bench"

# Polysemous / ASR-homophone rules directly traced to human validation notes
DROP_RULES: list[tuple[str, set[str] | None, str]] = [
    ("matrix algebra", {"kn_14", "kn_23", "sq_04"}, "ASR 'performance matrix' or confusion matrix collision"),
    ("alpha hyperparameter", {"kn_35", "mit_13"}, "AdaBoost stump weight / physical polarizability collision"),
    ("gene expression", {"sq_11", "sq_16", "mit_02", "mit_12"}, "Outcome variable / crystal symmetry / DNA variation collision"),
    ("energy states", {"mit_10", "mit_21", "mit_22"}, "Thermodynamics intro / scattering / vacancy energy collision"),
    ("molecular structure", {"mit_14", "mit_18"}, "Immunology / hydrogen spectroscopy collision"),
    ("chemical reaction kinetics", {"mit_21"}, "Nuclear fusion yield collision"),
    ("probability distribution", {"sq_06", "sq_13", "sq_18", "sq_22"}, "Single-event odds / log-likelihood / cutoff collision"),
    ("residuals", {"sq_25"}, "Passing mention in Ridge regression intro"),
    ("R-squared", {"mit_21"}, "Unrelated plasma physics"),
    ("Gaussian distribution", {"mit_05"}, "Gaussian integral approximation, not distribution"),
    ("vector spaces", {"mit_06", "mit_11"}, "Physical vector argument, not vector spaces"),
    ("decision tree", {"kn_24", "kn_26"}, "Assumes decision trees rather than explaining them"),
    ("missing values", {"cx_04"}, "Outlier capping reference to earlier lecture"),
    ("odds and log odds", {"sq_14"}, "Focuses on odds ratios / log odds ratios"),
]

# Concepts that are genuinely polysemous across domains — restrict multi-label expansion!
STRICT_SINGLE_LABEL_CONCEPTS = {
    "matrix algebra", "alpha hyperparameter", "gene expression", "energy states",
    "molecular structure", "vector spaces", "error analysis", "variance", "residual",
}


def timing_type_for(lids: list[str], meta_map: dict[str, dict]) -> str:
    if not lids:
        return "none"
    srcs = {meta_map.get(l, {}).get("transcript_source", "") for l in lids}
    if any("mit_ocw" in s for s in srcs):
        return "mit_ocw_estimated"
    if any("whisper" in s for s in srcs):
        return "whisper_exact"
    return "youtube_exact"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--push", action="store_true", help="Push v2.1 dataset metadata to HF Hub")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    corpus = pd.read_pickle(DATA_DIR / "corpus_v2.pkl")
    meta = json.loads((DATA_DIR / "lectures_meta.json").read_text(encoding="utf-8"))
    meta_map = {m["lecture_id"]: m for m in meta}

    # Load human validation lookup
    mv = pd.read_csv(MV_PATH)
    invalid_ids = set(mv[pd.to_numeric(mv["human_label_valid(0/1)"], errors="coerce") == 0]["id"].tolist())
    # Also exclude exact group_id for invalid rows so EN/HG/HI parallel copies are cleaned consistently!
    v2_rows = [json.loads(l) for l in V2_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    invalid_groups = {r["group_id"] for r in v2_rows if r["id"] in invalid_ids}
    human_status = {
        r["id"]: (
            int(r["human_label_valid(0/1)"]) if pd.notna(r["human_label_valid(0/1)"]) else None,
            int(r["human_ts_correct(0/1)"]) if pd.notna(r["human_ts_correct(0/1)"]) else None,
        )
        for _, r in mv.iterrows()
    }

    # Precompute concept -> lectures with >= 4 mentions for multi-label relevance
    concept_to_lids: dict[str, set[str]] = {}
    unique_concepts = {
        str(r.get("anchor_concept", "")).lower().strip()
        for r in v2_rows
        if r["type"] in ("factual", "conceptual") and r.get("anchor_concept")
    }
    for lid, sub in corpus.groupby("lecture_id"):
        blob = " ".join(sub["text"].astype(str).tolist()).lower()
        for c in unique_concepts:
            if not c or c in STRICT_SINGLE_LABEL_CONCEPTS or len(c) < 4:
                continue
            if blob.count(c) >= 4:
                concept_to_lids.setdefault(c, set()).add(lid)

    kept = []
    dropped_human = 0
    dropped_rule = 0
    drop_reasons: dict[str, int] = {}

    for r in v2_rows:
        gid = r["group_id"]
        if r["id"] in invalid_ids or gid in invalid_groups:
            dropped_human += 1
            continue

        concept = str(r.get("anchor_concept", "")).strip()
        exp_lids = set(r.get("expected_lectures", []))
        rule_hit = None
        for r_concept, bad_lids, reason in DROP_RULES:
            if concept.lower() == r_concept.lower() and (bad_lids is None or bool(exp_lids & bad_lids)):
                rule_hit = reason
                break
        if rule_hit:
            dropped_rule += 1
            drop_reasons[rule_hit] = drop_reasons.get(rule_hit, 0) + 1
            continue

        # Multi-label concept relevance: always includes expected_lectures, plus other lectures
        # teaching the same non-polysemous concept (>= 4 mentions)
        cl = concept.lower()
        if r["type"] in ("factual", "conceptual") and cl in concept_to_lids:
            all_rel = sorted(exp_lids | concept_to_lids[cl])
        else:
            all_rel = list(r.get("expected_lectures", []))

        h_info = human_status.get(r["id"])
        kept.append({
            **r,
            "all_relevant_lectures": all_rel,
            "timing_type": timing_type_for(r.get("expected_lectures", []), meta_map),
            "human_validated": h_info is not None and h_info[0] == 1,
            "human_ts_correct": h_info[1] if h_info is not None else None,
        })

    out_jsonl = OUT_DIR / "benchmark_v2_1.jsonl"
    with out_jsonl.open("w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    rdf = pd.DataFrame(kept)
    avg_rel = round(float(rdf[rdf["type"].isin(["factual", "conceptual"])]["all_relevant_lectures"].apply(len).mean()), 2)
    stats = {
        "version": "2.1.0",
        "v2_total": len(v2_rows),
        "v2_1_total": len(kept),
        "dropped_human_invalid_incl_parallel": dropped_human,
        "dropped_polysemous_rule_incl_parallel": dropped_rule,
        "avg_all_relevant_lectures_factual_conceptual": avg_rel,
        "by_lang": rdf["lang"].value_counts().to_dict(),
        "by_type": rdf["type"].value_counts().to_dict(),
        "by_split": rdf["split"].value_counts().to_dict(),
        "by_timing_type": rdf["timing_type"].value_counts().to_dict(),
        "drop_reasons": drop_reasons,
    }
    (OUT_DIR / "benchmark_v2_1_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))

    if args.push:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError("HF_TOKEN missing from .env")
        url_map = {m["lecture_id"]: m["url"] for m in meta}
        clean_rows = [
            {
                "id": r["id"],
                "group_id": r["group_id"],
                "lang": r["lang"],
                "type": r["type"],
                "split": r["split"],
                "question": r["question"],
                "expected_lectures": r["expected_lectures"],
                "all_relevant_lectures": r["all_relevant_lectures"],
                "expected_urls": [url_map.get(l, "") for l in r["expected_lectures"]],
                "expected_windows_json": json.dumps(r["expected_windows"]),
                "timing_type": r["timing_type"],
                "instructor": r["instructor"],
                "subject": r["subject"],
                "anchor_concept": r.get("anchor_concept", ""),
                "validation_status": "human_validated" if r["human_validated"] else r["validation_status"],
            }
            for r in kept
        ]
        buckets: dict[str, list[dict]] = {}
        for r in clean_rows:
            sp = "validation" if r["split"] == "val" else r["split"]
            buckets.setdefault(sp, []).append(r)
        ds_dict = DatasetDict({sp: Dataset.from_list(items) for sp, items in buckets.items()})
        api = HfApi(token=token)
        ds_dict.push_to_hub(REPO_ID, token=token, private=False, commit_message="Upgrade benchmark to v2.1 (human-audited polysemy cleanup + multi-label relevance)")

        # Upload updated README
        readme = f"""---
language:
- en
- hi
tags:
- rag
- multilingual
- hinglish
- video-retrieval
- lecture-qa
- cross-lingual
task_categories:
- question-answering
- feature-extraction
size_categories:
- 1K<n<10K
---

# Multilingual ML & STEM Lecture RAG Benchmark v2.1 (EN / Hindi / Hinglish)

Cleaned, multi-label upgrade of the 107-lecture, 5-instructor cross-lingual video-lecture retrieval benchmark (**{stats['v2_1_total']} queries** across English, Devanagari Hindi, and Romanized Hinglish).

## What Changed in v2.1 (Human Validation Audit)
Following a **120-row manual ground-truth audit** (74.2% valid raw auto-anchors; 88.2% TS accuracy among valid rows) and a **60-row blind retrieval evaluation** (73.3% human-relevant vs 11.7% strict single-lecture Hit@1, revealing 39 false negatives):
- Removed **{dropped_human}** query rows tied to human-rejected anchors (`human_label_valid = 0`, propagated across EN/HI/Hinglish parallel groups).
- Removed **{dropped_rule}** additional rows matching human-discovered polysemous/ASR-collision rules (`"performance matrix"` → `"matrix algebra"`, `"alpha"` polarizability/AdaBoost weight, StatQuest outcome `"gene"`, etc.).
- Added **`all_relevant_lectures`** (multi-label concept-level relevance, avg **{avg_rel}** lectures per factual/conceptual query) alongside strict `expected_lectures`.
- Added **`timing_type`** (`whisper_exact` | `youtube_exact` | `mit_ocw_estimated`).

## Statistics
- **Total queries:** {stats['v2_1_total']} (down from {stats['v2_total']} in v2.0)
- **By language:** `{json.dumps(stats['by_lang'])}`
- **By type:** `{json.dumps(stats['by_type'])}`
- **By split:** `{json.dumps(stats['by_split'])}`
- **By timing type:** `{json.dumps(stats['by_timing_type'])}`

## Licensing Note
Publishes **only query metadata, timestamp windows, and source URL pointers** — no copyrighted third-party transcripts or video/audio files.
"""
        api.upload_file(
            path_or_fileobj=readme.encode("utf-8"),
            path_in_repo="README.md",
            repo_id=REPO_ID,
            repo_type="dataset",
            commit_message="Update dataset card for v2.1 human audit and multi-label relevance",
        )
        print(f"Published Benchmark v2.1 -> https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
