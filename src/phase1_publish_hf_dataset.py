"""Phase 1C: Publish benchmark metadata (NO copyrighted transcripts) to Hugging Face Hub.

Creates/updates `ash-myth/multilingual-ml-lecture-rag-bench` with:
  - train / validation / test_in_domain / test_unseen_instructor splits
  - Query metadata only (question, lang, type, expected_lectures, expected_urls, expected_windows)
  - Full Dataset Card documenting provenance, licensing note, and honest validation status.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from datasets import Dataset, DatasetDict
from dotenv import load_dotenv
from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

REPO_ID = "ash-myth/multilingual-ml-lecture-rag-bench"


def main():
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("HF_TOKEN missing from .env")

    meta = json.loads((ROOT / "data" / "v2" / "lectures_meta.json").read_text(encoding="utf-8"))
    url_map = {m["lecture_id"]: m["url"] for m in meta}

    rows = [
        json.loads(line)
        for line in (ROOT / "eval" / "v2" / "benchmark_v2.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Strip raw transcript reference_snippet to respect third-party copyright!
    clean_rows = []
    for r in rows:
        clean_rows.append(
            {
                "id": r["id"],
                "group_id": r["group_id"],
                "lang": r["lang"],
                "type": r["type"],
                "split": r["split"],
                "question": r["question"],
                "expected_lectures": r["expected_lectures"],
                "expected_urls": [url_map.get(lid, "") for lid in r["expected_lectures"]],
                "expected_windows_json": json.dumps(r["expected_windows"]),
                "instructor": r["instructor"],
                "subject": r["subject"],
                "anchor_concept": r.get("anchor_concept", ""),
                "validation_status": r["validation_status"],
            }
        )

    split_buckets: dict[str, list[dict]] = {}
    for r in clean_rows:
        sp = "validation" if r["split"] == "val" else r["split"]
        split_buckets.setdefault(sp, []).append(r)

    ds_dict = DatasetDict({sp: Dataset.from_list(items) for sp, items in split_buckets.items()})
    stats = json.loads((ROOT / "eval" / "v2" / "benchmark_v2_stats.json").read_text(encoding="utf-8"))

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", exist_ok=True, private=False)
    ds_dict.push_to_hub(REPO_ID, token=token, private=False)

    # Also upload lecture manifest (IDs, titles, URLs, instructors, durations — no raw transcripts)
    manifest_path = ROOT / "eval" / "v2" / "lectures_manifest.json"
    manifest_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    api.upload_file(
        path_or_fileobj=str(manifest_path),
        path_in_repo="lectures_manifest.json",
        repo_id=REPO_ID,
        repo_type="dataset",
    )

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

# Multilingual ML & STEM Lecture RAG Benchmark (EN / Hindi / Hinglish)

A **107-lecture, 5-instructor** cross-lingual video-lecture retrieval benchmark with **{stats['total_queries']} queries** spanning **English, Hindi (Devanagari), and Hinglish (Romanized code-switching)**.

## Licensing & Copyright Note
This repository intentionally publishes **only query annotations, timestamp windows, and source pointers (YouTube URLs / MIT OCW references)**. It does **not** redistribute copyrighted lecture transcripts or audio/video files.

## Corpus Coverage (`lectures_manifest.json`)
- **Krish Naik** (38 Hindi ML lectures, ~12.71 hrs)
- **MIT OCW** (30 English Numerical Methods / Modeling / STEM lectures, ~8.64 hrs) — *held-out unseen instructor*
- **StatQuest with Josh Starmer** (25 English ML & Statistics lectures, ~5.49 hrs) — *held-out unseen instructor*
- **3Blue1Brown** (10 English Deep Learning / Neural Network lectures, ~3.59 hrs) — *held-out unseen instructor*
- **CampusX** (4 Hindi/Hinglish ML lectures, ~1.45 hrs)

## Statistics
- **Total queries:** {stats['total_queries']}
- **By language:** `{json.dumps(stats['by_lang'])}`
- **By query type:** `{json.dumps(stats['by_type'])}`
- **By split:** `{json.dumps(stats['by_split'])}`
- **Verified zero-hit uncovered ML topics:** {stats['verified_zero_hit_uncovered_topics']}

## Honest Provenance & Validation Status
Queries are tagged with `validation_status`:
- `auto_anchored_pending_human_review`: constructed from verified high-density transcript windows across the lectures; a stratified 120-item blind review sheet is provided in the companion GitHub repo (`eval/v2/manual_validation_sample.csv`).
- `zero_hit_verified`: verified to have 0 matching chunks across all 34,228 segments.
- `manual_off_topic`: hand-written non-ML out-of-scope queries.

## Intended Use
Benchmarking multilingual dense retrievers, hybrid BM25+RRF pipelines, cross-encoder rerankers, query translation, temporal timestamp localisation, abstention/refusal gates, and unseen-instructor generalisation.
"""
    api.upload_file(
        path_or_fileobj=readme.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=REPO_ID,
        repo_type="dataset",
    )
    print(f"Published dataset to https://huggingface.co/datasets/{REPO_ID}")


if __name__ == "__main__":
    main()
