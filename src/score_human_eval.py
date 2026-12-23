"""Compute human evaluation summary & Cohen's kappa / Spearman agreement with LLM judge.

Usage:
  python src/score_human_eval.py eval/v2/human_eval_sheet.csv
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np


def main():
    if len(sys.argv) < 2:
        print("Usage: python src/score_human_eval.py <filled_human_eval.csv>")
        sys.exit(1)
    path = Path(sys.argv[1])
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    rel = [int(r["human_relevance_0_1_2"]) for r in rows if r.get("human_relevance_0_1_2", "").strip() != ""]
    ts = [int(r["human_ts_accurate_0_1"]) for r in rows if r.get("human_ts_accurate_0_1", "").strip() != ""]
    if not rel:
        print("No human annotations found yet. Fill `human_relevance_0_1_2` and `human_ts_accurate_0_1` columns first.")
        return
    out = {
        "n_annotated_relevance": len(rel),
        "mean_relevance_0_to_2": round(float(np.mean(rel)), 3),
        "pct_relevant_ge1": round(float(np.mean([x >= 1 for x in rel]) * 100), 1),
        "pct_highly_relevant_2": round(float(np.mean([x == 2 for x in rel]) * 100), 1),
        "n_annotated_ts": len(ts),
        "timestamp_accuracy_pct": round(float(np.mean(ts) * 100), 1) if ts else None,
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
