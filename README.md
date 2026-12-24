---
title: Multilingual ML Lecture RAG
emoji: 🤖
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# Multilingual ML & STEM Lecture Assistant

A cross-lingual RAG system indexing **107 ML & STEM lectures across 5 instructors** (`7,646` `hier20_90` hierarchical chunks with 90s `parent_text`, built from `34,228` segments: Krish Naik 38, MIT OCW 30, StatQuest 25, 3Blue1Brown 10, CampusX 4). Ask questions in **English, Hinglish, or Devanagari Hindi** and get grounded answers with verified inline video and timestamp citations.

- **Live Space backing store:** All 107 lectures (`chunks_hier20_90.pkl` + `faiss_hier20_90.index`) are loaded at startup from a **private Hugging Face Dataset** via `CORPUS_DATASET_REPO`, `CORPUS_CHUNKS_FILE`, `CORPUS_INDEX_FILE`, and `HF_TOKEN`, keeping raw third-party transcripts off public GitHub.
- **Public GitHub CI baseline:** Retains the original 38-lecture Krish Naik `chunks.pkl` + `faiss.index` so automated `eval/eval.py` checks run cleanly in GitHub Actions.

**Frontend:** [ash-myth.github.io/ml-course-assistant](https://ash-myth.github.io/ml-course-assistant)  
**API:** [ash-myth-rag-project.hf.space](https://ash-myth-rag-project.hf.space)

---

## Architecture

```
Multi-Source Lectures (Audio + Captions + MIT OCW)
      │
      ▼
hier20_90 Chunks        ← 7,646 chunks (avg 272 chars) + 90s parent_text across 107 lectures
      │                    (4.5× smaller & faster than raw 34,228 Whisper lines; avoids HI drop)
      ▼
ft-e5-small-ours        ← ash-myth/multilingual-e5-small-ml-lecture-rag (384D)
      │
      ▼
FAISS + Script-Gated    ← BM25 RRF for Latin (EN/Hinglish); pure dense for Devanagari
      │                    (+ multi-instructor / lecture_ids / language filters)
      ▼
Windowed CrossEncoder   ← mmarco-mMiniLMv2-L12-H384-v1 (-10/+35s, 45s dedup, rel-gate div)
      │
      ▼
Parent Context          ← pre-segmented 90s parent_text (+ timestamped YouTube URL)
      │
      ▼
Groq (gpt-oss-20b)      ← grounded answer + verbatim [Video X | MMmSSs] check
      │
      ▼
FastAPI + LangSmith     ← REST API with tracing, /corpus, /lectures, and /metrics
```

---

## What Makes This Different

**Cross-lingual retrieval** — source content is Hindi audio. Whisper translates during transcription so retrieval and generation happen entirely in English without losing the original lecture content.

**Retrieve-then-rerank** — FAISS retrieves 20 candidates, a cross-encoder reranks to 3. This two-stage approach is standard in production RAG systems and significantly improves precision over naive top-k retrieval.

**Timestamp-aware chunking** — every chunk carries its video number and timestamp. Retrieved context expands ±30 seconds around each hit before being passed to the LLM, giving it a coherent paragraph instead of isolated sentence fragments.

**MLOps instrumentation** — every pipeline run is traced in LangSmith with per-stage latency (retrieve, rerank, LLM). A `/metrics` endpoint exposes p50/p95 latency stats across all requests.

---

## Evaluation

Evaluated with both the lightweight CI regression check (`eval/eval.py`, 20 English queries in `eval/questions.json`, `k=20` → Hit@3 **80%**, 16/20) and an expanded **38-video multilingual & end-to-end benchmark** (`eval/benchmark.json`, `eval/run_benchmark.py`, 114 parallel EN/Hinglish/Hindi queries + 16 unanswerable/off-topic queries; results saved in `eval/results/latest_report.json`).

> **Provenance note:** Queries in `eval/benchmark.json` were curated against verified transcript windows in `chunks.pkl` (pending independent human native-speaker review of Hindi/Hinglish phrasing). All 10 uncovered-ML queries were verified to have **0 matching chunks** in the corpus.

### Retrieval & Reranking Ablation (English, n=38 videos)

| Experiment | Hit@1 | Hit@3 | MRR@3 | MRR@10 | Window Hit@3 (±30s) |
|---|---:|---:|---:|---:|---:|
| Dense retrieval (`all-MiniLM-L6-v2`, `k=10`) | 52.6% (20/38) | 76.3% (29/38) | 0.640 | 0.672 | 50.0% (19/38) |
| Dense (`k=10`) + Rerank (no penalty) | 55.3% (21/38) | 81.6% (31/38) | 0.667 | 0.691 | 60.5% (23/38) |
| Dense (`k=10`) + Rerank (prod w/ penalty) | 57.9% (22/38) | **81.6% (31/38)** | 0.680 | 0.703 | **60.5% (23/38)** |
| Dense (`k=20`) + Rerank (w/ penalty, CI `eval.py` setting) | 60.5% (23/38) | 78.9% (30/38) | 0.684 | 0.712 | 57.9% (22/38) |

### Cross-Lingual & Code-Switching Performance (n=38, `k=10` + Rerank)

Because `all-MiniLM-L6-v2` and `ms-marco-MiniLM-L-6-v2` are English-only models indexing Whisper-translated English text, raw Devanagari Hindi queries fail catastrophically. Adding a query-translation step to English (`qwen/qwen3.8-27b`, cached in `eval/results/translations_cache.json`) closes the gap completely:

| Query Language | Pipeline | Hit@1 | Hit@3 | MRR@3 | Window Hit@3 (±30s) |
|---|---|---:|---:|---:|---:|
| **English** | Raw → Dense + Rerank | 57.9% | 81.6% | 0.680 | 60.5% |
| **Hinglish** (Romanized) | Raw → Dense + Rerank | 50.0% | 68.4% | 0.579 | 50.0% |
| **Hinglish** (Romanized) | Translated → Dense + Rerank (w/ pen.) | 65.8% | 78.9% | 0.711 | 57.9% |
| **Hinglish** (Romanized) | Translated → Dense + Rerank (no pen.) | 63.2% | **81.6%** | 0.706 | 57.9% |
| **Hindi** (Devanagari) | Raw → Dense + Rerank | 5.3% | 5.3% | 0.053 | 0.0% |
| **Hindi** (Devanagari) | Translated → Dense + Rerank (w/ pen.) | 65.8% | 81.6% | 0.724 | 57.9% |
| **Hindi** (Devanagari) | Translated → Dense + Rerank (no pen.) | **65.8%** | **84.2%** | **0.732** | 57.9% |

### Generated Answers, Timestamp Citations & Unanswerable Handling

End-to-end evaluation (`answer=openai/gpt-oss-120b`, independent cross-model judge=`qwen/qwen3.8-27b` to avoid self-judging bias, `k=10`). Note: `openai/gpt-oss-20b` hit Groq's 100 RPD quota mid-run, so end-to-end generation was evaluated with `openai/gpt-oss-120b` using the exact production `answer()` prompt and `max_tokens=512`.

| Dimension | Metric | Score | Notes |
|---|---|---:|---|
| **Faithfulness** | Mean (1–5) / Pass ≥ 4 | **4.03 / 5** (80.6%, n=31) | Scored against retrieved context |
| **Correctness** | Mean (1–5) / Pass ≥ 4 | **4.00 / 5** (70.0%, n=30) | Scored vs. transcript reference points (`v04` judge returned text) |
| **Empty outputs** | Returned `""` | 3/38 (7.9%) | `max_tokens=512` exhausted by reasoning tokens (`v02`, `v06`, `v37`) |
| **Timestamp grounding** | Emitted citations verbatim in context | **50/50 (100.0%)** | Zero hallucinated timestamps |
| **Citation presence** | Answered items with ≥1 parsed citation | 26/31 (83.9%) | Unicode-normalized parser |
| **Ground-truth video cited** | All 38 / Answered 31 | 57.9% / 71.0% | `expected_video` cited in answer |
| **Ground-truth window cited** | All 38 / Answered 31 (±30s) | 47.4% / 58.1% | Cited timestamp falls in lecture window |
| **Unanswerable refusal** | Exact-prefix refusal (n=16) | **16/16 (100.0%)** | 10/10 uncovered ML + 6/6 off-topic; 16/16 sources stripped |
| **False refusal rate** | Answerable items refused (n=38) | 4/38 (10.5%) | All 4 (`v09`, `v11`, `v12`, `v22`) followed retrieval misses |

Run locally:

```bash
python eval/eval.py                                          # Legacy 20-query CI check
python eval/run_benchmark.py                                 # Retrieval + raw multilingual (no API calls)
python eval/run_benchmark.py --with-translate --with-llm     # Full benchmark (requires GROQ_API_KEY)
```

### Live Production Upgrade (Before → After, `n=38` native queries, ZERO translation LLM)

| Query Language | Old Prod (`all-MiniLM` + `ms-marco`) | **New Prod (`ft-e5-small` + script-gated BM25 RRF + `mmarco-mMiniLMv2`)** | Gain |
|---|---:|---:|---:|
| **English** | 81.6% Hit@3 | **84.2% Hit@3** (MRR@3 0.605) | **+2.6 pts** |
| **Hinglish** (Romanized) | 68.4% Hit@3 | **86.8% Hit@3** (MRR@3 0.662) | **+18.4 pts** |
| **Hindi** (Devanagari) | 5.3% Hit@3 | **78.9% Hit@3** (Hit@1 **57.9%**, MRR@3 **0.671**) | **+73.6 pts (15×)** |

### Known Findings & Next Improvements
- **CI alignment:** `eval/eval.py` still runs `k=20` on 20 legacy queries, whereas production defaults to `k=10`.
- **Script-gated BM25:** Adding BM25 RRF uniformly across scripts hurt overall multilingual Hit@3 (`-7.9 pts`, `p=3.3e-7`), proving BM25 should be gated to Latin/English/Hinglish queries only.

---

## Multi-Instructor Research Upgrade (Phases 1–7)

Full reproducible scripts live under [`src/`](src/), machine-readable reports under [`eval/v2/`](eval/v2/), and MLflow tracking under `mlruns/mlflow.db`.

### Published Hugging Face Artifacts
- **Dataset (107 lectures, 5 instructors, 1,131 EN/Hinglish/HI queries, URL pointers only):** [`ash-myth/multilingual-ml-lecture-rag-bench`](https://huggingface.co/datasets/ash-myth/multilingual-ml-lecture-rag-bench)
- **Fine-tuned bi-encoder (`118M`, best dense):** [`ash-myth/multilingual-e5-small-ml-lecture-rag`](https://huggingface.co/ash-myth/multilingual-e5-small-ml-lecture-rag)
- **Round 2 6-layer distilled student (`107M`, 1.91× faster, beats base 12L!):** [`ash-myth/e5-small-6l-ml-lecture-student`](https://huggingface.co/ash-myth/e5-small-6l-ml-lecture-student)
- **Fine-tuned reranker (published, honest negative result vs base):** [`ash-myth/mmarco-reranker-ml-lecture-rag`](https://huggingface.co/ash-myth/mmarco-reranker-ml-lecture-rag)
- **Phase 3 cross-space student (superseded by Round 2 6L student above):** [`ash-myth/minilm-l12-ml-lecture-student`](https://huggingface.co/ash-myth/minilm-l12-ml-lecture-student)

### Phase 2–3 + Kaggle T4 Flagship Leaderboard (`n=227`/lang, 107 lectures, `hier20_90` chunks)

| Model | Params | Enc Time | EN H@3 / MRR / NDCG | Hinglish H@3 / MRR / NDCG | Hindi H@3 / MRR / NDCG | Unseen Instr. H@3 (EN / HG / HI) |
|---|---:|---:|---:|---:|---:|---:|
| `BAAI/bge-m3` (zero-shot, Kaggle T4) | 568M | 57.0s | 50.7% / 0.421 / 0.476 | 40.5% / 0.346 / 0.407 | 39.2% / 0.310 / 0.368 | 47.4% / 37.0% / 36.5% |
| `intfloat/multilingual-e5-large` (Kaggle T4) | 560M | 44.5s | 47.1% / 0.407 / 0.466 | 42.7% / 0.330 / 0.386 | 33.0% / 0.266 / 0.321 | 44.8% / 37.5% / 28.1% |
| **`ft-e5-small-ours` (dense, trained 66s)** | **118M** | **17.5s** | **52.0%** / 0.419 / **0.481** | **51.1% / 0.411 / 0.480** | 37.0% / **0.314 / 0.377** | **48.4% / 46.4%** / 32.3% |
| `bge-m3 + bge-reranker-v2-m3` | 1.1B+ | — | 51.5% / 0.397 / 0.462 | 48.9% / 0.381 / 0.438 | 40.5% / 0.324 / 0.375 | 48.4% / 45.3% / 38.5% |
| **`ft-e5-small-ours + bge-reranker-v2-m3`** | ~686M | — | **52.0%** / 0.402 / 0.470 | **52.4% / 0.417 / 0.479** | **44.9% / 0.353 / 0.411** | **50.0% / 48.4% / 40.6%** |

### Phase 4 — Multimodal Retrieval (303 scene-change keyframes, 12 lectures, 20 visual queries)
| Modality | Hit@1 | Hit@3 | Hit@5 | MRR@10 |
|---|---:|---:|---:|---:|
| `ocr_only_tesseract` | 25.0% | 40.0% | 50.0% | 0.380 |
| `visual_only_siglip` (`siglip-base-patch16-224`) | 25.0% | 60.0% | 85.0% | 0.474 |
| `transcript_only_ft_e5` | 65.0% | 100.0% | 100.0% | 0.800 |
| **`multimodal_weighted_tr_ocr_siglip` (0.55/0.15/0.30)** | **75.0%** | **100.0%** | **100.0%** | **0.867** |

### Phase 5 — Generation Fixes (`eval/v2/phase5_generation_report.json`, `n=29`)
- **Empty responses:** **0/29 (0.0%)** (fixed from 3/38 = 7.9% via `max_tokens=1200` + retry + extractive fallback)
- **False refusals:** **0/20 (0.0%)** (down from 4/38 = 10.5%)
- **Unanswerable refusal:** **9/9 (100.0%)** (5/5 uncovered ML + 4/4 off-topic)
- **Inline citation precision:** **62/62 (100.0%)** verbatim grounded across EN, Hinglish, Hindi & multi-hop answers
- Also added `POST /ingest` to `app.py` for incremental YouTube lecture ingestion into FAISS.

### Phase 6 — Rigorous Statistical Evaluation (`n=681` held-out queries, 95% bootstrap CI)
- `S0` baseline (`all-MiniLM-L6-v2`): **28.5%** H@3 `[25.2, 31.9]` | MRR **0.239**
- `S1` base `multilingual-e5-small`: **35.2%** H@3 `[31.7, 38.8]` | MRR **0.291** (McNemar `p=1.4e-4`)
- **`S2` fine-tuned `e5-small` (ours):** **46.8%** H@3 `[43.2, 50.4]` | MRR **0.382** (**+11.6 pts vs S1**, McNemar **`p=7.46e-13`**, Wilcoxon **`p=8.90e-16`**)
- `S3` `ft-e5 + BM25 RRF` (all scripts): **38.9%** H@3 (`-7.9 pts`, `p=3.3e-7`)
- `S4` `S3 + mmarco-mMiniLMv2`: **45.4%** H@3 (**+16.9 pts vs S0**, `p=5.4e-16`)
- **S4 human evaluation (completed, `n=60` blind top-1 + `n=120` GT validation, [human_eval_report.json](eval/v2/human_eval_report.json)):**
  - **Blind retrieval relevance (`n=60`):** **73.3% (44/60)** relevant (`≥1`), **40.0%** highly relevant (`2`), mean **`1.133/2`**, **51.7%** timestamp accuracy (`EN` 80.8% / `Hinglish` 85.7% / `HI` 55.0%). Automated single-lecture Hit@1 was only **11.7%** on those rows (**39 false negatives**, `κ=-0.007`), proving exact-lecture ID matching is a strict lower bound on overlapping multi-instructor courses.
  - **Ground-truth validation (`n=120`):** **74.2% (89/120)** valid overall (**100%** unanswerable, **93.3%** `test_in_domain`, **100%** `3Blue1Brown`, **85.4%** `Krish Naik`, **65.5%** `StatQuest`, **50.0%** `MIT OCW`); timestamp window accuracy **64.7%** overall (**88.2%** among valid labels). Main error sources: polysemous keywords (`matrix`, `alpha`, `energy states`, `gene expression`) and Whisper ASR homophones (`"performance matrix"`).
- **Cleaned Benchmark v2.1 (`1,035` queries, published to HF Hub, [v2_1_eval_report.json](eval/v2_1/v2_1_eval_report.json)):**
  - Dropped **96 noisy rows** (`93` human-rejected incl. parallel copies + `3` polysemous rule catches), added multi-label `all_relevant_lectures` (avg **3.5** lectures/query) and `timing_type`.
  - **`n=603` held-out (`all` / EN / Hinglish / HI):**
    - `S0` `all-MiniLM-L6-v2`: Strict H@3 **30.3%** | Multi-label H@3 **42.3%** (`72.1%` / `39.8%` / `14.9%`)
    - `S1` `base multilingual-e5-small`: Strict H@3 **37.5%** | Multi-label H@3 **58.7%** (`77.1%` / `56.7%` / `42.3%`)
    - **`S2` `ft-e5-small-ours`:** Strict H@3 **50.6%** (**+20.3 pts vs S0**) | Multi-label H@3 **70.5%** (**`77.6%` / `72.1%` / `61.7%`**, closely matching the **73.3%** blind human relevance score!)
- **Kaggle T4 Round 2 ([round2_report.json](eval/v2_1/round2_v2_out/round2_report.json), `n=603` held-out v2.1):**
  - **6-layer distilled student (`e5-small-6l`, pruned `[0,2,4,6,8,10]`, `1.91×` faster `13.0s → 6.8s`):** Strict H@3 **45.3%** | Multi-label H@3 **63.9%** / MRR **0.533** (`75.1%` EN / `70.2%` Hinglish / `46.3%` HI) — **retains 90.6% of 12L teacher and beats base 12L `e5-small` by +5.2 pts** (fixing Phase 3's cross-space collapse!).
  - **Scaled CE reranker (`2,079` hard-negative pairs, val checkpoint selection):** epoch 0 (base `mmarco-mMiniLMv2`) won val (`ml_MRR 0.7669 → 0.7012 → 0.6140 → 0.6115`), keeping base CE at **71.3% ML H@3 / 0.634 MRR** on test v2.1 (`75.6%` EN / `73.1%` Hinglish / `65.2%` HI).

### Phase 7 — ONNX Runtime Optimization (`ft-e5-small-ours`)
| Runtime | Size | p50 | p95 | Batch-32 QPS | Cosine vs PT FP32 |
|---|---:|---:|---:|---:|---:|
| PyTorch CPU FP32 | 470.6 MB | 29.89 ms | 32.05 ms | 209.6 | 1.00000 |
| ONNX CPU FP32 | 470.2 MB | **9.29 ms (3.2×)** | 14.24 ms | 259.9 | **1.00000** |
| **ONNX CPU INT8** | **118.1 MB (4.0×)** | **5.13 ms (5.8×)** | **6.35 ms** | **487.9** | **0.98544** |
| PyTorch CUDA FP16 (RTX 3050) | 470.6 MB | 12.89 ms | 28.12 ms | **2,702.2** | 1.00000 |

---

## Stack

| Layer | Technology |
|---|---|
| Transcription | OpenAI Whisper (medium) |
| Embeddings | `ash-myth/multilingual-e5-small-ml-lecture-rag` (384D, fine-tuned) |
| Vector Store + Lexical | FAISS (`IndexFlatIP`) + script-gated BM25 (`rank-bm25`, RRF) |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` |
| LLM | Groq API — openai/gpt-oss-20b |
| API | FastAPI + Uvicorn |
| Tracing | LangSmith |
| Container | Docker + Docker Compose |

---

## Dataset

[Krish Naik Hindi ML Playlist](https://www.youtube.com/playlist?list=PLTDARY42LDV7WGmlzZtY-w9pemyPrKNUZ) — 38 lectures covering linear regression, logistic regression, SVM, decision trees, random forests, ensemble methods, cross validation, performance metrics, EDA, clustering, and more.

---

## Project Structure

```
ml-course-assistant/
├── create_chunks.py     # Whisper transcription + translation
├── embed_chunks.py      # Sentence embeddings + FAISS index
├── retrieve.py          # FAISS retrieval
├── rerank.py            # Cross-encoder reranking
├── answer.py            # Context expansion + LLM call + LangSmith tracing
├── app.py               # FastAPI server with metrics
├── index.html           # Frontend — chat UI with YouTube timestamp links
├── eval/
│   ├── questions.json       # 20 legacy ground-truth CI queries
│   ├── eval.py              # CI Hit@3 regression check (k=20)
│   ├── benchmark.json       # 38-video EN/Hinglish/Hindi + 16 unanswerable queries
│   ├── run_benchmark.py     # Full retrieval, multilingual, LLM-judge & citation harness
│   └── results/             # Saved benchmark reports and translation cache
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env
```

---

## Setup

### Prerequisites
- Python 3.10+
- Docker
- Groq API key — [console.groq.com](https://console.groq.com)
- LangSmith API key — [smith.langchain.com](https://smith.langchain.com) (optional, for tracing)

### 1. Clone

```bash
git clone https://github.com/ash-myth/ml-course-assistant
cd ml-course-assistant
```

### 2. Environment

Create `.env`:

```
GROQ_API_KEY=your_groq_key
LANGCHAIN_API_KEY=your_langsmith_key
LANGCHAIN_TRACING_V2=true
LANGCHAIN_PROJECT=krish-naik-rag
```

### 3. Build the index

Download the playlist and transcribe (one-time, runs overnight):

```bash
pip install yt-dlp openai-whisper
yt-dlp -x --audio-format mp3 -o "audios/%(playlist_index)02d_%(title)s.%(ext)s" "https://www.youtube.com/playlist?list=PLTDARY42LDV7WGmlzZtY-w9pemyPrKNUZ"
python create_chunks.py
python embed_chunks.py
```

### 4. Run with Docker

```bash
docker compose up --build
```

API runs at `http://localhost:7860`. Open `index.html` in your browser.

### 5. Run without Docker

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

---

## API

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | Health check |
| GET | `/metrics` | p50/p95 latency stats, error rate |
| POST | `/ask` | RAG query |

### Example

```bash
curl -X POST http://localhost:7860/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "what is precision and recall"}'
```

```json
{
  "answer": "Precision is the ratio of true positives to true positives plus false positives...",
  "sources": [
    {
      "title": "Performance Metrics, Accuracy, Precision, Recall...",
      "number": "14",
      "timestamp": "19m02s",
      "text": "..."
    }
  ],
  "latency": {
    "retrieve_ms": 41,
    "rerank_ms": 93,
    "llm_ms": 707,
    "total_ms": 839
  }
}
```
## Load testing

With the API running locally:

```bash
python load_test.py
```

To test a deployed instance, pass its base URL or set `RAG_API_URL`:

```bash
python load_test.py --url https://your-space.hf.space
```
## Screenshots

### LangSmith Trace
![LangSmith trace showing retrieve, rerank, LLM spans](assets/langsmith-trace.png)

### Metrics API
![/metrics endpoint showing p50/p95 latency breakdown](assets/metrics-endpoint.png)

### Frontend
![ML Course Assistant chat UI](assets/frontend.png)
---
## Design Decisions
k=10 for retrieval — initially set to 20 to improve recall during 
position bias experiments. Reverted to 10 after metrics showed rerank 
was the bottleneck (p50 719ms) with no measurable quality gain from 
higher k.

---
## Built by [Ashmit Chatterjee](https://github.com/ash-myth)
