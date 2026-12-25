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

A cross-lingual video-lecture RAG workbench indexing **107 ML & STEM lectures across 5 instructors** (`31.88` hours → `7,646` `hier20_90` hierarchical chunks with 90 s `parent_text`). Query in **English, Romanized Hinglish, or Devanagari Hindi** with **no query-translation LLM** and get grounded answers with clickable inline timestamp citations, lazy YouTube previews, and deterministic verbatim citation verification.

- **Live UI:** [ash-myth.github.io/ml-course-assistant](https://ash-myth.github.io/ml-course-assistant)
- **Live API:** [ash-myth-rag-project.hf.space](https://ash-myth-rag-project.hf.space) ([OpenAPI docs](https://ash-myth-rag-project.hf.space/docs))
- **Public Benchmark v2.1 (`1,035` queries, metadata + URLs only):** [ash-myth/multilingual-ml-lecture-rag-bench](https://huggingface.co/datasets/ash-myth/multilingual-ml-lecture-rag-bench)
- **Production Bi-Encoder (`118M`):** [ash-myth/multilingual-e5-small-ml-lecture-rag](https://huggingface.co/ash-myth/multilingual-e5-small-ml-lecture-rag)

> **Privacy & licensing split:** The live Hugging Face Space downloads `chunks_hier20_90.pkl` + `faiss_hier20_90.index` at startup from a **private** Hugging Face Dataset (`CORPUS_DATASET_REPO` + `HF_TOKEN`), keeping third-party transcripts off public GitHub. The public GitHub repo retains the original 38-lecture CI baseline (`chunks.pkl` + `faiss.index`) so GitHub Actions `eval/eval.py` runs cleanly.

---

## Screenshots

### Ask Workbench (107 Lectures · 5 Instructors · Script Gate)
![Ask workbench showing clickable instructor micro-bars, Scope bar, and multilingual composer](assets/ask-workbench.png)

### Cross-Instructor Answer & Inline Citation Verification
![Cross-instructor comparison with KaTeX math, clickable inline citations, and unverified badge](assets/cross-instructor-answer.png)

### Lecture Library & Pinned Scoping
![Lecture library grouped by instructor with search, language filters, and sticky pin bar](assets/lecture-library.png)

### Benchmarks & Ablations View
![Benchmarks dashboard showing verified v2.1 metrics and negative results](assets/benchmarks.png)

---

## Architecture

```
Multi-Source Lectures (38 Hindi Whisper + 69 Captions / MIT OCW)
      │
      ▼
hier20_90 Chunks        ← 7,646 chunks (avg 272 chars) + 90s parent_text (avg 1,203 chars)
      │                    (4.5× smaller than raw 34,228 Whisper lines; avoids -4.98 pt HI drop)
      ▼
ft-e5-small-ours        ← ash-myth/multilingual-e5-small-ml-lecture-rag (384D, FAISS IndexFlatIP)
      │
      ▼
Script-Gated Hybrid     ← BM25 + dense RRF (k=60) for Latin (EN/Hinglish); pure dense for Devanagari
      │                    (+ instructors[], lecture_ids[], source_language filters)
      ▼
Windowed CrossEncoder   ← mmarco-mMiniLMv2-L12-H384-v1 (-10/+35s, 700 chars, 45s dedup, rel-gate div)
      │
      ▼
Parent Context          ← pre-segmented 90s parent_text (+ timestamped YouTube / OCW links)
      │
      ▼
Groq (gpt-oss-20b)      ← grounded EN / Hinglish / HI reply + verbatim [Video X | MMmSSs] check
      │
      ▼
FastAPI + LangSmith     ← /ask, /corpus, /lectures, /ingest, /metrics + single-file dark UI
```

---

## What Makes This Different

- **Native cross-lingual retrieval (no translation LLM):** Fine-tuned `multilingual-e5-small` (`118M`) maps English, Hinglish, and Devanagari Hindi directly into the same vector space, lifting native Hindi Hit@3 on the 38-video benchmark from **5.3% → 78.9% (15×)** without a translation call.
- **Script-gated BM25 RRF:** Uniform BM25 hurt aggregate Hit@3 by **-7.9 pts (`p=3.3e-7`)** because Devanagari has zero lexical overlap with English transcripts. Gating BM25 to Latin queries keeps lexical precision for EN/Hinglish without hurting Hindi.
- **Hierarchical `hier20_90` + windowed reranking:** Measured on all `603` held-out v2.1 queries (Kaggle T4), replacing raw 45-char Whisper lines with `hier20_90` (`7,646` chunks + 90 s `parent_text`) avoids a **-4.98 pt Hindi regression** and lifts raw top-3 ML hit from **68.0% → 72.1%**.
- **Deterministic citation verification & adaptive routing:** Every `[Video X | MMmSSs]` citation is checked verbatim against the retrieved context. Multi-hop queries auto-expand depth to `k=20`; `Scope` filters let users pin specific lectures or compare instructors.

---

## Dataset

### 1. Live Multi-Instructor Corpus (`107` lectures · `31.88` hrs · `7,646` `hier20_90` chunks)

| Instructor | Lectures | Raw Segments | `hier20_90` Chunks | Hours | Language | Source / Domain |
|---|---:|---:|---:|---:|---|---|
| **Krish Naik** | 38 | 17,619 | 3,064 | 12.71 | `hi` (Whisper → EN) | [Hindi ML Playlist](https://www.youtube.com/playlist?list=PLTDARY42LDV7WGmlzZtY-w9pemyPrKNUZ) (Classical ML) |
| **MIT OCW** | 30 | 1,560 | 2,052 | 8.64 | `en` (CC transcripts) | OpenCourseWare (Physics, Bio, Chem, Numerical Methods) |
| **StatQuest** | 25 | 7,642 | 1,322 | 5.49 | `en` (captions) | YouTube (ML & Statistics) |
| **3Blue1Brown** | 10 | 5,701 | 859 | 3.59 | `en` (captions) | YouTube (Deep Learning & Transformers) |
| **CampusX** | 4 | 1,706 | 349 | 1.45 | `hi-en` (captions) | YouTube (100 Days of ML & Feature Eng.) |
| **Total** | **107** | **34,228** | **7,646** | **31.88** | **EN / HI / HI-EN** | Private HF backing store (`chunks_hier20_90.pkl`) |

### 2. Published Evaluation Benchmark — [Benchmark v2.1](https://huggingface.co/datasets/ash-myth/multilingual-ml-lecture-rag-bench)

Metadata-only public dataset (**no copyrighted transcripts, audio, or video** — ships query text, timestamp windows, splits, multi-label `all_relevant_lectures`, `timing_type`, and source URL pointers):

- **Total queries:** **`1,035`** (cleaned from `1,131` in v2.0 after a `120`-row human ground-truth audit removed `96` noisy/polysemous rows)
- **Languages:** `345` English, `345` Romanized Hinglish, `345` Devanagari Hindi
- **Query types:** `531` factual, `264` conceptual, `114` numerical, `42` multi-hop, `33` ambiguous, `27` unanswerable (uncovered ML), `24` unanswerable (off-topic)
- **Splits:** `300` train, `105` val, `129` `test_in_domain`, `501` `test_unseen_instructor` (`603` held-out answerable test queries evaluated below)
- **Timing provenance:** `465` `whisper_exact`, `333` `youtube_exact`, `186` `mit_ocw_estimated`, `51` `none` (unanswerable)

---

## Published Hugging Face Artifacts

| Artifact | Role | Link |
|---|---|---|
| Benchmark v2.1 (`1,035` queries) | Public metadata-only eval dataset | [`ash-myth/multilingual-ml-lecture-rag-bench`](https://huggingface.co/datasets/ash-myth/multilingual-ml-lecture-rag-bench) |
| `ft-e5-small-ours` (`118M`, 12L) | **Production bi-encoder** | [`ash-myth/multilingual-e5-small-ml-lecture-rag`](https://huggingface.co/ash-myth/multilingual-e5-small-ml-lecture-rag) |
| `e5-small-6l-student` (`107M`, 6L) | Distilled CPU student (`1.91×` faster T4, beats base 12L) | [`ash-myth/e5-small-6l-ml-lecture-student`](https://huggingface.co/ash-myth/e5-small-6l-ml-lecture-student) |
| `mmarco-reranker-ml-lecture-rag` | Fine-tuned CE (honest negative result vs base) | [`ash-myth/mmarco-reranker-ml-lecture-rag`](https://huggingface.co/ash-myth/mmarco-reranker-ml-lecture-rag) |
| `minilm-l12-ml-lecture-student` | Earlier cross-space student (superseded by 6L above) | [`ash-myth/minilm-l12-ml-lecture-student`](https://huggingface.co/ash-myth/minilm-l12-ml-lecture-student) |

---

## Evaluation

### 1. Live Production Upgrade vs Original Baseline (`n=38` Krish Naik native queries, ZERO translation LLM)

| Query Language | Old Prod (`all-MiniLM` + `ms-marco`) | **New Prod (`ft-e5-small` + script-gated BM25 RRF + `mmarco-mMiniLMv2`)** | Gain |
|---|---:|---:|---:|
| **English** | 81.6% Hit@3 | **84.2% Hit@3** (MRR@3 0.605) | **+2.6 pts** |
| **Hinglish** (Romanized) | 68.4% Hit@3 | **86.8% Hit@3** (MRR@3 0.662) | **+18.4 pts** |
| **Hindi** (Devanagari) | 5.3% Hit@3 | **78.9% Hit@3** (Hit@1 **57.9%**, MRR@3 **0.671**) | **+73.6 pts (15×)** |

> Legacy CI check (`eval/eval.py`, 20 English queries, `k=20`) remains **80.0% (16/20)** and runs automatically in GitHub Actions. Full 38-video ablations (including query-translation baseline and independent LLM judging) are saved in [`eval/results/latest_report.json`](eval/results/latest_report.json).

### 2. Kaggle T4 Flagship Retrieval Leaderboard (`n=227`/lang, 107 lectures, `hier20_90` chunks)

| Model | Params | Enc Time | EN H@3 / MRR / NDCG | Hinglish H@3 / MRR / NDCG | Hindi H@3 / MRR / NDCG | Unseen Instr. H@3 (EN / HG / HI) |
|---|---:|---:|---:|---:|---:|---:|
| `BAAI/bge-m3` (zero-shot, Kaggle T4) | 568M | 57.0s | 50.7% / 0.421 / 0.476 | 40.5% / 0.346 / 0.407 | 39.2% / 0.310 / 0.368 | 47.4% / 37.0% / 36.5% |
| `intfloat/multilingual-e5-large` (Kaggle T4) | 560M | 44.5s | 47.1% / 0.407 / 0.466 | 42.7% / 0.330 / 0.386 | 33.0% / 0.266 / 0.321 | 44.8% / 37.5% / 28.1% |
| **`ft-e5-small-ours` (dense, trained 66s)** | **118M** | **17.5s** | **52.0%** / 0.419 / **0.481** | **51.1% / 0.411 / 0.480** | 37.0% / **0.314 / 0.377** | **48.4% / 46.4%** / 32.3% |
| `bge-m3 + bge-reranker-v2-m3` | 1.1B+ | — | 51.5% / 0.397 / 0.462 | 48.9% / 0.381 / 0.438 | 40.5% / 0.324 / 0.375 | 48.4% / 45.3% / 38.5% |
| **`ft-e5-small-ours + bge-reranker-v2-m3`** | ~686M | — | **52.0%** / 0.402 / 0.470 | **52.4% / 0.417 / 0.479** | **44.9% / 0.353 / 0.411** | **50.0% / 48.4% / 40.6%** |

### 3. Cleaned Benchmark v2.1 & Round 2 Distillation (`n=603` held-out)

Sources: [`v2_1_eval_report.json`](eval/v2_1/v2_1_eval_report.json) and [`round2_report.json`](eval/v2_1/round2_v2_out/round2_report.json).

| Model | Strict H@3 | Multi-Label H@3 | EN / HG / HI (ML H@3) | ML MRR@10 | Notes |
|---|---:|---:|---:|---:|---|
| `all-MiniLM-L6-v2` (`S0`) | 30.3% | 42.3% | 72.1% / 39.8% / 14.9% | 0.372 | Legacy baseline |
| `base multilingual-e5-small` (`S1`) | 37.5% | 58.7% | 77.1% / 56.7% / 42.3% | 0.502 | Zero-shot 12L |
| `e5-small-6l-student` (distilled 6L) | 45.3% | 63.9% | 75.1% / 70.2% / 46.3% | 0.533 | `107M`, `1.91×` faster T4 (`13.0s → 6.8s`) |
| **`ft-e5-small-ours` (`S2`, 12L)** | **50.6%** | **70.5%** | 77.6% / 72.1% / 61.7% | 0.626 | Closely matches `73.3%` blind human relevance |
| `mmarco-mMiniLMv2` CE (raw) | 49.6% | 71.3% | 75.6% / 73.1% / 65.2% | **0.634** | Epoch 0 beat fine-tuned CE on val (`0.767 → 0.612`) |

### 4. Windowed Rerank & Chunk Granularity Ablation (Kaggle T4, `n=603` v2.1)

Source: [`windowed_rerank_v21_report.json`](eval/v2_1/windowed_eval_out/windowed_rerank_v21_report.json) ([Kaggle kernel](https://www.kaggle.com/code/ashmitchatta/ml-lecture-rag-windowed-rerank-eval)).

| Corpus | Config | Strict H@3 | **ML H@3** | ML MRR@10 | **Raw Top-3 ML Hit** | Multi-Instr. Top-3 |
|---|---|---:|---:|---:|---:|---:|
| **`hier20_90` (`7,646` chunks)** | `raw_ce` | 49.6% | 71.3% | **0.634** | 68.0% | 35.2% |
| **`hier20_90` (`7,646` chunks)** | `win_ce_nodedup` (`-10/+35s`) | **50.4%** | **72.6%** | 0.633 | 68.7% | 33.2% |
| **`hier20_90` (`7,646` chunks)** | **`win_ce_dedup45_relgate_div` (live prod)** | 49.6% | **72.5%** | 0.627 | **72.1%** | **49.4%** |
| `chunks_v2` (`34,228` raw 45-char) | `raw_ce` | 50.4% | 72.5% | 0.624 | 69.8% | 35.5% |
| `chunks_v2` (`34,228` raw 45-char) | `win_ce_nodedup` (`-10/+35s`) | 48.4% | 69.8% | 0.620 | 62.9% | 30.2% |
| `chunks_v2` (`34,228` raw 45-char) | `win_ce_dedup45_relgate_div` | 47.1% | 70.7% | 0.618 | 69.8% | 49.2% |

Why we migrated live prod from `chunks_v2` → **`hier20_90`**: windowed reranking dropped Devanagari Hindi by **-4.98 pts** (`64.7% → 59.7%`) on raw 45-char Whisper lines, whereas on `hier20_90` it lifted Hindi (`65.2% → 66.7%`), Hinglish (`73.1% → 75.6%`), raw top-3 ML hit (**+4.15 pts**), and multi-instructor diversity (**+14.2 pts**) while cutting FAISS size **4.5×** (`52.6 MB → 11.7 MB`).

### 5. Human Eval, Multimodal (Phase 4), Generation (Phase 5), Statistics (Phase 6) & ONNX (Phase 7)

- **Blind human eval (`n=60` top-1 + `n=120` GT audit, [`human_eval_report.json`](eval/v2/human_eval_report.json)):** **73.3% (44/60)** human-relevant vs `11.7%` strict single-lecture auto Hit@1 (`39` false negatives, `κ=-0.007`); GT audit found **74.2% (89/120)** valid auto-anchors (`88.2%` TS accuracy among valid labels).
- **Phase 4 Multimodal (303 storyboard keyframes, 12 lectures, `n=20`):** Weighted `0.55 TR + 0.15 OCR + 0.30 SigLIP` hit **75.0% H@1 / 100.0% H@3 / 0.867 MRR** vs `65.0% / 0.800` transcript-only.
- **Phase 5 Generation (`n=29`):** **0.0%** empty responses (down from `7.9%`), **0.0%** false refusals (down from `10.5%`), **9/9 (100%)** unanswerable refusals, **62/62 (100%)** verbatim grounded citations.
- **Phase 6 Significance (`n=681`):** `S1 → S2` **+11.6 pts H@3** (McNemar `p=7.46e-13`, Wilcoxon `p=8.90e-16`); uniform BM25 `S2 → S3` **-7.9 pts** (`p=3.3e-7`).
- **Phase 7 ONNX (`ft-e5-small-ours`, [`phase7_optimization_report.json`](eval/v2/phase7_optimization_report.json)):** PyTorch CPU FP32 `470.6 MB` / `29.89 ms` p50 → ONNX FP32 `9.29 ms` (`3.2×`) → **ONNX INT8 `118.1 MB` (`4.0×`) / `5.13 ms` (`5.8×`) / `487.9` bs32 QPS / `0.98544` cosine**.

---

## Stack

| Layer | Technology |
|---|---|
| Transcription / Sources | OpenAI Whisper (`medium`) + YouTube captions + MIT OCW transcripts |
| Chunking | Hierarchical `hier20_90` (`7,646` chunks + 90 s `parent_text`) |
| Embeddings | `ash-myth/multilingual-e5-small-ml-lecture-rag` (384D, fine-tuned) |
| Vector + Lexical Search | FAISS (`IndexFlatIP`) + script-gated BM25 (`rank-bm25`, RRF `k=60`) |
| Reranker | `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (windowed `-10/+35 s`, `45 s` dedup) |
| LLM | Groq API (`openai/gpt-oss-20b`, `max_tokens=1200` + retry + fallback) |
| API & Observability | FastAPI + Uvicorn + LangSmith + MLflow (`mlruns/mlflow.db`) |
| Frontend | Single-file dark-only `index.html` (zero build, KaTeX, Mermaid, GitHub Pages) |
| Container | Docker + Docker Compose (HF Spaces `cpu-basic`) |

---

## Project Structure

```
ml-course-assistant/
├── app.py                   # FastAPI server (/ask, /corpus, /lectures, /ingest, /metrics)
├── answer.py                # parent_text context, quality-gated diversify, EN/HG/HI prompt
├── retrieve.py              # Private HF loader, flexible scoping, script-gated BM25 RRF
├── rerank.py                # Windowed cross-encoder reranking + 45s temporal dedup
├── create_chunks.py         # Legacy Whisper transcription + translation pipeline
├── embed_chunks.py          # Embedding + FAISS builder
├── index.html               # Dark-only workbench (Ask, Library, Benchmarks, Arch, Metrics)
├── assets/                  # Verified UI screenshots embedded in this README
├── src/                     # Phases 1–7 reproducible research scripts
├── eval/
│   ├── questions.json       # 20 legacy CI queries
│   ├── eval.py              # CI Hit@3 regression gate (k=20)
│   ├── benchmark.json       # 38-video EN/Hinglish/HI + 16 unanswerable queries
│   ├── v2/                  # Human eval, multimodal, Phase 2–7 & bge-m3 reports
│   └── v2_1/                # Cleaned v2.1 benchmark, Round 2 & windowed T4 reports
├── kaggle_jobs/             # T4 benchmark, Round 2 training & windowed eval kernels
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── load_test.py
```

---

## API

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/corpus` | Total lectures, chunks, and per-instructor counts |
| `GET` | `/lectures` | Metadata-only catalog of all 107 lectures (no raw transcript text) |
| `GET` | `/metrics` | In-memory p50/p95/mean latency stats and error rate |
| `POST` | `/ask` | RAG query (`question`, `k`, `instructors[]`, `lecture_ids[]`, `source_language`, `diversify`, `response_lang`, `history`) |
| `POST` | `/ingest` | Incrementally ingest a captioned YouTube lecture into FAISS |

### Example

```bash
curl -X POST https://ash-myth-rag-project.hf.space/ask \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Compare gradient descent explanations across instructors",
    "k": 12,
    "diversify": true,
    "response_lang": "en"
  }'
```

---

## Setup & Local Run

### 1. Clone & install

```bash
git clone https://github.com/ash-myth/ml-course-assistant
cd ml-course-assistant
pip install -r requirements.txt
```

### 2. Environment (`.env`)

```bash
GROQ_API_KEY=your_groq_key
LANGCHAIN_API_KEY=your_langsmith_key   # optional
LANGCHAIN_TRACING_V2=true              # optional
LANGCHAIN_PROJECT=ml-lecture-rag       # optional

# Optional: load private 107-lecture hier20_90 index from HF Hub
# (omit to fall back to the public 38-lecture CI baseline in this repo)
HF_TOKEN=your_hf_token
CORPUS_DATASET_REPO=ash-myth/ml-lecture-rag-corpus-private
CORPUS_CHUNKS_FILE=chunks_hier20_90.pkl
CORPUS_INDEX_FILE=faiss_hier20_90.index
```

### 3. Run API or Docker

```bash
uvicorn app:app --reload               # local Python
docker compose up --build              # Docker on http://localhost:7860
```

Serve `index.html` over HTTP (e.g., `python -m http.server 8000`) or open the hosted GitHub Pages app so inline YouTube embeds send a valid HTTP `Referer` header.

### 4. Run evaluation & load testing

```bash
python eval/eval.py                                      # Legacy 20-query CI check
python eval/run_benchmark.py                             # 38-video retrieval benchmark
python eval/run_benchmark.py --with-translate --with-llm # Full benchmark (needs GROQ_API_KEY)
python load_test.py --url https://ash-myth-rag-project.hf.space
```

---

## Key Design Decisions

- **Private HF Dataset backing store:** Raw third-party transcripts stay out of public GitHub and the public HF Dataset (which publishes metadata + URL pointers only), while the live Space loads `chunks_hier20_90.pkl` + `faiss_hier20_90.index` at startup.
- **`hier20_90` over raw 45-char Whisper segments:** 4.5× smaller (`11.7 MB` vs `52.6 MB` FAISS), faster reranking, higher raw top-3 hit (`72.1%` vs `69.8%`), and avoids the `-4.98 pt` Devanagari Hindi drop caused by noisy expanded Whisper windows.
- **Script-gated BM25 RRF:** Uniform BM25 hurt aggregate Hit@3 by `-7.9 pts`; gating it to Latin script keeps EN/Hinglish exact-match benefits without breaking Hindi.
- **Quality-gated `diversify` (`top_score - 2.5`):** Spreads top-3 across instructors when alternate lectures are genuinely competitive (`49.4%` multi-instructor top-3) without letting weak passing mentions crowd out the real explanation (the bug that previously caused false refusals on F-beta).
- **Honest negative baselines:** Both the scaled fine-tuned CE reranker (`0.767 → 0.612` val MRR collapse) and the Phase 3 cross-space MiniLM student are kept published and documented rather than hidden.

---

## Built by [Ashmit Chatterjee](https://github.com/ash-myth)
