"""Comprehensive evaluation harness for the Krish Naik Hindi ML Course RAG pipeline.

Usage:
  python eval/run_benchmark.py                          # retrieval + rerank + multilingual baseline only (no API calls)
  python eval/run_benchmark.py --with-translate         # adds Groq query-translation ablation for Hindi & Hinglish
  python eval/run_benchmark.py --with-llm               # adds answer faithfulness/correctness, citation accuracy & refusal eval
  python eval/run_benchmark.py --with-translate --with-llm
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

from retrieve import retrieve
from rerank import rerank, reranker

BENCHMARK_PATH = ROOT / "eval" / "benchmark.json"
RESULTS_DIR = ROOT / "eval" / "results"
TRANSLATION_CACHE_PATH = RESULTS_DIR / "translations_cache.json"

REFUSAL_PREFIXES = (
    "This topic isn't covered in this course.",
    "I can only answer questions about this ML course.",
)


def parse_timestamp_sec(ts: str) -> int | None:
    m = re.fullmatch(r"(\d+)m(\d{2})s", ts.strip())
    if not m:
        return None
    return int(m.group(1)) * 60 + int(m.group(2))


def in_window(sec: float, window: list[int], tolerance_s: int = 30) -> bool:
    return (window[0] - tolerance_s) <= sec <= (window[1] + tolerance_s)


def rerank_no_penalty(query: str, results, top_k: int = 3):
    r = results.copy()
    pairs = [[query, text] for text in r["text"].tolist()]
    r = r.assign(rerank_score=reranker.predict(pairs))
    r = r.sort_values("rerank_score", ascending=False).drop_duplicates(subset=["text"])
    return r.head(top_k).reset_index(drop=True)


def eval_ranked_items(
    items: list[dict[str, Any]],
    rows_fn,
    expected_window_tolerance_s: int = 30,
) -> dict[str, Any]:
    n = len(items)
    hit1 = hit3 = hit10 = win_hit3 = 0
    mrr3 = mrr10 = 0.0
    per_item = []

    for item in items:
        exp_v = item["expected_video"]
        exp_w = item["expected_window"]
        df = rows_fn(item)
        nums = df["number"].astype(str).tolist()
        starts = df["start"].astype(float).tolist()

        h1 = exp_v in nums[:1]
        h3 = exp_v in nums[:3]
        h10 = exp_v in nums[:10]
        w3 = any(
            v == exp_v and in_window(s, exp_w, expected_window_tolerance_s)
            for v, s in zip(nums[:3], starts[:3])
        )

        r3 = next((i + 1 for i, v in enumerate(nums[:3]) if v == exp_v), None)
        r10 = next((i + 1 for i, v in enumerate(nums[:10]) if v == exp_v), None)

        hit1 += int(h1)
        hit3 += int(h3)
        hit10 += int(h10)
        win_hit3 += int(w3)
        mrr3 += (1.0 / r3) if r3 else 0.0
        mrr10 += (1.0 / r10) if r10 else 0.0

        per_item.append(
            {
                "id": item["id"],
                "expected_video": exp_v,
                "top3_videos": nums[:3],
                "top3_starts_s": [round(s) for s in starts[:3]],
                "hit1": h1,
                "hit3": h3,
                "window_hit3": w3,
                "rank_in_10": r10,
            }
        )

    return {
        "n": n,
        "hit1": hit1,
        "hit1_pct": round(hit1 / n * 100, 1),
        "hit3": hit3,
        "hit3_pct": round(hit3 / n * 100, 1),
        "hit10": hit10,
        "hit10_pct": round(hit10 / n * 100, 1),
        "mrr3": round(mrr3 / n, 3),
        "mrr10": round(mrr10 / n, 3),
        "window_hit3": win_hit3,
        "window_hit3_pct": round(win_hit3 / n * 100, 1),
        "details": per_item,
    }


def strip_details(metrics: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in metrics.items() if k != "details"}


def get_groq_client():
    from groq import Groq

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set.")
    return Groq(api_key=api_key)


def groq_chat(
    client,
    prompt: str,
    model: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    allow_empty: bool = False,
) -> str:
    last_err = None
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            content = (r.choices[0].message.content or "").strip()
            # Strip <think>...</think> blocks if a reasoning model emits them
            content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
            if content or allow_empty:
                return content
            last_err = RuntimeError("Empty content returned by model (likely exhausted max_tokens on reasoning)")
            print(f"  [groq empty content retry {attempt + 1}/5]")
            max_tokens = min(2048, max_tokens * 2)
            time.sleep(1.0)
        except Exception as e:
            last_err = e
            wait = min(30, 2 ** (attempt + 1))
            print(f"  [groq retry {attempt + 1}/5 after {wait}s] {e}")
            time.sleep(wait)
    raise RuntimeError(f"Groq API failed after retries: {last_err}")


def translate_queries(
    client,
    items: list[dict[str, Any]],
    langs: list[str],
    model: str,
) -> dict[str, dict[str, str]]:
    cache: dict[str, dict[str, str]] = {}
    if TRANSLATION_CACHE_PATH.exists():
        cache = json.loads(TRANSLATION_CACHE_PATH.read_text(encoding="utf-8"))

    for lang in langs:
        cache.setdefault(lang, {})
        for idx, item in enumerate(items, 1):
            raw_q = item[lang]
            if raw_q in cache[lang] and cache[lang][raw_q].strip():
                continue
            prompt = (
                "Translate the following machine learning question into concise, natural English "
                "for semantic search. Preserve technical ML terms accurately. Output ONLY the "
                "English question, with no explanation or quotes.\n\n"
                f"Question: {raw_q}"
            )
            translated = groq_chat(client, prompt, model=model, max_tokens=1024, temperature=0.0)
            lines = [ln.strip().strip('"').strip("'") for ln in translated.splitlines() if ln.strip()]
            clean = lines[-1] if lines else raw_q
            cache[lang][raw_q] = clean
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            TRANSLATION_CACHE_PATH.write_text(
                json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            print(f"  [tr {lang} {idx:2d}/{len(items)}] {clean[:80]}")
            time.sleep(0.3)

    return cache


def extract_citations(answer_text: str) -> list[tuple[str, str]]:
    """Extract (video_number, timestamp) citation pairs from an LLM answer.

    Normalizes Unicode narrow/non-breaking spaces emitted by models and accepts
    formats like 'Video 14 | 19m02s', 'Video 14, 19 m 02 s', 'Video 14 (5 min 55 s)',
    and 'Video 8 at 9:24'.
    """
    t = re.sub(r"[\u00a0\u202f\u2009\u2007]+", " ", answer_text)
    vid_re = re.compile(r"Video\s*(\d{1,2})\b", flags=re.IGNORECASE)
    ts_re = re.compile(
        r"(\d{1,3})\s*(?:m|min(?:ute)?s?)\s*(\d{1,2})\s*(?:s|sec(?:ond)?s?)\b"
        r"|(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])",
        flags=re.IGNORECASE,
    )
    matches = list(vid_re.finditer(t))
    pairs: list[tuple[str, str]] = []
    for i, vm in enumerate(matches):
        vid = str(int(vm.group(1)))
        start = vm.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(t)
        span = t[start : min(end, start + 180)].split("\n\n")[0]
        for tm in ts_re.finditer(span):
            if tm.group(1) is not None:
                pairs.append((vid, f"{int(tm.group(1))}m{int(tm.group(2)):02d}s"))
            else:
                pairs.append((vid, f"{int(tm.group(3))}m{int(tm.group(4)):02d}s"))
    # Deduplicate preserving order
    seen = set()
    uniq = []
    for p in pairs:
        if p not in seen:
            seen.add(p)
            uniq.append(p)
    return uniq


def parse_judge_json(raw: str) -> dict[str, Any] | None:
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def judge_answer(
    client,
    model: str,
    question: str,
    reference_points: str,
    context: list[dict[str, Any]],
    generated_answer: str,
) -> dict[str, Any]:
    ctx_str = "\n\n".join(
        f"[Video {c['number']}: {c['title']} | {c['timestamp']}]\n{c['text']}"
        for c in context
    )
    prompt = f"""You are a strict evaluator for a RAG teaching assistant.
Grade the ANSWER on two independent 1-5 rubrics:

1. faithfulness (1-5): Are ALL factual claims in ANSWER supported by the RETRIEVED CONTEXT?
   - 5: Fully grounded in context, no unsupported claims or invented facts.
   - 4: Almost fully grounded, minor harmless phrasing extrapolation.
   - 3: Partially grounded; mixes supported facts with unsupported claims.
   - 2: Mostly unsupported / relies heavily on outside knowledge not in context.
   - 1: Hallucinated or contradicts the context.

2. correctness (1-5): Does ANSWER accurately address the QUESTION and cover the REFERENCE KEY POINTS?
   - 5: Accurate and covers all key points clearly.
   - 4: Accurate and covers most key points with minor omissions.
   - 3: Partially correct or misses major key points.
   - 2: Mostly incorrect or wrong topic.
   - 1: Incorrect, empty, or refused a valid question.

QUESTION: {question}
REFERENCE KEY POINTS: {reference_points}

RETRIEVED CONTEXT:
{ctx_str}

ANSWER:
{generated_answer}

Return ONLY valid JSON with these exact keys:
{{"faithfulness": <int 1-5>, "correctness": <int 1-5>, "faithfulness_reason": "<short>", "correctness_reason": "<short>"}}"""

    raw = groq_chat(client, prompt, model=model, max_tokens=1024, temperature=0.0)
    parsed = parse_judge_json(raw)
    if parsed and "faithfulness" in parsed and "correctness" in parsed:
        return parsed
    return {
        "faithfulness": None,
        "correctness": None,
        "faithfulness_reason": f"parse_error: {raw[:120]}",
        "correctness_reason": "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-translate", action="store_true", help="Run Groq query-translation ablation for Hindi/Hinglish")
    parser.add_argument("--with-llm", action="store_true", help="Run end-to-end LLM answer, citation, faithfulness & refusal eval")
    parser.add_argument("--translate-model", default="", help="Model ID for query translation (defaults to GROQ_MODEL)")
    parser.add_argument("--judge-model", default="", help="Model ID for LLM-as-judge (defaults to GROQ_MODEL)")
    parser.add_argument("--answer-model", default="", help="Override GROQ_MODEL used by answer()")
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on answerable items for smoke tests")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    bench = json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    answerable = bench["answerable"]
    if args.limit > 0:
        answerable = answerable[: args.limit]
    unanswerable = bench["unanswerable"]

    report: dict[str, Any] = {
        "metadata": bench["metadata"],
        "n_answerable_evaluated": len(answerable),
        "n_unanswerable_evaluated": len(unanswerable),
        "retrieval": {},
        "llm_eval": None,
        "unanswerable_eval": None,
    }

    print(f"=== 1. Retrieval & Reranking Ablation (English, n={len(answerable)}) ===")
    en_k10 = {it["id"]: retrieve(it["en"], k=10) for it in answerable}
    en_k20 = {it["id"]: retrieve(it["en"], k=20) for it in answerable}

    configs = [
        ("en_dense_k10", lambda it: en_k10[it["id"]]),
        ("en_rerank_k10_no_penalty", lambda it: rerank_no_penalty(it["en"], en_k10[it["id"]], top_k=10)),
        ("en_rerank_k10_with_penalty", lambda it: rerank(it["en"], en_k10[it["id"]], top_k=10)),
        ("en_rerank_k20_no_penalty", lambda it: rerank_no_penalty(it["en"], en_k20[it["id"]], top_k=20)),
        ("en_rerank_k20_with_penalty", lambda it: rerank(it["en"], en_k20[it["id"]], top_k=20)),
    ]
    for name, fn in configs:
        m = eval_ranked_items(answerable, fn)
        report["retrieval"][name] = strip_details(m)
        print(
            f"  {name:30s} | Hit@1={m['hit1_pct']:5.1f}% | Hit@3={m['hit3_pct']:5.1f}% | "
            f"MRR@3={m['mrr3']:.3f} | MRR@10={m['mrr10']:.3f} | WinHit@3={m['window_hit3_pct']:5.1f}%"
        )

    print(f"\n=== 2. Multilingual Baseline (raw queries, k=10, n={len(answerable)}) ===")
    for lang in ("hinglish", "hi"):
        cache_k10 = {it["id"]: retrieve(it[lang], k=10) for it in answerable}
        m_dense = eval_ranked_items(answerable, lambda it, c=cache_k10: c[it["id"]])
        m_rerank = eval_ranked_items(answerable, lambda it, c=cache_k10, l=lang: rerank(it[l], c[it["id"]], top_k=10))
        report["retrieval"][f"{lang}_raw_dense_k10"] = strip_details(m_dense)
        report["retrieval"][f"{lang}_raw_rerank_k10_with_penalty"] = strip_details(m_rerank)
        print(
            f"  {lang + '_raw_dense_k10':30s} | Hit@1={m_dense['hit1_pct']:5.1f}% | Hit@3={m_dense['hit3_pct']:5.1f}% | "
            f"MRR@3={m_dense['mrr3']:.3f} | WinHit@3={m_dense['window_hit3_pct']:5.1f}%"
        )
        print(
            f"  {lang + '_raw_rerank_k10':30s} | Hit@1={m_rerank['hit1_pct']:5.1f}% | Hit@3={m_rerank['hit3_pct']:5.1f}% | "
            f"MRR@3={m_rerank['mrr3']:.3f} | WinHit@3={m_rerank['window_hit3_pct']:5.1f}%"
        )

    base_model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    answer_model = args.answer_model or base_model
    translate_model = args.translate_model or base_model
    judge_model = args.judge_model or base_model
    if args.answer_model:
        os.environ["GROQ_MODEL"] = args.answer_model
    client = get_groq_client() if (args.with_translate or args.with_llm) else None

    if args.with_translate and client is not None:
        print(f"\n=== 3. Multilingual + Query Translation Ablation ({translate_model}, k=10, n={len(answerable)}) ===")
        tcache = translate_queries(client, answerable, ["hinglish", "hi"], model=translate_model)
        for lang in ("hinglish", "hi"):
            tr_k10 = {it["id"]: retrieve(tcache[lang][it[lang]], k=10) for it in answerable}
            m_dense = eval_ranked_items(answerable, lambda it, c=tr_k10: c[it["id"]])
            m_rerank = eval_ranked_items(
                answerable,
                lambda it, c=tr_k10, l=lang: rerank(tcache[l][it[l]], c[it["id"]], top_k=10),
            )
            m_rerank_np = eval_ranked_items(
                answerable,
                lambda it, c=tr_k10, l=lang: rerank_no_penalty(tcache[l][it[l]], c[it["id"]], top_k=10),
            )
            report["retrieval"][f"{lang}_translated_dense_k10"] = strip_details(m_dense)
            report["retrieval"][f"{lang}_translated_rerank_k10_with_penalty"] = strip_details(m_rerank)
            report["retrieval"][f"{lang}_translated_rerank_k10_no_penalty"] = strip_details(m_rerank_np)
            print(
                f"  {lang + '_tr_dense_k10':30s} | Hit@1={m_dense['hit1_pct']:5.1f}% | Hit@3={m_dense['hit3_pct']:5.1f}% | "
                f"MRR@3={m_dense['mrr3']:.3f} | WinHit@3={m_dense['window_hit3_pct']:5.1f}%"
            )
            print(
                f"  {lang + '_tr_rerank_k10_pen':30s} | Hit@1={m_rerank['hit1_pct']:5.1f}% | Hit@3={m_rerank['hit3_pct']:5.1f}% | "
                f"MRR@3={m_rerank['mrr3']:.3f} | WinHit@3={m_rerank['window_hit3_pct']:5.1f}%"
            )
            print(
                f"  {lang + '_tr_rerank_k10_nopen':30s} | Hit@1={m_rerank_np['hit1_pct']:5.1f}% | Hit@3={m_rerank_np['hit3_pct']:5.1f}% | "
                f"MRR@3={m_rerank_np['mrr3']:.3f} | WinHit@3={m_rerank_np['window_hit3_pct']:5.1f}%"
            )

    if args.with_llm and client is not None:
        from answer import answer as rag_answer

        print(f"\n=== 4. End-to-End LLM Answer, Citation & Faithfulness Eval (answer={answer_model}, judge={judge_model}, n={len(answerable)}) ===")
        llm_details = []
        faith_scores = []
        corr_scores = []
        false_refusals = 0
        empty_answers = 0

        total_citations = 0
        grounded_citations = 0
        answers_with_citation = 0
        answers_citing_exp_video = 0
        answers_citing_exp_window = 0
        non_refusal_count = 0
        latencies = []

        for idx, it in enumerate(answerable, 1):
            ans_text, ctx, lat = rag_answer(it["en"], k=10)
            ans_text = ans_text or ""
            latencies.append(lat)
            is_empty = len(ans_text.strip()) == 0
            is_refusal = ans_text.strip().startswith(REFUSAL_PREFIXES)
            empty_answers += int(is_empty)
            false_refusals += int(is_refusal)

            ctx_pairs = {(str(int(c["number"])), c["timestamp"].lower()) for c in ctx}
            cites = extract_citations(ans_text)
            cites_grounded = [p for p in cites if p in ctx_pairs]

            if not is_refusal and not is_empty:
                non_refusal_count += 1
                total_citations += len(cites)
                grounded_citations += len(cites_grounded)
                if cites:
                    answers_with_citation += 1
                if any(v == it["expected_video"] for v, _ in cites):
                    answers_citing_exp_video += 1
                if any(
                    v == it["expected_video"]
                    and (sec := parse_timestamp_sec(ts)) is not None
                    and in_window(sec, it["expected_window"], tolerance_s=30)
                    for v, ts in cites
                ):
                    answers_citing_exp_window += 1

            j = (
                {"faithfulness": None, "correctness": None, "faithfulness_reason": "empty_or_refusal", "correctness_reason": ""}
                if (is_empty or is_refusal)
                else judge_answer(client, judge_model, it["en"], it["reference_points"], ctx, ans_text)
            )
            if isinstance(j.get("faithfulness"), (int, float)):
                faith_scores.append(j["faithfulness"])
            if isinstance(j.get("correctness"), (int, float)):
                corr_scores.append(j["correctness"])

            llm_details.append(
                {
                    "id": it["id"],
                    "question": it["en"],
                    "expected_video": it["expected_video"],
                    "expected_window": it["expected_window"],
                    "retrieved_sources": [{"number": c["number"], "timestamp": c["timestamp"]} for c in ctx],
                    "answer": ans_text,
                    "is_empty": is_empty,
                    "is_refusal": is_refusal,
                    "citations_emitted": cites,
                    "citations_grounded": cites_grounded,
                    "judge": j,
                    "latency": lat,
                }
            )
            print(
                f"  [{idx:2d}/{len(answerable)}] {it['id']} | ref={is_refusal} empty={is_empty} | "
                f"cites={len(cites_grounded)}/{len(cites)} | faith={j.get('faithfulness')} corr={j.get('correctness')} | "
                f"{lat['total_ms']}ms"
            )
            (RESULTS_DIR / "llm_eval_details.json").write_text(
                json.dumps(llm_details, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            time.sleep(0.4)

        n_a = len(answerable)
        report["llm_eval"] = {
            "answer_model": answer_model,
            "judge_model": judge_model,
            "n": n_a,
            "non_refusal_non_empty": non_refusal_count,
            "empty_answers": empty_answers,
            "false_refusals": false_refusals,
            "false_refusal_rate_pct": round(false_refusals / n_a * 100, 1),
            "faithfulness_mean": round(sum(faith_scores) / len(faith_scores), 2) if faith_scores else None,
            "faithfulness_pass_ge4_pct": round(sum(s >= 4 for s in faith_scores) / len(faith_scores) * 100, 1) if faith_scores else None,
            "correctness_mean": round(sum(corr_scores) / len(corr_scores), 2) if corr_scores else None,
            "correctness_pass_ge4_pct": round(sum(s >= 4 for s in corr_scores) / len(corr_scores) * 100, 1) if corr_scores else None,
            "citations_total_emitted": total_citations,
            "citations_grounded_verbatim": grounded_citations,
            "citation_grounding_accuracy_pct": round(grounded_citations / total_citations * 100, 1) if total_citations else 0.0,
            "answers_with_citation_pct": round(answers_with_citation / non_refusal_count * 100, 1) if non_refusal_count else 0.0,
            "answers_citing_expected_video_pct": round(answers_citing_exp_video / n_a * 100, 1),
            "answers_citing_expected_window_pct": round(answers_citing_exp_window / n_a * 100, 1),
            "latency_p50_total_ms": sorted(l["total_ms"] for l in latencies)[len(latencies) // 2] if latencies else None,
            "latency_p50_retrieve_ms": sorted(l["retrieve_ms"] for l in latencies)[len(latencies) // 2] if latencies else None,
            "latency_p50_rerank_ms": sorted(l["rerank_ms"] for l in latencies)[len(latencies) // 2] if latencies else None,
            "latency_p50_llm_ms": sorted(l["llm_ms"] for l in latencies)[len(latencies) // 2] if latencies else None,
        }
        (RESULTS_DIR / "llm_eval_details.json").write_text(
            json.dumps(llm_details, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        print(f"\n=== 5. Unanswerable / Out-of-Scope Refusal Eval (n={len(unanswerable)}) ===")
        unans_details = []
        stats = {
            "uncovered_ml": {"n": 0, "any_refusal": 0, "exact_prefix": 0, "sources_hidden": 0},
            "off_topic": {"n": 0, "any_refusal": 0, "exact_prefix": 0, "sources_hidden": 0},
        }
        for idx, it in enumerate(unanswerable, 1):
            ans_text, ctx, lat = rag_answer(it["question"], k=10)
            ans_text = ans_text or ""
            stripped = ans_text.strip()
            any_ref = stripped.startswith(REFUSAL_PREFIXES)
            exact_ref = stripped.startswith(it["expected_prefix"])
            sources_hidden = any_ref  # mirrors app.py line 85
            st = stats[it["type"]]
            st["n"] += 1
            st["any_refusal"] += int(any_ref)
            st["exact_prefix"] += int(exact_ref)
            st["sources_hidden"] += int(sources_hidden)
            unans_details.append(
                {
                    "id": it["id"],
                    "type": it["type"],
                    "question": it["question"],
                    "expected_prefix": it["expected_prefix"],
                    "answer": ans_text,
                    "any_refusal": any_ref,
                    "exact_prefix": exact_ref,
                    "sources_hidden": sources_hidden,
                    "top_rerank_score_sources": [{"number": c["number"], "timestamp": c["timestamp"]} for c in ctx],
                }
            )
            print(
                f"  [{idx:2d}/{len(unanswerable)}] {it['id']} ({it['type']:12s}) | "
                f"any_ref={any_ref} exact={exact_ref} | {ans_text[:70].replace(chr(10), ' ')}"
            )
            time.sleep(0.4)

        tot_u = len(unanswerable)
        tot_ref = stats["uncovered_ml"]["any_refusal"] + stats["off_topic"]["any_refusal"]
        tot_exact = stats["uncovered_ml"]["exact_prefix"] + stats["off_topic"]["exact_prefix"]
        report["unanswerable_eval"] = {
            "n": tot_u,
            "any_refusal_count": tot_ref,
            "any_refusal_rate_pct": round(tot_ref / tot_u * 100, 1),
            "exact_prefix_count": tot_exact,
            "exact_prefix_rate_pct": round(tot_exact / tot_u * 100, 1),
            "by_type": {
                k: {
                    **v,
                    "any_refusal_rate_pct": round(v["any_refusal"] / v["n"] * 100, 1) if v["n"] else 0.0,
                    "exact_prefix_rate_pct": round(v["exact_prefix"] / v["n"] * 100, 1) if v["n"] else 0.0,
                }
                for k, v in stats.items()
            },
        }
        (RESULTS_DIR / "unanswerable_eval_details.json").write_text(
            json.dumps(unans_details, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    out_json = RESULTS_DIR / "latest_report.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full report to {out_json}")


if __name__ == "__main__":
    main()
