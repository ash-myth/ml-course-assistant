"""Phase 5: Advanced Answer Generation Pipeline.

Upgrades over baseline answer.py:
  1. Fixes token exhaustion / empty responses (max_tokens=1200 + empty-output retry + clean fallback)
  2. Evidence-based inline timestamp citation generation + deterministic post-verification
  3. Confidence-based abstention / answerability gate calibrated on validation retrieval scores
  4. Adaptive retrieval routing by query complexity:
       - 'simple'   -> k=10 single-pass
       - 'multi_hop' -> clause decomposition + multi-lecture RRF + k=20
       - 'visual'   -> flags visual/diagram/equation intent
  5. Multilingual answer generation (auto-matches or accepts target_lang: en | hi | hinglish)
  6. Multi-lecture synthesis (deduplicates/diversifies top-k sources across distinct lectures for comparisons)
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from groq import Groq

load_dotenv()

REFUSAL_UNCOVERED = "This topic isn't covered in this course. Try searching for it elsewhere."
REFUSAL_OFF_TOPIC = "I can only answer questions about this ML course."


@dataclass
class QueryRoute:
    complexity: str  # "simple" | "multi_hop" | "visual"
    recommended_k: int
    sub_queries: list[str]
    target_lang: str  # "en" | "hi" | "hinglish"


def detect_language(query: str) -> str:
    if re.search(r"[\u0900-\u097F]", query):
        return "hi"
    hinglish_markers = {"kya", "kaise", "kyun", "kyu", "aur", "hai", "hain", "hota", "samjhao", "batao", "antar", "farak", "karo", "karein", "me", "mein", "ka", "ki", "ke"}
    tokens = set(re.findall(r"[a-z]+", query.lower()))
    if len(tokens & hinglish_markers) >= 2:
        return "hinglish"
    return "en"


def route_query(query: str) -> QueryRoute:
    ql = query.lower()
    lang = detect_language(query)
    visual_kw = ("diagram", "plot", "curve", "graph", "equation", "formula", "whiteboard", "slide", "chart", "visual", "table", "heatmap", "draw", "code screenshot")
    multi_kw = ("compare", "contrast", "difference between", " vs ", "versus", "relate", "combine", "both ", "together")

    if any(k in ql for k in multi_kw):
        parts = [p.strip(" ?.") for p in re.split(r"\b(?:and|vs\.?|versus|compared to|compare|with)\b", query, flags=re.IGNORECASE) if len(p.strip().split()) >= 2]
        return QueryRoute(complexity="multi_hop", recommended_k=20, sub_queries=parts if len(parts) >= 2 else [query], target_lang=lang)
    if any(k in ql for k in visual_kw):
        return QueryRoute(complexity="visual", recommended_k=12, sub_queries=[query], target_lang=lang)
    return QueryRoute(complexity="simple", recommended_k=10, sub_queries=[query], target_lang=lang)


def diversify_sources(sources: list[dict[str, Any]], max_per_lecture: int = 2, top_k: int = 4) -> list[dict[str, Any]]:
    counts: dict[str, int] = {}
    picked = []
    for s in sources:
        lid = str(s.get("number") or s.get("lecture_id"))
        if counts.get(lid, 0) < max_per_lecture:
            picked.append(s)
            counts[lid] = counts.get(lid, 0) + 1
        if len(picked) >= top_k:
            break
    return picked


def check_abstention(max_dense_score: float, max_rerank_score: float, dense_thresh: float = 0.28, rerank_thresh: float = -7.5) -> tuple[bool, float]:
    """Return (should_abstain, confidence_0_to_1)."""
    # Smooth confidence score combining normalized cosine + sigmoid rerank logit
    c_dense = max(0.0, min(1.0, (max_dense_score - 0.15) / 0.65))
    c_rerank = 1.0 / (1.0 + pow(2.718281828, -0.5 * (max_rerank_score + 2.0)))
    confidence = round(0.55 * c_dense + 0.45 * c_rerank, 3)
    abstain = (max_dense_score < dense_thresh) and (max_rerank_score < rerank_thresh)
    return abstain, confidence


def verify_citations(answer_text: str, context: list[dict[str, Any]]) -> dict[str, Any]:
    """Deterministically verify all [Video X | MMmSSs] citations exist verbatim in context."""
    valid_pairs = {(str(c.get("number", c.get("lecture_id"))), str(c["timestamp"]).lower()) for c in context}
    t = re.sub(r"[\u00a0\u202f\u2009\u2007]+", " ", answer_text)
    vid_re = re.compile(r"Video\s*(\w+)\b", flags=re.IGNORECASE)
    ts_re = re.compile(r"(\d{1,3})\s*(?:m|min)\s*(\d{1,2})\s*(?:s|sec)\b|(?<![\d:])(\d{1,2}):(\d{2})(?![\d:])", flags=re.IGNORECASE)
    found = []
    matches = list(vid_re.finditer(t))
    for i, vm in enumerate(matches):
        vid = vm.group(1)
        if vid.isdigit():
            vid = str(int(vid))
        end = matches[i + 1].start() if i + 1 < len(matches) else len(t)
        span = t[vm.end() : min(end, vm.end() + 180)].split("\n\n")[0]
        for tm in ts_re.finditer(span):
            ts = f"{int(tm.group(1))}m{int(tm.group(2)):02d}s" if tm.group(1) is not None else f"{int(tm.group(3))}m{int(tm.group(4)):02d}s"
            found.append((vid, ts))
    grounded = [p for p in found if p in valid_pairs]
    hallucinated = [p for p in found if p not in valid_pairs]
    return {
        "total_citations": len(found),
        "grounded_citations": len(grounded),
        "hallucinated_citations": hallucinated,
        "citation_precision": round(len(grounded) / len(found), 3) if found else None,
    }


def generate_grounded_answer(
    query: str,
    context: list[dict[str, Any]],
    response_lang: str = "en",
    max_tokens: int = 1200,
    model: str | None = None,
) -> dict[str, Any]:
    """Generate answer with strict evidence-based citations and reasoning-token exhaustion protection."""
    client = Groq(api_key=os.environ.get("GROQ_API_KEY"))
    model_id = model or os.environ.get("GROQ_MODEL", "openai/gpt-oss-20b")
    lang_instr = {
        "en": "Respond in clear English.",
        "hi": "Respond in clear Hindi (Devanagari script), keeping standard ML terms readable.",
        "hinglish": "Respond in natural Hinglish (Romanized Hindi mixed with English ML terms).",
    }.get(response_lang, "Respond in clear English.")

    ctx_block = "\n\n".join(
        f"[Video {c.get('number', c.get('lecture_id'))}: {c['title']} | {c['timestamp']}]\n{c['text']}"
        for c in context
    )
    prompt = f"""You are a teaching assistant for a multi-instructor ML & STEM lecture course.

Rules:
- Use ONLY the lecture excerpts below. Synthesize across multiple lectures when relevant.
- Cite evidence inline using the exact bracket format [Video X | MMmSSs] copied verbatim from the excerpt header. NEVER invent timestamps.
- If the question is ML/STEM-related but NOT supported by the excerpts below, reply ONLY: "{REFUSAL_UNCOVERED}"
- If the question is completely unrelated to ML/STEM courses, reply ONLY: "{REFUSAL_OFF_TOPIC}"
- {lang_instr}

LECTURE EXCERPTS:
{ctx_block}

QUESTION: {query}

ANSWER:"""

    t0 = time.perf_counter()
    text = ""
    budget = max_tokens
    for attempt in range(5):
        try:
            r = client.chat.completions.create(
                model=model_id,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.2,
                max_tokens=budget,
            )
            raw = (r.choices[0].message.content or "").strip()
            raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()
            if raw:
                text = raw
                break
            # Reasoning model exhausted budget -> double max_tokens on retry!
            budget = min(2400, budget * 2)
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                time.sleep(min(25, 4 * (attempt + 1)))
                continue
            raise

    llm_ms = round((time.perf_counter() - t0) * 1000)
    if not text:
        # Deterministic extractive fallback — NEVER return an empty answer!
        top = context[0]
        text = (
            f"Based on [Video {top.get('number', top.get('lecture_id'))} | {top['timestamp']}], "
            f"relevant lecture excerpt: {top['text'][:350]}..."
        )
    cite_check = verify_citations(text, context)
    is_refusal = text.strip().startswith((REFUSAL_UNCOVERED, REFUSAL_OFF_TOPIC))
    return {
        "answer": text,
        "is_refusal": is_refusal,
        "citation_check": cite_check,
        "llm_ms": llm_ms,
        "model": model_id,
        "response_lang": response_lang,
    }
