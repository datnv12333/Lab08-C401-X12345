"""
eval.py — Sprint 4: Evaluation & Scorecard
==========================================
Mục tiêu Sprint 4 (60 phút):
  - Chạy 10 test questions qua pipeline
  - Chấm điểm theo 4 metrics: Faithfulness, Relevance, Context Recall, Completeness
  - So sánh baseline vs variant
  - Ghi kết quả ra scorecard

Definition of Done Sprint 4:
  ✓ Demo chạy end-to-end (index → retrieve → answer → score)
  ✓ Scorecard trước và sau tuning
  ✓ A/B comparison: baseline vs variant với giải thích vì sao variant tốt hơn

A/B Rule: Chỉ đổi MỘT biến mỗi lần.
"""

import json
import csv
import re
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime

from rag_answer import rag_answer, call_llm

# =============================================================================
# CẤU HÌNH
# =============================================================================

TEST_QUESTIONS_PATH = Path(__file__).parent / "data" / "test_questions.json"
RESULTS_DIR = Path(__file__).parent / "results"

BASELINE_CONFIG = {
    "retrieval_mode": "dense",
    "top_k_search": 10,
    "top_k_select": 3,
    "use_rerank": False,
    "label": "baseline_dense",
}

VARIANT_CONFIG = {
    "retrieval_mode": "hybrid",
    "top_k_search": 10,
    "top_k_select": 3,
    "use_rerank": True,
    "label": "variant_hybrid_rerank",
}

# Số lần retry khi LLM trả về JSON lỗi
JUDGE_MAX_RETRIES = 2


def _load_questions(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Questions file phải là JSON array. Nhận: {type(data)}")
    return data


# =============================================================================
# LLM-AS-JUDGE — CORE
# =============================================================================

def _parse_judge_json(raw: str) -> Optional[Dict[str, Any]]:
    """
    Parse JSON từ LLM output. Chịu được markdown fence và whitespace thừa.
    Trả về None nếu không parse được.
    """
    # Bóc ```json ... ``` hoặc ``` ... ```
    fence = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", raw)
    text = fence.group(1) if fence else raw

    # Thử tìm object JSON đầu tiên trong text
    obj_match = re.search(r"\{[\s\S]+\}", text)
    if not obj_match:
        return None

    try:
        return json.loads(obj_match.group())
    except json.JSONDecodeError:
        # Thử sửa lỗi trailing comma đơn giản
        cleaned = re.sub(r",\s*([}\]])", r"\1", obj_match.group())
        try:
            return json.loads(cleaned)
        except json.JSONDecodeError:
            return None


def _judge_all_metrics(
    query: str,
    answer: str,
    context: str,
    expected_answer: str,
) -> Dict[str, Any]:
    """
    Gọi LLM một lần để chấm cả 4 metrics cùng lúc.
    Tiết kiệm API call so với gọi riêng từng metric.

    Trả về dict với 4 keys: faithfulness, relevance, context_recall, completeness.
    Mỗi key là {"score": int(1-5), "reason": str}.
    """
    prompt = f"""You are a senior RAG evaluation expert with deep experience in information retrieval, NLP, and QA system assessment. Your task is to rigorously evaluate a RAG (Retrieval-Augmented Generation) system's output across four quality dimensions.

---
## INPUT DATA

### Query (what the user asked)
{query}

### Retrieved Context (chunks retrieved by the RAG system)
{context}

### System Answer (what the RAG system generated)
{answer}

### Expected Answer / Ground Truth
{expected_answer if expected_answer else "(not provided — use your best judgment based on the query and context)"}

---
## YOUR EVALUATION TASK

You must score the System Answer on **4 metrics**. Read ALL sections carefully before scoring.
Think step-by-step for each metric: identify specific evidence, then assign a score.

---
## METRIC RUBRICS (read carefully before scoring)

### 1. FAITHFULNESS — "Does the Answer make things up?"
Measures: Are ALL factual claims in the System Answer directly supported by the Retrieved Context?
This metric is ONLY about the Answer vs. the Context — ignore whether the context itself is correct.

| Score | Criteria |
|-------|----------|
| 5 | Every single claim, number, name, and fact in the Answer can be traced to the Context. Zero hallucination. |
| 4 | Nearly all claims grounded; at most 1 minor unsupported detail (e.g., a filler phrase, not a factual claim). |
| 3 | Most claims grounded, but 1–2 factual statements cannot be verified from the Context. |
| 2 | Several claims contradict or go beyond the Context; the Answer is partially fabricated. |
| 1 | The Answer is largely or entirely fabricated — the Context does not support the core claims. |

⚠️ Watch for: numbers, dates, names, causal statements, and superlatives — these are common hallucination sites.

---
### 2. RELEVANCE — "Does the Answer actually answer the question?"
Measures: How well does the System Answer address the intent and specific asks of the Query?
Ignore whether the answer is correct — only judge if it's on-topic and responsive.

| Score | Criteria |
|-------|----------|
| 5 | Directly and completely addresses the query's core intent. No irrelevant content. |
| 4 | Addresses the main intent; minor tangential content or slight incompleteness. |
| 3 | Partially addresses the query — answers some aspects but misses or ignores others. |
| 2 | Mostly off-topic; only a small portion relates to the query. |
| 1 | Completely ignores the query or addresses an entirely different question. |

⚠️ Watch for: vague answers that seem relevant but never directly answer the question.

---
### 3. CONTEXT_RECALL — "Did the retrieval system find the right information?"
Measures: Does the Retrieved Context contain the information actually needed to answer the Query?
This is evaluated independently of the Answer — judge the Context against the Query (and Expected Answer if provided).

| Score | Criteria |
|-------|----------|
| 5 | The Context contains all key information needed to fully answer the Query. |
| 4 | The Context contains most needed information; only minor details are missing. |
| 3 | The Context contains some relevant information but has significant gaps. |
| 2 | The Context has minimal relevant information; mostly irrelevant chunks retrieved. |
| 1 | The Context is entirely irrelevant to the Query — retrieval completely failed. |

⚠️ If Expected Answer is provided: check whether its key facts appear in the Context.

---
### 4. COMPLETENESS — "Does the Answer cover everything it should?"
Measures: How thoroughly does the System Answer cover all key points that a complete answer should include?
If Expected Answer is provided: compare against it directly.
If not provided: judge based on what a complete answer to this Query would reasonably require.

| Score | Criteria |
|-------|----------|
| 5 | All key points and important details are covered. Nothing significant is missing. |
| 4 | All major points covered; only minor details or nuances are absent. |
| 3 | Core topic addressed but 1–2 important points or sub-questions are missing. |
| 2 | Only a fraction of the required content is present; major gaps throughout. |
| 1 | The answer is so incomplete it fails to meaningfully address the question. |

⚠️ Do NOT penalize for conciseness — a brief answer that hits all key points scores 5.

---
## SCORING RULES

1. **Score each metric independently** — a bad retrieval (low context_recall) should not automatically lower faithfulness.
2. **Be precise with evidence** — your reason must cite a specific observation, not a generic statement.
3. **Use the full 1–5 range** — do not default to 3 when unsure; commit to a score based on evidence.
4. **Reason first, score second** — mentally identify your evidence before assigning the number.

---
## OUTPUT FORMAT

Return ONLY a valid JSON object. No markdown fences, no explanation, no text before or after.
The "reason" field must be ONE specific sentence citing concrete evidence from the inputs.

{{
  "faithfulness":   {{"score": <int 1-5>, "reason": "<one specific sentence with evidence>"}},
  "relevance":      {{"score": <int 1-5>, "reason": "<one specific sentence with evidence>"}},
  "context_recall": {{"score": <int 1-5>, "reason": "<one specific sentence with evidence>"}},
  "completeness":   {{"score": <int 1-5>, "reason": "<one specific sentence with evidence>"}}
}}"""
#     prompt = f"""You are an expert RAG evaluation judge. Score the following RAG system output.

# ## Query
# {query}

# ## Retrieved Context (what the system retrieved)
# {context}

# ## System Answer
# {answer}

# ## Expected Answer (ground truth)
# {expected_answer if expected_answer else "(not provided)"}

# ---

# Rate each metric on a scale of 1–5 using ONLY the definitions below.
# Output a single JSON object — no markdown, no explanation outside the JSON.

# ### Metric Definitions

# **faithfulness** (1–5): Is every claim in the Answer grounded in the Retrieved Context?
#   5 = fully grounded  |  3 = mostly grounded, 1-2 unsupported claims  |  1 = answer fabricated

# **relevance** (1–5): Does the Answer actually address the Query?
#   5 = directly and completely answers  |  3 = partially on-topic  |  1 = off-topic

# **context_recall** (1–5): Does the Retrieved Context contain the information needed to answer the Query?
#   5 = context has all needed info  |  3 = partial info  |  1 = context irrelevant

# **completeness** (1–5): Does the Answer cover all key points in the Expected Answer?
#   5 = all key points covered  |  3 = major points covered, details missing  |  1 = most key points missing
#   (If expected answer is not provided, score based on whether the answer seems complete.)

# ### Required Output Format (strict JSON, no other text)
# {{
#   "faithfulness":    {{"score": <1-5>, "reason": "<one sentence>"}},
#   "relevance":       {{"score": <1-5>, "reason": "<one sentence>"}},
#   "context_recall":  {{"score": <1-5>, "reason": "<one sentence>"}},
#   "completeness":    {{"score": <1-5>, "reason": "<one sentence>"}}
# }}"""

    for attempt in range(1, JUDGE_MAX_RETRIES + 2):
        try:
            raw = call_llm(prompt, temperature=0.0, max_tokens=512)
            parsed = _parse_judge_json(raw)
            if parsed and all(k in parsed for k in ("faithfulness", "relevance", "context_recall", "completeness")):
                # Validate và clamp scores
                for key in ("faithfulness", "relevance", "context_recall", "completeness"):
                    entry = parsed[key]
                    if isinstance(entry, dict):
                        entry["score"] = max(1, min(5, int(entry.get("score", 3))))
                    else:
                        # LLM trả về số thay vì dict
                        parsed[key] = {"score": max(1, min(5, int(entry))), "reason": ""}
                return parsed
        except Exception as e:
            if attempt <= JUDGE_MAX_RETRIES:
                time.sleep(1)
            else:
                print(f"  [judge] LLM error after {attempt} attempts: {e}")

    # Fallback nếu tất cả retries đều thất bại
    return {
        k: {"score": None, "reason": "LLM judge failed"}
        for k in ("faithfulness", "relevance", "context_recall", "completeness")
    }


# =============================================================================
# SCORING FUNCTIONS (4 metrics)
# =============================================================================

def score_faithfulness(
    answer: str,
    chunks_used: List[Dict[str, Any]],
    _judge_cache: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Faithfulness: Câu trả lời có bám đúng retrieved context không?

    Dùng LLM-as-Judge. Nếu _judge_cache được truyền vào (từ _judge_all_metrics),
    dùng cache để tránh gọi LLM thêm lần nữa.
    """
    if _judge_cache and "faithfulness" in _judge_cache:
        entry = _judge_cache["faithfulness"]
        return {"score": entry.get("score"), "notes": entry.get("reason", "")}

    # Standalone call
    context = "\n\n".join(c.get("text", "")[:300] for c in chunks_used)
    result = _judge_all_metrics("(see faithfulness only)", answer, context, "")
    entry = result.get("faithfulness", {})
    return {"score": entry.get("score"), "notes": entry.get("reason", "")}


def score_answer_relevance(
    query: str,
    answer: str,
    _judge_cache: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Answer Relevance: Answer có trả lời đúng câu hỏi không?
    """
    if _judge_cache and "relevance" in _judge_cache:
        entry = _judge_cache["relevance"]
        return {"score": entry.get("score"), "notes": entry.get("reason", "")}

    result = _judge_all_metrics(query, answer, "", "")
    entry = result.get("relevance", {})
    return {"score": entry.get("score"), "notes": entry.get("reason", "")}


def score_context_recall(
    chunks_used: List[Dict[str, Any]],
    expected_sources: List[str],
    _judge_cache: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Context Recall: Retriever có mang về đủ evidence cần thiết không?

    Kết hợp 2 tín hiệu:
    - Heuristic: kiểm tra expected_sources có trong retrieved chunks (nhanh, deterministic)
    - LLM: chấm dựa trên nội dung thực tế của context (nếu có judge cache)

    Score cuối = trung bình có trọng số (heuristic 60% + LLM 40%).
    Nếu không có expected_sources, dùng LLM score.
    """
    retrieved_sources = {
        c.get("metadata", {}).get("source", "")
        for c in chunks_used
    }

    # ── Heuristic source-matching ─────────────────────────────────────────────
    heuristic_score: Optional[float] = None
    found = 0
    missing: List[str] = []

    if expected_sources:
        for expected in expected_sources:
            expected_stem = Path(expected).stem.lower()
            if any(expected_stem in r.lower() for r in retrieved_sources):
                found += 1
            else:
                missing.append(expected)
        recall_ratio = found / len(expected_sources)
        heuristic_score = round(recall_ratio * 4) + 1   # map [0,1] → [1,5]
        heuristic_score = max(1, min(5, heuristic_score))

    # ── LLM judge score ───────────────────────────────────────────────────────
    llm_score: Optional[int] = None
    llm_reason = ""
    if _judge_cache and "context_recall" in _judge_cache:
        entry = _judge_cache["context_recall"]
        llm_score = entry.get("score")
        llm_reason = entry.get("reason", "")

    # ── Kết hợp ───────────────────────────────────────────────────────────────
    if heuristic_score is not None and llm_score is not None:
        final_score = round(0.6 * heuristic_score + 0.4 * llm_score)
    elif heuristic_score is not None:
        final_score = heuristic_score
    elif llm_score is not None:
        final_score = llm_score
    else:
        final_score = None

    notes_parts = []
    if expected_sources:
        notes_parts.append(f"source match {found}/{len(expected_sources)}")
        if missing:
            notes_parts.append(f"missing: {missing}")
    if llm_reason:
        notes_parts.append(f"judge: {llm_reason}")

    return {
        "score": final_score,
        "recall": found / len(expected_sources) if expected_sources else None,
        "found": found,
        "missing": missing,
        "notes": " | ".join(notes_parts) if notes_parts else "no expected sources",
    }


def score_completeness(
    query: str,
    answer: str,
    expected_answer: str,
    _judge_cache: Optional[Dict] = None,
) -> Dict[str, Any]:
    """
    Completeness: Answer có bao phủ đủ thông tin so với expected_answer không?
    """
    if _judge_cache and "completeness" in _judge_cache:
        entry = _judge_cache["completeness"]
        return {"score": entry.get("score"), "notes": entry.get("reason", "")}

    result = _judge_all_metrics(query, answer, "", expected_answer)
    entry = result.get("completeness", {})
    return {"score": entry.get("score"), "notes": entry.get("reason", "")}


# =============================================================================
# SCORECARD RUNNER
# =============================================================================

def run_scorecard(
    config: Dict[str, Any],
    test_questions: Optional[List[Dict]] = None,
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """
    Chạy toàn bộ test questions qua pipeline và chấm điểm bằng LLM-as-Judge.

    Args:
        config:         Pipeline config (retrieval_mode, top_k, use_rerank, label, ...)
        test_questions: List câu hỏi; load từ TEST_QUESTIONS_PATH nếu None
        verbose:        In kết quả từng câu

    Returns:
        List[dict] — mỗi item là một row trong scorecard
    """
    if test_questions is None:
        test_questions = _load_questions(TEST_QUESTIONS_PATH)

    label = config.get("label", "unnamed")
    results: List[Dict[str, Any]] = []

    print(f"\n{'='*70}")
    print(f"Scorecard: {label}")
    print(f"Config   : retrieval={config.get('retrieval_mode')} | "
          f"top_k={config.get('top_k_search')}→{config.get('top_k_select')} | "
          f"rerank={config.get('use_rerank')} | "
          f"transform={config.get('query_transform')}")
    print("=" * 70)

    for q in test_questions:
        qid      = q["id"]
        query    = q["question"]
        expected = q.get("expected_answer", "")
        sources  = q.get("expected_sources", [])
        category = q.get("category", "")
        difficulty = q.get("difficulty", "")
        points = q.get("points")
        rag_skill_tested = q.get("rag_skill_tested", "")
        grading_criteria = q.get("grading_criteria")
        failure_modes = q.get("failure_modes")

        if verbose:
            print(f"\n[{qid}] {query}")
            if difficulty:
                print(f"  Difficulty: {difficulty}")
            if rag_skill_tested:
                print(f"  Skill     : {rag_skill_tested}")
            if isinstance(points, (int, float)):
                print(f"  Points    : {points}")
            if isinstance(grading_criteria, list) and grading_criteria:
                print("  Criteria  : " + " | ".join(str(x) for x in grading_criteria))
            if isinstance(failure_modes, list) and failure_modes:
                print("  Failure   : " + " | ".join(str(x) for x in failure_modes))

        # ── Bước 1: Gọi RAG pipeline ─────────────────────────────────────────
        t0 = time.perf_counter()
        answer       = ""
        chunks_used  = []
        rag_latency  = 0.0
        rag_error    = ""

        try:
            res = rag_answer(
                query=query,
                retrieval_mode=config.get("retrieval_mode", "dense"),
                top_k_search=config.get("top_k_search", 10),
                top_k_select=config.get("top_k_select", 3),
                use_rerank=config.get("use_rerank", False),
                query_transform=config.get("query_transform"),
                verbose=False,
            )
            answer      = res["answer"]
            chunks_used = res["chunks_used"]
            rag_latency = res["latency_ms"]
        except Exception as e:
            answer    = f"PIPELINE_ERROR: {e}"
            rag_error = str(e)

        if verbose:
            print(f"  Answer ({rag_latency:.0f}ms): {answer[:120]}{'...' if len(answer) > 120 else ''}")

        # ── Bước 2: Chuẩn bị context string cho judge ────────────────────────
        context_for_judge = "\n\n".join(
            f"[{i+1}] {c.get('metadata', {}).get('source', '')} | "
            f"{c.get('metadata', {}).get('section', '')}\n{c.get('text', '')[:400]}"
            for i, c in enumerate(chunks_used)
        )

        # ── Bước 3: Gọi LLM-as-Judge một lần cho tất cả 4 metrics ───────────
        judge_cache: Dict[str, Any] = {}
        if answer and not rag_error:
            judge_cache = _judge_all_metrics(query, answer, context_for_judge, expected)
            if verbose:
                scores_str = " | ".join(
                    f"{k[:5]}={judge_cache.get(k, {}).get('score', '?')}"
                    for k in ("faithfulness", "relevance", "context_recall", "completeness")
                )
                print(f"  Judge  : {scores_str}")

        # ── Bước 4: Chấm từng metric ─────────────────────────────────────────
        faith    = score_faithfulness(answer, chunks_used, judge_cache)
        relevance = score_answer_relevance(query, answer, judge_cache)
        recall   = score_context_recall(chunks_used, sources, judge_cache)
        complete = score_completeness(query, answer, expected, judge_cache)

        row: Dict[str, Any] = {
            # Câu hỏi
            "id":               qid,
            "category":         category,
            "difficulty":       difficulty,
            "points":           points,
            "rag_skill_tested": rag_skill_tested,
            "query":            query,
            "expected_answer":  expected,
            "expected_sources": ", ".join(sources),
            # Pipeline output
            "answer":           answer,
            "rag_latency_ms":   rag_latency,
            "rag_error":        rag_error,
            # Scores
            "faithfulness":          faith["score"],
            "faithfulness_notes":    faith["notes"],
            "relevance":             relevance["score"],
            "relevance_notes":       relevance["notes"],
            "context_recall":        recall["score"],
            "context_recall_notes":  recall["notes"],
            "completeness":          complete["score"],
            "completeness_notes":    complete["notes"],
            # Config
            "config_label":     label,
            "config_mode":      config.get("retrieval_mode"),
            "config_rerank":    config.get("use_rerank"),
            "config_transform": config.get("query_transform"),
        }
        results.append(row)

    # ── Tính average scores ───────────────────────────────────────────────────
    _print_averages(results, label)
    return results


def _print_averages(results: List[Dict], label: str) -> None:
    """In bảng average scores sau khi chạy xong."""
    metrics = ["faithfulness", "relevance", "context_recall", "completeness"]
    print(f"\n{'─'*50}")
    print(f"Summary — {label}")
    print(f"{'─'*50}")
    total_scored = 0
    for metric in metrics:
        scores = [r[metric] for r in results if isinstance(r.get(metric), (int, float))]
        if scores:
            avg = sum(scores) / len(scores)
            bar = "█" * round(avg) + "░" * (5 - round(avg))
            print(f"  {metric:<20} {bar}  {avg:.2f}/5  (n={len(scores)})")
            total_scored += len(scores)
        else:
            print(f"  {metric:<20} N/A")
    print(f"{'─'*50}")
    print(f"  Total questions: {len(results)}  |  Scored cells: {total_scored}")


# =============================================================================
# A/B COMPARISON
# =============================================================================

def compare_ab(
    baseline_results: List[Dict],
    variant_results: List[Dict],
    output_csv: Optional[str] = "ab_comparison.csv",
    output_md: Optional[str] = "ab_comparison.md",
) -> str:
    """
    So sánh baseline vs variant theo từng câu hỏi và tổng thể.

    Returns:
        str — Markdown report của comparison.
    """
    metrics = ["faithfulness", "relevance", "context_recall", "completeness"]

    b_label = baseline_results[0].get("config_label", "baseline") if baseline_results else "baseline"
    v_label = variant_results[0].get("config_label", "variant")   if variant_results  else "variant"

    # ── Console summary ───────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print(f"A/B Comparison:  {b_label}  vs  {v_label}")
    print("=" * 70)
    print(f"\n{'Metric':<22} {'Baseline':>10} {'Variant':>10} {'Delta':>8} {'Winner':>10}")
    print("─" * 65)

    metric_rows: List[Dict] = []
    for metric in metrics:
        b_vals = [r[metric] for r in baseline_results if isinstance(r.get(metric), (int, float))]
        v_vals = [r[metric] for r in variant_results  if isinstance(r.get(metric), (int, float))]

        b_avg = sum(b_vals) / len(b_vals) if b_vals else None
        v_avg = sum(v_vals) / len(v_vals) if v_vals else None
        delta = (v_avg - b_avg) if (b_avg is not None and v_avg is not None) else None

        b_str = f"{b_avg:.2f}" if b_avg is not None else "N/A"
        v_str = f"{v_avg:.2f}" if v_avg is not None else "N/A"
        d_str = f"{delta:+.2f}" if delta is not None else "N/A"

        if delta is None:
            winner = "N/A"
        elif delta > 0.1:
            winner = "✓ Variant"
        elif delta < -0.1:
            winner = "✓ Baseline"
        else:
            winner = "≈ Tie"

        print(f"  {metric:<20} {b_str:>10} {v_str:>10} {d_str:>8} {winner:>10}")
        metric_rows.append({
            "metric": metric,
            "baseline": b_avg, "variant": v_avg,
            "delta": delta, "winner": winner,
        })

    # ── Per-question breakdown ────────────────────────────────────────────────
    print(f"\n{'ID':<6} {'Category':<14}", end="")
    for m in metrics:
        print(f"  B/{m[:3].upper()} V/{m[:3].upper()}", end="")
    print("  Better?")
    print("─" * 80)

    b_by_id = {r["id"]: r for r in baseline_results}
    v_by_id = {r["id"]: r for r in variant_results}
    all_ids = sorted(set(b_by_id) | set(v_by_id))

    per_question_rows: List[Dict] = []
    for qid in all_ids:
        b = b_by_id.get(qid, {})
        v = v_by_id.get(qid, {})

        b_total = sum(b.get(m) or 0 for m in metrics)
        v_total = sum(v.get(m) or 0 for m in metrics)
        better  = "Variant" if v_total > b_total else ("Baseline" if b_total > v_total else "Tie")

        print(f"{qid:<6} {b.get('category', ''):<14}", end="")
        for m in metrics:
            bv = b.get(m, "-")
            vv = v.get(m, "-")
            print(f"  {str(bv):>4}/{str(vv):<4}", end="")
        print(f"  {better}")

        per_question_rows.append({
            "id": qid,
            "query": b.get("query", v.get("query", "")),
            "category": b.get("category", v.get("category", "")),
            "b_answer": b.get("answer", ""),
            "v_answer": v.get("answer", ""),
            "better": better,
            **{f"b_{m}": b.get(m) for m in metrics},
            **{f"v_{m}": v.get(m) for m in metrics},
        })

    # ── Observations ──────────────────────────────────────────────────────────
    variant_wins   = sum(1 for r in per_question_rows if r["better"] == "Variant")
    baseline_wins  = sum(1 for r in per_question_rows if r["better"] == "Baseline")
    ties           = len(per_question_rows) - variant_wins - baseline_wins

    print(f"\nQuestion-level: Variant wins {variant_wins} | Baseline wins {baseline_wins} | Ties {ties}")

    # ── Export CSV ────────────────────────────────────────────────────────────
    if output_csv:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        csv_path = RESULTS_DIR / output_csv
        combined = baseline_results + variant_results
        if combined:
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(combined[0].keys()))
                writer.writeheader()
                writer.writerows(combined)
            print(f"CSV saved → {csv_path}")

    # ── Build Markdown report ─────────────────────────────────────────────────
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    md_lines = [
        f"# A/B Comparison: {b_label} vs {v_label}",
        f"_Generated: {timestamp}_",
        "",
        "## Metric Summary",
        "",
        "| Metric | Baseline | Variant | Delta | Winner |",
        "|--------|----------|---------|-------|--------|",
    ]
    for row in metric_rows:
        b_s = f"{row['baseline']:.2f}" if row['baseline'] else "N/A"
        v_s = f"{row['variant']:.2f}"  if row['variant']  else "N/A"
        d_s = f"{row['delta']:+.2f}"   if row['delta']    else "N/A"
        md_lines.append(
            f"| {row['metric'].replace('_',' ').title()} | {b_s} | {v_s} | {d_s} | {row['winner']} |"
        )

    md_lines += [
        "",
        "## Per-Question Breakdown",
        "",
        "| ID | Category | Query | Baseline (F/R/Rc/C) | Variant (F/R/Rc/C) | Better |",
        "|----|----------|-------|--------------------|--------------------|--------|",
    ]
    for row in per_question_rows:
        b_scores = "/".join(str(row.get(f"b_{m}", "?")) for m in metrics)
        v_scores = "/".join(str(row.get(f"v_{m}", "?")) for m in metrics)
        query_short = row["query"][:60].replace("|", "│")
        md_lines.append(
            f"| {row['id']} | {row['category']} | {query_short} | {b_scores} | {v_scores} | {row['better']} |"
        )

    md_lines += [
        "",
        "## Analysis",
        "",
        f"- **Variant wins**: {variant_wins}/{len(per_question_rows)} questions",
        f"- **Baseline wins**: {baseline_wins}/{len(per_question_rows)} questions",
        f"- **Ties**: {ties}/{len(per_question_rows)} questions",
        "",
        "### Questions Where Variant Excels",
        "",
    ]

    for row in per_question_rows:
        if row["better"] == "Variant":
            delta_sum = sum(
                (row.get(f"v_{m}") or 0) - (row.get(f"b_{m}") or 0) for m in metrics
            )
            md_lines.append(f"- **[{row['id']}]** {row['query'][:80]} (Δ={delta_sum:+d})")

    md_lines += [
        "",
        "### Questions Where Baseline Excels",
        "",
    ]
    for row in per_question_rows:
        if row["better"] == "Baseline":
            delta_sum = sum(
                (row.get(f"v_{m}") or 0) - (row.get(f"b_{m}") or 0) for m in metrics
            )
            md_lines.append(f"- **[{row['id']}]** {row['query'][:80]} (Δ={delta_sum:+d})")

    md_lines += [
        "",
        "## Takeaways",
        "",
        "TODO: Điền nhận xét của nhóm vào đây sau khi xem kết quả.",
        "",
        "- Variant tốt hơn baseline ở **câu nào**? Vì sao?",
        "- Biến nào (hybrid / rerank / transform) đóng góp nhiều nhất?",
        "- Có câu nào variant lại kém hơn không? Nguyên nhân?",
    ]

    md_report = "\n".join(md_lines)

    if output_md:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        md_path = RESULTS_DIR / output_md
        md_path.write_text(md_report, encoding="utf-8")
        print(f"MD  saved → {md_path}")

    return md_report


# =============================================================================
# SCORECARD SUMMARY (Markdown)
# =============================================================================

def generate_scorecard_summary(results: List[Dict], label: str) -> str:
    """
    Tạo Markdown scorecard cho một run.
    """
    metrics    = ["faithfulness", "relevance", "context_recall", "completeness"]
    averages   = {}
    for m in metrics:
        vals = [r[m] for r in results if isinstance(r.get(m), (int, float))]
        averages[m] = sum(vals) / len(vals) if vals else None

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    config_note = ""
    if results:
        r0 = results[0]
        config_note = (
            f"retrieval={r0.get('config_mode')} | "
            f"rerank={r0.get('config_rerank')} | "
            f"transform={r0.get('config_transform')}"
        )

    lines = [
        f"# Scorecard: {label}",
        f"_Generated: {timestamp}_",
        f"_Config: {config_note}_",
        "",
        "## Summary",
        "",
        "| Metric | Avg Score | Bar |",
        "|--------|-----------|-----|",
    ]
    for m, avg in averages.items():
        avg_s = f"{avg:.2f}/5" if avg else "N/A"
        bar   = ("█" * round(avg) + "░" * (5 - round(avg))) if avg else "─────"
        lines.append(f"| {m.replace('_',' ').title()} | {avg_s} | {bar} |")

    lines += [
        "",
        "## Per-Question Results",
        "",
        "| ID | Category | F | R | Rc | C | Answer Preview |",
        "|----|----------|---|---|----|---|----------------|",
    ]
    for r in results:
        preview = (r.get("answer") or "")[:60].replace("\n", " ").replace("|", "│")
        lines.append(
            f"| {r['id']} | {r.get('category','')} | "
            f"{r.get('faithfulness','?')} | {r.get('relevance','?')} | "
            f"{r.get('context_recall','?')} | {r.get('completeness','?')} | "
            f"{preview} |"
        )

    lines += [
        "",
        "_F=Faithfulness, R=Relevance, Rc=Context Recall, C=Completeness (all 1–5)_",
    ]
    return "\n".join(lines)


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("Sprint 4: Evaluation & Scorecard")
    print("=" * 70)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--questions",
        type=str,
        default=str(TEST_QUESTIONS_PATH),
        help="Path tới file JSON questions (test_questions.json hoặc grading_questions.json)",
    )
    parser.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help="Prefix cho tên file output trong thư mục results/ (mặc định = stem của questions file)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Chạy giới hạn N câu đầu (0 = chạy hết)",
    )
    args = parser.parse_args()

    questions_path = Path(args.questions)
    use_standard_names = (args.out_prefix.strip() == "") and (questions_path.name == "test_questions.json")
    out_prefix = "" if use_standard_names else (args.out_prefix.strip() or questions_path.stem)

    # ── Load test questions ───────────────────────────────────────────────────
    print(f"\nLoading: {questions_path}")
    try:
        test_questions = _load_questions(questions_path)
        if args.limit and args.limit > 0:
            test_questions = test_questions[: args.limit]
        print(f"Loaded {len(test_questions)} questions")
        for q in test_questions[:3]:
            print(f"  [{q['id']}] {q['question']} ({q.get('category','')})")
        if len(test_questions) > 3:
            print(f"  ... (+{len(test_questions)-3} more)")
    except FileNotFoundError:
        print(f"ERROR: {questions_path} not found!")
        print("Tạo file data/test_questions.json với format:")
        print(json.dumps([{
            "id": "Q01", "category": "sla",
            "question": "SLA xử lý ticket P1 là bao lâu?",
            "expected_answer": "4 giờ",
            "expected_sources": ["sla-policy.txt"],
        }], ensure_ascii=False, indent=2))
        raise SystemExit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # ── Sprint 4.1: Baseline ──────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Step 1/3: Baseline scorecard")
    baseline_results = run_scorecard(
        config=BASELINE_CONFIG,
        test_questions=test_questions,
        verbose=True,
    )
    baseline_md = generate_scorecard_summary(baseline_results, BASELINE_CONFIG["label"])
    b_path = RESULTS_DIR / ("scorecard_baseline.md" if use_standard_names else f"scorecard_{out_prefix}_baseline.md")
    b_path.write_text(baseline_md, encoding="utf-8")
    print(f"Saved → {b_path}")

    # ── Sprint 4.2: Variant ───────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Step 2/3: Variant scorecard")
    variant_results = run_scorecard(
        config=VARIANT_CONFIG,
        test_questions=test_questions,
        verbose=True,
    )
    variant_md = generate_scorecard_summary(variant_results, VARIANT_CONFIG["label"])
    v_path = RESULTS_DIR / ("scorecard_variant.md" if use_standard_names else f"scorecard_{out_prefix}_variant.md")
    v_path.write_text(variant_md, encoding="utf-8")
    print(f"Saved → {v_path}")

    # ── Sprint 4.3: A/B Comparison ────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("Step 3/3: A/B Comparison")
    ab_md = compare_ab(
        baseline_results,
        variant_results,
        output_csv=("ab_comparison.csv" if use_standard_names else f"ab_{out_prefix}.csv"),
        output_md=("ab_comparison.md" if use_standard_names else f"ab_{out_prefix}.md"),
    )

    # ── Final checklist ───────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("Sprint 4 — Checklist")
    print("=" * 70)
    print(f"  ✓ Baseline scorecard   → {b_path}")
    print(f"  ✓ Variant scorecard    → {v_path}")
    if use_standard_names:
        print(f"  ✓ A/B comparison CSV   → {RESULTS_DIR}/ab_comparison.csv")
        print(f"  ✓ A/B comparison MD    → {RESULTS_DIR}/ab_comparison.md")
    else:
        print(f"  ✓ A/B comparison CSV   → {RESULTS_DIR}/ab_{out_prefix}.csv")
        print(f"  ✓ A/B comparison MD    → {RESULTS_DIR}/ab_{out_prefix}.md")
    print()
    print("Việc còn lại:")
    if use_standard_names:
        print("  • Xem results/ab_comparison.md, điền phần 'Takeaways' với nhận xét của nhóm")
    else:
        print(f"  • Xem results/ab_{out_prefix}.md, điền phần 'Takeaways' với nhận xét của nhóm")
    print("  • Copy kết quả vào docs/tuning-log.md")
    print("  • Nếu variant chưa tốt hơn → thử đổi 1 biến khác (A/B Rule)")
