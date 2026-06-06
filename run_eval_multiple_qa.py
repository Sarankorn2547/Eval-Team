"""Pipeline entry-point for running OpenThaiEval evaluation.

Loads questions via OpenThaiEvalLoader, sends them to a self-hosted
OpenAI-compatible LLM endpoint (e.g. Typhoon / vLLM), extracts answers,
compares against ground truth, and saves per-category accuracy results.

Usage:
    # Full a_level run against local vLLM
    python run_eval_multiple_qa.py --base_url http://localhost:8000/v1 --model typhoon

    # Quick test with 5 questions
    python run_eval_multiple_qa.py --base_url http://localhost:8000/v1 --model typhoon --limit 5

    # Chain-of-thought prompting
    python run_eval_multiple_qa.py --strategy cot --limit 10

    # Specific exam type
    python run_eval_multiple_qa.py --exam_type onet_m6_thai
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from openai import OpenAI, APIError

from LOADER.OpenThaiEvalLoader import EXAM_TYPES, OpenThaiEvalLoader


# ---------------------------------------------------------------------------
# Prompting
# ---------------------------------------------------------------------------

def create_prompt(sample: dict, strategy: str = "direct") -> str:
    """Build the user-message prompt from a question sample.

    Strategies
    ----------
    direct   : instruction + input + "คำตอบ:"
    cot      : same but asks the model to explain reasoning first
    few_shot : prepends a single demonstration example
    """
    if strategy == "direct":
        return f"""{sample['instruction']}

{sample['input']}

คำตอบ:"""

    if strategy == "cot":
        return f"""{sample['instruction']}

{sample['input']}

ให้อธิบายขั้นตอนการคิดก่อนตอบ:
ขั้นตอนการคิด:"""

    if strategy == "few_shot":
        return f"""ตัวอย่าง:
คำถาม: เลือกคำตอบที่ถูกต้อง
(1) ตัวเลือก A
(2) ตัวเลือก B
คำตอบ: (1)

คำถาม: {sample['instruction']}
{sample['input']}
คำตอบ:"""

    # Fallback: bare instruction
    return sample["instruction"]


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

_ANSWER_RE = re.compile(r"\([1-5]\)")
_LEADING_DIGIT_RE = re.compile(r"^[1-5]")


def extract_answer(generated_text: str) -> str:
    """Extract a normalised answer like ``(3)`` from raw LLM output.

    Priority:
      1. First occurrence of ``(1)``–``(5)``
      2. Leading bare digit ``1``–``5``  → wrapped as ``(n)``
      3. First 10 characters (last resort)
    """
    match = _ANSWER_RE.search(generated_text)
    if match:
        return match.group()

    match = _LEADING_DIGIT_RE.search(generated_text.strip())
    if match:
        return f"({match.group()})"

    return generated_text.strip()[:10]


# ---------------------------------------------------------------------------
# Tokenisation helper (uses the vLLM /tokenize endpoint)
# ---------------------------------------------------------------------------

def _count_tokens(client: OpenAI, model: str, text: str) -> int:
    """Return the exact token count for *text* via the vLLM ``/tokenize`` endpoint."""
    resp = client.post(
        "/tokenize",
        body={"model": model, "prompt": text},
    )
    data = resp.json() if hasattr(resp, "json") else resp
    if isinstance(data, dict) and "count" in data:
        return data["count"]
    # Fallback: very conservative estimate (~1.5 tokens per char for Thai).
    return max(1, int(len(text) * 1.5))


# ---------------------------------------------------------------------------
# LLM call
# ---------------------------------------------------------------------------

def _truncate_to_char_limit(text: str, max_chars: int) -> str:
    """Truncate *text* to at most *max_chars*, appending a marker."""
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "\n[...truncated...]"


def call_llm(
    client: OpenAI,
    model: str | None,
    prompt: str,
    max_tokens: int = 32,
    max_model_len: int = 512,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> tuple[str, bool]:
    """Send *prompt* to the completions endpoint and return ``(text, truncated)``.

    If the prompt is too long for the model's context window it is
    automatically truncated from the end so that
    ``prompt_tokens + max_tokens <= max_model_len``.

    On transient API errors the request is retried up to *max_retries*
    times with *retry_delay* seconds between attempts.
    """
    model_name = model or ""
    max_prompt_tokens = max_model_len - max_tokens
    truncated = False

    # Get exact token count from the model and truncate if necessary.
    if model_name:
        try:
            tok_count = _count_tokens(client, model_name, prompt)
        except Exception:
            tok_count = int(len(prompt) * 1.5)  # conservative fallback

        if tok_count > max_prompt_tokens:
            # Binary-search-ish approach: estimate chars from token ratio,
            # then verify with the tokenizer.
            ratio = tok_count / max(len(prompt), 1)
            target_chars = int(max_prompt_tokens / ratio) - 10  # safety margin
            target_chars = max(target_chars, 50)
            prompt = _truncate_to_char_limit(prompt, target_chars)
            truncated = True

    # Attempt with retry loop.
    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            return _do_completion(client, model, prompt, max_tokens), truncated
        except APIError as exc:
            last_exc = exc
            # On context-length errors, truncate and retry immediately
            # (no point waiting — the prompt won't shrink on its own).
            if "maximum context length" in str(exc):
                safe_chars = max(50, int(len(prompt) * 0.5))
                prompt = _truncate_to_char_limit(prompt, safe_chars)
                truncated = True
                continue
            # Transient error — wait then retry.
            if attempt < max_retries:
                print(f"    [retry {attempt}/{max_retries}] q error: {exc}  "
                      f"retrying in {retry_delay}s...")
                time.sleep(retry_delay)

    # All retries exhausted; one last aggressive truncation attempt.
    if last_exc and "maximum context length" in str(last_exc):
        safe_chars = max(50, int(len(prompt) * 0.3))
        prompt = _truncate_to_char_limit(prompt, safe_chars)
        return _do_completion(client, model, prompt, max_tokens), True

    raise last_exc  # type: ignore[misc]


def _do_completion(client: OpenAI, model: str | None, prompt: str, max_tokens: int) -> str:
    """Single completion request."""
    kwargs: dict[str, Any] = {
        "prompt": prompt,
        "max_tokens": max_tokens,
    }
    if model:
        kwargs["model"] = model

    response = client.completions.create(**kwargs)
    return response.choices[0].text or ""


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(
    loader: OpenThaiEvalLoader,
    client: OpenAI,
    args: argparse.Namespace,
) -> list[dict]:
    """Iterate over *loader*, call the LLM, and collect per-question results."""
    results: list[dict] = []
    correct = 0
    total = 0
    errors = 0

    n_questions = min(len(loader), args.limit) if args.limit else len(loader)

    print(f"\n{'='*60}")
    print(f"  Evaluating {n_questions} questions  (strategy={args.strategy})")
    print(f"{'='*60}\n")

    for idx, sample in enumerate(loader):
        if args.limit and idx >= args.limit:
            break

        prompt = create_prompt(sample, args.strategy)

        try:
            raw_response, was_truncated = call_llm(
                client, args.model, prompt,
                max_tokens=args.max_tokens,
                max_model_len=args.max_model_len,
                max_retries=args.max_retries,
                retry_delay=args.retry_delay,
            )
        except APIError as exc:
            errors += 1
            print(f"  [ERROR] q={sample['question_id']}  {exc}")
            results.append({
                "question_id": sample["question_id"],
                "exam_type": sample["exam_type"],
                "predicted": "",
                "ground_truth": sample["result"],
                "correct": False,
                "truncated": False,
                "raw_response": str(exc),
            })
            total += 1
            continue

        predicted = extract_answer(raw_response)
        ground_truth = sample["result"].strip()
        is_correct = predicted == ground_truth

        if is_correct:
            correct += 1
        total += 1

        results.append({
            "question_id": sample["question_id"],
            "exam_type": sample["exam_type"],
            "predicted": predicted,
            "ground_truth": ground_truth,
            "correct": is_correct,
            "truncated": was_truncated,
            "raw_response": raw_response,
        })

        # Progress every 50 questions
        if (idx + 1) % 50 == 0:
            acc = correct / total if total else 0
            print(f"  Progress: {idx + 1}/{n_questions}  Accuracy: {acc:.2%}  Errors: {errors}")

    print(f"\n  Final: {correct}/{total} correct  ({correct/total:.2%})  errors={errors}")
    return results


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def compute_metrics(results: list[dict]) -> dict[str, Any]:
    """Compute overall and per-exam-type accuracy."""
    overall_correct = sum(1 for r in results if r["correct"])
    total = len(results)

    category: dict[str, dict[str, Any]] = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in results:
        et = r["exam_type"]
        category[et]["total"] += 1
        if r["correct"]:
            category[et]["correct"] += 1

    category_analysis = {}
    for et in sorted(category):
        s = category[et]
        category_analysis[et] = {
            "accuracy": s["correct"] / s["total"] if s["total"] else 0,
            "correct": s["correct"],
            "total": s["total"],
        }

    return {
        "overall_accuracy": overall_correct / total if total else 0,
        "total_questions": total,
        "total_correct": overall_correct,
        "category_analysis": category_analysis,
    }


def print_metrics(metrics: dict[str, Any]) -> None:
    """Pretty-print evaluation metrics."""
    print(f"\n{'='*60}")
    print(f"  Overall Accuracy: {metrics['overall_accuracy']:.2%}  "
          f"({metrics['total_correct']}/{metrics['total_questions']})")
    print(f"{'='*60}")

    if metrics["category_analysis"]:
        print(f"\n  {'Exam Type':30} {'Accuracy':>10}  {'Correct/Total'}")
        print(f"  {'-'*55}")
        for et, info in metrics["category_analysis"].items():
            print(f"  {et:30} {info['accuracy']:>9.2%}  {info['correct']:>4}/{info['total']:<4}")


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_results(
    results: list[dict],
    metrics: dict[str, Any],
    args: argparse.Namespace,
) -> Path:
    """Write JSON results file and return its path."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    filename = f"{timestamp}_{args.exam_type}_results.json"
    out_path = output_dir / filename

    payload = {
        "timestamp": timestamp,
        "config": {
            "exam_type": args.exam_type,
            "answerable_only": args.answerable_only,
            "strategy": args.strategy,
            "base_url": args.base_url,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "max_model_len": args.max_model_len,
            "max_retries": args.max_retries,
            "retry_delay": args.retry_delay,
            "limit": args.limit,
        },
        "metrics": metrics,
        "detailed_results": results,
    }

    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    return out_path


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_data(args: argparse.Namespace) -> OpenThaiEvalLoader:
    """Instantiate and return the data loader."""
    loader = OpenThaiEvalLoader(
        data_path=args.data_path,
        exam_type=args.exam_type,
        answerable_only=args.answerable_only,
    )
    print(f"[load] exam_type={args.exam_type!r}  answerable_only={args.answerable_only}")
    print(f"[load] {len(loader)} questions across {len(loader.exam_types())} exam type(s)")
    return loader


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the OpenThaiEval evaluation pipeline.",
    )

    # Data
    parser.add_argument(
        "--data_path", type=str,
        default=str(Path(__file__).resolve().parent / "DATASET" / "openthaieval" / "data" / "test.parquet"),
        help="Path to test.parquet (default: DATASET/openthaieval/data/test.parquet).",
    )
    parser.add_argument(
        "--exam_type", type=str, default="a_level",
        choices=sorted(EXAM_TYPES),
        help="Exam type to evaluate (default: a_level).",
    )
    parser.add_argument(
        "--answerable_only", action="store_true",
        help="Only include answerable questions.",
    )

    # LLM endpoint
    parser.add_argument(
        "--base_url", type=str, default="http://127.0.0.1:8001/v1",
        help="OpenAI-compatible base URL for the self-hosted LLM (default: http://127.0.0.1:8001/v1).",
    )
    parser.add_argument(
        "--api_key", type=str, default=None,
        help="API key (default: OPENAI_API_KEY env var, or 'dummy').",
    )
    parser.add_argument(
        "--model", type=str, default="datathai-smoke",
        help="Model name to pass to the API endpoint (default: datathai-smoke).",
    )

    # Generation
    parser.add_argument(
        "--strategy", type=str, default="direct",
        choices=["direct", "cot", "few_shot"],
        help="Prompting strategy (default: direct).",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=32,
        help="Max tokens for LLM generation (default: 32).",
    )
    parser.add_argument(
        "--max_model_len", type=int, default=512,
        help="Maximum context length of the model in tokens (default: 512). "
             "Used to auto-reduce max_tokens when a prompt is too long.",
    )
    parser.add_argument(
        "--max_retries", type=int, default=3,
        help="Max retry attempts per question on API errors (default: 3).",
    )
    parser.add_argument(
        "--retry_delay", type=float, default=2.0,
        help="Seconds to wait between retries (default: 2.0).",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Cap number of questions (for quick testing).",
    )

    # Output
    parser.add_argument(
        "--output_dir", type=str, default="results",
        help="Directory to write result files (default: results/).",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_pipeline(args: argparse.Namespace) -> None:
    """Run the full evaluation pipeline."""
    start = time.time()

    # 1. Load data
    loader = load_data(args)

    # 2. Create OpenAI client
    api_key = args.api_key or os.environ.get("OPENAI_API_KEY", "dummy")
    client = OpenAI(base_url=args.base_url, api_key=api_key)
    print(f"[llm]  endpoint={args.base_url}  model={args.model or '(default)'}")

    # 3. Evaluate
    results = evaluate(loader, client, args)

    # 4. Metrics
    metrics = compute_metrics(results)
    print_metrics(metrics)

    # 5. Save
    out_path = save_results(results, metrics, args)
    elapsed = time.time() - start
    print(f"\n[save] Results written to {out_path}")
    print(f"[done] Total time: {elapsed:.1f}s")


if __name__ == "__main__":
    run_pipeline(parse_args())
