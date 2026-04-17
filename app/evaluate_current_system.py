from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent   # project root
APP_DIR = ROOT_DIR / "app"                          # code folder
DATA_DIR = ROOT_DIR / "data"                        # database folder at project root
QA_XLSX = ROOT_DIR / "QA/my_QA_dataset.xlsx"
OUTPUT_XLSX = ROOT_DIR / "evaluation_results.xlsx"

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

load_dotenv(ROOT_DIR / ".env")
load_dotenv(APP_DIR / ".env")

from agent import Agent  # type: ignore  # noqa: E402
from utils import build_runtime_context, get_sample_rows_text, sqlite_schema  # type: ignore  # noqa: E402


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DATASET_MAP = {
    "ai4i2020": {
        "db_path": DATA_DIR / "ai4i2020.db",
        "description": "AI4I2020 predictive maintenance dataset used for manufacturing analytics.",
    },
    "manufacturing_6G_dataset": {
        "db_path": DATA_DIR / "manufacturing_6g_dataset.db",
        "description": "Synthetic intelligent manufacturing 6G dataset used for smart manufacturing analytics.",
    },
}

GENERIC_FAILURE_MESSAGE = "I could not generate a final answer. Please try rephrasing the question."
DEFAULT_NUMERIC_ABS_TOL = 1e-2
DEFAULT_NUMERIC_REL_TOL = 1e-3
MAX_RETRIES_429 = 6
INITIAL_BACKOFF_SEC = 3.0
INTER_QUESTION_DELAY_SEC = 1.2


# -----------------------------------------------------------------------------
# Data classes
# -----------------------------------------------------------------------------
@dataclass
class RunResult:
    answer_text: str
    answer_text_clean: str
    charts_count: int
    latency_sec: float
    debug: Dict[str, Any]
    phase1_status: str
    sql_error: str
    success: bool
    clarification_requested: bool
    generic_failure: bool
    raw_candidate_text: str


# -----------------------------------------------------------------------------
# Helpers: agent setup
# -----------------------------------------------------------------------------
def build_agent_for_sheet(sheet_name: str) -> Agent:
    if sheet_name not in DATASET_MAP:
        raise ValueError(f"Unknown sheet: {sheet_name}")

    db_path = DATASET_MAP[sheet_name]["db_path"]
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found for sheet '{sheet_name}': {db_path}")

    description = DATASET_MAP[sheet_name]["description"]
    schema_text = sqlite_schema(str(db_path))
    sample_rows_text = get_sample_rows_text(str(db_path), limit=3)
    runtime_context = build_runtime_context(description, schema_text, sample_rows_text)
    return Agent(db_path=str(db_path), runtime_context=runtime_context)


# -----------------------------------------------------------------------------
# Helpers: text cleanup / extraction
# -----------------------------------------------------------------------------
def normalize_space(text: Any) -> str:
    return re.sub(r"\s+", " ", str(text or "").strip())


def normalize_text(text: Any) -> str:
    text = str(text or "").strip().lower()
    text = re.sub(r"\*\*", "", text)
    text = re.sub(r"[`]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_trust_summary(answer_text: str) -> str:
    if not answer_text:
        return ""
    marker = "**Trust summary**"
    idx = answer_text.find(marker)
    if idx >= 0:
        return answer_text[:idx].strip()
    return answer_text.strip()


def extract_all_numbers(text: Any) -> List[float]:
    raw = str(text or "")
    matches = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", raw)
    values: List[float] = []
    for match in matches:
        try:
            values.append(float(match.replace(",", "")))
        except Exception:
            continue
    return values



def contains_negative_signal(text: str) -> bool:
    patterns = [
        r"\bno\b",
        r"\bnone\b",
        r"\bno such\b",
        r"\bdoes not\b",
        r"\bdo not\b",
        r"\bnot found\b",
        r"\bnot present\b",
        r"\bthere (?:is|are) no\b",
        r"\b0 entries\b",
        r"\b0 rows\b",
        r"\b0 results?\b",
        r"\bcount\s*\(\*\)\s*[:=]?\s*0\b",
    ]
    return any(re.search(p, text) for p in patterns)


def contains_positive_signal(text: str) -> bool:
    patterns = [
        r"\byes\b",
        r"\bcontains?\b",
        r"\bthere (?:is|are)\b",
        r"\bfound\b",
        r"\bentries?\b",
        r"\brows?\b",
        r"\bresults?\b",
        r"\bexists?\b",
        r"\bpresent\b",
    ]
    return any(re.search(p, text) for p in patterns)


def extract_tool_output_text(debug: Dict[str, Any]) -> str:
    parts: List[str] = []
    tool_outputs = debug.get("tool_outputs") or []
    for item in tool_outputs:
        output = item.get("output") if isinstance(item, dict) else None
        if isinstance(output, dict):
            markdown = output.get("markdown")
            if markdown:
                parts.append(str(markdown))
            rows = output.get("rows")
            if rows:
                parts.append(json.dumps(rows, ensure_ascii=False))
        elif output:
            parts.append(str(output))
    return "\n".join(parts).strip()


def build_candidate_text(answer_text_clean: str, debug: Dict[str, Any]) -> str:
    tool_text = extract_tool_output_text(debug)
    if tool_text:
        return answer_text_clean + "\n" + tool_text
    return answer_text_clean


# -----------------------------------------------------------------------------
# Helpers: expected-answer typing
# -----------------------------------------------------------------------------
def infer_answer_kind(expected_answer: str, qtype: str, qsubtype: str) -> str:
    text = str(expected_answer or "").strip()
    qsub = str(qsubtype or "").strip().lower()

    if qsub == "chartgeneration":
        return "series"

    lowered = text.lower()
    if lowered in {"yes", "no", "true", "false"}:
        return "boolean"

    nums = extract_all_numbers(text)
    if nums and len(text.split()) <= 4 and len(nums) == 1:
        return "numeric"

    if nums and (":" in text or "\n" in text or ";" in text or text.startswith("[")):
        return "series"

    if nums and len(nums) <= 3 and len(text.split()) > 4:
        return "mixed_text_numeric"

    return "text"


# -----------------------------------------------------------------------------
# Helpers: comparisons
# -----------------------------------------------------------------------------
def float_close(a: float, b: float, abs_tol: float = DEFAULT_NUMERIC_ABS_TOL, rel_tol: float = DEFAULT_NUMERIC_REL_TOL) -> bool:
    return math.isclose(a, b, abs_tol=abs_tol, rel_tol=rel_tol)


def compare_numeric(expected: str, candidate_text: str) -> Tuple[bool, str]:
    expected_nums = extract_all_numbers(expected)
    candidate_nums = extract_all_numbers(candidate_text)
    if not expected_nums:
        return False, "numeric_expected_missing"
    if not candidate_nums:
        return False, "numeric_pred_missing"
    target = expected_nums[0]
    ok = any(float_close(target, val) for val in candidate_nums)
    return ok, "numeric_any_match"


def compare_boolean(expected: str, candidate_text: str) -> Tuple[bool, str]:
    exp = normalize_text(expected)
    cand = normalize_text(candidate_text)
    candidate_nums = extract_all_numbers(candidate_text)

    # Direct lexical match first
    if exp in {"yes", "true"} and any(tok in cand for tok in ["yes", "true"]):
        return True, "boolean_direct_yes"
    if exp in {"no", "false"} and any(tok in cand for tok in ["no", "false"]):
        return True, "boolean_direct_no"

    # Heuristic count-based inference:
    # if the model answers with a count > 0, treat that as YES
    if candidate_nums:
        positive_count = any(val > 0 for val in candidate_nums)
        zero_count = all(abs(val) < DEFAULT_NUMERIC_ABS_TOL for val in candidate_nums)

        if exp in {"yes", "true"} and positive_count and not contains_negative_signal(cand):
            return True, "boolean_positive_count"
        if exp in {"no", "false"} and zero_count:
            return True, "boolean_zero_count"

    # Phrase-based fallback
    if exp in {"yes", "true"}:
        if contains_positive_signal(cand) and not contains_negative_signal(cand):
            return True, "boolean_positive_phrase"
        return False, "boolean_no_positive_signal"

    if exp in {"no", "false"}:
        if contains_negative_signal(cand):
            return True, "boolean_negative_phrase"
        return False, "boolean_no_negative_signal"

    return False, "boolean_unknown"


def compare_text(expected: str, candidate_text: str) -> Tuple[bool, str]:
    exp = normalize_text(expected)
    cand = normalize_text(candidate_text)
    if not exp or not cand:
        return False, "text_missing"
    if exp == cand:
        return True, "text_exact"
    if exp in cand:
        return True, "text_contains"
    return False, "text_no_match"


def compare_mixed_text_numeric(expected: str, candidate_text: str) -> Tuple[bool, str]:
    expected_nums = extract_all_numbers(expected)
    candidate_nums = extract_all_numbers(candidate_text)
    exp_norm = normalize_text(expected)
    cand_norm = normalize_text(candidate_text)

    numbers_ok = True
    for num in expected_nums:
        if not any(float_close(num, c) for c in candidate_nums):
            numbers_ok = False
            break

    qualitative_terms = []
    for phrase in ["weak positive", "weak negative", "strong positive", "strong negative", "positive relationship", "negative relationship"]:
        if phrase in exp_norm:
            qualitative_terms.append(phrase)

    terms_ok = True
    if qualitative_terms:
        terms_ok = any(term in cand_norm for term in qualitative_terms)

    return numbers_ok or terms_ok, "mixed_text_numeric"


def compare_series(expected: str, candidate_text: str) -> Tuple[bool, str]:
    expected_nums = extract_all_numbers(expected)
    candidate_nums = extract_all_numbers(candidate_text)
    if not expected_nums:
        return False, "series_expected_missing"
    if len(candidate_nums) < len(expected_nums):
        return False, "series_pred_too_few_numbers"

    # order-sensitive first
    if len(candidate_nums) >= len(expected_nums):
        head = candidate_nums[: len(expected_nums)]
        if all(float_close(a, b) for a, b in zip(expected_nums, head)):
            return True, "series_ordered_match"

    # order-insensitive fallback
    used = [False] * len(candidate_nums)
    for exp_val in expected_nums:
        matched = False
        for i, cand_val in enumerate(candidate_nums):
            if used[i]:
                continue
            if float_close(exp_val, cand_val):
                used[i] = True
                matched = True
                break
        if not matched:
            return False, "series_unordered_no_match"
    return True, "series_unordered_match"


def compare_answer(expected: str, qtype: str, qsubtype: str, candidate_text: str) -> Tuple[bool, str, str]:
    answer_kind = infer_answer_kind(expected, qtype, qsubtype)

    if answer_kind == "numeric":
        ok, method = compare_numeric(expected, candidate_text)
    elif answer_kind == "boolean":
        ok, method = compare_boolean(expected, candidate_text)
    elif answer_kind == "series":
        ok, method = compare_series(expected, candidate_text)
    elif answer_kind == "mixed_text_numeric":
        ok, method = compare_mixed_text_numeric(expected, candidate_text)
    else:
        ok, method = compare_text(expected, candidate_text)

    return ok, answer_kind, method


# -----------------------------------------------------------------------------
# Helpers: run one question
# -----------------------------------------------------------------------------
def run_single_question(agent: Agent, question: str) -> RunResult:
    agent.clear()

    last_error = ""
    for attempt in range(1, MAX_RETRIES_429 + 1):
        start = time.perf_counter()
        try:
            answer_text, charts, debug = agent.answer(question)
            latency_sec = time.perf_counter() - start

            phase1_status = ((debug or {}).get("phase1") or {}).get("status", "")
            sql_error = (debug or {}).get("sql_error") or ""
            answer_text_clean = strip_trust_summary(answer_text)
            generic_failure = GENERIC_FAILURE_MESSAGE.lower() in normalize_text(answer_text_clean)
            clarification_requested = phase1_status == "clarification_requested"

            success = True
            if clarification_requested:
                success = False
            if generic_failure:
                success = False
            if sql_error:
                success = False
            if not normalize_space(answer_text_clean):
                success = False

            candidate_text = build_candidate_text(answer_text_clean, debug or {})

            return RunResult(
                answer_text=answer_text,
                answer_text_clean=answer_text_clean,
                charts_count=len(charts or []),
                latency_sec=latency_sec,
                debug=debug or {},
                phase1_status=phase1_status,
                sql_error=sql_error,
                success=success,
                clarification_requested=clarification_requested,
                generic_failure=generic_failure,
                raw_candidate_text=candidate_text,
            )
        except RuntimeError as exc:
            err = str(exc)
            last_error = err
            if "HTTP 429" in err or "Too Many Requests" in err:
                wait_sec = INITIAL_BACKOFF_SEC * (2 ** (attempt - 1))
                print(f"Rate limited on attempt {attempt}/{MAX_RETRIES_429}. Waiting {wait_sec:.1f}s...")
                time.sleep(wait_sec)
                continue
            raise

    debug = {"evaluation_error": last_error, "phase1": {"status": "evaluation_rate_limited"}}
    return RunResult(
        answer_text="",
        answer_text_clean="",
        charts_count=0,
        latency_sec=0.0,
        debug=debug,
        phase1_status="evaluation_rate_limited",
        sql_error=last_error,
        success=False,
        clarification_requested=False,
        generic_failure=False,
        raw_candidate_text="",
    )


# -----------------------------------------------------------------------------
# Helpers: failure tagging
# -----------------------------------------------------------------------------
def classify_failure(run: RunResult, is_correct: bool) -> str:
    if run.clarification_requested:
        return "clarification_requested"
    if run.sql_error:
        return "tool_or_sql_error"
    if run.generic_failure:
        return "generic_failure"
    if not normalize_space(run.answer_text_clean):
        return "empty_answer"
    if not is_correct:
        return "wrong_answer"
    return "none"


# -----------------------------------------------------------------------------
# Main evaluation
# -----------------------------------------------------------------------------
def evaluate_sheet(sheet_name: str) -> pd.DataFrame:
    df = pd.read_excel(QA_XLSX, sheet_name=sheet_name)
    if "Question" not in df.columns or "Answer" not in df.columns:
        raise ValueError(f"Sheet '{sheet_name}' must contain Question and Answer columns")

    agent = build_agent_for_sheet(sheet_name)
    results: List[Dict[str, Any]] = []

    for idx, row in df.iterrows():
        question = str(row.get("Question", "")).strip()
        expected = str(row.get("Answer", "")).strip()
        qtype = str(row.get("qtype", "")).strip()
        qsubtype = str(row.get("qsubtype", "")).strip()

        run = run_single_question(agent, question)
        is_correct, answer_kind, match_method = compare_answer(expected, qtype, qsubtype, run.raw_candidate_text)
        failure_type = classify_failure(run, is_correct)

        results.append(
            {
                "sheet_name": sheet_name,
                "row_index": idx + 1,
                "question_type": qtype,
                "question_subtype": qsubtype,
                "question": question,
                "expected_answer": expected,
                "predicted_answer": run.answer_text_clean,
                "candidate_text_used_for_match": run.raw_candidate_text,
                "answer_kind": answer_kind,
                "match_method": match_method,
                "is_correct": is_correct,
                "is_success": run.success,
                "failure_type": failure_type,
                "clarification_requested": run.clarification_requested,
                "phase1_status": run.phase1_status,
                "sql_error": run.sql_error,
                "charts_generated": run.charts_count,
                "latency_sec": round(run.latency_sec, 4),
                "raw_answer_with_trust_summary": run.answer_text,
            }
        )
        time.sleep(INTER_QUESTION_DELAY_SEC)

    return pd.DataFrame(results)


def build_overall_metrics(results_df: pd.DataFrame) -> pd.DataFrame:
    total = len(results_df)
    correct = int(results_df["is_correct"].sum())
    success = int(results_df["is_success"].sum())
    errors = int((results_df["failure_type"] != "none").sum())
    charts = int((results_df["charts_generated"] > 0).sum())
    return pd.DataFrame([
        {
            "total_questions": total,
            "correct_answers": correct,
            "accuracy_pct": round((correct / total) * 100, 2) if total else 0.0,
            "successful_runs": success,
            "success_rate_pct": round((success / total) * 100, 2) if total else 0.0,
            "error_count": errors,
            "chart_outputs": charts,
            "avg_latency_sec": round(results_df["latency_sec"].mean(), 4) if total else 0.0,
        }
    ])


def build_metrics_by(results_df: pd.DataFrame, column_name: str) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for value, group in results_df.groupby(column_name, dropna=False):
        total = len(group)
        correct = int(group["is_correct"].sum())
        success = int(group["is_success"].sum())
        rows.append(
            {
                column_name: value,
                "total_questions": total,
                "correct_answers": correct,
                "accuracy_pct": round((correct / total) * 100, 2) if total else 0.0,
                "successful_runs": success,
                "success_rate_pct": round((success / total) * 100, 2) if total else 0.0,
                "avg_latency_sec": round(group["latency_sec"].mean(), 4) if total else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values(by=column_name)


def build_failure_frequency(results_df: pd.DataFrame) -> pd.DataFrame:
    freq = (
        results_df[results_df["failure_type"] != "none"]
        .groupby("failure_type")
        .size()
        .reset_index(name="count")
        .sort_values(by="count", ascending=False)
    )
    return freq


def evaluate_all_sheets() -> Dict[str, pd.DataFrame]:
    all_results: List[pd.DataFrame] = []
    for sheet_name in ["ai4i2020", "manufacturing_6G_dataset"]:
        print(f"Evaluating sheet: {sheet_name}")
        all_results.append(evaluate_sheet(sheet_name))
    full_results = pd.concat(all_results, ignore_index=True)

    outputs = {
        "raw_results": full_results,
        "overall_metrics": build_overall_metrics(full_results),
        "metrics_by_qtype": build_metrics_by(full_results, "question_type"),
        "metrics_by_qsubtype": build_metrics_by(full_results, "question_subtype"),
        "failure_frequency": build_failure_frequency(full_results),
        "incorrect_cases": full_results[full_results["is_correct"] == False].copy(),
    }
    return outputs


def save_outputs(outputs: Dict[str, pd.DataFrame], out_path: Path) -> None:
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        for sheet_name, frame in outputs.items():
            frame.to_excel(writer, sheet_name=sheet_name[:31], index=False)


def main() -> None:
    if not QA_XLSX.exists():
        raise FileNotFoundError(f"QA workbook not found: {QA_XLSX}")
    if not os.getenv("NVIDIA_API_KEY"):
        raise RuntimeError("NVIDIA_API_KEY is not set. Add it to your environment or .env before running evaluation.")

    outputs = evaluate_all_sheets()
    save_outputs(outputs, OUTPUT_XLSX)
    print(f"Saved evaluation workbook to: {OUTPUT_XLSX}")


if __name__ == "__main__":
    main()
