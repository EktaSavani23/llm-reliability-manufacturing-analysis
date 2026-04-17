from __future__ import annotations

import json
import re
import sqlite3
from typing import Any, Dict, List, Tuple

from bot import NvidiaToolAgent
from tools import create_plotly_figure, get_tool_schemas, plot_chart, query_db
from utils import detect_clarification_need, get_schema_catalog


CHART_KEYWORDS = (
    "chart",
    "plot",
    "graph",
    "bar chart",
    "line chart",
    "scatter",
    "scatter plot",
    "pie chart",
    "visualize",
    "visualise",
)

EXACT_STAT_KEYWORDS = (
    "median",
    "percentile",
    "quartile",
    "interquartile range",
    "iqr",
    "variance",
    "standard deviation",
    "std dev",
    "stddev",
    "count",
    "sum",
    "average",
    "avg",
    "mean",
    "minimum",
    "maximum",
    "min",
    "max",
)

EFFECT_ANALYSIS_KEYWORDS = (
    "affect",
    "affects",
    "effect",
    "effects",
    "impact",
    "impacts",
    "influence",
    "influences",
    "relationship",
    "association",
    "associated",
    "associated with",
    "contribution",
    "contribute",
    "contributes",
    "correlation",
    "correlate",
    "correlated",
    "causal",
    "causally",
)

GROUPED_COMPARISON_HINTS = (
    "for each",
    "group by",
    "by",
    "across",
    "compare",
    "comparison",
    "break down",
    "breakdown",
    "different",
    "distribution",
)

GROUPED_METRIC_HINTS = (
    "rate",
    "failure rate",
    "error rate",
    "average",
    "avg",
    "mean",
    "proportion",
    "percentage",
    "percent",
    "share",
    "ratio",
)

FAILURE_MODE_COLUMNS = ("TWF", "HDF", "PWF", "OSF", "RNF")
FAILURE_MODE_QUESTION_HINTS = (
    "failure type",
    "failure types",
    "different failure types",
    "caused by different failure types",
    "caused by failure types",
    "failure modes",
    "failure mode",
)

ENTITY_HINTS = ("product id", "machine id", "tool id", "id")
EXTREMUM_LOW_HINTS = ("lowest", "smallest", "minimum", "min")
EXTREMUM_HIGH_HINTS = ("highest", "largest", "maximum", "max")

GENERIC_FINAL_FAILURE_MESSAGE = "I could not generate a final answer. Please try rephrasing the question."

CONFIDENCE_STOPWORDS = {
    "how", "what", "which", "who", "when", "where", "why", "can", "could", "would", "should", "do",
    "does", "did", "is", "are", "was", "were", "be", "been", "being", "the", "a", "an", "and",
    "or", "to", "of", "in", "on", "for", "with", "from", "into", "than", "then", "that", "this",
    "these", "those", "it", "its", "their", "them", "there", "overall", "different", "across", "each",
    "per", "between", "show", "give", "tell", "compare", "comparison", "chart", "plot", "graph",
    "visualize", "visualise", "rate", "average", "avg", "mean", "affect", "affects", "effect", "effects",
    "impact", "impacts", "influence", "influences", "relationship", "association", "associated", "causal",
    "causally", "correlation", "correlated",
}

VAGUE_REFERENCE_TERMS = (
    "this", "that", "these", "those", "it", "they", "them", "same", "above", "below",
)

AGGREGATE_FUNCTIONS = {
    "max", "min", "avg", "sum", "count", "variance", "stddev", "corr", "round", "coalesce", "abs",
    "upper", "lower", "cast", "distinct", "row_number", "rank", "dense_rank", "lag", "lead", "case",
}

QUOTED_IDENTIFIER_RE = re.compile(r'[`"]([^`"]+)[`"]')


def build_system_message(runtime_context: str) -> str:
    return f"""You are an agentic manufacturing and tabular-data analysis assistant.

Your job is to answer user questions strictly from the currently selected uploaded dataset.

RUNTIME RULES:
- Use only the runtime context, the conversation history, and tool outputs.
- Never claim to know hidden benchmark answers, QA answers, or offline evaluation references.
- Preserve the original analytical intent from the user question.
- If the user asks for numbers, counts, averages, sums, comparisons, grouped analysis, trends, medians, max/min, correlations, associations, or effect-style questions, use the query_db tool unless a direct exact execution path is provided by the runtime.
- For statistical questions such as median, percentile, variance, standard deviation, count, sum, average, min, and max, compute the final statistic directly in SQL.
- Never retrieve raw rows and then estimate a statistic from preview rows or truncated tool output.
- If the user asks for a chart, query the needed values first and then call plot_chart in the same turn.
- If the user asks about failure types or failure modes and the dataset contains TWF/HDF/PWF/OSF/RNF-style columns, use those failure-mode columns rather than a generic Type column or the binary Machine failure column.
- For simple entity-extremum questions like \"Which product ID has the lowest tool wear?\", use deterministic tie handling instead of an unstable ORDER BY ... LIMIT 1 over grouped minima.
- Use SQLite syntax only.
- Never invent values. If a value is needed, query the database.
- Do not use SELECT *.
- Prefer the smallest result set that fully answers the question.
- Use exact table and column names from the runtime context.
- Quote names with double quotes when needed.
- When a tool returns an error, fix the query and try again.

RESPONSE STYLE:
- Give the answer first.
- Then briefly explain the result.
- Keep the wording simple and practical.

RUNTIME CONTEXT:
{runtime_context}
"""


def _lower(text: str) -> str:
    return (text or "").lower()


def _contains_any(text: str, terms: Tuple[str, ...]) -> bool:
    return any(term in text for term in terms)


def _question_requests_chart(question: str) -> bool:
    return _contains_any(_lower(question), CHART_KEYWORDS)


def _question_requests_exact_statistic(question: str) -> bool:
    return _contains_any(_lower(question), EXACT_STAT_KEYWORDS)


def _question_requests_iqr(question: str) -> bool:
    text = _lower(question)
    return "interquartile range" in text or " iqr" in f" {text}" or "quartile range" in text


def _question_requests_effect_analysis(question: str) -> bool:
    return _contains_any(_lower(question), EFFECT_ANALYSIS_KEYWORDS)


def _question_requests_failure_mode_breakdown(question: str) -> bool:
    text = _lower(question)
    has_failure_phrase = _contains_any(text, FAILURE_MODE_QUESTION_HINTS)
    has_context = "failure" in text
    has_breakdown_signal = _question_requests_chart(text) or _contains_any(text, GROUPED_METRIC_HINTS) or "caused by" in text
    return has_failure_phrase and has_context and has_breakdown_signal


def _question_requests_extremum_entity(question: str) -> bool:
    text = _lower(question)
    if _question_requests_failure_mode_breakdown(text):
        return False
    if any(term in text for term in ("average", "avg", "mean", "proportion", "percentage", "percent", "ratio", "share")):
        return False
    asks_entity = any(term in text for term in ENTITY_HINTS) or text.startswith("which ")
    asks_extremum = any(term in text for term in EXTREMUM_LOW_HINTS + EXTREMUM_HIGH_HINTS)
    return asks_entity and asks_extremum


def _question_requests_grouped_metric(question: str) -> bool:
    text = _lower(question)
    has_metric = _contains_any(text, GROUPED_METRIC_HINTS)
    has_group_signal = _contains_any(text, GROUPED_COMPARISON_HINTS) or " for each " in f" {text} "
    return has_metric and has_group_signal


def _question_has_multiple_valid_analyses(question: str) -> bool:
    text = _lower(question)
    has_effect = _question_requests_effect_analysis(text)
    has_metric = _contains_any(text, GROUPED_METRIC_HINTS)
    has_group_signal = _contains_any(text, GROUPED_COMPARISON_HINTS) or " for each " in f" {text} "
    explicitly_association = any(term in text for term in (
        "correlation coefficient",
        "pearson",
        "spearman",
        "regression coefficient",
        "effect size",
        "association value",
        "association values",
        "effect value",
        "effect values",
    ))
    explicitly_grouped = any(term in text for term in (
        "failure rate by",
        "percentage by",
        "proportion by",
        "average by",
        "for each",
        "group by",
        "bar chart",
        "pie chart",
    )) and not has_effect
    if explicitly_association or explicitly_grouped or _question_requests_failure_mode_breakdown(text) or _question_requests_extremum_entity(text):
        return False
    return has_effect and has_metric and has_group_signal


def _multi_analysis_clarification_message(question: str) -> str:
    return (
        "I can answer this in more than one reasonable way. "
        "Do you want a grouped summary such as percentages or rates by category, "
        "or an association/correlation-style analysis?"
    )


def _question_requests_association_scalar(question: str, analysis_policy: Dict[str, Any] | None = None) -> bool:
    text = _lower(question)
    if analysis_policy and analysis_policy.get("type") == "effect_analysis":
        return True
    if _question_has_multiple_valid_analyses(text):
        return False
    return any(term in text for term in ("correlation", "relationship", "associated", "association", "influence", "impact", "causal", "causally")) and not _question_requests_grouped_metric(text)


def _augment_question_for_analysis_policy(question: str) -> Tuple[str, Dict[str, Any] | None]:
    q = (question or "").strip()

    if _question_requests_failure_mode_breakdown(q):
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This question asks for a breakdown by failure mode / failure type.\n"
            "- If the dataset contains TWF, HDF, PWF, OSF, and RNF columns, use those columns.\n"
            "- Do not group by a generic Type column.\n"
            "- Do not group by the binary Machine failure column.\n"
            "- Return one row per failure mode with count and proportion percentage.\n"
            "- If a chart was requested, plot the grouped breakdown.\n"
        )
        return augmented, {"type": "failure_mode_breakdown"}

    if _question_requests_extremum_entity(q):
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This question asks for the entity with the lowest/highest value.\n"
            "- Use deterministic SQL with explicit tie handling.\n"
            "- Compute the global minimum or maximum first, then select matching rows.\n"
            "- Use a stable tie-breaker instead of an unstable grouped ORDER BY ... LIMIT 1 pattern.\n"
        )
        return augmented, {"type": "extremum_entity"}

    lowered = q.lower()

    if _question_requests_iqr(q):
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This is an interquartile range question.\n"
            "- Compute Q1 and Q3 in exact SQLite-compatible SQL using a filtered CTE and ordered row-number logic.\n"
            "- Do not use unsupported percentile functions.\n"
            "- Return Q1, Q3, and IQR = Q3 - Q1 as a compact result.\n"
            "- Keep filters from the user question exactly.\n"
        )
        return augmented, {"type": "iqr_exact_sql"}

    if "median" in lowered:
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This is a median question.\n"
            "- You must compute the exact median in SQL.\n"
            "- Do not fetch raw values and infer the median from preview rows.\n"
            "- In SQLite, use a filtered CTE, then ROW_NUMBER() OVER (ORDER BY target_column) and COUNT() OVER (), then return AVG(target_column) over the middle row(s).\n"
            "- Return the final scalar median value, not a long list of rows."
        )
        return augmented, {"type": "median_exact_sql"}

    if _question_requests_grouped_metric(q):
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This question clearly asks for a grouped metric comparison.\n"
            "- Preserve the requested grouping concept, target concept, and metric from the original question.\n"
            "- Do not substitute a different grouping variable or target metric.\n"
            "- Compute the grouped result directly in SQL.\n"
            "- If the target is binary and the user asked for a rate, proportion, or percentage, compute it as 100.0 * AVG(target_binary_column).\n"
            "- Return one row per requested group and keep the final result compact."
        )
        return augmented, {"type": "grouped_metric_sql"}

    if _question_requests_effect_analysis(q):
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This question asks for association, relationship, influence, or correlation.\n"
            "- Preserve the original variables from the user request.\n"
            "- If the predictor is a continuous numeric field, do not group by each raw value.\n"
            "- Prefer a compact association-style answer that matches the user wording.\n"
            "- Use observational wording unless the data supports stronger claims.\n"
            "- Return the final compact result, not a long raw-row listing."
        )
        return augmented, {"type": "effect_analysis"}

    if _question_requests_exact_statistic(q) and not _question_requests_chart(q):
        augmented = (
            f"{q}\n\n"
            "Execution policy:\n"
            "- This is a statistics question.\n"
            "- Compute the final statistic directly in SQL.\n"
            "- Do not retrieve raw rows unless absolutely necessary.\n"
            "- Return the final aggregated result."
        )
        return augmented, {"type": "exact_stat_sql"}

    return q, None


def _infer_plot_type(question: str) -> str:
    q = _lower(question)
    if "pie" in q:
        return "pie"
    if "scatter" in q:
        return "scatter"
    if "line" in q or "trend" in q or "over time" in q or "time series" in q:
        return "line"
    return "bar"


def _is_number(value: Any) -> bool:
    if isinstance(value, bool) or value is None:
        return False
    if isinstance(value, (int, float)):
        return True
    try:
        float(value)
        return True
    except Exception:
        return False


def _auto_chart_payload_from_query(parsed_output: Dict[str, Any], question: str) -> Dict[str, Any] | None:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return None
    columns = parsed_output.get("columns") or []
    rows = parsed_output.get("rows") or []
    if not columns or not rows:
        return None

    preferred_numeric_names = {"proportion_pct", "proportion", "percentage", "percent", "failure_count", "count", "value", "extremum_value"}

    numeric_idx = None
    for idx in range(1, len(columns)):
        col_name = str(columns[idx]).lower()
        values = [row[idx] for row in rows if len(row) > idx]
        if values and all(_is_number(v) for v in values):
            if numeric_idx is None:
                numeric_idx = idx
            if col_name in preferred_numeric_names:
                numeric_idx = idx
                break

    if len(rows) == 1 and len(columns) >= 2:
        row = rows[0]
        x_values: List[str] = []
        y_values: List[float] = []
        for col, val in zip(columns, row):
            if _is_number(val):
                x_values.append(str(col))
                y_values.append(float(val))
        if y_values:
            return {
                "plot_type": _infer_plot_type(question),
                "x_values": x_values,
                "y_values": y_values,
                "plot_title": "Chart",
                "x_label": "Category",
                "y_label": "Value",
            }

    if numeric_idx is None:
        return None

    x_values = [str(row[0]) for row in rows if len(row) > numeric_idx]
    y_values = [float(row[numeric_idx]) for row in rows if len(row) > numeric_idx]
    if not x_values or not y_values or len(x_values) != len(y_values):
        return None

    return {
        "plot_type": _infer_plot_type(question),
        "x_values": x_values,
        "y_values": y_values,
        "plot_title": f"{columns[numeric_idx]} by {columns[0]}",
        "x_label": str(columns[0]),
        "y_label": str(columns[numeric_idx]),
    }


def _question_answer_mismatch(question: str, sql: str | None, answer_text: str) -> bool:
    q = _lower(question)
    combined = f"{_lower(sql or '')} {_lower(answer_text or '')}"
    if _question_requests_failure_mode_breakdown(q):
        if not any(col.lower() in combined for col in FAILURE_MODE_COLUMNS):
            return True
        if re.search(r'\btype\b', combined) and not any(col.lower() in combined for col in FAILURE_MODE_COLUMNS):
            return True
        if re.search(r'\bmachine failure\b', combined):
            return True
    if "product" in q and "operation mode" not in q and ("operation_mode" in combined or "operation mode" in combined):
        return True
    if ("machine failure" in q or "failure rate" in q) and "error rate" in combined and "error rate" not in q:
        return True
    return False


def _format_scalar(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _fallback_answer_from_query(parsed_output: Dict[str, Any] | None) -> str | None:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return None
    columns = parsed_output.get("columns") or []
    rows = parsed_output.get("rows") or []
    if not rows:
        return "I could not find matching rows for that question."
    if len(rows) == 1 and len(columns) == 1:
        return f"{columns[0]}: {_format_scalar(rows[0][0])}"
    if len(columns) >= 2:
        lines: List[str] = []
        for row in rows[:12]:
            if len(row) >= 2:
                lines.append(f"{_format_scalar(row[0])}: {_format_scalar(row[1])}")
        if lines:
            if len(rows) > 12:
                lines.append("...")
            return "\n".join(lines)
    markdown = parsed_output.get("markdown")
    if isinstance(markdown, str) and markdown.strip():
        return markdown.strip()
    return None


def _normalize_term(word: str) -> str:
    w = word.lower().strip("_")
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _important_question_terms(question: str) -> List[str]:
    words = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", _lower(question))
    terms: List[str] = []
    seen = set()
    for word in words:
        norm = _normalize_term(word)
        if len(norm) <= 2 or norm in CONFIDENCE_STOPWORDS:
            continue
        if norm not in seen:
            seen.add(norm)
            terms.append(norm)
    return terms


def _question_contains_vague_reference(question: str) -> bool:
    text = f" {_lower(question)} "
    return any(f" {term} " in text for term in VAGUE_REFERENCE_TERMS)


def _question_needs_data_execution(question: str, analysis_policy: Dict[str, Any] | None) -> bool:
    if analysis_policy and analysis_policy.get("type") != "none":
        return True
    text = _lower(question)
    return any(term in text for term in ("count", "average", "mean", "sum", "median", "minimum", "maximum", "compare", "rate", "plot", "chart", "trend", "variance", "correlation", "relationship", "influence"))


def _result_has_group_shape(parsed_output: Dict[str, Any] | None) -> bool:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return False
    columns = parsed_output.get("columns") or []
    rows = parsed_output.get("rows") or []
    if len(columns) < 2 or len(rows) < 2:
        return False
    for idx in range(1, len(columns)):
        values = [row[idx] for row in rows if len(row) > idx]
        if values and all(_is_number(v) for v in values):
            return True
    return False


def _result_has_scalar_shape(parsed_output: Dict[str, Any] | None) -> bool:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return False
    columns = parsed_output.get("columns") or []
    rows = parsed_output.get("rows") or []
    return len(rows) == 1 and len(columns) >= 1


def _looks_like_grouped_by_continuous_numeric(parsed_output: Dict[str, Any] | None) -> bool:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return False
    rows = parsed_output.get("rows") or []
    if len(rows) <= 5:
        return False
    first_values = [row[0] for row in rows if row]
    if not first_values:
        return False
    numeric_count = sum(1 for v in first_values if _is_number(v))
    return numeric_count >= max(4, int(0.7 * len(first_values)))


def _result_failure_mode_labels(parsed_output: Dict[str, Any] | None) -> List[str]:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return []
    rows = parsed_output.get("rows") or []
    return [str(row[0]).upper() for row in rows if row]


def _failure_mode_result_is_valid(parsed_output: Dict[str, Any] | None) -> bool:
    return set(_result_failure_mode_labels(parsed_output)) == set(FAILURE_MODE_COLUMNS)


def _sql_has_unstable_limit_1_extremum(sql: str | None, question: str) -> bool:
    if not sql or not _question_requests_extremum_entity(question):
        return False
    lowered = _lower(sql)
    if "limit 1" not in lowered:
        return False
    if "rowid" in lowered:
        return False
    if "with extremum" in lowered or "with min_value" in lowered or "with max_value" in lowered:
        return False
    return ("order by" in lowered) and ("min(" in lowered or "max(" in lowered)


def _result_shape_level(question: str, analysis_policy: Dict[str, Any] | None, last_query_output: Dict[str, Any] | None) -> Tuple[str, str]:
    if not isinstance(last_query_output, dict) or not last_query_output.get("ok"):
        return "low", "No successful query result was available."
    row_count = int(last_query_output.get("row_count") or 0)
    if row_count <= 0:
        return "low", "The query returned no matching rows."
    policy_type = (analysis_policy or {}).get("type", "none")
    if policy_type == "failure_mode_breakdown":
        if _failure_mode_result_is_valid(last_query_output):
            return "high", "The result shape matches the expected five failure-mode groups."
        labels = _result_failure_mode_labels(last_query_output)
        if len(labels) in {2, 3}:
            return "low", "The result grouped generic categories like 0/1 or L/M/H instead of the five failure modes."
        return "medium", "The query succeeded, but the labels do not match the expected failure-mode groups."
    if policy_type in {"median_exact_sql", "exact_stat_sql", "iqr_exact_sql", "extremum_entity"}:
        if _result_has_scalar_shape(last_query_output):
            return "high", "The query result shape matches a single-answer result."
        return "medium", "The query succeeded, but the result shape is broader than a single-answer result."
    if policy_type == "grouped_metric_sql" or _question_requests_chart(question):
        if _result_has_group_shape(last_query_output):
            return "high", "The query result shape matches a grouped comparison."
        return "medium", "The query succeeded, but the result shape is not a clean grouped comparison."
    if _question_requests_association_scalar(question, analysis_policy):
        if _result_has_scalar_shape(last_query_output) and not _looks_like_grouped_by_continuous_numeric(last_query_output):
            return "high", "The result shape matches a compact association-style answer."
        if _looks_like_grouped_by_continuous_numeric(last_query_output):
            return "low", "The result grouped by many raw numeric values instead of returning a compact association result."
        return "medium", "The query succeeded, but the result shape is not yet a compact association answer."
    columns = last_query_output.get("columns") or []
    rows = last_query_output.get("rows") or []
    if rows and columns:
        return "high", "The query returned a usable result shape."
    return "medium", "The query succeeded, but the result shape is limited."


def _chart_suitability_level(question: str, charts: List[Any], last_query_output: Dict[str, Any] | None) -> Tuple[str, str]:
    if not _question_requests_chart(question):
        return "not_needed", "The question did not ask for a chart."
    if charts:
        return "high", "A chart was produced successfully."
    if _auto_chart_payload_from_query(last_query_output or {}, question) is not None:
        return "medium", "The query result is chartable, but a chart was not produced."
    return "low", "The current result is not suitable for the requested chart."


def _sql_success_level(needs_data_execution: bool, last_query_output: Dict[str, Any] | None, last_query_error: str | None) -> Tuple[str, str]:
    if not needs_data_execution:
        return "high", "This question did not need database execution."
    if isinstance(last_query_output, dict) and last_query_output.get("ok"):
        row_count = int(last_query_output.get("row_count") or 0)
        if row_count > 0:
            return "high", "The SQL query executed successfully and returned rows."
        return "medium", "The SQL query executed successfully but returned no rows."
    if last_query_error:
        return "low", f"The SQL path did not succeed: {last_query_error}"
    return "low", "No successful SQL result was produced for a question that appears to need data execution."


def _schema_match_level(question: str, last_sql: str | None, answer_text: str, last_query_output: Dict[str, Any] | None) -> Tuple[str, str]:
    combined_parts = [last_sql or "", answer_text or ""]
    if isinstance(last_query_output, dict):
        cols = last_query_output.get("columns") or []
        combined_parts.append(" ".join(str(col) for col in cols))
        combined_parts.append(" ".join(_result_failure_mode_labels(last_query_output)))
    combined = " ".join(combined_parts).lower()

    if _question_answer_mismatch(question, last_sql, answer_text):
        return "low", "The SQL or answer drifted away from the fields requested in the question."

    if _question_requests_failure_mode_breakdown(question):
        if _failure_mode_result_is_valid(last_query_output):
            return "high", "The query and answer align with the expected failure-mode fields."
        return "low", "The query or answer did not align with the expected failure-mode fields."

    if _question_requests_extremum_entity(question) and _sql_has_unstable_limit_1_extremum(last_sql, question):
        return "low", "The SQL selects one extremum row without explicit deterministic tie handling."

    important_terms = _important_question_terms(question)
    if not important_terms:
        return "medium", "The question did not expose many concrete schema terms to match."
    matched = [term for term in important_terms if term in combined]
    ratio = len(matched) / max(1, len(important_terms))
    if ratio >= 0.6:
        return "high", f"The query and answer align well with the requested schema concepts: {', '.join(matched[:6])}."
    if ratio >= 0.35:
        return "medium", f"There is partial alignment with the requested schema concepts: {', '.join(matched[:6])}."
    return "low", "The query and answer do not align strongly with the main schema concepts in the question."


def _intent_clarity_level(question: str, phase1_status: str, analysis_policy: Dict[str, Any] | None) -> Tuple[str, str]:
    text = _lower(question).strip()
    token_count = len(re.findall(r"\w+", text))
    if phase1_status == "clarification_resolved":
        return "high", "The intent was clarified earlier in the conversation."
    if token_count <= 2:
        return "low", "The question is too short to be interpreted safely."
    if _question_contains_vague_reference(text) and token_count < 8:
        return "low", "The question relies on vague references without enough surrounding detail."
    if _question_has_multiple_valid_analyses(text):
        return "low", "The wording supports more than one reasonable analysis style."
    if analysis_policy and analysis_policy.get("type") != "none":
        return "high", f"The question maps cleanly to the {analysis_policy.get('type')} policy."
    if _question_requests_chart(text) or _question_requests_exact_statistic(text) or _question_requests_extremum_entity(text):
        return "high", "The question clearly requests a chart, statistic, or extremum entity."
    if token_count < 5:
        return "medium", "The question is short but still usable."
    return "medium", "The question is understandable, but the intent is not strongly typed by the current rules."


def _confidence_action(components: Dict[str, Dict[str, str]], question: str) -> Tuple[str, str]:
    chart_requested = _question_requests_chart(question)
    critical_low = {name for name in ("intent_clarity", "schema_match", "sql_success") if components.get(name, {}).get("level") == "low"}
    low_any = {name for name, comp in components.items() if comp.get("level") == "low"}
    medium_any = {name for name, comp in components.items() if comp.get("level") == "medium"}
    if len(critical_low) >= 2 or ({"schema_match", "sql_success"} <= critical_low):
        return "very_low", "avoid_final_answer"
    if "intent_clarity" in critical_low or "schema_match" in critical_low or "sql_success" in critical_low:
        return "low", "ask_clarification"
    if chart_requested and components.get("chart_suitability", {}).get("level") == "low":
        return "medium", "verify"
    if "result_shape" in low_any:
        return "medium", "verify"
    if len(medium_any) >= 2:
        return "medium", "verify"
    return "high", "answer"


def _confidence_clarification_message(question: str, confidence: Dict[str, Any]) -> str:
    components = confidence.get("components") or {}
    important_terms = _important_question_terms(question)
    if _question_has_multiple_valid_analyses(question):
        return _multi_analysis_clarification_message(question)
    if components.get("schema_match", {}).get("level") == "low":
        if important_terms:
            return f"Please confirm the exact fields you want me to use, for example around: {', '.join(important_terms[:5])}."
        return "Please confirm the exact grouping field and target metric you want me to use."
    if components.get("sql_success", {}).get("level") == "low":
        return "I could not execute a reliable query yet. Please confirm the exact table or column names you want me to use."
    if components.get("result_shape", {}).get("level") == "low":
        return "Please tell me whether you want a single number, a grouped comparison, or a chart."
    if components.get("chart_suitability", {}).get("level") == "low":
        return "Please confirm the chart type and which field should go on each axis."
    return "Please restate the question with the exact grouping field, target metric, and any filters you want."


def _assess_confidence(*, question: str, phase1_status: str, analysis_policy: Dict[str, Any] | None, answer_text: str, charts: List[Any], last_sql: str | None, last_query_output: Dict[str, Any] | None, last_query_error: str | None) -> Dict[str, Any]:
    needs_data_execution = _question_needs_data_execution(question, analysis_policy)
    intent_level, intent_reason = _intent_clarity_level(question, phase1_status, analysis_policy)
    schema_level, schema_reason = _schema_match_level(question, last_sql, answer_text, last_query_output)
    sql_level, sql_reason = _sql_success_level(needs_data_execution, last_query_output, last_query_error)
    result_level, result_reason = _result_shape_level(question, analysis_policy, last_query_output)
    chart_level, chart_reason = _chart_suitability_level(question, charts, last_query_output)
    components = {
        "intent_clarity": {"level": intent_level, "reason": intent_reason},
        "schema_match": {"level": schema_level, "reason": schema_reason},
        "sql_success": {"level": sql_level, "reason": sql_reason},
        "result_shape": {"level": result_level, "reason": result_reason},
        "chart_suitability": {"level": chart_level, "reason": chart_reason},
    }
    level, action = _confidence_action(components, question)
    return {"level": level, "action": action, "components": components, "question_needs_data_execution": needs_data_execution}


def _apply_confidence_policy(*, question: str, answer_text: str, charts: List[Any], confidence: Dict[str, Any]) -> Tuple[str, List[Any]]:
    level = confidence.get("level")
    action = confidence.get("action")
    if action == "answer":
        return answer_text, charts
    if action == "verify":
        if answer_text:
            return f"Preliminary answer (please verify):\n{answer_text}", charts
        return "Preliminary answer available, but please verify the selected fields and metric.", charts
    clarification_message = _confidence_clarification_message(question, confidence)
    if action == "ask_clarification":
        return f"I’m not confident I matched the right fields yet. {clarification_message}", []
    if level == "very_low":
        return f"I’m not confident it is safe to give a final answer yet. {clarification_message}", []
    return answer_text, charts


def _schema_tables_and_columns(schema_catalog: Any, db_path: str | None = None) -> Dict[str, List[str]]:
    table_columns: Dict[str, List[str]] = {}
    if isinstance(schema_catalog, dict):
        for key, val in schema_catalog.items():
            if isinstance(val, list):
                cols = [str(x) for x in val]
                if cols:
                    table_columns[str(key)] = cols
            elif isinstance(val, dict):
                if isinstance(val.get("columns"), list):
                    table_columns[str(key)] = [str(x) for x in val.get("columns")]
                elif isinstance(val.get("schema"), list):
                    table_columns[str(key)] = [str(x) for x in val.get("schema")]
        if table_columns:
            return table_columns
        for key, val in schema_catalog.items():
            if isinstance(val, dict) and val:
                table_columns[str(key)] = [str(x) for x in val.keys()]
        if table_columns:
            return table_columns
    if isinstance(schema_catalog, list):
        for item in schema_catalog:
            if not isinstance(item, dict):
                continue
            table_name = item.get("table") or item.get("table_name") or item.get("name")
            columns = item.get("columns") or item.get("schema")
            if table_name and isinstance(columns, list):
                table_columns[str(table_name)] = [str(x) for x in columns]
            elif table_name and isinstance(columns, dict):
                table_columns[str(table_name)] = [str(x) for x in columns.keys()]
        if table_columns:
            return table_columns
    if db_path:
        try:
            with sqlite3.connect(db_path) as con:
                cur = con.cursor()
                cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
                tables = [row[0] for row in cur.fetchall()]
                for table_name in tables:
                    cur.execute(f'PRAGMA table_info("{table_name}")')
                    cols = [str(row[1]) for row in cur.fetchall() if len(row) > 1]
                    if cols:
                        table_columns[str(table_name)] = cols
        except Exception:
            pass
    return table_columns


def _dedupe_keep_order(items: List[str]) -> List[str]:
    out: List[str] = []
    seen = set()
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _extract_quoted_identifiers(sql: str) -> List[str]:
    return [m.group(1).strip() for m in QUOTED_IDENTIFIER_RE.finditer(sql or "") if m.group(1).strip()]


def _extract_table_names_from_sql(sql: str | None, schema_catalog: Any, db_path: str | None = None) -> List[str]:
    if not sql:
        return []
    text = sql
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    known_tables = list(table_map.keys())
    found: List[str] = []
    for pattern in (
        r'\bfrom\s+[`"]?([A-Za-z_][A-Za-z0-9_]*)[`"]?',
        r'\bjoin\s+[`"]?([A-Za-z_][A-Za-z0-9_]*)[`"]?',
    ):
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            name = match.group(1)
            if name in known_tables:
                found.append(name)
    if found:
        return _dedupe_keep_order(found)
    if len(known_tables) == 1:
        return known_tables
    lowered = text.lower()
    for name in known_tables:
        if re.search(rf'\b{re.escape(name.lower())}\b', lowered):
            found.append(name)
    if found:
        return _dedupe_keep_order(found)
    raw_found: List[str] = []
    for pattern in (
        r'\bfrom\s+[`"]?([A-Za-z_][A-Za-z0-9_]*)[`"]?',
        r'\bjoin\s+[`"]?([A-Za-z_][A-Za-z0-9_]*)[`"]?',
    ):
        for match in re.finditer(pattern, text, flags=re.IGNORECASE):
            raw_found.append(match.group(1))
    return _dedupe_keep_order(raw_found)


def _extract_columns_from_sql(sql: str | None, schema_catalog: Any, result_columns: List[Any] | None = None, db_path: str | None = None) -> List[str]:
    if not sql:
        return [str(col) for col in (result_columns or []) if isinstance(col, str) and "(" not in col and ")" not in col]
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    known_columns = _dedupe_keep_order([col for cols in table_map.values() for col in cols])
    known_tables = set(table_map.keys())
    if not known_columns:
        raw_columns = [identifier for identifier in _extract_quoted_identifiers(sql) if identifier not in known_tables]
        if raw_columns:
            return _dedupe_keep_order(raw_columns)
        return [str(col) for col in (result_columns or []) if isinstance(col, str) and "(" not in col and ")" not in col]
    found: List[str] = []
    for identifier in _extract_quoted_identifiers(sql):
        if identifier in known_columns:
            found.append(identifier)
    lowered_sql = sql.lower()
    for col in known_columns:
        if re.search(r"\s", col):
            continue
        if col.lower() in AGGREGATE_FUNCTIONS:
            continue
        if re.search(rf'\b{re.escape(col.lower())}\b', lowered_sql):
            found.append(col)
    for col in (result_columns or []):
        if isinstance(col, str) and col in known_columns:
            found.append(col)
    return _dedupe_keep_order(found)


def _build_provenance(*, schema_catalog: Any, db_path: str | None, sql: str | None, last_query_output: Dict[str, Any] | None, confidence: Dict[str, Any], phase1: Dict[str, Any] | None, phase3: Dict[str, Any] | None) -> Dict[str, Any]:
    result_columns = (last_query_output or {}).get("columns") or []
    tables = _extract_table_names_from_sql(sql, schema_catalog, db_path=db_path)
    columns = _extract_columns_from_sql(sql, schema_catalog, result_columns=result_columns, db_path=db_path)
    return {
        "tables_used": tables,
        "columns_used": columns,
        "sql_used": sql or "",
        "row_count": int((last_query_output or {}).get("row_count") or 0),
        "confidence_level": confidence.get("level", "unknown"),
        "clarification_happened": bool((phase1 or {}).get("status") in {"clarification_requested", "clarification_resolved"}),
        "repair_happened": bool((phase3 or {}).get("repair_count") or 0),
    }


def _format_trust_summary(provenance: Dict[str, Any]) -> str:
    tables = provenance.get("tables_used") or []
    columns = provenance.get("columns_used") or []
    sql_used = (provenance.get("sql_used") or "").strip()
    lines = ["", "---", "", "**Trust summary**", ""]
    lines.append(f"- **Table used:** {', '.join(f'`{t}`' for t in tables) if tables else 'Not identified'}")
    lines.append(f"- **Columns used:** {', '.join(f'`{c}`' for c in columns) if columns else 'Not identified'}")
    lines.append(f"- **Rows returned:** {provenance.get('row_count', 0)}")
    lines.append(f"- **Confidence:** {provenance.get('confidence_level', 'unknown')}")
    lines.append(f"- **Clarification happened:** {'Yes' if provenance.get('clarification_happened') else 'No'}")
    lines.append(f"- **Repair happened:** {'Yes' if provenance.get('repair_happened') else 'No'}")
    if sql_used:
        lines.extend(["", "**SQL used**", "", "```sql", sql_used, "```"])
    return "\n".join(lines)


def _repair_needed(*, question: str, analysis_policy: Dict[str, Any] | None, last_query_output: Dict[str, Any] | None, last_query_error: str | None, charts: List[Any], answer_text: str, last_sql: str | None) -> Tuple[bool, List[str]]:
    reasons: List[str] = []
    if last_query_error:
        reasons.append("sql_error")
    if _question_needs_data_execution(question, analysis_policy) and isinstance(last_query_output, dict) and last_query_output.get("ok") and int(last_query_output.get("row_count") or 0) == 0:
        reasons.append("empty_result")
    if _question_answer_mismatch(question, last_sql, answer_text):
        reasons.append("wrong_fields")
    result_level, _ = _result_shape_level(question, analysis_policy, last_query_output)
    if result_level == "low":
        reasons.append("wrong_result_shape")
    if _question_requests_chart(question) and not charts:
        chart_level, _ = _chart_suitability_level(question, charts, last_query_output)
        if chart_level in {"low", "medium"}:
            reasons.append("unusable_chart_shape")
    return bool(reasons), reasons


def _build_repair_prompt(*, question: str, analysis_policy: Dict[str, Any] | None, last_sql: str | None, last_query_error: str | None, repair_reasons: List[str]) -> str:
    reasons_text = ", ".join(repair_reasons) if repair_reasons else "unknown issue"
    extra = ""
    if _question_requests_failure_mode_breakdown(question):
        extra += (
            "- This is a failure-mode breakdown question. Use TWF/HDF/PWF/OSF/RNF if present.\n"
            "- Do not group by generic Type or Machine failure.\n"
        )
    if _question_requests_extremum_entity(question):
        extra += (
            "- This is an entity-extremum question. Compute the global minimum or maximum first.\n"
            "- Then select matching rows with deterministic tie handling.\n"
            "- Do not use unstable grouped ORDER BY ... LIMIT 1 SQL.\n"
        )
    return (
        "The previous attempt needs repair.\n\n"
        f"Original question:\n{question}\n\n"
        f"Previous SQL:\n{last_sql or 'None'}\n\n"
        f"Observed issue(s): {reasons_text}.\n"
        f"Previous SQL error: {last_query_error or 'None'}.\n\n"
        "Repair rules:\n"
        "- Preserve the original variables and metric from the user question.\n"
        "- If this is an association or correlation question over a continuous numeric predictor, do not group by each raw numeric value.\n"
        + extra +
        "- If SQL failed, fix the query using the exact schema names.\n"
        "- If the result shape was wrong, regenerate SQL that returns a compact result suitable for the question type.\n"
        "- If a chart was requested, produce chartable grouped values and call the plotting tool.\n"
        "- Answer only from corrected tool outputs."
    )


def _normalized_phrase(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", _lower(text)).strip()


def _question_subject_fragment(question: str) -> str:
    text = question or ""
    lower = _lower(text)
    split_points = []
    for marker in (" for ", " where ", " with ", " without "):
        idx = lower.find(marker)
        if idx >= 0:
            split_points.append(idx)
    if split_points:
        return text[: min(split_points)]
    return text


def _score_column_match(fragment: str, column: str) -> int:
    frag_tokens = [t for t in _normalized_phrase(fragment).split() if t]
    col_tokens = [t for t in _normalized_phrase(column).split() if t]
    score = 0
    for tok in frag_tokens:
        if tok in {"what", "is", "the", "of", "iqr", "interquartile", "range", "quartile", "which", "has"}:
            continue
        if tok in col_tokens:
            score += 3
        elif any(tok in ct or ct in tok for ct in col_tokens):
            score += 1
    return score


def _infer_target_column_for_exact_stat(question: str, schema_catalog: Any, db_path: str | None = None) -> tuple[str | None, str | None]:
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    if not table_map:
        return None, None
    subject = _question_subject_fragment(question)
    best_table = None
    best_col = None
    best_score = 0
    for table, cols in table_map.items():
        for col in cols:
            score = _score_column_match(subject, col)
            if score > best_score:
                best_score = score
                best_table = table
                best_col = col
    if best_score <= 0:
        if len(table_map) == 1:
            table, cols = next(iter(table_map.items()))
            for col in cols:
                if "temperature" in _normalized_phrase(col):
                    return table, col
        return None, None
    return best_table, best_col


def _infer_simple_binary_filters(question: str, schema_catalog: Any, db_path: str | None = None) -> list[str]:
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    known_columns = _dedupe_keep_order([c for cols in table_map.values() for c in cols])
    qnorm = f" {_normalized_phrase(question)} "
    filters: list[str] = []
    for col in known_columns:
        cnorm = _normalized_phrase(col)
        if not cnorm:
            continue
        if any(key in cnorm for key in ("failure", "flag", "status")):
            if f" without {cnorm} " in qnorm or f" no {cnorm} " in qnorm:
                filters.append(f'"{col}" = 0')
            elif f" with {cnorm} " in qnorm:
                filters.append(f'"{col}" = 1')
    return _dedupe_keep_order(filters)


def _build_iqr_sql(table: str, column: str, filters: list[str]) -> str:
    where_parts = [f'"{column}" IS NOT NULL'] + filters
    where_sql = " AND ".join(where_parts)
    return f"""WITH filtered AS (
    SELECT "{column}" AS value
    FROM "{table}"
    WHERE {where_sql}
),
ordered AS (
    SELECT
        value,
        ROW_NUMBER() OVER (ORDER BY value) AS rn,
        COUNT(*) OVER () AS n
    FROM filtered
),
quartiles AS (
    SELECT
        MAX(CASE WHEN rn = CAST(((n - 1) * 0.25) + 1 AS INT) THEN value END) AS q1,
        MAX(CASE WHEN rn = CAST(((n - 1) * 0.75) + 1 AS INT) THEN value END) AS q3
    FROM ordered
)
SELECT q1, q3, (q3 - q1) AS iqr
FROM quartiles"""


def _format_iqr_answer(column: str, parsed_output: Dict[str, Any]) -> str | None:
    rows = parsed_output.get("rows") or []
    cols = parsed_output.get("columns") or []
    if not rows or not cols:
        return None
    row = rows[0]
    data = {str(c): row[i] for i, c in enumerate(cols) if i < len(row)}
    q1 = data.get("q1")
    q3 = data.get("q3")
    iqr = data.get("iqr")
    if iqr is None:
        return None
    answer = f"The interquartile range of {column} is {_format_scalar(iqr)}."
    if q1 is not None and q3 is not None:
        answer += f" Q1 is {_format_scalar(q1)} and Q3 is {_format_scalar(q3)}."
    return answer


def _failure_mode_table(schema_catalog: Any, db_path: str | None = None) -> str | None:
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    for table, cols in table_map.items():
        if all(col in cols for col in FAILURE_MODE_COLUMNS):
            return table
    return None


def _build_failure_mode_breakdown_sql(table: str) -> str:
    return f"""WITH failure_counts AS (
    SELECT 'TWF' AS failure_type, SUM("TWF") AS failure_count FROM "{table}"
    UNION ALL
    SELECT 'HDF', SUM("HDF") FROM "{table}"
    UNION ALL
    SELECT 'PWF', SUM("PWF") FROM "{table}"
    UNION ALL
    SELECT 'OSF', SUM("OSF") FROM "{table}"
    UNION ALL
    SELECT 'RNF', SUM("RNF") FROM "{table}"
)
SELECT
    failure_type,
    failure_count,
    100.0 * failure_count / SUM(failure_count) OVER () AS proportion_pct
FROM failure_counts
ORDER BY failure_count DESC"""


def _format_failure_mode_breakdown_answer(parsed_output: Dict[str, Any], question: str) -> str | None:
    if not isinstance(parsed_output, dict) or not parsed_output.get("ok"):
        return None
    rows = parsed_output.get("rows") or []
    if not rows:
        return None
    count_lines: List[str] = []
    pct_lines: List[str] = []
    for row in rows:
        if len(row) < 3:
            continue
        label = str(row[0])
        count_lines.append(f"{label}: {_format_scalar(row[1])}")
        pct_lines.append(f"{label}: {_format_scalar(row[2])}%")
    if not count_lines:
        return None
    if _question_requests_chart(question):
        return (
            "Machine-failure breakdown by failure type:\n"
            + "\n".join(count_lines)
            + "\n\nProportion of all recorded failure-mode events:\n"
            + "\n".join(pct_lines)
        )
    return "\n".join(count_lines)


def _infer_extremum_direction(question: str) -> str | None:
    text = _lower(question)
    if any(term in text for term in EXTREMUM_LOW_HINTS):
        return "min"
    if any(term in text for term in EXTREMUM_HIGH_HINTS):
        return "max"
    return None


def _infer_entity_column(question: str, schema_catalog: Any, db_path: str | None = None) -> tuple[str | None, str | None]:
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    if not table_map:
        return None, None
    q = _normalized_phrase(question)
    preferred_names = ["Product ID", "Machine ID", "Tool ID"]
    for preferred in preferred_names:
        for table, cols in table_map.items():
            if preferred in cols and _normalized_phrase(preferred) in q:
                return table, preferred
    best_table = None
    best_col = None
    best_score = 0
    for table, cols in table_map.items():
        for col in cols:
            c_norm = _normalized_phrase(col)
            score = 0
            if " id" in f" {c_norm} ":
                score += 2
            if c_norm in q:
                score += 3
            if "product" in q and "product" in c_norm:
                score += 2
            if "machine" in q and "machine" in c_norm:
                score += 2
            if score > best_score:
                best_score = score
                best_table = table
                best_col = col
    return best_table, best_col


def _infer_metric_column_for_extremum(question: str, schema_catalog: Any, db_path: str | None = None) -> tuple[str | None, str | None]:
    table_map = _schema_tables_and_columns(schema_catalog, db_path=db_path)
    if not table_map:
        return None, None
    q = _normalized_phrase(question)
    best_table = None
    best_col = None
    best_score = 0
    skip_tokens = {"which", "what", "lowest", "highest", "minimum", "maximum", "smallest", "largest", "product", "machine", "id", "has", "and", "how", "much", "it"}
    for table, cols in table_map.items():
        for col in cols:
            c_norm = _normalized_phrase(col)
            if " id" in f" {c_norm} ":
                continue
            score = 0
            if c_norm in q:
                score += 4
            for tok in c_norm.split():
                if tok in q and tok not in skip_tokens:
                    score += 1
            if score > best_score:
                best_score = score
                best_table = table
                best_col = col
    return best_table, best_col


def _build_extremum_entity_sql(table: str, entity_col: str, metric_col: str, direction: str) -> str:
    agg = "MIN" if direction == "min" else "MAX"
    return f"""WITH extremum AS (
    SELECT {agg}("{metric_col}") AS extremum_value
    FROM "{table}"
    WHERE "{metric_col}" IS NOT NULL
)
SELECT "{entity_col}", "{metric_col}" AS extremum_value
FROM "{table}"
WHERE "{metric_col}" = (SELECT extremum_value FROM extremum)
ORDER BY rowid ASC
LIMIT 1"""


def _format_extremum_entity_answer(question: str, entity_col: str, metric_col: str, parsed_output: Dict[str, Any]) -> str | None:
    rows = parsed_output.get("rows") or []
    if not rows or len(rows[0]) < 2:
        return None
    entity = rows[0][0]
    value = rows[0][1]
    direction = _infer_extremum_direction(question)
    if direction == "min":
        return f"The {entity_col} with the lowest {metric_col} is {entity}, and the amount is {_format_scalar(value)}."
    if direction == "max":
        return f"The {entity_col} with the highest {metric_col} is {entity}, and the amount is {_format_scalar(value)}."
    return f"{entity_col}: {_format_scalar(entity)} | value: {_format_scalar(value)}"


def _maybe_run_direct_exact_stat(*, question: str, analysis_policy: Dict[str, Any] | None, schema_catalog: Any, db_path: str) -> tuple[str, Dict[str, Any], str] | None:
    if (analysis_policy or {}).get("type") != "iqr_exact_sql":
        return None
    table, column = _infer_target_column_for_exact_stat(question, schema_catalog, db_path=db_path)
    if not table or not column:
        return None
    filters = _infer_simple_binary_filters(question, schema_catalog, db_path=db_path)
    sql = _build_iqr_sql(table, column, filters)
    raw = query_db(sql_query=sql, db_path=db_path)
    parsed = json.loads(raw)
    if not parsed.get("ok") or int(parsed.get("row_count") or 0) <= 0:
        return None
    answer = _format_iqr_answer(column, parsed)
    if not answer:
        return None
    return answer, parsed, sql


def _maybe_run_direct_failure_mode_breakdown(*, question: str, analysis_policy: Dict[str, Any] | None, schema_catalog: Any, db_path: str) -> tuple[str, Dict[str, Any], str, List[Any], List[Dict[str, Any]], str | None] | None:
    if (analysis_policy or {}).get("type") != "failure_mode_breakdown":
        return None
    table = _failure_mode_table(schema_catalog, db_path=db_path)
    if not table:
        return None
    sql = _build_failure_mode_breakdown_sql(table)
    raw = query_db(sql_query=sql, db_path=db_path)
    parsed = json.loads(raw)
    if not parsed.get("ok") or int(parsed.get("row_count") or 0) <= 0:
        return None
    answer = _format_failure_mode_breakdown_answer(parsed, question)
    if not answer:
        return None
    charts: List[Any] = []
    tool_outputs: List[Dict[str, Any]] = [{
        "tool_name": "query_db_direct_failure_mode",
        "arguments": {"sql_query": sql, "db_path": db_path},
        "output": parsed,
    }]
    chart_error: str | None = None
    if _question_requests_chart(question):
        rows = parsed.get("rows") or []
        chart_payload = {
            "plot_type": _infer_plot_type(question),
            "x_values": [str(row[0]) for row in rows if len(row) >= 3],
            "y_values": [float(row[2]) for row in rows if len(row) >= 3],
            "plot_title": "Proportion of machine failures by failure type",
            "x_label": "Failure type",
            "y_label": "Proportion (%)",
        }
        try:
            chart_raw = plot_chart(**chart_payload)
            chart_output = json.loads(chart_raw)
            tool_outputs.append(
                {
                    "tool_name": "plot_chart_direct_failure_mode",
                    "arguments": chart_payload,
                    "output": chart_output,
                }
            )
            if chart_output.get("ok"):
                charts.append(create_plotly_figure(chart_output))
            else:
                chart_error = chart_output.get("error")
        except Exception as exc:
            chart_error = str(exc)
    return answer, parsed, sql, charts, tool_outputs, chart_error


def _maybe_run_direct_extremum_entity(*, question: str, analysis_policy: Dict[str, Any] | None, schema_catalog: Any, db_path: str) -> tuple[str, Dict[str, Any], str] | None:
    if (analysis_policy or {}).get("type") != "extremum_entity":
        return None
    direction = _infer_extremum_direction(question)
    if direction is None:
        return None
    entity_table, entity_col = _infer_entity_column(question, schema_catalog, db_path=db_path)
    metric_table, metric_col = _infer_metric_column_for_extremum(question, schema_catalog, db_path=db_path)
    if not entity_table or not entity_col or not metric_table or not metric_col:
        return None
    if entity_table != metric_table:
        return None
    sql = _build_extremum_entity_sql(entity_table, entity_col, metric_col, direction)
    raw = query_db(sql_query=sql, db_path=db_path)
    parsed = json.loads(raw)
    if not parsed.get("ok") or int(parsed.get("row_count") or 0) <= 0:
        return None
    answer = _format_extremum_entity_answer(question, entity_col, metric_col, parsed)
    if not answer:
        return None
    return answer, parsed, sql


class Agent:
    def __init__(self, db_path: str, runtime_context: str):
        self.db_path = db_path
        self.runtime_context = runtime_context
        self.schema_catalog = get_schema_catalog(db_path)
        self.pending_clarification: Dict[str, Any] | None = None
        self.bot = NvidiaToolAgent(
            system_message=build_system_message(runtime_context),
            tools_schema=get_tool_schemas(db_path),
            tool_functions={"query_db": query_db, "plot_chart": plot_chart},
        )

    def clear(self) -> None:
        self.pending_clarification = None
        self.bot.clear_conversation_history()

    def _maybe_handle_clarification(self, question: str) -> Tuple[str | None, Dict[str, Any] | None]:
        if self.pending_clarification is not None:
            original_question = self.pending_clarification.get("original_question", "")
            clarification_message = self.pending_clarification.get("message", "")
            merged_question = (
                "Original user request:\n"
                f"{original_question}\n\n"
                "The system asked this clarification question:\n"
                f"{clarification_message}\n\n"
                "The user clarified with this reply:\n"
                f"{question}\n\n"
                "Use the clarification only to resolve the specific ambiguity. Preserve the original analytical intent, target variable, grouping variable, filter conditions, and question type from the original user request unless the user explicitly changes them. Do not replace the original task with a different one. Do not ask the same clarification again unless the new reply is still impossible to interpret."
            )
            debug = {"phase1": {"status": "clarification_resolved", "original_question": original_question, "user_clarification": question}}
            self.pending_clarification = None
            return merged_question, debug

        if _question_has_multiple_valid_analyses(question):
            message = _multi_analysis_clarification_message(question)
            self.pending_clarification = {
                "reason": "multiple_valid_analyses",
                "message": message,
                "original_question": question,
                "candidates": ["grouped_summary", "association_analysis"],
            }
            debug = {
                "phase1": {
                    "status": "clarification_requested",
                    "reason": "multiple_valid_analyses",
                    "candidates": ["grouped_summary", "association_analysis"],
                },
                "sql": None,
                "tool_outputs": [],
                "confidence": {"level": "low", "action": "ask_clarification"},
            }
            return message, debug

        clarification = detect_clarification_need(question, self.schema_catalog)
        if clarification is not None:
            self.pending_clarification = {**clarification, "original_question": question}
            debug = {
                "phase1": {"status": "clarification_requested", "reason": clarification.get("reason"), "candidates": clarification.get("candidates", [])},
                "sql": None,
                "tool_outputs": [],
                "confidence": {"level": "low", "action": "ask_clarification"},
            }
            return clarification.get("message") or "Please clarify your request.", debug
        return None, None

    def _collect_tool_outputs(self, steps: List[Dict[str, Any]], question: str) -> Tuple[List[Any], List[Dict[str, Any]], str | None, Dict[str, Any] | None, str | None]:
        charts: List[Any] = []
        tool_outputs: List[Dict[str, Any]] = []
        last_sql = None
        last_query_output: Dict[str, Any] | None = None
        last_query_error: str | None = None
        for step in steps:
            if step.get("kind") != "tool_call":
                continue
            tool_name = step.get("tool_name")
            output_text = step.get("output") or ""
            try:
                parsed_output = json.loads(output_text)
            except Exception:
                parsed_output = None
            tool_outputs.append({"tool_name": tool_name, "arguments": step.get("arguments") or {}, "output": parsed_output if parsed_output is not None else output_text})
            if tool_name == "query_db" and isinstance(parsed_output, dict):
                if parsed_output.get("sql"):
                    last_sql = parsed_output["sql"]
                if parsed_output.get("ok"):
                    last_query_output = parsed_output
                    last_query_error = None
                else:
                    last_query_error = parsed_output.get("error") or "Unknown SQL error"
            if tool_name == "plot_chart" and isinstance(parsed_output, dict) and parsed_output.get("ok"):
                try:
                    charts.append(create_plotly_figure(parsed_output))
                except Exception:
                    pass
        if not charts and _question_requests_chart(question) and last_query_output is not None:
            fallback_payload = _auto_chart_payload_from_query(last_query_output, question)
            if fallback_payload is not None:
                try:
                    fallback_output = json.loads(plot_chart(**fallback_payload))
                    if fallback_output.get("ok"):
                        charts.append(create_plotly_figure(fallback_output))
                        tool_outputs.append({"tool_name": "plot_chart_fallback", "arguments": fallback_payload, "output": fallback_output})
                except Exception:
                    pass
        return charts, tool_outputs, last_sql, last_query_output, last_query_error

    def answer(self, question: str) -> Tuple[str, List[Any], Dict[str, Any]]:
        incoming_question = question
        clarification_output, clarification_debug = self._maybe_handle_clarification(question)
        if clarification_output is not None and clarification_debug is not None:
            if clarification_debug.get("phase1", {}).get("status") == "clarification_requested":
                return clarification_output, [], clarification_debug
            question = clarification_output

        confidence_question = incoming_question
        if clarification_debug and clarification_debug.get("phase1", {}).get("status") == "clarification_resolved":
            confidence_question = clarification_debug.get("phase1", {}).get("original_question") or incoming_question

        routed_question, analysis_policy = _augment_question_for_analysis_policy(question)

        direct_failure_mode = _maybe_run_direct_failure_mode_breakdown(
            question=confidence_question,
            analysis_policy=analysis_policy or {"type": "none"},
            schema_catalog=self.schema_catalog,
            db_path=self.db_path,
        )
        if direct_failure_mode is not None:
            answer_text, last_query_output, last_sql, charts, tool_outputs, chart_error = direct_failure_mode
            last_query_error = chart_error
            phase1_status = clarification_debug.get("phase1", {}).get("status") if clarification_debug else "direct_execution"
            confidence = _assess_confidence(
                question=confidence_question,
                phase1_status=phase1_status,
                analysis_policy=analysis_policy or {"type": "none"},
                answer_text=answer_text,
                charts=charts,
                last_sql=last_sql,
                last_query_output=last_query_output,
                last_query_error=last_query_error,
            )
            answer_text, charts = _apply_confidence_policy(question=confidence_question, answer_text=answer_text, charts=charts, confidence=confidence)
            phase3 = {"repair_attempted": False, "repair_count": 0, "repair_reasons": []}
            provenance = _build_provenance(
                schema_catalog=self.schema_catalog,
                db_path=self.db_path,
                sql=last_sql,
                last_query_output=last_query_output,
                confidence=confidence,
                phase1=clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
                phase3=phase3,
            )
            if confidence.get("action") in {"answer", "verify"}:
                answer_text = answer_text.rstrip() + _format_trust_summary(provenance)
            debug = {
                "phase1": clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
                "phase2": {"status": "confidence_evaluated", "confidence_level": confidence.get("level"), "action": confidence.get("action")},
                "phase3": phase3,
                "phase4": {"status": "provenance_built", **provenance},
                "analysis_policy": analysis_policy or {"type": "none"},
                "sql": last_sql,
                "sql_error": last_query_error,
                "tool_outputs": tool_outputs,
                "confidence": confidence,
                "provenance": provenance,
            }
            return answer_text, charts, debug

        direct_extremum = _maybe_run_direct_extremum_entity(
            question=confidence_question,
            analysis_policy=analysis_policy or {"type": "none"},
            schema_catalog=self.schema_catalog,
            db_path=self.db_path,
        )
        if direct_extremum is not None:
            answer_text, last_query_output, last_sql = direct_extremum
            charts: List[Any] = []
            tool_outputs = [{"tool_name": "query_db_direct_extremum_entity", "arguments": {"sql_query": last_sql, "db_path": self.db_path}, "output": last_query_output}]
            last_query_error = None
            phase1_status = clarification_debug.get("phase1", {}).get("status") if clarification_debug else "direct_execution"
            confidence = _assess_confidence(
                question=confidence_question,
                phase1_status=phase1_status,
                analysis_policy=analysis_policy or {"type": "none"},
                answer_text=answer_text,
                charts=charts,
                last_sql=last_sql,
                last_query_output=last_query_output,
                last_query_error=last_query_error,
            )
            answer_text, charts = _apply_confidence_policy(question=confidence_question, answer_text=answer_text, charts=charts, confidence=confidence)
            phase3 = {"repair_attempted": False, "repair_count": 0, "repair_reasons": []}
            provenance = _build_provenance(
                schema_catalog=self.schema_catalog,
                db_path=self.db_path,
                sql=last_sql,
                last_query_output=last_query_output,
                confidence=confidence,
                phase1=clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
                phase3=phase3,
            )
            if confidence.get("action") in {"answer", "verify"}:
                answer_text = answer_text.rstrip() + _format_trust_summary(provenance)
            debug = {
                "phase1": clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
                "phase2": {"status": "confidence_evaluated", "confidence_level": confidence.get("level"), "action": confidence.get("action")},
                "phase3": phase3,
                "phase4": {"status": "provenance_built", **provenance},
                "analysis_policy": analysis_policy or {"type": "none"},
                "sql": last_sql,
                "sql_error": None,
                "tool_outputs": tool_outputs,
                "confidence": confidence,
                "provenance": provenance,
            }
            return answer_text, charts, debug

        direct_exact = _maybe_run_direct_exact_stat(
            question=confidence_question,
            analysis_policy=analysis_policy or {"type": "none"},
            schema_catalog=self.schema_catalog,
            db_path=self.db_path,
        )
        if direct_exact is not None:
            answer_text, last_query_output, last_sql = direct_exact
            charts: List[Any] = []
            tool_outputs = [{"tool_name": "query_db_direct_exact_stat", "arguments": {"sql_query": last_sql, "db_path": self.db_path}, "output": last_query_output}]
            last_query_error = None
            phase1_status = clarification_debug.get("phase1", {}).get("status") if clarification_debug else "direct_execution"
            confidence = _assess_confidence(
                question=confidence_question,
                phase1_status=phase1_status,
                analysis_policy=analysis_policy or {"type": "none"},
                answer_text=answer_text,
                charts=charts,
                last_sql=last_sql,
                last_query_output=last_query_output,
                last_query_error=last_query_error,
            )
            answer_text, charts = _apply_confidence_policy(question=confidence_question, answer_text=answer_text, charts=charts, confidence=confidence)
            phase3 = {"repair_attempted": False, "repair_count": 0, "repair_reasons": []}
            provenance = _build_provenance(
                schema_catalog=self.schema_catalog,
                db_path=self.db_path,
                sql=last_sql,
                last_query_output=last_query_output,
                confidence=confidence,
                phase1=clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
                phase3=phase3,
            )
            if confidence.get("action") in {"answer", "verify"}:
                answer_text = answer_text.rstrip() + _format_trust_summary(provenance)
            debug = {
                "phase1": clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
                "phase2": {"status": "confidence_evaluated", "confidence_level": confidence.get("level"), "action": confidence.get("action")},
                "phase3": phase3,
                "phase4": {"status": "provenance_built", **provenance},
                "analysis_policy": analysis_policy or {"type": "none"},
                "sql": last_sql,
                "sql_error": None,
                "tool_outputs": tool_outputs,
                "confidence": confidence,
                "provenance": provenance,
            }
            return answer_text, charts, debug

        assistant_message, steps = self.bot.ask(routed_question)
        charts, tool_outputs, last_sql, last_query_output, last_query_error = self._collect_tool_outputs(steps, confidence_question)
        answer_text = (assistant_message.get("content") or "").strip()

        repair_attempted = False
        repair_reasons: List[str] = []
        for _ in range(2):
            needs_repair, current_reasons = _repair_needed(
                question=confidence_question,
                analysis_policy=analysis_policy or {"type": "none"},
                last_query_output=last_query_output,
                last_query_error=last_query_error,
                charts=charts,
                answer_text=answer_text,
                last_sql=last_sql,
            )
            if not needs_repair:
                break
            repair_attempted = True
            repair_reasons = current_reasons
            repair_prompt = _build_repair_prompt(
                question=confidence_question,
                analysis_policy=analysis_policy or {"type": "none"},
                last_sql=last_sql,
                last_query_error=last_query_error,
                repair_reasons=current_reasons,
            )
            assistant_message, steps = self.bot.ask(repair_prompt)
            charts, tool_outputs, last_sql, last_query_output, last_query_error = self._collect_tool_outputs(steps, confidence_question)
            answer_text = (assistant_message.get("content") or "").strip()

        if not answer_text or answer_text == GENERIC_FINAL_FAILURE_MESSAGE:
            fallback_answer = _fallback_answer_from_query(last_query_output)
            answer_text = fallback_answer or GENERIC_FINAL_FAILURE_MESSAGE

        phase1_status = clarification_debug.get("phase1", {}).get("status") if clarification_debug else "direct_execution"
        confidence = _assess_confidence(
            question=confidence_question,
            phase1_status=phase1_status,
            analysis_policy=analysis_policy or {"type": "none"},
            answer_text=answer_text,
            charts=charts,
            last_sql=last_sql,
            last_query_output=last_query_output,
            last_query_error=last_query_error,
        )
        answer_text, charts = _apply_confidence_policy(question=confidence_question, answer_text=answer_text, charts=charts, confidence=confidence)

        phase3 = {"repair_attempted": repair_attempted, "repair_count": 1 if repair_attempted else 0, "repair_reasons": repair_reasons}
        provenance = _build_provenance(
            schema_catalog=self.schema_catalog,
            db_path=self.db_path,
            sql=last_sql,
            last_query_output=last_query_output,
            confidence=confidence,
            phase1=clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
            phase3=phase3,
        )
        if confidence.get("action") in {"answer", "verify"}:
            answer_text = answer_text.rstrip() + _format_trust_summary(provenance)

        debug = {
            "phase1": clarification_debug.get("phase1") if clarification_debug else {"status": "direct_execution"},
            "phase2": {"status": "confidence_evaluated", "confidence_level": confidence.get("level"), "action": confidence.get("action")},
            "phase3": phase3,
            "phase4": {"status": "provenance_built", **provenance},
            "analysis_policy": analysis_policy or {"type": "none"},
            "sql": last_sql,
            "sql_error": last_query_error,
            "tool_outputs": tool_outputs,
            "confidence": confidence,
            "provenance": provenance,
        }
        return answer_text, charts, debug
