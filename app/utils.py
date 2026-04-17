from __future__ import annotations

import difflib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple


# ============================================================================
# Text controls
# ============================================================================

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "between",
    "by",
    "compare",
    "count",
    "create",
    "each",
    "for",
    "from",
    "get",
    "give",
    "graph",
    "group",
    "how",
    "in",
    "is",
    "it",
    "line",
    "list",
    "make",
    "me",
    "of",
    "on",
    "or",
    "per",
    "pie",
    "plot",
    "scatter",
    "show",
    "sum",
    "the",
    "to",
    "total",
    "trend",
    "using",
    "value",
    "what",
    "which",
    "with",
    "bar",
    "chart",
    "average",
    "mean",
    "median",
    "min",
    "max",
    "minimum",
    "maximum",
    "across",
    "over",
    "time",
    "please",
    "can",
    "could",
    "would",
    "should",
    "tell",
    "find",
    "compute",
    "calculate",
    "draw",
    "visualize",
    "visualise",
}

# Words that often appear in prompts or instructions and should never drive
# schema clarification.
INSTRUCTION_LEAK_TOKENS = {
    "you",
    "your",
    "yours",
    "reliable",
    "manufacturing",
    "agent",
    "faithfully",
    "provided",
    "schema",
    "context",
    "tool",
    "tools",
    "output",
    "outputs",
    "finalising",
    "finalizing",
    "confidence",
    "critical",
    "rules",
    "task",
    "answer",
    "question",
    "questions",
    "carefully",
    "briefly",
    "exact",
    "correctly",
    "final",
    "reply",
    "system",
    "user",
    "assistant",
    "grounded",
    "clarification",
    "column",
    "columns",
    "table",
    "tables",
    "dataset",
    "datasets",
    "sql",
    "sqlite",
    "analysis",
    "analysi",
    "data",
}

# Generic analytic terms that only matter if they map to multiple real columns.
AMBIGUOUS_TOKENS = {
    "temperature",
    "failure",
    "speed",
    "wear",
    "id",
    "type",
    "time",
    "date",
    "pressure",
    "value",
    "amount",
    "score",
    "status",
    "label",
    "rate",
    "mode",
}

COMMON_LITERAL_VALUES = {
    "active",
    "idle",
    "maintenance",
    "normal",
    "high",
    "low",
    "medium",
    "yes",
    "no",
    "true",
    "false",
    "on",
    "off",
    "open",
    "closed",
    "pass",
    "fail",
    "good",
    "bad",
}

PROTECTED_METRIC_PHRASES = {
    "failure rate",
    "machine failure rate",
    "error rate",
    "defect rate",
    "production rate",
    "maintenance score",
}

ANALYTIC_HINT_WORDS = {
    "average",
    "avg",
    "mean",
    "sum",
    "total",
    "median",
    "variance",
    "std",
    "deviation",
    "count",
    "number",
    "ratio",
    "proportion",
    "percentage",
    "percent",
    "correlation",
    "relationship",
    "association",
    "affect",
    "impact",
    "influence",
    "distribution",
    "compare",
    "comparison",
    "trend",
}


# ============================================================================
# Basic text helpers
# ============================================================================


def sanitize_table_name(name: str) -> str:
    safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(name).strip())
    safe = safe.strip("_") or "dataset"
    if safe[0].isdigit():
        safe = f"t_{safe}"
    return safe.lower()



def normalize_text(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", " ", str(text).strip().lower())
    return re.sub(r"\s+", " ", cleaned).strip()



def tokenize_text(text: str) -> List[str]:
    return [tok for tok in normalize_text(text).split() if tok and tok not in STOPWORDS]



def _tokenize_for_clarification(text: str) -> List[str]:
    tokens: List[str] = []
    for token in tokenize_text(text):
        if len(token) < 3:
            continue
        if token in INSTRUCTION_LEAK_TOKENS:
            continue
        tokens.append(token)
    return tokens


# ============================================================================
# SQLite helpers
# ============================================================================


def sqlite_schema(db_path: str) -> str:
    with sqlite3.connect(db_path) as con:
        cur = con.cursor()
        cur.execute(
            "SELECT sql FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name;"
        )
        rows = cur.fetchall()
    return "\n".join(row[0] for row in rows if row and row[0])



def list_tables(db_path: str) -> List[str]:
    with sqlite3.connect(db_path) as con:
        cur = con.cursor()
        cur.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name;"
        )
        rows = cur.fetchall()
    return [row[0] for row in rows]



def pragma_table_info(db_path: str, table: str) -> List[str]:
    with sqlite3.connect(db_path) as con:
        cur = con.cursor()
        cur.execute(f'PRAGMA table_info("{table}");')
        rows = cur.fetchall()
    return [row[1] for row in rows]



def get_schema_catalog(db_path: str) -> List[Dict[str, Any]]:
    catalog: List[Dict[str, Any]] = []

    for table in list_tables(db_path):
        for column in pragma_table_info(db_path, table):
            catalog.append(
                {
                    "table": table,
                    "column": column,
                    "normalized": normalize_text(column),
                    "tokens": tokenize_text(column),
                }
            )

    return catalog



def get_sample_rows_text(db_path: str, limit: int = 3) -> str:
    parts: List[str] = []

    with sqlite3.connect(db_path) as con:
        for table in list_tables(db_path):
            cur = con.execute(f'SELECT * FROM "{table}" LIMIT {int(limit)};')
            cols = [desc[0] for desc in cur.description] if cur.description else []
            rows = cur.fetchall()

            parts.append(f"Table: {table}")
            parts.append(f"Columns: {', '.join(cols)}")

            if rows:
                for row in rows:
                    parts.append(f"Sample row: {row}")
            else:
                parts.append("Sample row: (no rows)")

            parts.append("")

    return "\n".join(parts).strip()


# ============================================================================
# Rendering / JSON helpers
# ============================================================================


def rows_to_markdown(
    headers: List[str],
    rows: List[Tuple[Any, ...]],
    max_rows: int = 30,
) -> str:
    limited_rows = rows[:max_rows]

    def esc(value: Any) -> str:
        text = "" if value is None else str(value)
        return text.replace("\n", " ").replace("|", "\\|")

    header_line = "| " + " | ".join(esc(h) for h in headers) + " |"
    separator = "| " + " | ".join(["---"] * len(headers)) + " |"
    body = ["| " + " | ".join(esc(v) for v in row) + " |" for row in limited_rows]

    if not body:
        body = ["| " + " | ".join([""] * len(headers)) + " |"]

    extra = ""
    if len(rows) > max_rows:
        extra = f"\n\nShowing first {max_rows} rows out of {len(rows)}."

    return "\n".join([header_line, separator] + body) + extra



def ensure_json_string(payload: Dict[str, Any]) -> str:
    return json.dumps(payload, ensure_ascii=False)



def load_data_dictionary(json_path: str) -> Dict[str, Any]:
    path = Path(json_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))



def save_data_dictionary(json_path: str, payload: Dict[str, Any]) -> None:
    path = Path(json_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )



def build_runtime_context(description: str, schema_text: str, sample_rows_text: str) -> str:
    user_description = (description or "").strip() or "(No user dataset description provided.)"
    return (
        "DATASET DESCRIPTION\n"
        f"{user_description}\n\n"
        "SQLITE SCHEMA\n"
        f"{schema_text}\n\n"
        "SAMPLE ROWS\n"
        f"{sample_rows_text}"
    )


# ============================================================================
# Clarification helpers
# ============================================================================


def _extract_user_question_only(text: str) -> str:
    """
    Defensive cleanup only.
    Best practice is still to pass the raw user question directly.
    """
    raw = str(text or "").strip()
    if not raw:
        return ""

    lowered = raw.lower()
    markers = [
        "[user question]",
        "user question:",
        "question:",
        "user query:",
        "[question]",
    ]

    best_index = -1
    best_marker = ""
    for marker in markers:
        idx = lowered.rfind(marker)
        if idx > best_index:
            best_index = idx
            best_marker = marker

    if best_index >= 0:
        return raw[best_index + len(best_marker):].strip()

    return raw



def _quoted_phrases(question: str) -> List[str]:
    if not question:
        return []

    phrases: List[str] = []
    for match in re.findall(r'"([^"]+)"|\'([^\']+)\'', question):
        phrase = (match[0] or match[1]).strip()
        if phrase:
            phrases.append(phrase)

    return phrases



def _all_columns(schema_catalog: List[Dict[str, Any]]) -> List[str]:
    seen = set()
    columns: List[str] = []

    for item in schema_catalog:
        column = item["column"]
        if column not in seen:
            seen.add(column)
            columns.append(column)

    return columns



def _exact_columns_in_question(
    question: str,
    schema_catalog: List[Dict[str, Any]],
) -> List[str]:
    q_norm = f" {normalize_text(question)} "
    found: List[str] = []
    seen = set()

    for column in _all_columns(schema_catalog):
        c_norm = normalize_text(column)
        if c_norm and f" {c_norm} " in q_norm and column not in seen:
            seen.add(column)
            found.append(column)

    return found



def _extract_candidate_phrases(question: str) -> List[str]:
    """
    Extract likely schema-like phrases from the user question only.
    Conservative on purpose.
    """
    question = question or ""

    patterns = [
        r"(?:average|avg|mean|sum|total|median|min|minimum|max|maximum|count|number of|variance|standard deviation|std)\s+(.+?)(?:\s+for each|\s+by|\s+per|\s+across|\s+where|\s+with|\s+above|\s+below|\s+greater than|\s+less than|\s*$)",
        r"(?:for each|by|per|across)\s+(.+?)(?:\s+where|\s+with|\s+above|\s+below|\s+greater than|\s+less than|\s*$)",
        r"how\s+do\s+(.+?)\s+affect\s+(.+?)(?:\s*$)",
        r"how\s+does\s+(.+?)\s+affect\s+(.+?)(?:\s*$)",
        r"impact\s+of\s+(.+?)\s+on\s+(.+?)(?:\s*$)",
        r"influence\s+of\s+(.+?)\s+on\s+(.+?)(?:\s*$)",
        r"relationship\s+between\s+(.+?)\s+and\s+(.+?)(?:\s*$)",
        r"association\s+between\s+(.+?)\s+and\s+(.+?)(?:\s*$)",
        r"correlation\s+between\s+(.+?)\s+and\s+(.+?)(?:\s*$)",
    ]

    phrases: List[str] = []
    for pattern in patterns:
        for match in re.finditer(pattern, question, flags=re.IGNORECASE):
            groups = [g.strip(" ?.,") for g in match.groups() if g and g.strip(" ?.,")]
            phrases.extend(groups)

    seen = set()
    ordered: List[str] = []

    for phrase in phrases:
        key = normalize_text(phrase)
        if key and key not in seen:
            seen.add(key)
            ordered.append(phrase)

    return ordered



def _closest_columns(
    phrase: str,
    schema_catalog: List[Dict[str, Any]],
    n: int = 3,
    min_score: float = 0.72,
) -> List[str]:
    normalized_phrase = normalize_text(phrase)
    phrase_tokens = set(tokenize_text(phrase))
    all_columns = _all_columns(schema_catalog)

    scored: List[Tuple[float, str]] = []

    for column in all_columns:
        column_normalized = normalize_text(column)
        column_tokens = set(tokenize_text(column))

        seq_score = difflib.SequenceMatcher(
            None,
            normalized_phrase,
            column_normalized,
        ).ratio()

        overlap_score = 0.0
        union = phrase_tokens | column_tokens
        if union:
            overlap_score = len(phrase_tokens & column_tokens) / len(union)

        score = max(seq_score, 0.55 * seq_score + 0.45 * overlap_score)
        if score >= min_score:
            scored.append((score, column))

    scored.sort(key=lambda item: (-item[0], item[1]))

    seen = set()
    results: List[str] = []

    for _, column in scored:
        if column not in seen:
            seen.add(column)
            results.append(column)
        if len(results) >= n:
            break

    return results



def _looks_like_literal_value(token_or_phrase: str, question: str) -> bool:
    value = normalize_text(token_or_phrase)
    q = question or ""

    if not value:
        return False

    if value in COMMON_LITERAL_VALUES:
        return True

    if f"'{token_or_phrase}'" in q or f'"{token_or_phrase}"' in q:
        return True

    patterns = [
        rf"=\s*['\"]?{re.escape(token_or_phrase)}['\"]?",
        rf"\bis\s+['\"]?{re.escape(token_or_phrase)}['\"]?",
        rf"\bequals\s+['\"]?{re.escape(token_or_phrase)}['\"]?",
        rf"\bstatus\s+['\"]?{re.escape(token_or_phrase)}['\"]?",
        rf"\bmode\s+['\"]?{re.escape(token_or_phrase)}['\"]?",
        rf"\btype\s+['\"]?{re.escape(token_or_phrase)}['\"]?",
    ]

    for pattern in patterns:
        if re.search(pattern, q, flags=re.IGNORECASE):
            return True

    return False



def _protected_metric_phrases(question: str) -> List[str]:
    normalized_question = normalize_text(question)
    return [phrase for phrase in PROTECTED_METRIC_PHRASES if phrase in normalized_question]



def _token_to_matching_columns(
    token: str,
    schema_catalog: List[Dict[str, Any]],
) -> List[str]:
    matched: List[str] = []

    for item in schema_catalog:
        if token in item["tokens"] or token == item["normalized"]:
            matched.append(item["column"])

    return list(dict.fromkeys(matched))



def _question_has_column_differentiator(
    token: str,
    matching_columns: List[str],
    question_tokens: set[str],
    exact_columns_found: List[str],
) -> bool:
    exact_set = set(exact_columns_found)

    for column in matching_columns:
        if column in exact_set:
            return True

        extra_tokens = [t for t in tokenize_text(column) if t != token]
        if any(t in question_tokens for t in extra_tokens):
            return True

    return False


# ============================================================================
# Main clarification detector
# ============================================================================


def detect_clarification_need(
    question: str,
    schema_catalog: List[Dict[str, Any]],
) -> Dict[str, Any] | None:
    """
    IMPORTANT:
    Pass only the raw user question here.
    Do not pass the full system prompt, runtime context, or message history.
    """
    raw_question = _extract_user_question_only(question)
    if not raw_question.strip():
        return None

    question_tokens = set(_tokenize_for_clarification(raw_question))
    exact_columns_found = _exact_columns_in_question(raw_question, schema_catalog)
    quoted_values = {normalize_text(value) for value in _quoted_phrases(raw_question)}
    protected_phrases = set(_protected_metric_phrases(raw_question))
    all_column_norms = {normalize_text(col) for col in _all_columns(schema_catalog)}

    # ------------------------------------------------------------------
    # 1. Ambiguous generic token detection
    # ------------------------------------------------------------------
    candidate_ambiguities: List[Tuple[str, List[str]]] = []

    for token in sorted(question_tokens):
        if token in quoted_values:
            continue
        if token in protected_phrases:
            continue
        if token in INSTRUCTION_LEAK_TOKENS:
            continue
        if _looks_like_literal_value(token, raw_question):
            continue

        if token == "rate" and protected_phrases:
            continue
        if token not in AMBIGUOUS_TOKENS:
            continue

        matching_columns = _token_to_matching_columns(token, schema_catalog)
        if len(matching_columns) < 2:
            continue

        has_differentiator = _question_has_column_differentiator(
            token=token,
            matching_columns=matching_columns,
            question_tokens=question_tokens,
            exact_columns_found=exact_columns_found,
        )
        if has_differentiator:
            continue

        candidate_ambiguities.append((token, matching_columns))

    if candidate_ambiguities:
        token, candidates = sorted(
            candidate_ambiguities,
            key=lambda item: (-len(item[1]), item[0]),
        )[0]

        return {
            "kind": "clarification_needed",
            "reason": "ambiguous_column_family",
            "token": token,
            "candidates": candidates,
            "message": (
                f"I want to answer this correctly, but '{token}' could refer to multiple columns in your dataset. "
                f"Please choose one of these columns: {', '.join(candidates)}. "
                f"You can reply with just the exact column name."
            ),
        }

    # ------------------------------------------------------------------
    # 2. Conservative schema-mismatch detection
    # ------------------------------------------------------------------
    phrases = _extract_candidate_phrases(raw_question)
    quoted_phrase_norms = {normalize_text(value) for value in _quoted_phrases(raw_question)}

    for phrase in phrases:
        normalized_phrase = normalize_text(phrase)
        if not normalized_phrase:
            continue

        if normalized_phrase in protected_phrases:
            continue
        if normalized_phrase in quoted_phrase_norms:
            continue
        if _looks_like_literal_value(phrase, raw_question):
            continue

        if normalized_phrase in all_column_norms:
            continue

        phrase_tokens = set(_tokenize_for_clarification(phrase))
        if not phrase_tokens:
            continue

        # Skip purely generic analytic language.
        if phrase_tokens.issubset(
            ANALYTIC_HINT_WORDS | AMBIGUOUS_TOKENS | INSTRUCTION_LEAK_TOKENS
        ):
            continue

        # If exact columns are already present and the phrase overlaps them,
        # avoid unnecessary clarification.
        if exact_columns_found:
            exact_token_pool = set()
            for column in exact_columns_found:
                exact_token_pool.update(tokenize_text(column))

            if phrase_tokens & exact_token_pool:
                continue

        # If the phrase already overlaps schema tokens, treat it as grounded enough.
        token_overlap_found = False
        for item in schema_catalog:
            if phrase_tokens & set(item["tokens"]):
                token_overlap_found = True
                break

        if token_overlap_found:
            continue

        close_matches = _closest_columns(
            phrase,
            schema_catalog,
            n=3,
            min_score=0.72,
        )
        if close_matches:
            return {
                "kind": "clarification_needed",
                "reason": "schema_mismatch",
                "phrase": phrase,
                "candidates": close_matches,
                "message": (
                    f"I could not find an exact schema match for '{phrase}'. "
                    f"Did you mean one of these columns: {', '.join(close_matches)}? "
                    f"Please reply with the exact column name you want me to use."
                ),
            }

    return None
