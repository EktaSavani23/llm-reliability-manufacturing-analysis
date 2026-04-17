
from __future__ import annotations

import ast
import json
import math
import os
import sqlite3
from typing import Any, Dict, List, Sequence

import plotly.graph_objects as go

from utils import ensure_json_string, rows_to_markdown


MAX_RETURN_ROWS = 200
SUPPORTED_PLOT_TYPES = {"bar", "line", "scatter", "pie"}


# ============================================================================
# SQLite analytical aggregates
# ============================================================================

class _VarianceAggregate:
    def __init__(self) -> None:
        self.count = 0
        self.sum_x = 0.0
        self.sum_x2 = 0.0

    def step(self, value: Any) -> None:
        if value is None:
            return
        x = float(value)
        self.count += 1
        self.sum_x += x
        self.sum_x2 += x * x

    def finalize(self) -> float | None:
        if self.count == 0:
            return None
        mean = self.sum_x / self.count
        variance = (self.sum_x2 / self.count) - (mean * mean)
        return max(variance, 0.0)


class _StdDevAggregate(_VarianceAggregate):
    def finalize(self) -> float | None:
        variance = super().finalize()
        if variance is None:
            return None
        return math.sqrt(variance)


class _CorrelationAggregate:
    def __init__(self) -> None:
        self.count = 0
        self.sum_x = 0.0
        self.sum_y = 0.0
        self.sum_x2 = 0.0
        self.sum_y2 = 0.0
        self.sum_xy = 0.0

    def step(self, x_value: Any, y_value: Any) -> None:
        if x_value is None or y_value is None:
            return
        x = float(x_value)
        y = float(y_value)
        self.count += 1
        self.sum_x += x
        self.sum_y += y
        self.sum_x2 += x * x
        self.sum_y2 += y * y
        self.sum_xy += x * y

    def finalize(self) -> float | None:
        if self.count == 0:
            return None

        numerator = (self.count * self.sum_xy) - (self.sum_x * self.sum_y)
        denom_x = (self.count * self.sum_x2) - (self.sum_x * self.sum_x)
        denom_y = (self.count * self.sum_y2) - (self.sum_y * self.sum_y)
        denominator = math.sqrt(max(denom_x, 0.0) * max(denom_y, 0.0))

        if denominator == 0:
            return None
        return numerator / denominator


def _register_sqlite_functions(connection: sqlite3.Connection) -> None:
    connection.create_aggregate("VARIANCE", 1, _VarianceAggregate)
    connection.create_aggregate("VAR_POP", 1, _VarianceAggregate)
    connection.create_aggregate("STDDEV", 1, _StdDevAggregate)
    connection.create_aggregate("STDDEV_POP", 1, _StdDevAggregate)
    connection.create_aggregate("CORR", 2, _CorrelationAggregate)
    connection.create_function(
        "POWER",
        2,
        lambda x, y: None if x is None or y is None else float(x) ** float(y),
    )
    connection.create_function(
        "SQRT",
        1,
        lambda x: None if x is None else math.sqrt(float(x)),
    )
    connection.create_function(
        "ROUND_SAFE",
        2,
        lambda x, n: None if x is None else round(float(x), int(n)),
    )


# ============================================================================
# Public tool schemas
# ============================================================================

def get_tool_schemas(db_path: str) -> List[Dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "query_db",
                "description": (
                    "Run a read-only SQLite query against the active uploaded dataset. "
                    "Use this for counts, averages, sums, grouped comparisons, ratios, "
                    "variance, standard deviation, and correlation. "
                    "Custom SQL aggregates available: VARIANCE(column), STDDEV(column), CORR(x, y)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "sql_query": {
                            "type": "string",
                            "description": (
                                "A valid read-only SQLite query using the exact runtime schema names. "
                                "Only one SELECT, WITH, or PRAGMA statement is allowed."
                            ),
                        },
                        "db_path": {
                            "type": "string",
                            "description": "Path to the active SQLite database.",
                            "default": db_path,
                        },
                    },
                    "required": ["sql_query", "db_path"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "plot_chart",
                "description": (
                    "Create a chart from already computed values. Supported plot types are "
                    "bar, line, scatter, and pie. Use grouped or aggregated values, not raw rows."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "plot_type": {
                            "type": "string",
                            "description": "One of: bar, line, scatter, pie.",
                        },
                        "x_values": {
                            "type": "array",
                            "items": {"anyOf": [{"type": "string"}, {"type": "number"}]},
                            "description": "Category labels or x-axis values.",
                        },
                        "y_values": {
                            "type": "array",
                            "items": {"anyOf": [{"type": "number"}, {"type": "string"}]},
                            "description": "Numeric values aligned with x_values.",
                        },
                        "plot_title": {"type": "string"},
                        "x_label": {"type": "string"},
                        "y_label": {"type": "string"},
                    },
                    "required": [
                        "plot_type",
                        "x_values",
                        "y_values",
                        "plot_title",
                        "x_label",
                        "y_label",
                    ],
                },
            },
        },
    ]


# ============================================================================
# SQL helpers
# ============================================================================

def _strip_markdown_fences(text: str) -> str:
    cleaned = (text or "").strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3:
            cleaned = "\n".join(lines[1:-1]).strip()
    return cleaned


def _normalize_sql(sql_query: str) -> str:
    sql = _strip_markdown_fences(sql_query).strip()
    if sql.endswith(";"):
        sql = sql[:-1].strip()
    return sql


def _validate_read_only_sql(sql_query: str) -> str | None:
    sql = _normalize_sql(sql_query)
    lowered = sql.lower()

    if not sql:
        return "SQL query is empty."

    if ";" in sql:
        return "Only one SQL statement is allowed."

    if not (
        lowered.startswith("select")
        or lowered.startswith("with")
        or lowered.startswith("pragma")
    ):
        return "Only SELECT, WITH, or PRAGMA statements are allowed."

    blocked_tokens = [
        "insert ",
        "update ",
        "delete ",
        "drop ",
        "alter ",
        "create ",
        "attach ",
        "detach ",
        "replace ",
        "truncate ",
        "vacuum ",
        "reindex ",
    ]
    if any(token in lowered for token in blocked_tokens):
        return "Only read-only queries are allowed."

    return None


def _json_safe_cell(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (int, str, bool)):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return str(value)


def _format_sql_error(exc: Exception) -> str:
    message = str(exc)
    lower_message = message.lower()

    if "near" in lower_message and "syntax error" in lower_message:
        return (
            f"SQL syntax error: {message}. "
            "Check commas, parentheses, aliases, and whether SQLite-compatible functions were used."
        )
    if "no such column" in lower_message:
        return f"SQL error: {message}. Use exact column names from the dataset schema."
    if "no such table" in lower_message:
        return f"SQL error: {message}. Use the exact uploaded table name."
    if "misuse of aggregate" in lower_message:
        return (
            f"SQL error: {message}. "
            "Aggregate functions usually need GROUP BY or a simpler SELECT."
        )
    return f"SQL error: {message}"


def query_db(sql_query: str, db_path: str) -> str:
    normalized_sql = _normalize_sql(sql_query)

    if not os.path.exists(db_path):
        return ensure_json_string(
            {
                "ok": False,
                "error": f"Database not found: {db_path}",
                "sql": normalized_sql,
            }
        )

    validation_error = _validate_read_only_sql(normalized_sql)
    if validation_error:
        return ensure_json_string(
            {
                "ok": False,
                "error": validation_error,
                "sql": normalized_sql,
            }
        )

    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30) as connection:
            _register_sqlite_functions(connection)
            cursor = connection.cursor()
            cursor.execute(normalized_sql)

            if cursor.description is None:
                return ensure_json_string(
                    {
                        "ok": True,
                        "sql": normalized_sql,
                        "columns": [],
                        "rows": [],
                        "row_count": 0,
                        "returned_row_count": 0,
                        "truncated": False,
                        "markdown": "Query executed successfully. No rows returned.",
                    }
                )

            columns = [desc[0] for desc in cursor.description]
            rows = cursor.fetchall()
            limited_rows = rows[:MAX_RETURN_ROWS]
            rows_json = [[_json_safe_cell(value) for value in row] for row in limited_rows]
            markdown = rows_to_markdown(columns, limited_rows)

            if len(rows) > MAX_RETURN_ROWS:
                markdown += f"\n\nShowing first {MAX_RETURN_ROWS} of {len(rows)} rows."

            return ensure_json_string(
                {
                    "ok": True,
                    "sql": normalized_sql,
                    "columns": columns,
                    "rows": rows_json,
                    "row_count": len(rows),
                    "returned_row_count": len(limited_rows),
                    "truncated": len(rows) > MAX_RETURN_ROWS,
                    "markdown": markdown,
                }
            )
    except Exception as exc:
        return ensure_json_string(
            {
                "ok": False,
                "error": _format_sql_error(exc),
                "sql": normalized_sql,
            }
        )


# ============================================================================
# Chart helpers
# ============================================================================

def _normalize_chart_series(value: Any) -> Any:
    if isinstance(value, list):
        return value

    if isinstance(value, tuple):
        return list(value)

    if isinstance(value, str):
        text = value.strip()
        if text.startswith("[") and text.endswith("]"):
            try:
                return json.loads(text)
            except Exception:
                try:
                    return ast.literal_eval(text)
                except Exception:
                    return value

    return value


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip().lower() in {"", "none", "null", "nan"}:
        return True
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return True
    return False


def _clean_numeric_string(value: str) -> str:
    cleaned = value.strip().replace(",", "")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    return cleaned


def _clean_chart_pairs(x_values: Sequence[Any], y_values: Sequence[Any]) -> tuple[List[str], List[float]]:
    cleaned_pairs: List[tuple[str, float]] = []

    for x_value, y_value in zip(x_values, y_values):
        if _is_missing(x_value) or _is_missing(y_value):
            continue

        if isinstance(y_value, str):
            numeric_y = float(_clean_numeric_string(y_value))
        else:
            numeric_y = float(y_value)

        cleaned_pairs.append((str(x_value), numeric_y))

    if not cleaned_pairs:
        return [], []

    cleaned_x = [x for x, _ in cleaned_pairs]
    cleaned_y = [y for _, y in cleaned_pairs]
    return cleaned_x, cleaned_y


def plot_chart(
    x_values: List[str],
    y_values: List[float],
    plot_title: str,
    x_label: str,
    y_label: str,
    plot_type: str = "bar",
) -> str:
    normalized_x = _normalize_chart_series(x_values)
    normalized_y = _normalize_chart_series(y_values)
    normalized_plot_type = (plot_type or "bar").strip().lower()

    if normalized_plot_type not in SUPPORTED_PLOT_TYPES:
        return ensure_json_string(
            {
                "ok": False,
                "error": (
                    f"Unsupported plot_type '{plot_type}'. "
                    f"Supported types: {sorted(SUPPORTED_PLOT_TYPES)}"
                ),
            }
        )

    if not isinstance(normalized_x, list) or not isinstance(normalized_y, list):
        return ensure_json_string(
            {
                "ok": False,
                "error": "x_values and y_values must be lists.",
            }
        )

    if len(normalized_x) != len(normalized_y):
        return ensure_json_string(
            {
                "ok": False,
                "error": "x_values and y_values must have the same length.",
            }
        )

    if not normalized_x:
        return ensure_json_string(
            {
                "ok": False,
                "error": "Chart data is empty.",
            }
        )

    try:
        cleaned_x, cleaned_y = _clean_chart_pairs(normalized_x, normalized_y)
    except Exception as exc:
        return ensure_json_string(
            {
                "ok": False,
                "error": f"Chart values could not be normalized: {exc}",
            }
        )

    if not cleaned_x:
        return ensure_json_string(
            {
                "ok": False,
                "error": "Chart data became empty after removing missing values.",
            }
        )

    if normalized_plot_type == "pie":
        if any(value < 0 for value in cleaned_y):
            return ensure_json_string(
                {
                    "ok": False,
                    "error": "Pie charts require non-negative values.",
                }
            )
        if sum(cleaned_y) == 0:
            return ensure_json_string(
                {
                    "ok": False,
                    "error": "Pie chart values cannot all be zero.",
                }
            )

    return ensure_json_string(
        {
            "ok": True,
            "plot_type": normalized_plot_type,
            "x_values": cleaned_x,
            "y_values": cleaned_y,
            "plot_title": (plot_title or "Chart").strip() or "Chart",
            "x_label": (x_label or "X").strip() or "X",
            "y_label": (y_label or "Y").strip() or "Y",
        }
    )


def create_plotly_figure(chart_data: Dict[str, Any]) -> go.Figure:
    plot_type = str(chart_data.get("plot_type") or "bar").lower()
    x_values = _normalize_chart_series(chart_data.get("x_values") or [])
    y_values = _normalize_chart_series(chart_data.get("y_values") or [])
    plot_title = chart_data.get("plot_title") or "Chart"
    x_label = chart_data.get("x_label") or "X"
    y_label = chart_data.get("y_label") or "Y"

    if not isinstance(x_values, list):
        x_values = [x_values]
    if not isinstance(y_values, list):
        y_values = [y_values]

    cleaned_x, cleaned_y = _clean_chart_pairs(x_values, y_values)

    if plot_type == "line":
        figure = go.Figure(
            data=[go.Scatter(x=cleaned_x, y=cleaned_y, mode="lines+markers")]
        )
    elif plot_type == "scatter":
        figure = go.Figure(
            data=[go.Scatter(x=cleaned_x, y=cleaned_y, mode="markers")]
        )
    elif plot_type == "pie":
        figure = go.Figure(
            data=[go.Pie(labels=cleaned_x, values=cleaned_y, hole=0.0)]
        )
    else:
        figure = go.Figure(data=[go.Bar(x=cleaned_x, y=cleaned_y)])

    layout_kwargs: Dict[str, Any] = {
        "title": plot_title,
        "template": "plotly_white",
        "margin": dict(l=40, r=40, t=70, b=40),
    }

    if plot_type != "pie":
        layout_kwargs["xaxis_title"] = x_label
        layout_kwargs["yaxis_title"] = y_label

    figure.update_layout(**layout_kwargs)
    return figure
