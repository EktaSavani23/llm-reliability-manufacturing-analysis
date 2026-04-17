from __future__ import annotations

import ast
import json
from typing import Any, Callable, Dict, List, Tuple

from nvidia_client import NvidiaClient


RELIABILITY_RULES = """
You are a reliable tool-using data analysis agent.

Rules:
1. Understand the user's actual analytical intent before calling tools.
2. Use only the provided tools and their outputs. Never invent tool results.
3. Preserve the user's original intent. Do not silently answer a different question.
4. Distinguish carefully between:
   - column names
   - literal values
   - grouped categories
   - derived metrics
5. Ask for clarification only when ambiguity would materially change the answer.
6. If a tool fails, do not repeat the exact same failed call blindly.
   Instead, repair the arguments, choose a better tool, ask for clarification,
   or explain the limitation briefly.
7. Before finalising, check that the output labels and aggregation match the question.
8. If confidence is low, say so briefly instead of giving a confident wrong answer.
9. Be concise.
""".strip()


class NvidiaToolAgent:
    """
    Lightweight but safer tool-using conversational agent.

    Key behaviors:
    - keeps compact conversation history
    - blocks repeated identical tool calls after a limit
    - nudges the model to repair after tool failures
    - trims large tool outputs before storing them in history
    - returns a safe fallback when no final answer is produced
    """

    def __init__(
        self,
        system_message: str,
        tools_schema: List[Dict[str, Any]],
        tool_functions: Dict[str, Callable[..., str]],
        *,
        max_history_messages: int = 12,
        max_tool_output_chars: int = 2500,
        repeat_tool_call_limit: int = 2,
        timeout: float = 180.0,
        max_tokens: int = 1200,
        temperature: float = 0.0,
        top_p: float = 0.7,
    ) -> None:
        self.client = NvidiaClient(timeout=timeout)
        self.system_message = system_message
        self.tools_schema = tools_schema
        self.tool_functions = tool_functions

        self.max_history_messages = max_history_messages
        self.max_tool_output_chars = max_tool_output_chars
        self.repeat_tool_call_limit = repeat_tool_call_limit
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p

        self.history: List[Dict[str, Any]] = []
        self.last_steps: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Public helpers
    # ------------------------------------------------------------------

    def clear_conversation_history(self) -> None:
        self.history = []
        self.last_steps = []

    def clear(self) -> None:
        """Compatibility alias used by some callers."""
        self.clear_conversation_history()

    # ------------------------------------------------------------------
    # Parsing / normalization helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _parse_tool_arguments(arguments: Any) -> Dict[str, Any]:
        if isinstance(arguments, dict):
            return arguments

        if not isinstance(arguments, str):
            return {}

        text = arguments.strip()
        if not text:
            return {}

        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            pass

        try:
            parsed = ast.literal_eval(text)
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def _coerce_list_like(value: Any) -> Any:
        if isinstance(value, list):
            return value

        if not isinstance(value, str):
            return value

        text = value.strip()
        if not (text.startswith("[") and text.endswith("]")):
            return value

        try:
            return json.loads(text)
        except Exception:
            try:
                return ast.literal_eval(text)
            except Exception:
                return value

    @classmethod
    def _normalize_tool_args(cls, tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        normalized = dict(args)

        if tool_name in {"plot_chart", "plot_chart_fallback"}:
            if "x_values" in normalized:
                normalized["x_values"] = cls._coerce_list_like(normalized["x_values"])
            if "y_values" in normalized:
                normalized["y_values"] = cls._coerce_list_like(normalized["y_values"])

        return normalized

    @staticmethod
    def _stable_json(value: Any) -> str:
        try:
            return json.dumps(value, sort_keys=True, ensure_ascii=False)
        except Exception:
            return str(value)

    @classmethod
    def _tool_signature(cls, tool_name: str, args: Dict[str, Any]) -> str:
        return f"{tool_name}::{cls._stable_json(args)}"

    # ------------------------------------------------------------------
    # Message shaping helpers
    # ------------------------------------------------------------------

    def _trim_text(self, text: str, limit: int | None = None) -> str:
        max_len = limit or self.max_tool_output_chars
        safe_text = text or ""
        if len(safe_text) <= max_len:
            return safe_text
        return safe_text[:max_len] + "\n... [truncated for context efficiency]"

    def _compact_message(self, message: Dict[str, Any]) -> Dict[str, Any]:
        compact = dict(message)
        role = compact.get("role")

        if role == "tool":
            compact["content"] = self._trim_text(str(compact.get("content", "")))
        elif role == "assistant":
            compact["content"] = self._trim_text(str(compact.get("content", "")), 2000)

        return compact

    def _build_messages(self, user_message: str) -> List[Dict[str, Any]]:
        recent_history = [
            self._compact_message(message)
            for message in self.history[-self.max_history_messages :]
        ]
        return [
            {"role": "system", "content": self.system_message},
            {"role": "system", "content": RELIABILITY_RULES},
            *recent_history,
            {"role": "user", "content": user_message},
        ]

    @staticmethod
    def _append_assistant_message(
        messages: List[Dict[str, Any]],
        assistant_message: Dict[str, Any],
    ) -> None:
        payload: Dict[str, Any] = {
            "role": "assistant",
            "content": assistant_message.get("content") or "",
        }
        if assistant_message.get("tool_calls"):
            payload["tool_calls"] = assistant_message["tool_calls"]
        messages.append(payload)

    @staticmethod
    def _tool_failed(tool_output: str) -> bool:
        try:
            parsed = json.loads(tool_output)
        except Exception:
            return False
        return isinstance(parsed, dict) and parsed.get("ok") is False

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------

    def _execute_tool(self, tool_name: str, args: Dict[str, Any]) -> str:
        if tool_name not in self.tool_functions:
            return json.dumps({"ok": False, "error": f"Unknown tool: {tool_name}"})

        try:
            return self.tool_functions[tool_name](**args)
        except Exception as exc:
            return json.dumps({"ok": False, "error": str(exc)})

    def _run_tool_calls(
        self,
        messages: List[Dict[str, Any]],
        tool_calls: List[Dict[str, Any]],
        tool_call_counter: Dict[str, int],
    ) -> None:
        for tool_call in tool_calls:
            function_block = tool_call.get("function") or {}
            tool_name = function_block.get("name") or ""
            raw_args = function_block.get("arguments")
            parsed_args = self._parse_tool_arguments(raw_args)
            args = self._normalize_tool_args(tool_name, parsed_args)

            signature = self._tool_signature(tool_name, args)
            tool_call_counter[signature] = tool_call_counter.get(signature, 0) + 1

            tool_step: Dict[str, Any] = {
                "kind": "tool_call",
                "tool_name": tool_name,
                "raw_arguments": raw_args,
                "arguments": args,
                "signature": signature,
                "attempt_count": tool_call_counter[signature],
            }

            if tool_call_counter[signature] > self.repeat_tool_call_limit:
                tool_output = json.dumps(
                    {
                        "ok": False,
                        "error": (
                            "Blocked repeated identical tool call. Do not repeat the same failed call. "
                            "Repair the arguments, choose another tool, ask clarification, "
                            "or provide the best grounded answer."
                        ),
                    }
                )
            else:
                tool_output = self._execute_tool(tool_name, args)

            tool_step["output"] = tool_output
            self.last_steps.append(tool_step)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.get("id"),
                    "name": tool_name,
                    "content": self._trim_text(tool_output),
                }
            )

            if self._tool_failed(tool_output):
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "The previous tool call failed. Do not blindly repeat it. "
                            "Either repair the arguments, select a more suitable tool, "
                            "ask for clarification if necessary, or answer with a brief grounded limitation."
                        ),
                    }
                )

    # ------------------------------------------------------------------
    # History pruning
    # ------------------------------------------------------------------

    def _prune_history(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        pruned = messages[2:]  # drop the two system messages
        if len(pruned) <= self.max_history_messages:
            return [self._compact_message(message) for message in pruned]
        return [self._compact_message(message) for message in pruned[-self.max_history_messages :]]

    # ------------------------------------------------------------------
    # Main interaction loop
    # ------------------------------------------------------------------

    def ask(
        self,
        user_message: str,
        max_rounds: int = 4,
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        messages = self._build_messages(user_message)
        self.last_steps = []
        tool_call_counter: Dict[str, int] = {}

        final_assistant: Dict[str, Any] = {"role": "assistant", "content": ""}

        for round_index in range(max_rounds):
            assistant_message = self.client.chat_message(
                messages=messages,
                temperature=self.temperature,
                top_p=self.top_p,
                max_tokens=self.max_tokens,
                tools=self.tools_schema,
                tool_choice="auto",
            )

            self.last_steps.append(
                {
                    "kind": "assistant",
                    "round": round_index + 1,
                    "message": assistant_message,
                }
            )

            self._append_assistant_message(messages, assistant_message)

            tool_calls = assistant_message.get("tool_calls") or []
            if tool_calls:
                self._run_tool_calls(messages, tool_calls, tool_call_counter)
                final_assistant = assistant_message
                continue

            content = (assistant_message.get("content") or "").strip()
            if not content and round_index < max_rounds - 1:
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "You did not provide a final answer. "
                            "Now provide the best grounded final answer or a concise clarification question."
                        ),
                    }
                )
                final_assistant = assistant_message
                continue

            final_assistant = assistant_message
            break

        final_content = (final_assistant.get("content") or "").strip()
        if not final_content:
            final_assistant = {
                "role": "assistant",
                "content": (
                    "I could not produce a reliable final answer from the available tool results. "
                    "Please inspect the latest tool error or narrow the question."
                ),
            }

        self.history = self._prune_history(messages)
        return final_assistant, self.last_steps
