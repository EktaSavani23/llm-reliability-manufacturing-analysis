from __future__ import annotations

import json
import os
import time
from typing import Any, Dict, List, Optional

import httpx


class NvidiaClient:
    """
    Small OpenAI-compatible client for NVIDIA chat completions.

    Reliability improvements:
    - validates environment settings early
    - retries 429 / transient 5xx / network failures
    - parses API error bodies into clearer messages
    - validates response shape before returning message content
    """

    def __init__(
        self,
        timeout: float = 180.0,
        max_retries: int = 4,
        backoff_base_seconds: float = 1.0,
    ) -> None:
        self.base_url = (
            os.getenv("NVIDIA_BASE_URL") or "https://integrate.api.nvidia.com/v1"
        ).rstrip("/")
        self.api_key = (os.getenv("NVIDIA_API_KEY") or "").strip()
        self.model = (os.getenv("NVIDIA_MODEL") or "meta/llama-3.3-70b-instruct").strip()
        self.timeout = float(timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_seconds = max(0.1, float(backoff_base_seconds))

        if not self.api_key:
            raise RuntimeError("NVIDIA_API_KEY is missing in .env or environment variables.")
        if not self.base_url:
            raise RuntimeError("NVIDIA_BASE_URL is empty.")
        if not self.model:
            raise RuntimeError("NVIDIA_MODEL is empty.")

    def _headers(self) -> Dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    @staticmethod
    def _retry_after_seconds(response: httpx.Response) -> float | None:
        header = response.headers.get("Retry-After")
        if not header:
            return None
        try:
            return max(0.0, float(header.strip()))
        except Exception:
            return None

    @staticmethod
    def _should_retry(response: httpx.Response) -> bool:
        return response.status_code == 429 or 500 <= response.status_code < 600

    def _sleep_before_retry(
        self,
        attempt: int,
        response: httpx.Response | None = None,
    ) -> None:
        retry_after = self._retry_after_seconds(response) if response is not None else None
        if retry_after is not None:
            time.sleep(retry_after)
            return

        delay = self.backoff_base_seconds * (2 ** attempt)
        time.sleep(delay)

    @staticmethod
    def _safe_json(response: httpx.Response) -> Dict[str, Any] | None:
        try:
            data = response.json()
            return data if isinstance(data, dict) else None
        except Exception:
            return None

    @classmethod
    def _extract_error_message(cls, response: httpx.Response) -> str:
        data = cls._safe_json(response)
        if data is not None:
            error_block = data.get("error")
            if isinstance(error_block, dict):
                message = error_block.get("message") or error_block.get("detail")
                if message:
                    return str(message)
            if isinstance(error_block, str) and error_block.strip():
                return error_block.strip()
            detail = data.get("detail") or data.get("message")
            if isinstance(detail, str) and detail.strip():
                return detail.strip()

        text = response.text.strip()
        if text:
            return text[:600]
        return f"HTTP {response.status_code} with empty response body"

    @staticmethod
    def _build_payload(
        *,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float,
        top_p: float,
        max_tokens: int,
        tools: Optional[List[Dict[str, Any]]],
        tool_choice: str | Dict[str, Any],
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice
        return payload

    @staticmethod
    def _validate_completion_response(data: Dict[str, Any]) -> Dict[str, Any]:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise RuntimeError("NVIDIA API response did not contain a valid 'choices' list.")

        first_choice = choices[0]
        if not isinstance(first_choice, dict):
            raise RuntimeError("NVIDIA API response contained an invalid first choice.")

        message = first_choice.get("message")
        if not isinstance(message, dict):
            raise RuntimeError("NVIDIA API response did not contain a valid assistant message.")

        if "content" not in message and "tool_calls" not in message:
            raise RuntimeError("NVIDIA API message did not contain 'content' or 'tool_calls'.")

        return data

    def chat_completion(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
        top_p: float = 0.7,
        max_tokens: int = 1600,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str | Dict[str, Any] = "auto",
    ) -> Dict[str, Any]:
        payload = self._build_payload(
            model=self.model,
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
        )

        last_error: Exception | None = None

        with httpx.Client(timeout=self.timeout) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    response = client.post(
                        f"{self.base_url}/chat/completions",
                        headers=self._headers(),
                        json=payload,
                    )

                    if self._should_retry(response) and attempt < self.max_retries:
                        self._sleep_before_retry(attempt, response)
                        continue

                    if response.is_error:
                        error_message = self._extract_error_message(response)
                        raise RuntimeError(
                            f"NVIDIA API request failed with HTTP {response.status_code}: {error_message}"
                        )

                    data = response.json()
                    if not isinstance(data, dict):
                        raise RuntimeError("NVIDIA API returned a non-object JSON response.")

                    return self._validate_completion_response(data)

                except RuntimeError as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    raise
                except json.JSONDecodeError as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    raise RuntimeError(f"NVIDIA API returned invalid JSON: {exc}") from exc
                except (httpx.ConnectError, httpx.ReadTimeout, httpx.WriteError, httpx.RemoteProtocolError) as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    raise RuntimeError(f"NVIDIA API transport error after retries: {exc}") from exc
                except httpx.HTTPError as exc:
                    last_error = exc
                    if attempt < self.max_retries:
                        self._sleep_before_retry(attempt)
                        continue
                    raise RuntimeError(f"NVIDIA API HTTP error after retries: {exc}") from exc

        raise RuntimeError(f"NVIDIA chat completion failed after retries: {last_error}")

    def chat_message(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
        top_p: float = 0.7,
        max_tokens: int = 1600,
        tools: Optional[List[Dict[str, Any]]] = None,
        tool_choice: str | Dict[str, Any] = "auto",
    ) -> Dict[str, Any]:
        data = self.chat_completion(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            tools=tools,
            tool_choice=tool_choice,
        )
        return data["choices"][0]["message"]

    def chat_text(
        self,
        messages: List[Dict[str, Any]],
        temperature: float = 0.0,
        top_p: float = 0.7,
        max_tokens: int = 1600,
    ) -> str:
        message = self.chat_message(
            messages=messages,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
        )
        content = message.get("content")
        if isinstance(content, list):
            return " ".join(str(part) for part in content).strip()
        return (content or "").strip()
