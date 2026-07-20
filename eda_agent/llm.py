"""OpenRouter chat client.

OpenRouter exposes an OpenAI-compatible API, so we use the `openai` SDK pointed
at OpenRouter's base URL. The SDK is imported lazily so the whole deterministic
pipeline (profiling, analysis, deterministic report) works even when `openai`
isn't installed or no API key is set.
"""

from __future__ import annotations

import time
from typing import Any, Optional

from .config import Settings


class LLMError(RuntimeError):
    """Raised when the LLM layer cannot be used (missing dep, key, or API failure)."""


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client = None  # created on first use

    # ------------------------------------------------------------------ #
    def _ensure_client(self):
        if self._client is not None:
            return self._client
        try:
            from openai import OpenAI  # lazy import
        except ImportError as exc:  # pragma: no cover
            raise LLMError(
                "The 'openai' package is required to talk to OpenRouter. "
                "Install it with: pip install openai   (or run with --no-llm)"
            ) from exc

        if not self.settings.openrouter_api_key:
            raise LLMError(
                "OPENROUTER_API_KEY is not set. Add it to your environment or a .env "
                "file (see .env.example), or run with --no-llm for a deterministic report."
            )

        headers: dict[str, str] = {}
        if self.settings.site_url:
            headers["HTTP-Referer"] = self.settings.site_url
        if self.settings.app_name:
            headers["X-Title"] = self.settings.app_name

        from openai import OpenAI

        self._client = OpenAI(
            base_url=self.settings.openrouter_base_url,
            api_key=self.settings.openrouter_api_key,
            timeout=self.settings.request_timeout,
            default_headers=headers or None,
        )
        return self._client

    # ------------------------------------------------------------------ #
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict]] = None,
        tool_choice: Any = "auto",
        max_retries: int = 4,
    ):
        """One chat completion with retry/backoff. Returns the message object."""
        client = self._ensure_client()
        kwargs: dict[str, Any] = dict(
            model=self.settings.model,
            messages=messages,
            temperature=self.settings.temperature,
            max_tokens=self.settings.max_tokens,
        )
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = tool_choice

        last_exc: Exception | None = None
        for attempt in range(max_retries):
            try:
                resp = client.chat.completions.create(**kwargs)
                if not resp.choices:
                    raise LLMError(f"Model '{self.settings.model}' returned no choices.")
                return resp.choices[0].message
            except LLMError:
                raise
            except Exception as exc:  # transient network / rate-limit / 5xx
                last_exc = exc
                status = getattr(exc, "status_code", None)
                # Don't retry clear client errors except rate limiting (429).
                if status is not None and status != 429 and 400 <= status < 500:
                    raise LLMError(f"OpenRouter request failed ({status}): {exc}") from exc
                if attempt < max_retries - 1:
                    time.sleep(min(2 ** attempt, 8))
        raise LLMError(
            f"OpenRouter request failed after {max_retries} attempts: {last_exc}"
        ) from last_exc
