"""
llm_client.py — LLM API client supporting Groq primary & local Ollama fallback.

Supports three provider modes:
  - "auto"  : Groq primary with automatic local Ollama fallback on 429/5xx/connection errors.
  - "groq"  : Groq primary only (no fallback).
  - "local" : Local Ollama directly (skips Groq entirely).
"""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
import urllib.request
import urllib.error
import uuid
from types import SimpleNamespace
from typing import Any

from openai import OpenAI, RateLimitError, APIStatusError, APIConnectionError

logger = logging.getLogger(__name__)


class ToolUseFailedError(Exception):
    """
    Raised when the model produces a malformed tool call (e.g. Groq error code
    'tool_use_failed'). The agent catches this to inject a recovery prompt.
    """
    pass


class ToolCallFunction:
    def __init__(self, name: str, arguments: str):
        self.name = name
        self.arguments = arguments

    def __repr__(self) -> str:
        return f"ToolCallFunction(name={self.name!r}, arguments={self.arguments!r})"


class SyntheticToolCall:
    """OpenAI ChatCompletionMessageToolCall compatible wrapper."""
    def __init__(self, tool_id: str, name: str, arguments: str):
        self.id = tool_id
        self.type = "function"
        self.function = ToolCallFunction(name, arguments)

    def __repr__(self) -> str:
        return f"SyntheticToolCall(id={self.id!r}, function={self.function!r})"


def extract_tool_call_from_text(content: str) -> list[SyntheticToolCall] | None:
    """
    Recovers tool calls from malformed model output in multiple observed
    shapes:
      - JSON: {"name": "list_dir", "arguments": {"path": "."}}
      - XML-ish: <function=list_dir{"path": "."}</function>
      - XML-ish with space: <function=list_dir {"path": "."}</function>
      - Anthropic-style: <invoke>list_dir</invoke>
    Uses brace-depth matching for the arguments object instead of a single
    regex, since malformed tags vary in exact punctuation.
    """
    if not content or not isinstance(content, str):
        return None

    tool_calls: list[SyntheticToolCall] = []

    # --- Pattern A: <function=NAME ...{ARGS}... ---
    for m in re.finditer(r'<function=([a-zA-Z_][a-zA-Z0-9_]*)', content):
        name = m.group(1)
        brace_start = content.find('{', m.end())
        if brace_start == -1:
            continue
        args = _extract_json_object(content, brace_start)
        if args is not None:
            tool_calls.append(_make_tool_call(name, args))

    if tool_calls:
        return tool_calls

    # --- Pattern B: {"name": "...", "arguments": {...}} ---
    for m in re.finditer(r'"name"\s*:\s*"([a-zA-Z_][a-zA-Z0-9_]*)"\s*,\s*"arguments"\s*:', content):
        name = m.group(1)
        brace_start = content.find('{', m.end())
        if brace_start == -1:
            continue
        args = _extract_json_object(content, brace_start)
        if args is not None:
            tool_calls.append(_make_tool_call(name, args))

    return tool_calls or None


def _extract_json_object(text: str, start: int) -> dict | None:
    """Extract a JSON object starting at index `start` (which must point
    at '{'), using brace-depth counting. If unclosed at EOF, attempts repair."""
    depth = 0
    end_idx = -1
    for i in range(start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                end_idx = i + 1
                break

    if end_idx != -1:
        try:
            return json.loads(text[start:end_idx])
        except json.JSONDecodeError:
            pass

    # Attempt truncation repair for unclosed quotes/braces
    candidate = text[start:].rstrip(" \t\r\n,")
    if candidate.count('"') % 2 != 0:
        candidate += '"'
    open_b = candidate.count('{') - candidate.count('}')
    if open_b > 0:
        candidate += '}' * open_b
    try:
        data = json.loads(candidate)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return None


def _make_tool_call(name: str, args: dict) -> SyntheticToolCall:
    return SyntheticToolCall(
        tool_id=f"call_{uuid.uuid4().hex[:12]}",
        name=name,
        arguments=json.dumps(args),
    )


def check_ollama_available(base_url: str = "http://localhost:11434/v1", timeout: float = 2.0) -> bool:
    """
    Healthcheck to test if Ollama server is running.
    Makes a fast HTTP GET request to {base_url}/models.
    """
    url = f"{base_url.rstrip('/')}/models"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "AI-Coding-Agent"})
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except (urllib.error.URLError, TimeoutError, OSError, Exception):
        return False


class LLMClient:
    """
    Provider-agnostic LLM Client interface with local Ollama fallback support.
    """

    DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
    DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
    DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
    RETRY_DELAY_SECONDS = 5

    def __init__(self, provider_mode: str | None = None) -> None:
        self.provider_mode = (
            provider_mode
            or os.environ.get("PROVIDER_MODE")
            or os.environ.get("LLM_PROVIDER")
            or "auto"
        ).lower()

        if self.provider_mode not in ("auto", "groq", "local"):
            logger.warning("Unknown provider mode '%s', defaulting to 'auto'", self.provider_mode)
            self.provider_mode = "auto"

        self.groq_api_key = os.environ.get("GROQ_API_KEY")
        self.groq_model = os.environ.get("GROQ_MODEL", self.DEFAULT_GROQ_MODEL)

        self.ollama_base_url = os.environ.get("OLLAMA_BASE_URL", self.DEFAULT_OLLAMA_BASE_URL)
        self.ollama_model = os.environ.get("OLLAMA_MODEL", self.DEFAULT_OLLAMA_MODEL)

        enable_fallback_env = os.environ.get("ENABLE_LOCAL_FALLBACK", "true").lower()
        self.enable_local_fallback = enable_fallback_env not in ("false", "0", "no")

        self.ollama_available = check_ollama_available(self.ollama_base_url)

        if self.provider_mode == "local":
            if not self.ollama_available:
                err_msg = (
                    f"Ollama not running — start it with `ollama serve` and ensure "
                    f"'{self.ollama_model}' is pulled (checked {self.ollama_base_url})."
                )
                print(f"\n❌  Fatal error: {err_msg}\n", file=sys.stderr)
                raise RuntimeError(err_msg)
            self.active_provider = "local"
            self.model = self.ollama_model
            self._client = OpenAI(api_key="ollama", base_url=self.ollama_base_url)

        elif self.provider_mode == "groq":
            if not self.groq_api_key:
                raise EnvironmentError("GROQ_API_KEY is not set for groq provider mode.")
            self.active_provider = "groq"
            self.model = self.groq_model
            self._client = OpenAI(api_key=self.groq_api_key, base_url="https://api.groq.com/openai/v1")

        else:  # "auto"
            if not self.groq_api_key:
                if self.ollama_available and self.enable_local_fallback:
                    logger.warning("GROQ_API_KEY not set. Starting in local mode directly.")
                    self.active_provider = "local"
                    self.model = self.ollama_model
                    self._client = OpenAI(api_key="ollama", base_url=self.ollama_base_url)
                else:
                    raise EnvironmentError("GROQ_API_KEY is not set and local Ollama is not available.")
            else:
                self.active_provider = "groq"
                self.model = self.groq_model
                self._client = OpenAI(api_key=self.groq_api_key, base_url="https://api.groq.com/openai/v1")

                if not self.ollama_available and self.enable_local_fallback:
                    logger.warning("Local Ollama not detected at %s. Fallback will not be available this run.", self.ollama_base_url)

        self._groq_client = (
            OpenAI(api_key=self.groq_api_key, base_url="https://api.groq.com/openai/v1")
            if self.groq_api_key else None
        )
        self._local_client = OpenAI(api_key="ollama", base_url=self.ollama_base_url)

        logger.info(
            "LLMClient initialised — mode: %s, active provider: %s (%s)",
            self.provider_mode,
            self.active_provider,
            self.model,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
    ) -> Any:
        """
        Call the chat completions endpoint using the active provider, with auto fallback if enabled.
        Normalizes response into a canonical tool_calls list on the returned message object.
        """
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        if self.provider_mode != "auto" or self.active_provider == "local" or not self.enable_local_fallback:
            return self._execute_call(self._client, kwargs, self.active_provider)

        try:
            return self._execute_call(self._groq_client or self._client, kwargs, "groq")
        except (RateLimitError, APIConnectionError) as exc:
            return self._handle_fallback(messages, tools, exc)
        except APIStatusError as exc:
            if exc.status_code >= 500:
                return self._handle_fallback(messages, tools, exc)
            raise
        except RuntimeError as exc:
            # _execute_call already tried recovery internally and failed
            return self._handle_fallback(messages, tools, exc)

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _execute_call(self, client: OpenAI, kwargs: dict[str, Any], provider_label: str) -> Any:
        """Execute a completions call with retries and normalize tool_calls."""
        kwargs["model"] = self.model
        attempt = 0
        last_exc = None

        while attempt < 10:  # high ceiling; logic inside controls actual retries
            attempt += 1
            try:
                response = client.chat.completions.create(**kwargs)
                self._log_usage(response)

                msg = response.choices[0].message
                setattr(msg, "_provider_info", f"{provider_label}:{self.model}")

                # Response Normalization across all providers
                tc = getattr(msg, "tool_calls", None)
                if not tc:
                    content = getattr(msg, "content", None)
                    if content:
                        recovered = extract_tool_call_from_text(content)
                        if recovered:
                            logger.warning(
                                "Fallback parsing required: provider %s (%s) emitted tool call in text content.",
                                provider_label,
                                self.model,
                            )
                            print(
                                f"\n[FALLBACK PARSER] Provider {provider_label} ({self.model}) "
                                f"emitted tool call in text content - parsed {len(recovered)} tool call(s).\n"
                            )
                            msg.tool_calls = recovered
                            msg.content = None

                return msg

            except RateLimitError as exc:
                last_exc = exc
                if self.provider_mode == "auto" and provider_label == "groq":
                    raise

                wait_time = self.RETRY_DELAY_SECONDS
                err_msg = str(exc)
                
                # Parse Groq's typical wait time format: "try again in 12m54.123s"
                m = re.search(r'try again in (?:(\d+)m)?(\d+(?:\.\d+)?)s', err_msg)
                if m:
                    minutes = float(m.group(1)) if m.group(1) else 0.0
                    seconds = float(m.group(2)) if m.group(2) else 0.0
                    wait_time = (minutes * 60) + seconds + 1.0  # Add 1s buffer
                
                logger.warning(
                    "Rate limit hit on %s. Error: %s",
                    provider_label,
                    err_msg
                )

                # Parse Groq's wait time to distinguish short TPM limits from long TPD limits.
                # TPM limits reset in seconds (< 60s), TPD limits reset in minutes.
                is_short_limit = wait_time < 60.0  # TPM-style: retry multiple times
                max_attempts = 5 if is_short_limit else 2

                if attempt < max_attempts:
                    print(f"\n[RATE LIMIT] {provider_label.upper()} rate limit reached.")
                    print(f"             Sleeping for {wait_time:.1f} seconds before retrying (attempt {attempt}/{max_attempts})...\n")
                    time.sleep(wait_time)
                    continue
                else:
                    raise RuntimeError(f"{provider_label.upper()} rate limit exceeded after {attempt} attempts: {err_msg}") from exc

            except APIStatusError as exc:
                last_exc = exc
                if exc.status_code >= 500:
                    if self.provider_mode == "auto" and provider_label == "groq":
                        raise
                    logger.warning("Server error %d on %s (attempt %d/2). Waiting %ds...", exc.status_code, attempt, self.RETRY_DELAY_SECONDS)
                else:
                    recovered = self._try_recover_tool_use_failed(exc, provider_label)
                    if recovered:
                        return recovered
                    self._check_tool_use_failed(exc)
                    raise RuntimeError(f"{provider_label.upper()} API error {exc.status_code}: {exc.message}") from exc

            except APIConnectionError as exc:
                last_exc = exc
                if self.provider_mode == "auto" and provider_label == "groq":
                    raise
                logger.warning("Connection error on %s (attempt %d/2). Waiting %ds...", provider_label, attempt, self.RETRY_DELAY_SECONDS)

            if attempt < 2:
                time.sleep(self.RETRY_DELAY_SECONDS)

        raise RuntimeError(f"{provider_label.upper()} request failed after {attempt} attempts: {last_exc}")

    def _try_recover_tool_use_failed(self, exc: APIStatusError, provider_label: str) -> Any | None:
        """Attempt to extract tool calls from 400 tool_use_failed error failed_generation field."""
        err_body = getattr(exc, "body", {})
        # Always try to extract from the raw error string first, as it's the most reliable source
        if "tool_use_failed" in str(exc):
            m = re.search(r"'failed_generation':\s*'(.*?)'\}", str(exc), re.DOTALL)
            if not m:
                m = re.search(r'"failed_generation":\s*"(.*?)"\}', str(exc), re.DOTALL)
            
            if m:
                failed_gen = m.group(1).replace('\\n', '\n').replace('\\t', '\t').replace('\\\'', '\'')
                err_body = {"error": {"code": "tool_use_failed", "failed_generation": failed_gen}}
        
        if not isinstance(err_body, dict):
            return None

        err_dict = err_body.get("error")
        if not isinstance(err_dict, dict):
            return None
        if err_dict.get("code") != "tool_use_failed":
            return None

        failed_gen = err_dict.get("failed_generation")
        if isinstance(failed_gen, str) and failed_gen:
            recovered = extract_tool_call_from_text(failed_gen)
            if recovered:
                logger.warning(
                    "Recovered %d tool call(s) from 400 tool_use_failed API error on %s (%s).",
                    len(recovered),
                    provider_label,
                    self.model,
                )
                print(
                    f"\n[TOOL RECOVERY] Provider {provider_label} ({self.model}) "
                    f"emitted tool call in API 400 response - recovered {len(recovered)} call(s).\n"
                )
                msg = SimpleNamespace(
                    role="assistant",
                    content=None,
                    tool_calls=recovered,
                    _provider_info=f"{provider_label}:{self.model}",
                )
                return msg
        return None

    def _handle_fallback(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, err: Exception) -> Any:
        """Process fallback execution to local Ollama model."""
        if not self.ollama_available:
            msg = (
                f"Groq failed ({err}) and local Ollama fallback is not available "
                f"(Ollama server not reachable at {self.ollama_base_url})."
            )
            logger.error(msg)
            raise RuntimeError(msg) from err

        fallback_msg = (
            f"Groq unavailable ({err}). "
            f"Falling back to local model {self.ollama_model} via Ollama."
        )
        logger.warning(fallback_msg)
        print(f"\n[FALLBACK] {fallback_msg}\n")

        self.active_provider = "local"
        self.model = self.ollama_model
        self._client = self._local_client

        kwargs: dict[str, Any] = {
            "model": self.ollama_model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            return self._execute_call(self._local_client, kwargs, "local")
        except Exception as local_err:
            raise RuntimeError(
                f"Both Groq and local Ollama failed. Groq error: {err}. Ollama error: {local_err}"
            ) from local_err

    @staticmethod
    def _check_tool_use_failed(exc: APIStatusError) -> None:
        """Check if status error body indicates an unrecoverable malformed tool call."""
        err_body = getattr(exc, "body", {})
        # Always try to extract from the raw error string first, as it's the most reliable source
        if "tool_use_failed" in str(exc):
            m = re.search(r"'failed_generation':\s*'(.*?)'\}", str(exc), re.DOTALL)
            if not m:
                m = re.search(r'"failed_generation":\s*"(.*?)"\}', str(exc), re.DOTALL)
            
            if m:
                failed_gen = m.group(1).replace('\\n', '\n').replace('\\t', '\t').replace('\\\'', '\'')
                err_body = {"error": {"code": "tool_use_failed", "failed_generation": failed_gen}}
        err_code = ""
        if isinstance(err_body, dict):
            err_err = err_body.get("error")
            if isinstance(err_err, dict):
                err_code = err_err.get("code", "")
        if err_code == "tool_use_failed":
            failed_gen = err_body.get("error", {}).get("failed_generation", "") if isinstance(err_body.get("error"), dict) else ""
            raise ToolUseFailedError(f"Model produced a malformed tool call: {failed_gen[:200]}") from exc

    def _log_usage(self, response: Any) -> None:
        """Log token usage from API response."""
        usage = getattr(response, "usage", None)
        if usage:
            logger.debug(
                "Token usage - prompt: %d, completion: %d, total: %d",
                getattr(usage, "prompt_tokens", 0),
                getattr(usage, "completion_tokens", 0),
                getattr(usage, "total_tokens", 0),
            )


def verify_tool_execution(client: LLMClient, repo_path: str) -> None:
    """
    Startup self-test: sends a synthetic message forcing a tool call to list_dir(path='.'),
    executes it against tools.py, and verifies that a real non-empty result containing
    ground-truth repo files is returned.
    """
    from agent.tools import TOOL_SCHEMAS, dispatch_tool, set_repo_root
    from agent.prompts import SYSTEM_PROMPT

    set_repo_root(repo_path)

    repo_files = [f for f in os.listdir(repo_path) if f not in (".git", "node_modules", "__pycache__")]
    if not repo_files:
        return

    provider = getattr(client, "active_provider", "unknown")
    model = getattr(client, "model", "unknown")

    test_messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "Please call list_dir with path '.' to view the repository directory tree."}
    ]

    tool_calls = []
    try:
        msg = client.chat_completion(test_messages, tools=TOOL_SCHEMAS)
        tool_calls = getattr(msg, "tool_calls", None) or []
    except ToolUseFailedError as exc:
        # Model produced a malformed tool call (e.g. XML-style) — try to recover tool calls
        # from the failed_generation field before giving up on the whole self-test.
        recovered = client._try_recover_tool_use_failed(exc.__cause__, provider) if exc.__cause__ else None
        if recovered:
            tool_calls = getattr(recovered, "tool_calls", None) or []
            print(
                f"\n[SELF-TEST RECOVERY] Recovered {len(tool_calls)} tool call(s) from malformed "
                f"self-test response on {provider} ({model}). Continuing...\n"
            )
        else:
            # Cannot recover — but don't abort; treat as no tool calls (warn only)
            print(
                f"\n[SELF-TEST WARNING] Provider {provider} ({model}) produced a malformed tool call "
                f"in the self-test but recovery failed. Proceeding anyway — tool-use quality may vary.\n",
                file=sys.stderr
            )
            return

    try:
        if not tool_calls:
            raise RuntimeError("Model did not generate any tool_calls for synthetic list_dir request.")

        tc = tool_calls[0]
        fn_name = tc.function.name
        try:
            args = json.loads(tc.function.arguments) if isinstance(tc.function.arguments, str) else tc.function.arguments
        except Exception:
            args = {"path": "."}

        result = dispatch_tool(fn_name, args)

        matches = [f for f in repo_files if f in result]
        if not result or result.startswith("ERROR") or not matches:
            raise RuntimeError(f"Tool execution returned ungrounded or empty result: {result[:200]}")

    except Exception as exc:
        err_msg = (
            f"[ERROR] Tool execution self-test failed for provider={provider} model={model}.\n"
            f"   Tool calls are not being grounded in real results. Aborting before wasting tokens/time on a hallucinated run.\n"
            f"   Reason: {exc}"
        )
        print(f"\n{err_msg}\n", file=sys.stderr)
        raise RuntimeError(err_msg) from exc

