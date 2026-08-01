"""
agent.py — Core agentic loop for the AI coding agent.

Maintains a message history and drives the tool-calling cycle:

  1. Send messages (including tool results) to the Grok API.
  2. If the response contains tool_calls → dispatch each tool, append
     results as role="tool" messages, loop.
  3. If the response has no tool_calls → treat it as a narrative
     checkpoint. Detect phase transitions and print phase headers.
  4. Repeat until the agent produces END_SUMMARY or MAX_ITERATIONS hit.

All events (model text, tool calls, tool results) are appended to a
structured transcript list and written to disk at the end of the run.
"""

from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.llm_client import LLMClient, ToolUseFailedError
from agent.prompts import SYSTEM_PROMPT, PHASE_HEADERS, PHASE_MARKERS
from agent.tools import TOOL_SCHEMAS, dispatch_tool, set_repo_root

logger = logging.getLogger(__name__)

# Maximum number of LLM API calls before a graceful stop.
DEFAULT_MAX_ITERATIONS = 25


class CodingAgent:
    """
    General-purpose AI coding agent.

    Args:
        repo_path:       Absolute path to the local git repository to edit.
        request:         One-line user request / feature description.
        transcript_path: Path where the JSON transcript will be saved.
        max_iterations:  Cap on LLM API calls (default: 25).
    """

    def __init__(
        self,
        repo_path: str,
        request: str,
        transcript_path: str,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
    ) -> None:
        self.repo_path = str(Path(repo_path).resolve())
        self.request = request
        self.transcript_path = transcript_path
        self.max_iterations = max_iterations

        # Anchor all tool paths to the target repo.
        set_repo_root(self.repo_path)

        self._client = LLMClient()
        self._messages: list[dict[str, Any]] = []
        self._transcript: list[dict[str, Any]] = []
        self._current_phase: str = "explore"
        self._iteration: int = 0

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def run(self) -> str:
        """
        Execute the full agentic loop.

        Returns:
            The agent's final SUMMARY text (also saved in the transcript).
        """
        self._print_phase_header("explore")
        self._log_event("run_start", {
            "repo": self.repo_path,
            "request": self.request,
            "model": self._client.model,
            "max_iterations": self.max_iterations,
        })

        # Seed the conversation.
        self._messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Repository path: {self.repo_path}\n\n"
                    f"User request: {self.request}\n\n"
                    f"Please begin by exploring the repository, then produce "
                    f"a plan, implement the changes, verify them, and finally "
                    f"provide a summary. Follow the five-phase workflow defined "
                    f"in your instructions."
                ),
            },
        ]
        self._log_event("messages_init", {"count": len(self._messages)})

        final_text = ""

        while self._iteration < self.max_iterations:
            self._iteration += 1
            logger.debug("Iteration %d / %d", self._iteration, self.max_iterations)

            # ── Call the LLM ──────────────────────────────────────────
            try:
                message = self._call_llm()
            except ToolUseFailedError as exc:
                # Model emitted a malformed tool call (e.g. XML-style instead
                # of JSON). Inject a correction message and retry — don't crash.
                logger.warning("Malformed tool call detected: %s", exc)
                print(
                    "\n  [!] Model produced a malformed tool call — "
                    "injecting correction and retrying...\n"
                )
                self._log_event("tool_use_failed_recovery", {"error": str(exc)})
                self._messages.append({
                    "role": "user",
                    "content": (
                        "Your last tool call was malformed (the server could not parse it). "
                        "Please call the tool again using the correct JSON format provided "
                        "in the tools schema. Do NOT use XML-style <function=...> syntax. "
                        "Use only standard JSON tool calls."
                    ),
                })
                continue

            # ── Narrative text (if any) ───────────────────────────────
            text_content = self._extract_text(message)
            if text_content:
                self._handle_text(text_content)
                final_text = text_content

            # ── Tool calls (if any) ───────────────────────────────────
            tool_calls = getattr(message, "tool_calls", None) or []
            if tool_calls:
                self._handle_tool_calls(tool_calls)
                # Loop — LLM needs to see tool results.
                continue

            # ── No tool calls → narrative checkpoint ──────────────────
            if not tool_calls:
                # Check whether the agent has finished.
                if "END_SUMMARY" in (text_content or ""):
                    logger.info("Agent completed — END_SUMMARY detected.")
                    break
                # If we're not done yet, nudge the agent forward.
                # (Prevents it from stopping mid-task.)
                if not self._is_done(text_content or ""):
                    self._nudge()

        else:
            # Max iterations hit — ask for a partial summary.
            logger.warning(
                "Max iterations (%d) reached. Requesting partial summary.",
                self.max_iterations,
            )
            self._request_partial_summary()

        # Save transcript.
        self._save_transcript()
        print(f"\n>> Transcript saved: {self.transcript_path}\n")
        return final_text

    # ------------------------------------------------------------------
    # Private — LLM interaction
    # ------------------------------------------------------------------

    def _call_llm(self) -> Any:
        """Call the LLM with the current message history and return the message."""
        start = time.monotonic()
        message = self._client.chat_completion(self._messages, tools=TOOL_SCHEMAS)
        elapsed = time.monotonic() - start

        provider_info = getattr(message, "_provider_info", self._client.active_provider)
        self._log_event("llm_response", {
            "iteration": self._iteration,
            "provider": provider_info,
            "elapsed_s": round(elapsed, 2),
            "has_tool_calls": bool(getattr(message, "tool_calls", None)),
            "content_preview": (
                (message.content or "")[:200]
                if message.content
                else None
            ),
        })

        # Append the assistant's message to history.
        self._messages.append(self._serialise_message(message))
        return message

    def _handle_tool_calls(self, tool_calls: list[Any]) -> None:
        """Dispatch each tool call and append results to the message history."""
        for tc in tool_calls:
            fn = tc.function
            tool_name = fn.name
            try:
                args: dict[str, Any] = json.loads(fn.arguments) if isinstance(fn.arguments, str) else (fn.arguments or {})
            except Exception:
                args = {}

            print(f"\n  >> Tool call: {tool_name}({self._format_args(args)})")
            self._log_event("tool_call", {
                "iteration": self._iteration,
                "tool": tool_name,
                "args": args,
            })

            result = dispatch_tool(tool_name, args)

            # Print a preview so screen recordings show the result.
            preview = result[:200] + ("..." if len(result) > 200 else "")
            print(f"   Result: {preview}\n")
            self._log_event("tool_result", {
                "tool": tool_name,
                "result_length": len(result),
                "result_preview": result[:500],
            })

            # Append tool result message.
            self._messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result,
            })

    def _handle_text(self, text: str) -> None:
        """Print model text and detect phase transitions."""
        # Detect phase change from content.
        new_phase = self._detect_phase(text)
        if new_phase and new_phase != self._current_phase:
            self._current_phase = new_phase
            self._print_phase_header(new_phase)

        print(text)
        self._log_event("model_text", {
            "iteration": self._iteration,
            "phase": self._current_phase,
            "text": text,
        })

    def _nudge(self) -> None:
        """Append a minimal nudge to keep the agent moving through phases."""
        nudge = (
            "Continue with the next phase of your workflow. "
            "If you have finished implementing, please verify the changes. "
            "If you have finished verifying, please output the SUMMARY."
        )
        self._messages.append({"role": "user", "content": nudge})
        self._log_event("nudge_sent", {"text": nudge})

    def _request_partial_summary(self) -> None:
        """Ask for a partial summary when max iterations are reached."""
        prompt = (
            "You have reached the maximum number of iterations. "
            "Please output a SUMMARY of what has been completed so far, "
            "including all files that have been changed, even if the work "
            "is not fully complete. Use the SUMMARY: / END_SUMMARY format."
        )
        self._messages.append({"role": "user", "content": prompt})
        try:
            message = self._call_llm()
            text = self._extract_text(message)
            if text:
                self._print_phase_header("summarize")
                print(text)
                self._log_event("partial_summary", {"text": text})
        except RuntimeError as exc:
            logger.error("Failed to get partial summary: %s", exc)

    # ------------------------------------------------------------------
    # Private — phase detection and control
    # ------------------------------------------------------------------

    def _detect_phase(self, text: str) -> str | None:
        """Heuristically detect which phase the agent has entered."""
        for phase, markers in PHASE_MARKERS.items():
            if any(marker in text for marker in markers):
                return phase
        return None

    def _is_done(self, text: str) -> bool:
        """Return True if the agent has signalled completion."""
        return "END_SUMMARY" in text

    # ------------------------------------------------------------------
    # Private — output and logging
    # ------------------------------------------------------------------

    def _print_phase_header(self, phase: str) -> None:
        """Print a formatted phase header to stdout."""
        label = PHASE_HEADERS.get(phase, phase.upper())
        bar = "=" * 60
        print(f"\n{bar}")
        print(f"  {label}")
        print(f"{bar}\n")

    def _log_event(self, event_type: str, data: dict[str, Any]) -> None:
        """Append a structured event to the transcript list."""
        self._transcript.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event_type,
            **data,
        })

    def _save_transcript(self) -> None:
        """Write the full transcript as a JSON file."""
        path = Path(self.transcript_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "run_metadata": {
                        "repo": self.repo_path,
                        "request": self.request,
                        "model": self._client.model,
                        "max_iterations": self.max_iterations,
                        "iterations_used": self._iteration,
                        "saved_at": datetime.now(timezone.utc).isoformat(),
                    },
                    "events": self._transcript,
                    "messages": self._messages,
                },
                fh,
                indent=2,
                default=str,  # handles non-serialisable objects gracefully
            )
        logger.info("Transcript saved: %s", self.transcript_path)

    # ------------------------------------------------------------------
    # Private — serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _extract_text(message: Any) -> str | None:
        """Extract text content from an API message object."""
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip() or None
        return None

    @staticmethod
    def _serialise_message(message: Any) -> dict[str, Any]:
        """
        Convert an API message object to a plain dict for the message history.

        Preserves tool_calls so the model maintains context of what it called.
        """
        msg: dict[str, Any] = {"role": message.role}

        if message.content:
            msg["content"] = message.content

        tool_calls = getattr(message, "tool_calls", None)
        if tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    },
                }
                for tc in tool_calls
            ]
            # The OpenAI API requires content to be present (can be null/None)
            # when tool_calls is present — ensure the key exists.
            if "content" not in msg:
                msg["content"] = None

        return msg

    @staticmethod
    def _format_args(args: dict[str, Any]) -> str:
        """Format tool arguments for concise display in stdout."""
        parts = []
        for k, v in args.items():
            v_str = repr(v) if isinstance(v, str) else str(v)
            if len(v_str) > 80:
                v_str = v_str[:77] + "…"
            parts.append(f"{k}={v_str}")
        return ", ".join(parts)
