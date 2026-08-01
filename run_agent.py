#!/usr/bin/env python3
"""
run_agent.py — CLI entrypoint for the AI coding agent.

Usage:
    python run_agent.py --repo /path/to/target-repo \\
                        --request "Improve the application so users can \\
                                   better organise and search their notes."

Optional flags:
    --model      Override the Groq model (default: GROQ_MODEL env var or llama-3.3-70b-versatile)
    --max-iter   Override the max iteration count (default: 25)
    --log-level  Logging verbosity: DEBUG, INFO, WARNING (default: WARNING)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Force UTF-8 output on Windows consoles that default to cp1252.
# This must happen before any print() calls that use non-ASCII characters.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except AttributeError:
        pass  # Python < 3.7 fallback (shouldn't occur on 3.11+)

# Load .env BEFORE importing agent modules so env vars are available.
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass  # python-dotenv not installed — rely on shell environment.

from agent.agent import CodingAgent
from agent.llm_client import verify_tool_execution


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_repo(repo_path: str) -> Path:
    """
    Validate that the given path exists and is a git repository.

    Raises SystemExit with a clear message if validation fails.
    """
    path = Path(repo_path).resolve()

    if not path.exists():
        print(f"❌  Error: Repository path does not exist: {repo_path}", file=sys.stderr)
        sys.exit(1)

    if not path.is_dir():
        print(f"❌  Error: Path is not a directory: {repo_path}", file=sys.stderr)
        sys.exit(1)

    if not (path / ".git").exists():
        print(
            f"❌  Error: '{repo_path}' does not appear to be a git repository "
            f"(no .git directory found).",
            file=sys.stderr,
        )
        sys.exit(1)

    return path


def _make_transcript_path(repo_path: Path) -> str:
    """Generate a timestamped transcript filename inside transcripts/."""
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    repo_name = repo_path.name.replace(" ", "-")
    transcripts_dir = Path(__file__).parent / "transcripts"
    transcripts_dir.mkdir(exist_ok=True)
    return str(transcripts_dir / f"{ts}_{repo_name}.json")


def _check_api_key() -> None:
    """Ensure GROQ_API_KEY (or legacy XAI_API_KEY) is set before any API calls."""
    if not (os.environ.get("GROQ_API_KEY") or os.environ.get("XAI_API_KEY")):
        print(
            "❌  Error: GROQ_API_KEY is not set.\n"
            "   Copy .env.example → .env and add your Groq API key,\n"
            "   or export it in your shell:\n"
            "     export GROQ_API_KEY=your_key_here",
            file=sys.stderr,
        )
        sys.exit(1)


def _print_banner(repo: Path, request: str, model: str, transcript: str) -> None:
    """Print a startup banner so screen recordings have clear context."""
    bar = "=" * 64
    print(f"\n{bar}")
    print("  [AI CODING AGENT]  --  powered by Groq")
    print(f"{bar}")
    print(f"  Repo    : {repo}")
    print(f"  Request : {request}")
    print(f"  Model   : {model}")
    print(f"  Log     : {transcript}")
    print(f"{bar}\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run_agent.py",
        description=(
            "AI coding agent that autonomously explores a git repository "
            "and implements a requested change using the Groq API."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_agent.py \\
      --repo ./demo-notes-app \\
      --request "Improve the application so users can better organise and search their notes."

  python run_agent.py \\
      --repo /path/to/my-project \\
      --request "Add rate limiting to all API endpoints." \\
      --model grok-3-mini \\
      --max-iter 30
        """,
    )

    parser.add_argument(
        "--repo",
        required=True,
        metavar="PATH",
        help="Path to the local git repository to edit.",
    )
    parser.add_argument(
        "--request",
        required=True,
        metavar="TEXT",
        help="One-line feature/improvement request for the agent.",
    )
    parser.add_argument(
        "--provider",
        choices=["auto", "groq", "local"],
        default="auto",
        help="Provider mode: auto (Groq primary with Ollama fallback), groq (Groq only), or local (Ollama directly).",
    )
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help=(
            "Model name to use (overrides GROQ_MODEL or OLLAMA_MODEL env var). "
            "E.g. llama-3.3-70b-versatile, qwen2.5-coder:7b-instruct-q4_K_M"
        ),
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=None,
        metavar="N",
        help="Maximum number of LLM API calls (default: 25 or MAX_ITERATIONS env var).",
    )
    parser.add_argument(
        "--log-level",
        default="WARNING",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity (default: WARNING).",
    )

    return parser.parse_args()


def main() -> None:
    args = _parse_args()

    # Configure logging.
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(name)s  %(levelname)s  %(message)s",
        datefmt="%H:%M:%S",
    )

    os.environ["PROVIDER_MODE"] = args.provider

    # Apply optional model override before importing LLMClient.
    if args.model:
        if args.provider == "local":
            os.environ["OLLAMA_MODEL"] = args.model
        else:
            os.environ["GROQ_MODEL"] = args.model

    # Apply optional max-iter override.
    max_iterations = args.max_iter or int(
        os.environ.get("MAX_ITERATIONS", "25")
    )

    # Pre-flight checks (only require key if provider mode includes groq).
    if args.provider in ("auto", "groq") and not os.environ.get("GROQ_API_KEY"):
        _check_api_key()

    repo_path = _validate_repo(args.repo)
    transcript_path = _make_transcript_path(repo_path)

    # Determine effective model name for display.
    if args.provider == "local":
        model_name = os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b-instruct-q4_K_M")
    else:
        model_name = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")

    _print_banner(repo_path, args.request, f"{args.provider.upper()} ({model_name})", transcript_path)

    # Run the agent.
    agent = CodingAgent(
        repo_path=str(repo_path),
        request=args.request,
        transcript_path=transcript_path,
        max_iterations=max_iterations,
    )

    # Startup self-test: verify tool execution grounding before starting Phase 1
    verify_tool_execution(agent._client, str(repo_path))

    try:
        agent.run()
    except KeyboardInterrupt:
        print("\n\n⚠️   Interrupted by user. Partial transcript may have been saved.")
        sys.exit(130)
    except RuntimeError as exc:
        print(f"\n❌  Fatal error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
