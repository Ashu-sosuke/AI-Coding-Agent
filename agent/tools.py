"""
tools.py — Filesystem and shell tools for the coding agent.

All tools are plain Python functions that return a str result.
They are exposed to the Grok model via OpenAI-style JSON schemas in
TOOL_SCHEMAS and dispatched through dispatch_tool().

Safety notes:
- run_shell enforces an explicit command-prefix allowlist.
- read_file truncates at MAX_READ_LINES to avoid flooding the context.
- edit_file requires old_str to appear exactly once (prevents mis-edits).
"""

from __future__ import annotations

import os
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MAX_READ_LINES = 500
MAX_SEARCH_RESULTS = 50
MAX_TREE_DEPTH = 5

_SKIP_DIRS = {
    ".git", "node_modules", "__pycache__", ".venv", "venv", "env",
    "dist", "build", ".eggs", ".mypy_cache", ".pytest_cache", "coverage",
    ".next", ".nuxt", "target",  # Java/Rust build dirs
}

# Allowlist of command *prefixes* that run_shell will execute.
# This is an intentionally conservative list — no rm, curl, wget, etc.
_SHELL_ALLOWLIST: list[str] = [
    "git",
    "node",
    "npm",
    "npx",
    "python",
    "python3",
    "pip",
    "pip3",
    "cat",
    "ls",
    "dir",
    "type",   # Windows equivalent of cat
    "grep",
    "find",
    "where",  # Windows which
    "which",
]

# Path to the repo being edited — set by the agent before dispatching tools.
_repo_root: str = "."


def set_repo_root(path: str) -> None:
    """Called by the agent to anchor all relative paths to the target repo."""
    global _repo_root
    _repo_root = str(Path(path).resolve())


def _resolve(path: str) -> Path:
    """Resolve a path relative to the repo root."""
    p = Path(path)
    if not p.is_absolute():
        p = Path(_repo_root) / p
    return p.resolve()


# ---------------------------------------------------------------------------
# Tool implementations
# ---------------------------------------------------------------------------


def list_dir(path: str = ".") -> str:
    """
    Recursively list files and folders under *path* (relative to repo root).

    Skips .git, node_modules, build artefacts, and virtual-env dirs.
    Depth is capped at MAX_TREE_DEPTH to avoid overwhelming output.

    Args:
        path: Directory to list (default: repo root ".").

    Returns:
        Indented ASCII tree of the directory, or an error string.
    """
    base = _resolve(path)
    if not base.exists():
        return f"ERROR: path does not exist: {path}"
    if not base.is_dir():
        return f"ERROR: not a directory: {path}"

    lines: list[str] = [str(base)]

    def _walk(directory: Path, depth: int, prefix: str) -> None:
        if depth > MAX_TREE_DEPTH:
            lines.append(f"{prefix}… (depth limit reached)")
            return
        try:
            entries = sorted(directory.iterdir(), key=lambda e: (e.is_file(), e.name))
        except PermissionError:
            lines.append(f"{prefix}[permission denied]")
            return

        for i, entry in enumerate(entries):
            if entry.name in _SKIP_DIRS:
                continue
            connector = "└── " if i == len(entries) - 1 else "├── "
            lines.append(f"{prefix}{connector}{entry.name}")
            if entry.is_dir():
                extension = "    " if i == len(entries) - 1 else "│   "
                _walk(entry, depth + 1, prefix + extension)

    _walk(base, 1, "")
    return "\n".join(lines)


def read_file(path: str) -> str:
    """
    Return the contents of a file with 1-indexed line numbers.

    Truncates at MAX_READ_LINES with a notice; the agent should use
    search_code to locate sections of interest in very large files.

    Args:
        path: Path to the file (relative to repo root or absolute).

    Returns:
        Numbered file contents, or an error string.
    """
    target = _resolve(path)
    if not target.exists():
        return f"ERROR: file not found: {path}"
    if not target.is_file():
        return f"ERROR: not a file: {path}"

    try:
        text = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"ERROR reading {path}: {exc}"

    lines = text.splitlines()
    total = len(lines)
    truncated = total > MAX_READ_LINES
    shown = lines[:MAX_READ_LINES]

    numbered = "\n".join(
        f"{i + 1:>4} | {line}" for i, line in enumerate(shown)
    )
    suffix = (
        f"\n… [{total - MAX_READ_LINES} more lines not shown — "
        f"use search_code to navigate large files]"
        if truncated
        else ""
    )
    return f"File: {target}\nLines: {total}\n\n{numbered}{suffix}"


def write_file(path: str, content: str) -> str:
    """
    Create a new file or fully overwrite an existing one.

    Parent directories are created automatically.

    Args:
        path:    Destination path (relative to repo root or absolute).
        content: Full text content to write.

    Returns:
        Success message with line count, or an error string.
    """
    target = _resolve(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        old_lines = (
            len(target.read_text(encoding="utf-8", errors="replace").splitlines())
            if target.exists()
            else None
        )
        target.write_text(content, encoding="utf-8")
        new_lines = len(content.splitlines())
        action = "Updated" if old_lines is not None else "Created"
        delta = (
            f" ({old_lines} → {new_lines} lines)"
            if old_lines is not None
            else f" ({new_lines} lines)"
        )
        return f"{action} {target}{delta}"
    except OSError as exc:
        return f"ERROR writing {path}: {exc}"


def edit_file(path: str, old_str: str, new_str: str) -> str:
    """
    Find-and-replace a unique substring in a file (surgical edit).

    Safer than write_file for small targeted changes — requires old_str
    to appear exactly once so the edit is unambiguous.

    Args:
        path:    File to edit (relative to repo root or absolute).
        old_str: The exact substring to find (must appear exactly once).
        new_str: The replacement text.

    Returns:
        Success message, or a descriptive error string.
    """
    target = _resolve(path)
    if not target.exists():
        return f"ERROR: file not found: {path}"

    if not old_str:
        return (
            f"ERROR: old_str cannot be empty when calling edit_file on {path}.\n"
            f"Always use read_file first to inspect exact file contents, and provide a unique non-empty old_str."
        )

    try:
        original = target.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return f"ERROR reading {path}: {exc}"

    count = original.count(old_str)
    if count == 0:
        # Provide a small context hint to help the model correct itself.
        preview = textwrap.shorten(old_str, width=120, placeholder="…")
        return (
            f"ERROR: old_str not found in {path}.\n"
            f"Searched for: {preview!r}\n"
            f"Tip: Use read_file to view the exact current contents "
            f"before calling edit_file."
        )
    if count > 1:
        return (
            f"ERROR: old_str appears {count} times in {path} — "
            f"it must be unique. Provide more surrounding context in old_str."
        )

    updated = original.replace(old_str, new_str, 1)
    try:
        target.write_text(updated, encoding="utf-8")
    except OSError as exc:
        return f"ERROR writing {path}: {exc}"

    old_lines = len(original.splitlines())
    new_lines = len(updated.splitlines())
    return f"Edited {target} ({old_lines} → {new_lines} lines)"


def search_code(pattern: str, path: str = ".") -> str:
    """
    Search for a regex pattern across files in the repository.

    Tries system grep first (fast); falls back to pure-Python re scan
    (works on Windows without grep in PATH).

    Args:
        pattern: Regex or literal string to search for.
        path:    Directory to search (default: repo root).

    Returns:
        Up to MAX_SEARCH_RESULTS matching lines in "file:line: text" format,
        or an error string.
    """
    base = _resolve(path)
    if not base.exists():
        return f"ERROR: path does not exist: {path}"

    results: list[str] = []

    # --- Try system grep first ---
    grep_cmd = [
        "grep", "-r", "-n", "--include=*",
        "-I",          # skip binary files
        "--max-count=10",  # per-file cap to avoid floods
        pattern, str(base),
    ]
    try:
        proc = subprocess.run(
            grep_cmd,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if proc.returncode in (0, 1):  # 1 = no matches (not an error)
            raw_lines = proc.stdout.splitlines()
            results = _filter_grep_results(raw_lines, base)
            if results:
                return _format_search_results(results, pattern)
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        pass  # grep not available — fall through to Python scan

    # --- Pure-Python fallback ---
    try:
        compiled = re.compile(pattern, re.IGNORECASE)
    except re.error as exc:
        # Treat as literal string if regex is invalid
        compiled = re.compile(re.escape(pattern), re.IGNORECASE)

    for root, dirs, files in os.walk(str(base)):
        # Prune skip dirs in-place
        dirs[:] = [d for d in dirs if d not in _SKIP_DIRS]
        for fname in files:
            fpath = Path(root) / fname
            try:
                text = fpath.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if compiled.search(line):
                    rel = fpath.relative_to(base)
                    results.append(f"{rel}:{lineno}: {line.rstrip()}")
                    if len(results) >= MAX_SEARCH_RESULTS:
                        break
            if len(results) >= MAX_SEARCH_RESULTS:
                break

    return _format_search_results(results, pattern)


def run_shell(command: str) -> str:
    """
    Execute a whitelisted shell command inside the repository directory.

    Only commands whose first token matches _SHELL_ALLOWLIST are permitted.
    This prevents destructive or network operations.

    Args:
        command: Shell command string to run (e.g. "node -c app.js").

    Returns:
        Combined stdout + stderr, or a safety/error message.
    """
    tokens = command.strip().split()
    if not tokens:
        return "ERROR: empty command."

    base_cmd = tokens[0].lower()
    # Strip path separators so "C:\Program Files\node.exe" → "node.exe"
    base_cmd_name = Path(base_cmd).stem.lower()

    allowed = any(
        base_cmd == allowed or base_cmd_name == allowed
        for allowed in _SHELL_ALLOWLIST
    )
    if not allowed:
        safe_list = ", ".join(_SHELL_ALLOWLIST)
        return (
            f"BLOCKED: '{tokens[0]}' is not in the command allowlist.\n"
            f"Allowed prefixes: {safe_list}"
        )

    try:
        result = subprocess.run(
            command,
            shell=True,
            cwd=_repo_root,
            capture_output=True,
            text=True,
            timeout=30,
        )
        output_parts = []
        if result.stdout.strip():
            output_parts.append(result.stdout.rstrip())
        if result.stderr.strip():
            output_parts.append(f"[stderr]\n{result.stderr.rstrip()}")
        output = "\n".join(output_parts) if output_parts else "(no output)"
        rc_note = f"\n[exit code: {result.returncode}]"
        return output + rc_note
    except subprocess.TimeoutExpired:
        return f"ERROR: command timed out after 30 seconds: {command}"
    except OSError as exc:
        return f"ERROR running command '{command}': {exc}"


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _filter_grep_results(lines: list[str], base: Path) -> list[str]:
    """Strip absolute prefix from grep output and filter skip dirs."""
    results: list[str] = []
    for line in lines:
        # Skip binary match notices
        if "Binary file" in line:
            continue
        # Remove the base path prefix to keep output repo-relative
        line = line.replace(str(base) + os.sep, "").replace(str(base) + "/", "")
        # Skip lines from ignored dirs
        first_part = line.split(os.sep)[0].split("/")[0]
        if first_part in _SKIP_DIRS:
            continue
        results.append(line)
        if len(results) >= MAX_SEARCH_RESULTS:
            break
    return results


def _format_search_results(results: list[str], pattern: str) -> str:
    """Format search results for display."""
    if not results:
        return f"No matches found for pattern: {pattern!r}"
    header = f"Found {len(results)} match(es) for {pattern!r}:"
    if len(results) >= MAX_SEARCH_RESULTS:
        header += f" (capped at {MAX_SEARCH_RESULTS})"
    return header + "\n" + "\n".join(results)


# ---------------------------------------------------------------------------
# Tool registry — maps tool names to callables
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Any] = {
    "list_dir": list_dir,
    "read_file": read_file,
    "write_file": write_file,
    "edit_file": edit_file,
    "search_code": search_code,
    "run_shell": run_shell,
}


def dispatch_tool(name: str, args: dict[str, Any]) -> str:
    """
    Dispatch a tool call by name with the given arguments.

    Args:
        name: Tool name as registered in TOOL_REGISTRY.
        args: Dict of keyword arguments for the tool function.

    Returns:
        Tool result string (never raises — errors are returned as strings).
    """
    fn = TOOL_REGISTRY.get(name)
    if fn is None:
        return f"ERROR: unknown tool '{name}'. Available: {list(TOOL_REGISTRY)}"
    try:
        return fn(**args)
    except TypeError as exc:
        return f"ERROR: invalid arguments for tool '{name}': {exc}"


# ---------------------------------------------------------------------------
# OpenAI-style JSON schemas for all tools
# ---------------------------------------------------------------------------

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": (
                "Recursively list files and directories under a given path "
                "(relative to the repo root). Skips .git, node_modules, "
                "and other build/cache directories. Use this first to "
                "understand the repository layout."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory path relative to the repo root. "
                            "Use '.' for the root itself."
                        ),
                    }
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": (
                "Read a file and return its contents with line numbers. "
                "Always read a file before editing it to confirm exact "
                "content. Truncates at 500 lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file (relative to repo root).",
                    }
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": (
                "Create a new file or fully overwrite an existing one. "
                "Use for new files or when the entire file needs replacing. "
                "For small targeted changes, prefer edit_file instead."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Destination path (relative to repo root).",
                    },
                    "content": {
                        "type": "string",
                        "description": "Full text content to write to the file.",
                    },
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": (
                "Find-and-replace a unique substring in a file. "
                "old_str must appear exactly once in the file. "
                "Prefer this over write_file for surgical changes. "
                "Always use read_file first to get the exact current text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Path to the file to edit.",
                    },
                    "old_str": {
                        "type": "string",
                        "description": (
                            "Exact substring to find (must be unique in the file). "
                            "Include enough surrounding context to be unambiguous."
                        ),
                    },
                    "new_str": {
                        "type": "string",
                        "description": "Replacement text for old_str.",
                    },
                },
                "required": ["path", "old_str", "new_str"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": (
                "Search for a pattern (regex or literal string) across "
                "all files in the repository. Use to locate where routes "
                "are defined, where a function is called, how errors are "
                "handled, etc. Returns up to 50 matching lines."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regex or literal string to search for.",
                    },
                    "path": {
                        "type": "string",
                        "description": (
                            "Directory to search (relative to repo root). "
                            "Defaults to the entire repo root."
                        ),
                    },
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shell",
            "description": (
                "Run a whitelisted shell command inside the repository "
                "directory. Safe commands only: git, node, npm, python, "
                "pip, cat, ls, dir, type, grep, find, where, which. "
                "Use for syntax checks (node -c file.js), listing "
                "dependencies (npm ls), checking git status, etc."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "Shell command to run, e.g. 'node -c app/routes/note.routes.js'"
                        ),
                    }
                },
                "required": ["command"],
            },
        },
    },
]
