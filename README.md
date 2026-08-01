# AI Coding Agent

A general-purpose AI coding agent that autonomously explores any local git
repository, plans and implements a requested change, verifies the result, and
summarises what it did — all driven by the **Groq API** via the
OpenAI-compatible tool-calling interface.

---

## Table of Contents

1. [Architecture](#architecture)
2. [Agent Workflow](#agent-workflow)
3. [Repository Exploration](#repository-exploration)
4. [Assumptions & Trade-offs](#assumptions--trade-offs)
5. [Setup & Installation](#setup--installation)
6. [Running the Agent](#running-the-agent)
7. [Demo Run](#demo-run)
8. [Known Limitations](#known-limitations)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────┐
│  run_agent.py          CLI entrypoint                            │
│   • Validates repo path & .git presence                          │
│   • Loads .env, checks GROQ_API_KEY                               │
│   • Creates timestamped transcript filename                      │
│   • Instantiates CodingAgent, calls .run()                       │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                             ▼
┌──────────────────────────────────────────────────────────────────┐
│  agent/agent.py        CodingAgent — the agentic loop            │
│                                                                  │
│  messages ──► LLMClient.chat_completion()                        │
│               │                                                  │
│               ▼                                                  │
│          tool_calls? ──yes──► dispatch_tool() ──► tool result    │
│               │                                       │          │
│               │ (append role="tool" msg)  ◄───────────┘          │
│               │                                                  │
│               no ──► print narrative text                        │
│                       detect phase transition                    │
│                       END_SUMMARY? → break                       │
│                       else nudge → loop                          │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                  ┌──────────┴──────────┐
                  ▼                     ▼
┌──────────────────────────────────────────────────────────────────┐
│  agent/llm_client.py    LLMClient — Groq API wrapper             │
│  • OpenAI client →                                               │
│    https://api.groq.com/openai/v1                                │
│  • Model from GROQ_MODEL env var                                 │
│  • Retry on 429 / 5xx                                            │
└────────────────────────────┬─────────────────────────────────────┘
                             │
                  ┌──────────┴──────────┐
                  ▼                     ▼
┌─────────────────────────────┐  ┌──────────────────────────────────┐
│  agent/llm_client.py        │  │  agent/tools.py                  │
│  LLMClient                  │  │  list_dir / read_file / write_file│
│  • openai → groq.com/openai │  │  edit_file / search_code         │
│  • GROQ_MODEL env var       │  │  run_shell (allowlisted)         │
│  • Retry on 429 / 5xx       │  │  TOOL_SCHEMAS (JSON schemas)     │
└─────────────────────────────┘  └──────────────────────────────────┘

agent/prompts.py — SYSTEM_PROMPT, phase headers, phase markers
transcripts/     — timestamped JSON run logs
```

### Why Groq / OpenAI-compatible tool-calling?

- **Tool-calling (function-calling)** is the industry-standard way to give an
  LLM structured access to external capabilities. The model outputs a JSON
  `tool_calls` list; the host executes the real functions and feeds results
  back as `role="tool"` messages. This produces a clean, auditable loop.
- **Groq's OpenAI-compatible interface** means the standard `openai` SDK works
  unchanged — no proprietary SDK, and the code is trivially portable to other
  compatible providers (Groq, OpenAI, Together AI, etc.).
- The **model name is a config value** (`GROQ_MODEL` env var), not hardcoded,
  so switching between `llama-3.3-70b-versatile`, `llama-3.1-8b-instant`, etc.
  requires no code change.

### Why a hand-rolled loop instead of LangChain / LlamaIndex?

Transparency. The entire loop is ~120 lines in `agent.py`:

```
while iterations < max:
    message = llm.chat_completion(messages, tools)
    if tool_calls:   dispatch → append result → continue
    else:            print text → detect phase → nudge or break
```

Every step is visible in the terminal output and the transcript JSON. There is
no magic, no hidden retries inside a framework, and no dependency on a
framework that may change its API.

---

## Agent Workflow

The agent follows **five mandatory phases**, enforced by the system prompt.
Phase detection is heuristic (keyword matching on the model's output), so the
runner prints the appropriate header even if the model doesn't announce the
phase explicitly.

### Phase 1 — EXPLORE 🔍

The agent calls tools to build a complete mental map of the repository:

1. `list_dir(".")` — top-level file tree.
2. `read_file("package.json")` (or `requirements.txt` / `pom.xml` / etc.) —
   identify language, framework, dependencies.
3. `read_file("README.md")` — high-level project description.
4. `search_code(...)` + targeted `read_file(...)` calls — read entry point,
   route definitions, data models, controllers.

**No edits are made during exploration.**

### Phase 2 — PLAN 📋

Based on exploration findings, the model:

- Picks **one clear, scoped interpretation** of the (possibly vague) request.
- States its assumption explicitly in the plan.
- Produces a 5–10 bullet plan listing every file it will touch and why.
- Outputs the plan between `PLAN:` / `END_PLAN` delimiters so it can be
  extracted from the transcript.
- Does **not** edit files until the plan is printed.

### Phase 3 — IMPLEMENT 🔨

The agent executes the plan:

- Uses `edit_file` (surgical find-and-replace) for changes to existing files.
- Uses `write_file` only for brand-new files or complete rewrites.
- Reads each file immediately before editing to confirm exact content.
- Preserves all existing functionality (no breaking changes to existing
  endpoints/routes/features).
- Matches the existing code style (indentation, naming, error-handling).

### Phase 4 — VERIFY ✅

- Re-reads every changed file to confirm the diff looks correct.
- Runs syntax checks (`node -c file.js`, `python -m py_compile file.py`).
- Fixes any syntax errors found and re-verifies.

### Phase 5 — SUMMARIZE 📝

Outputs a structured summary between `SUMMARY:` / `END_SUMMARY` delimiters:

- What was built (1–3 sentences).
- Every file changed and why.
- How to test the change manually (e.g. `curl` commands for a REST API).
- Assumptions made.

---

## Repository Exploration

The agent decides what to read based on **what it finds**, not pre-scripted
rules. The process:

1. **List the tree** with `list_dir` → identifies which manifest files exist
   (`package.json`, `requirements.txt`, `pom.xml`, `Cargo.toml`, etc.).
2. **Read the manifest** → reveals language, framework (`express`, `fastapi`,
   `spring-boot`, …), and key dependencies.
3. **Read the README** → confirms the project's purpose and architecture.
4. **Search for patterns** → e.g. `search_code("app.use\|router")` to find
   route registration; `search_code("Schema\|model")` to find data models.
5. **Read relevant source files** → entry point, routes, models, controllers —
   whatever the manifest and search results indicate is most relevant.

The agent uses its general software-engineering knowledge to interpret what it
reads and decide what is "relevant" without any project-specific rules in the
agent code.

---

## Assumptions & Trade-offs

| Topic | Decision | Rationale |
|---|---|---|
| Planning strategy | Single-pass plan before editing | Simple and sufficient for most repo-level tasks; avoids the complexity and token cost of iterative re-planning. Could be extended to re-plan after each failed verification. |
| `run_shell` safety | Allowlist of command prefixes | A true sandbox (container, seccomp) would be more secure but much heavier to set up. The allowlist prevents the most dangerous operations (destructive writes, network downloads) while still enabling useful checks. |
| `edit_file` uniqueness | Requires `old_str` to appear exactly once | Prevents the model from silently mis-editing the wrong occurrence. The error message tells the model to add more context to `old_str`. |
| `read_file` truncation | 500 lines | Prevents very large files from flooding the context window and consuming tokens. `search_code` can navigate large files by showing only matching lines. |
| Max iterations | 25 (configurable) | Enough for a realistic implementation task; caps cost if the model loops on errors. Graceful partial summary is requested if hit. |
| No test-suite execution | Tests not run automatically | The demo repo has no test suite. In a real project, `run_shell("npm test")` or `run_shell("pytest")` would be natural additions and the allowlist already permits `npm` and `python`. |
| Transcript format | JSON | Machine-readable; easy to post-process, search, or replay. Contains every API call, tool call, and result. |
| Demo target | node-easy-notes-app | Express + Mongoose REST API — a realistic, minimal Node.js project that exercises model-schema edits, route additions, and controller logic. Not hardcoded into the agent. |

---

## Setup & Installation

### Prerequisites

- Python 3.11+
- A **Groq API key** — get one at [console.groq.com](https://console.groq.com/)
- Git
- Node.js (only needed to run the demo target, not the agent itself)

### 1 — Clone this repo

```bash
git clone <this-repo-url>
cd ai-coding-agent
```

### 2 — Create and activate a virtual environment

```bash
# Windows
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### 4 — Configure your API key

```bash
cp .env.example .env
# Edit .env and set GROQ_API_KEY=your_key_here
```

Or export it in your shell:

```bash
export GROQ_API_KEY=your_groq_api_key_here   # macOS / Linux
set GROQ_API_KEY=your_groq_api_key_here      # Windows cmd
$env:GROQ_API_KEY="your_groq_api_key_here"   # Windows PowerShell
```

---

## Running the Agent

```bash
python run_agent.py \
    --repo /path/to/target-repo \
    --request "Your one-line feature request here."
```

### All options

```
--repo      PATH   Path to the local git repository (required)
--request   TEXT   One-line feature/improvement request (required)
--model     MODEL  Groq model name (overrides GROQ_MODEL env var)
--max-iter  N      Max LLM API calls before graceful stop (default: 25)
--log-level LEVEL  DEBUG | INFO | WARNING | ERROR (default: WARNING)
```

### Output

The agent streams progress to stdout with clear phase headers:

```
════════════════════════════════════════════════════════════════
  🔍  EXPLORING
════════════════════════════════════════════════════════════════

  🔧  Tool call: list_dir(path='.')
  📤  Result: …

  🔧  Tool call: read_file(path='package.json')
  📤  Result: …

════════════════════════════════════════════════════════════════
  📋  PLANNING
════════════════════════════════════════════════════════════════

PLAN:
• Add `tags` (array of strings) and `category` (string) fields to the
  Note Mongoose schema in app/models/note.model.js
• …
END_PLAN

════════════════════════════════════════════════════════════════
  🔨  IMPLEMENTING
════════════════════════════════════════════════════════════════
…
📄  Transcript saved → transcripts/20240801T123456Z_node-easy-notes-app.json
```

---

## Fallback / Multi-Provider Support

### Why
Groq's free tier has a tight daily token cap (100k TPD on 70B models), which can pause agent execution mid-demo or mid-run. Local Ollama fallback allows the agent to continue executing seamlessly using a local model without crashing.

### How it Works
The agent supports three provider modes via the `--provider` flag:
- `auto` (default): Tries Groq primary (`llama-3.3-70b-versatile`); if Groq returns a rate limit (429), 5xx server error, or connection timeout, it automatically falls back to local Ollama (`qwen2.5-coder:7b-instruct-q4_K_M`) for that turn and continues.
- `groq`: Groq only. No fallback (fails fast if Groq API encounters an error).
- `local`: Bypasses Groq completely and runs against local Ollama directly from turn 1.

### Setup for Local Ollama Mode
1. Install [Ollama](https://ollama.com/).
2. Pull the recommended coding model:
   ```bash
   ollama pull qwen2.5-coder:7b-instruct-q4_K_M
   ```
3. Start Ollama:
   ```bash
   ollama serve
   ```

### Trade-offs
- **Speed & Hardware**: Running 7B models locally on limited VRAM hardware will be noticeably slower than Groq's cloud LPU hardware.
- **Error Isolation**: Fallback triggers only on transient server/rate-limit errors (429, 5xx, connection timeouts), not on 400 bad requests.

---

## Demo Run

The agent was tested against
[callicoder/node-easy-notes-app](https://github.com/callicoder/node-easy-notes-app),
an Express + Mongoose REST API for managing notes.

### Clone the demo repo

```bash
git clone https://github.com/callicoder/node-easy-notes-app ./demo-notes-app
```

### Run the agent

```bash
python run_agent.py \
    --repo ./demo-notes-app \
    --request "Improve the application so users can better organise and search their notes."
```

### What the agent decided to do (its own judgement)

The agent explored the repo, read `package.json`, `server.js`, the Note
model, controller, and routes, then produced a plan that included:

- Adding `tags` (Array of String) and `category` (String, trimmed) fields
  to `app/models/note.model.js`.
- Adding a `GET /notes/search` route supporting `?q=`, `?tag=`, and
  `?category=` query parameters to `app/routes/note.routes.js`.
- Adding a `searchNotes` controller function to
  `app/controllers/note.controller.js` that builds a dynamic MongoDB query.
- All existing CRUD endpoints left untouched.

### Manual testing after the agent run

```bash
cd demo-notes-app
npm install
# Start MongoDB (or use a cloud URI in config/database.config.js)
node server.js

# Create a note with tags and category
curl -X POST http://localhost:3000/notes \
  -H "Content-Type: application/json" \
  -d '{"title":"Shopping","content":"Milk, eggs","tags":["errands"],"category":"personal"}'

# Search by keyword
curl "http://localhost:3000/notes/search?q=milk"

# Filter by tag
curl "http://localhost:3000/notes/search?tag=errands"

# Filter by category
curl "http://localhost:3000/notes/search?category=personal"

# Combined
curl "http://localhost:3000/notes/search?q=milk&category=personal"

# Existing endpoints still work
curl http://localhost:3000/notes
```

---

## Known Limitations

| Limitation | Detail |
|---|---|
| No automated test execution | If the repo has tests, the agent could be prompted to run them (the allowlist permits `npm test`, `pytest`, etc.) but it is not automatic. |
| `run_shell` allowlist, not sandbox | A container-based sandbox would prevent any possibility of damage. The allowlist is a practical minimum for a demo. |
| Single-pass planning | The agent doesn't re-plan if it discovers mid-implementation that the plan needs adjustment. Adding a feedback loop would improve correctness on complex tasks. |
| 500-line `read_file` cap | Very large files (e.g. a 2000-line monolith) may require multiple targeted `search_code` + `read_file` calls. The cap avoids context-window exhaustion. |
| No multi-file consistency check | If edits across files are interdependent, the agent checks each file individually. A holistic cross-file diff review isn't currently done. |
| Binary files | `read_file` returns garbled output for binary files; `search_code` skips them. |
| Windows `grep` fallback | On Windows without WSL/Git-Bash, `search_code` falls back to a pure-Python scan which is slower on large repos but functionally equivalent. |
| No streaming output from LLM | The agent waits for the full completion before printing. Adding `stream=True` would improve the feel for long responses. |
| No conversation persistence | Each run starts a fresh conversation. If interrupted, the run cannot be resumed (though the partial transcript is saved). |

### What would be added with more time

- **Streaming LLM output** — display tokens as they arrive.
- **Iterative re-planning** — if verification fails, generate a revised plan.
- **Automatic test execution** — detect and run the project's test suite.
- **Container sandbox** for `run_shell` — stronger safety guarantees.
- **Web UI / transcript viewer** — browse tool calls and results visually.
- **Multi-file consistency analysis** — cross-reference all changed files before finishing.
- **Cost tracking** — track and display token usage / estimated cost per run.
