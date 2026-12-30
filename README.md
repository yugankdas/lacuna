# Lacuna

A modular Python agent harness with a Groq-backed runtime, a unified tool registry,
local workspace tools, MCP integration, SQLite task history, and checkpoint-based
recovery.

## Development status

Lacuna is still under active development and is not bug-free. Bugs remain to be
fixed; recent fixes do not mean all known or undiscovered issues are resolved.
Verify important behavior before relying on it, and report bugs with steps to
reproduce them.

## Requirements

- Python 3.12+
- `uv` (recommended) or `pip`
- A Groq API key

## Setup

```bash
uv sync
cp .env.example .env
```

Add your key to `.env`:

```dotenv
GROQ_API_KEY=your_key_here
```

Start Lacuna:

```bash
uv run lacuna
```

Or:

```bash
uv run python -m agent_harness.main
```

## Commands

- `/help` — show terminal commands.
- `/multiline` — enter a multiline prompt; finish with `/send` or cancel with `/cancel`.
- `/status` — show model and registered capability counts.
- `/tools`, `/capabilities`, `/strategies` — inspect registries.
- `/tasks`, `/resume [TASK_ID]` — inspect and resume persisted tasks. A task
  awaiting invention review resumes only after explicit approval and activation.
- `/plan`, `/plans [TASK_ID]`, `/traces TASK_ID` — inspect autonomous plans,
  operation-level capability composition, bounded reasoning steps, dependency
  ordering, and execution traces.
- `/experiences`, `/inventions`, `/approvals` — inspect learning and invention state.
- `/approve ID`, `/reject ID` — make a human approval decision.
- `/activate ID`, `/deactivate ID` — explicitly activate or deactivate an approved invention.
- `/disable TOOL`, `/rollback` — lifecycle operations.
- `/quit` or `Ctrl+C` — exit.

## Project layout

- `runtime/` — LLM interaction and agent loop.
- `planning/` — objective analysis, model-assisted semantic DAG decomposition,
  deterministic plan validation, capability mapping, composition-first gap
  reasoning, and minimal invention proposals.
- `invention/`, `experimentation/`, `validation/`, `approval/` — autonomous
  specification design, independent oracle construction, proposed-tool generation,
  isolated validation, persistent human approval and explicit activation.
- `tools/` — tool models, registry, execution, local tools and MCP.
- `tasks/` — task lifecycle and checkpoint recovery.
- `storage/` — SQLite connection and schema.
- `memory/` — Markdown memory.
- `main.py` — startup and terminal interface.

## Web workspace

The UI connects to the local FastAPI runtime and SQLite database. At startup,
the API registers local tools, loads explicitly activated inventions, and
connects the configured MCP servers just like the CLI. If an MCP server is
unavailable, the API reports a startup warning and keeps local tools available.
Set up both dependency sets once:

```bash
uv sync --extra web
npm --prefix web install
```

Then start the API and UI together from one terminal:

```bash
npm --prefix web run dev:all
```

Open the UI address printed by the launcher. It picks available local ports,
starts both services, and stops both services with Ctrl+C. Configure
`GROQ_API_KEY` in the project `.env` file or use the key icon in the UI header
to configure it there. The UI stores the key in the project `.env` with
owner-only permissions; it is not returned to the browser. Assistant replies
render Markdown, and unrequested raw JSON is presented as readable text. The
Vite server proxies `/api` requests to the local API. Tool output sent back to
the model is capped at 8,000 source characters, plus a short truncation notice,
to avoid oversized requests; fetch
results are capped at the same size, and the assistant is instructed to disclose
when that limits the completeness of its answer.

To serve the production UI from FastAPI, build the frontend:

```bash
npm --prefix web run build
```

Approving an invention and activating it are independent actions. Activation
continues to require matching validation evidence and the existing sandbox
availability checks. The API documentation is served at `/docs`.

## Important limitations

- Tool execution timeouts stop waiting for a synchronous worker thread; they do not
  forcibly terminate that thread.
- Checkpoint recovery is at-least-once, not exactly-once. A tool side effect may be
  repeated if the process crashes after the tool runs but before its result is
  checkpointed.
- Generated tools are never executed in Lacuna's Python process. Validation and
  activated-tool calls require Docker or Podman, use a network-disabled container,
  and fail closed when no runtime or required dependency is available. Approval
  and activation are separate commands; activation is never implicit.
- Ordinary objectives pass through V9 semantic planning and V8.2 specification
  design before the tool loop. The configured Groq provider proposes an operation
  graph; a separate deterministic validator checks evidence, requested-outcome
  coverage, contracts, and dependencies before capability mapping or invention.
  For each genuine new gap, separate components generate and validate the tool
  contract and categorized test cases, compile a trusted oracle without
  implementation access, then generate implementation code. Specification and
  oracle versions are persisted with content hashes and provenance.
  Vague objectives request clarification; genuine, worthwhile gaps may enter the
  existing invention pipeline but still require human approval and explicit
  activation before `/resume` continues the original task.
- Startup prints the resolved project root, imported package path, SQLite database
  path, and applied schema migration. Planning resolves explicit and
  file-type-only inputs inside the workspace; missing inputs and multiple
  candidates pause for clarification before invention planning. The semantic
  planner records provider and prompt provenance, and preserves valid parallel
  branches in a validated dependency graph. A synchronous compatibility API
  retains only a clearly labeled conservative fallback for simple, single-action
  file requests; complex requests block rather than sending regex plans to
  capability mapping. Legacy persisted plans load with safe additive defaults.
- Sandbox validation includes deterministic trusted checks for PNG-to-grayscale
  tools. The grayscale verifier currently supports non-interlaced 8-bit grayscale,
  RGB and RGBA PNGs; other valid PNG variants fail closed. Autonomous tool proposals
  require valid JSON schemas and normal, boundary, malformed, and adversarial cases
  before implementation generation; they still require sandbox validation,
  integration validation, human approval, and explicit activation.
- MCP server commands use `uvx` and must be available in your environment.
