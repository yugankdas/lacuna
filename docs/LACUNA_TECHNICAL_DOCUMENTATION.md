# Lacuna Technical Documentation

## Table of contents

1. Project evolution
2. Codebase walkthrough
3. Major changes
4. Algorithms
5. End-to-end flows
6. Database
7. Security
8. Testing
9. Understanding and Extending Lacuna
10. Architecture decisions
11. Known limitations

## 1. Project evolution

The original implementation already provided a Groq runtime, in-memory tool
registry, workspace tools, MCP support, SQLite tasks and checkpoint recovery.
The main architectural addition was to turn the runtime from a direct tool loop
into a persistent control system for planning and capability evolution.

Preserved features include `/resume`, Groq tool calling, local file tools, MCP
connections, task statuses and Markdown memory. SQLite tables are additive,
so the original task and execution schema remains intact.

## 2. Codebase walkthrough

### `runtime/`

- `agent.py` starts tasks, loads checkpoints, calls Groq, validates tool calls,
  executes tools and records completion or failure.
- `orchestrator.py` produces a plan, detects gaps and records an experience.
- `messages.py` creates the system and user messages.

Web tasks stream progress and can be stopped through their task-specific cancel
endpoint; cancellation is persisted so a stopped run does not leave a task stuck
as running. Groq calls are queued on the runtime event loop, share provider
reset cooldowns, and use bounded retries for transient rate limits and
connection/server failures. Rate-limit and reset headers are honored; reset
windows up to five minutes are waited out, while daily or billing quota
exhaustion fails fast. The SDK's internal retries are disabled so there is one
coordinated retry policy. The server retains up to 100 completed
task streams in memory; active and subscribed runs are preserved, and older
streams fall back to persisted task traces.

### `planning/`

`TaskPlan` contains ordered `PlanStep` records. Steps have IDs, dependency IDs,
status, attempt counts and failure text. `PlanningService` changes step state.
`engine.py` coordinates objective analysis, semantic decomposition, independent
deterministic validation, capability mapping, gap reasoning, and minimal
invention planning before ordinary execution. The runtime awaits this async path
using its existing configured Groq client/model. Plans and structured analysis
are saved with task IDs; execution events are appended to a separate trace.

### `capabilities/`

`models.py` defines capability identity and lifecycle state. `registry.py`
searches and activates/disables capabilities. `matcher.py` extracts concrete
requirement keywords and searches capabilities, enabled tools, and persisted
inventions that are awaiting activation; pending inventions are recognized as
unavailable rather than proposed again. The V9 mapper also checks active
reusable strategies and their required capabilities.
`gap_detector.py` only reports a gap when no evidence-backed match exists.

### `invention/`

`runtime/understanding.py` separates execution, discovery, invention and
improvement intent while preserving the original request. Explicit invention
requests produce a validated `ToolSpecification`; missing contract fields are
returned for clarification rather than guessed. Schema descriptions are checked
recursively through nested properties and array items. `tool_generator.py`
generates source and supplementary tests, then checks Python syntax, the `run`
contract and restricted imports before the source may enter the sandbox. If
Groq rate-limits semantic planning, Lacuna uses its validated regex fallback only
for one explicitly safe, simple file action; complex requests remain blocked
rather than executing an incomplete plan.

### `experimentation/`

`sandbox.py` uses Docker or Podman only. Tests and approved-tool calls run with
network disabled, a read-only container filesystem, a temporary workspace mount,
CPU/memory/process limits, bounded output and a timeout. No host environment
variables are passed into the container. Generated code runs without network
access. The sandbox provisions only the pinned Pillow dependency for PNG
verification in a dedicated image before running code; unsupported dependencies
and unavailable container runtimes fail closed and cannot validate. Read and
write path arguments are resolved before execution; collisions, including
filesystem aliases, are rejected so declared inputs cannot be replaced by
outputs.
The host-owned `vcard_normalizer` profile independently checks canonical vCard
3.0 output, malformed and incomplete boundaries, required fields, ASCII-only
phone digits, structured errors, and the 1 MiB/100,000-card limits. It uses
only the standard library.

### `validation/`

`validator.py` combines static findings and sandbox evidence into a pass/fail
assessment. A container pass with no static findings is passed; failures remain
rejected. This is independent of the approval decision.

### `approval/`

Approval queue entries and decisions are read from SQLite. Submission requires a
passing report for the exact persisted invention version. `/approve` and
`/reject` require explicit human commands; approval does not activate or register
code. The web review API and interface expose both decisions. `/activate` is a
separate command and every invocation remains sandboxed.

### `strategies/`

Strategy records separate reusable problem-solving steps from tool
implementations. Evaluators compare success rates and then latency when success
rates tie.

### `experience/`

Experiences remain in memory for immediate retrieval and are also persisted in
SQLite. Retrieval ranks overlap with objective words. Consolidation limits the
in-memory experience count.

### `evolution/`

Lifecycle transitions are explicit. `improvement.py` compares success rate before
latency. `rollback.py` restores only an explicitly retained previous record.

### `observability/`

Structured events include timestamps and event names. Trace IDs and counters
support operational correlation without collecting secrets.

## 3. Major changes

The original tool registry remains the execution surface; lifecycle modules add
metadata and control around it. The original checkpoint format is unchanged.
SQLite initialization remains additive: old databases gain new tables without
deleting tasks, checkpoints or executions.

## 4. Algorithms

### Semantic planning and validation

Input: objective text and `ObjectiveAnalysis`. The existing configured provider
proposes a complete operation DAG; strict JSON parsing and explicit schema
validation reject malformed structures, with bounded repair attempts. Each
operation carries typed execution semantics, input/output contracts, evidence,
dependencies, and validation requirements. Provenance records provider/model,
prompt and objective hashes, response hash, attempt count, and validation
outcome.

`plan_validator.py` independently rejects missing or unsupported fields,
unanchored evidence, uncovered requested outcomes/inputs/outputs/constraints,
invalid schemas, incompatible dependency contracts, unknown dependencies,
self-dependencies, cycles, and non-topological ordering. It preserves parallel
branches and produces useful validation diagnostics. A failed validation is a
hard gate before capability mapping or invention; the validator never fills in
missing model output. Legacy persisted plans receive safe in-memory defaults
when loaded, without rewriting historical records.

Planning response schema version 2 separates declared task inputs from
operation-produced outputs. A task input records an ID, description, data type,
required status, constraints, source evidence, and origin. `external` file
paths may refer to files that do not yet exist; workspace availability and
permissions are checked at execution time. Existing workspace resources remain
explicitly distinguishable from abstract task inputs.

Every required operation input has exactly one field-level binding. Bindings
identify either a declared task input or an exact property from an upstream
operation output. Operation dependencies remain explicit ordering edges, and
an output binding must reference a dependency. The validator rejects missing
or undeclared sources, nonexistent output properties, incompatible JSON types,
missing dependency edges, and unbound required properties without guessing
field mappings. Per-attempt response hashes and validation diagnostics are
included in decomposition provenance. Persisted plans use schema version 2;
legacy records load with safe defaults and are not rewritten.

The synchronous compatibility function allows a labeled conservative regex
fallback for a simple single file action only. Compound, structured-parsing,
date/time, and deterministic-computation requests cannot use that fallback and
are blocked if semantic planning is unavailable. The production runtime calls
the async semantic planner for execution objectives. Explicit discovery,
invention, and improvement intents use a `not_applicable` plan record and retain
their intent-specific routes without requiring an execution graph. No separate
LLM client is introduced.

### Capability matching

Input: objective and validated typed operations. Processing: inspect enabled
tools, active capabilities, and active strategies with available prerequisites
for each operation. Each mapping distinguishes proposed execution mode from
verified executable coverage and records concrete evidence. Model reasoning
alone does not satisfy deterministic computation, structured parsing, file
manipulation, data transformation, or validation. Gap reasoning checks
composition first, then classifies existing reuse, multi-capability
composition, a strategy-backed workflow, unavailable capabilities, and genuine
missing tools. Only a clear, worthwhile uncovered operation can yield an
invention proposal; matching an existing or disabled name prevents duplicate
proposals.

### Invention

Input: the full original request and explicit invention intent. Processing:
extract a validated specification; persist it; generate and statically inspect
source; execute trusted contract tests and generated tests in a container; persist
the report; submit only a passing version for human review. Output: a persistent
invention and report. Validation failures or unavailable isolation do not enter
the approval queue.

### Pseudocode

```text
planning = analyze_decompose_map_and_reason(original_user_message)
if semantic_decomposition:
    proposed_dag = configured_provider.propose(original_user_message, planning.analysis)
    validation = deterministic_plan_validator(proposed_dag, planning.analysis)
    if not validation.passed:
        persist_blocked_plan(validation.diagnostics)
        stop_before_capability_mapping_or_invention()
    planning = map_and_reason(validated_dag)
persist(planning, trace_event="planning_completed")
if planning.needs_clarification:
    ask_for_clarification()
elif planning.has_unavailable_capability:
    stop_without_bypassing_permissions()
elif planning.has_worthwhile_genuine_gap and request.intent == "execute":
    specification = extract_contract(planning.invention_candidate)
    if specification_is_incomplete:
        ask_for_clarification()
    else:
        invention = existing_invention_pipeline(specification)
        if invention.validation_passed:
            submit_for_human_approval(invention)
            wait_for_explicit_approval_and_activation()
elif request.intent == "invent":
    if request.missing_fields:
        ask_for_only_those_fields()
    else:
        invention = generate_and_persist(request.specification)
        report = validate_in_container(invention)
        if report.passed:
            submit_for_human_approval(invention)
elif request.intent == "discover":
    show_available_tools()
elif request.intent == "execute":
    execute_with_existing_registered_tools(planning)
elif request.intent == "improve":
    report_unsupported_versioned_improvement()
activate_only_after_explicit_approval_and_command()
resume_original_task_only_after_active_registry_check()
persist_execution_trace_and_experience()
```

## 5. End-to-end flows

### Ordinary task

An objective creates a task and plan. Existing tools are shown to the Groq loop.
The LLM may call tools. Tool results are checkpointed and an experience is
recorded on the final response.

### Autonomous capability planning

Each ordinary task persists an `autonomous_plans` record and `planning_completed`
trace before execution. Existing capabilities are reused; multiple tools can be
composed in dependency order. A strategy-backed gap is not treated as a missing
tool. For a new gap, V8.2 separately generates the structured contract and test
vectors, validates JSON schemas, category coverage, expected-output consistency and
dependency compatibility, then compiles a trusted test oracle without implementation
access. Specification and oracle records are versioned with content hashes and
provenance before implementation generation begins. Incomplete or contradictory
designs stop before code generation. The workflow validates the exact artifact and
oracle in the fail-closed sandbox and submits only a passing report for human review.

The task enters `awaiting_approval` while the proposal is pending. Approval and
activation remain separate human commands. `/resume TASK_ID` checks the stored
invention state and the active runtime registry; rejected, pending, and approved
but inactive versions cannot continue the objective.

### Tool invention

`invent_tool()` persists the specification, generates source and supplementary
tests, runs static checks and starts an isolated container if available. Autonomous
batch inventions pass their separately persisted trusted oracle as the sandbox
contract test; the implementation generator can produce supplementary tests but
cannot replace that oracle. Only a passed report for the exact version enters the
persistent approval queue.

### Failure

Missing container runtime, missing dependency, absent independent test oracle,
static findings, timeout or test failure leave the invention blocked or failed
and never active.

Semantic decomposition parse, schema, evidence, coverage, or graph validation
failures are recorded as blocked planning results. They do not enter capability
mapping, invention planning, or the execution loop. The synchronous compatibility
API may use only the narrow conservative fallback described above.

### Approval

The human uses `/approve ID` or `/reject ID`. The decision is appended to
`approval_decisions`. Approval does not activate the code. `/activate ID` checks
the current passing report and approval record, then registers a wrapper that
executes the artifact in the isolated container. `/deactivate ID` removes the
tool from execution while preserving its historical record. Previously active
tools are restored from SQLite at startup.

### Recovery

Running, failed, and approval-waiting tasks are listed through `/resume`.
`/resume ID` loads the latest checkpoint and resumes with the original
description only after the invention approval gate, if present. Existing
checkpoint behavior remains at-least-once.

### Rollback

`rollback.py` only restores an explicitly supplied previous record. The new
implementation is never copied over retained data by default.

## 6. Database

Core tables:

- `tasks`: task IDs, status and timestamps.
- `executions`: tool calls and duration/results.
- `task_checkpoints`: complete message state JSON.
- `plans`: objective, state and JSON step records.
- `autonomous_plans`: structured goals, mappings, gap decisions, invention plan,
  dependency graph, decomposition provenance, and lifecycle status for each
  planned execution objective.
- `execution_traces`: ordered planning, approval, tool-execution, and recovery
  events linked to task and plan IDs.
- `capabilities`: formal capability metadata.
- `capability_versions`: retained implementation versions.
- `inventions`: proposed implementation artifacts and state.
- `specification_designs` and `trusted_oracles`: immutable autonomous contract and
  trusted-test versions, hashes, provenance and design validation results.
- `validation_reports`: requirements, tests, security and assessment.
- `approval_decisions`: audit decisions.
- `strategies`: reusable strategy data.
- `experiences`: objective, classification and JSON evidence.
- `observations`: structured operational events.

Relationships use task foreign keys for executions/checkpoints. Invention foreign
keys tie reports and approval decisions to inventions. Foreign keys are enabled
for each SQLite connection.

```text
tasks 1--* task_checkpoints
tasks 1--* executions
tasks 1--* plans
inventions 1--* validation_reports
inventions 1--* approval_decisions
capability_versions (capability_id, version)
```

## 7. Security

Controls and limitations:

- JSON Schema arguments protect tool boundaries, not implementation internals.
- Workspace path checks prevent file functions escaping `WORKSPACE`.
- MCP and tools run under existing timeout/execution policy logic.
- Container execution is network disabled and memory/CPU constrained.
- Environment variables are not passed to container subprocesses.
- Static checks reject high-risk imports and dynamic execution patterns, but are
  not a substitute for sandbox isolation or full code analysis.
- Human approval and a separate activation command are required.
- Built-in deterministic trusted profiles include PNG grayscale conversion and
  bounded vCard normalization. Autonomous proposals also use a host-owned oracle
  compiler over the specification designer's normal, boundary, malformed, and
  adversarial cases. A valid oracle checks the designed cases but cannot establish
  that the designed contract itself captures the user's intent.
- Structured generation may produce technically valid but semantically incorrect
  contracts or expected values. Dependency installation remains limited to the
  sandbox's pinned dependency allowlist; unsupported dependencies are rejected.

Residual risks include container-daemon compromise, mounted filesystem behavior,
host resource exhaustion, Docker image supply-chain trust and container escape.

## 8. Testing

Run:

```bash
uv run pytest -q
```

Tests cover registry lifecycle, workspace traversal, planning, capability
matching, request intent, full invention routing, persisted validation and
approval, explicit activation/deactivation, sandbox fail-closed behavior, static
checks and Groq tool-call recovery. Run the command above for current results.

No live Groq or live MCP test is required for ordinary unit tests.

## 9. Understanding and Extending Lacuna

### Add a built-in tool

Add or extend a `Tool` in `tools/local_tools.py` or another registration module.
Then update tests and the JSON Schema. Execution reaches `tools/executor.py`.

### Add an LLM provider

Introduce a provider interface and route `runtime/agent.py` through it. Keep
provider-specific imports out of planning and tool modules.

### Add a database model

Add an additive table to `storage/database.py`, a repository operation and tests.
Never overwrite existing tables or records.

### Add validation

Extend `validation/requirements.py` and `validator.py`. Treat independent
container evidence and static findings as separate inputs.

### Add a strategy

Create a `Strategy` and register it in `strategies/registry.py`. Evaluate actual
outcomes with `strategies/evaluator.py`.

## 10. Architecture decisions

- Python is retained for the existing codebase and ecosystem.
- Groq remains the initial provider.
- SQLite is used to preserve history and simplify terminal deployment.
- MCP remains an optional extension mechanism.
- Tools and strategies are separate because tool implementation is an operation
  while strategy is a reusable plan of operations.
- Container isolation is optional and fail-closed because subprocess execution
  does not provide a security boundary.
- Human approval is mandatory before activation.
- Versions and reports remain historical rather than replacing known-good records.

## 11. Known limitations

- Tool improvement currently reports an explicit unsupported lifecycle operation;
  it does not mutate or replace existing capabilities.
- Plan persistence is implemented, but plan state is not deeply integrated into
  every agent-turn checkpoint.
- Strategy and capability lifecycle logic are modular APIs rather than an
  automatic end-to-end scheduler.
- Container sandbox availability depends on Docker/Podman and host permissions.
- Experience persistence is currently simpler than an embedding-backed retrieval
  system.
- Inventions without a deterministic independent test oracle cannot be approved.
- Live MCP and Groq behavior require external credentials and services.
