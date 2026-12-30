# Lacuna Architecture

## Purpose

Lacuna is a modular Groq-backed terminal agent harness. It preserves the original
local tools, MCP integration, SQLite task history, checkpoints and memory, while
adding explicit planning, capability matching, gap detection, invention,
experiment isolation, validation, approval, strategies, experiences and lifecycle
controls.

## Data flow

```text
User objective
  -> objective analysis (goals, constraints, inputs, outputs, success criteria)
  -> configured Groq proposes a semantic operation DAG
  -> deterministic plan validation (evidence, coverage, contracts, dependencies)
  -> matching enabled tools, active capabilities, and reusable strategies
  -> gap reasoning (reuse, composition, missing workflow, unavailable, or missing tool)
  -> execute, clarify, block safely, or plan a minimal invention
  -> isolated experiment and independent contract validation
  -> persistent approval request (only after a passing report)
  -> explicit human approval and separate explicit registry activation
  -> optional /resume of the original objective after activation
  -> tool execution
  -> monitoring and experience recording
```

## Major components

- `runtime/agent.py`: Groq tool-call loop and task lifecycle.
- `runtime/understanding.py`: preserves the request and separates execute,
  discover, invent and improve intents.
- `runtime/orchestrator.py`: routes explicit discovery and invention requests.
- `planning/`: objective analysis, semantic DAG proposal, deterministic plan
  validation, capability mapping, gap reasoning, invention-worth estimates,
  persisted plans and traces.
- `capabilities/`: capability metadata, discovery, matching and gap classification.
- `invention/`: validated specifications, generated artifacts and explicit
  activation of approved tools.
- `experimentation/`: Docker/Podman-only fail-closed sandbox.
- `validation/`: requirements and independent pass/fail assessment.
- `approval/`: queue and explicit human decisions.
- `strategies/`: reusable strategy data and outcome evaluation.
- `experience/`: in-memory retrieval plus SQLite persistence.
- `evolution/`: version transitions, comparison and rollback.
- `observability/`: structured events, trace IDs and counters.
- `tools/`: existing unified registry and policy-aware executor.
- `tasks/` and `storage/`: task, checkpoint, plan and execution persistence.
- `memory/`: bounded Markdown factual memory.

## Trust boundaries

The Groq response is untrusted, as are tool arguments and generated code.
JSON Schema validates tool arguments. Existing workspace tools cannot escape the
configured workspace. Generated code runs only in Docker/Podman with network
disabled and resource limits. If a runtime, dependency, or independent test oracle
is unavailable, validation fails closed and the invention is not approvable.
Approved inventions still require an explicit activation command; activated code
continues to execute in the container with only declared workspace files mounted.

## V9 semantic planning and capability verification

Every ordinary objective is analyzed before the Groq tool loop. Lacuna reuses the
runtime's configured async provider and model; it does not create a second LLM
client. `semantic_decomposer.py` proposes typed operations with stable local IDs,
contracts, source evidence, deterministic-execution requirements, validation
requirements, and dependencies. Malformed or incomplete responses receive a
bounded number of repair attempts. Provider/model identity, prompt version and
hash, response hash, objective hash, attempts, and validation outcome are stored
as decomposition provenance.

The independent `plan_validator.py` checks operation identity and completeness,
supported types, evidence grounding, requested-outcome/input/output/constraint
coverage, JSON Schema validity, dependency references, dependency-first ordering,
cycles, and compatible contract edges. It reports diagnostics rather than
fabricating operations or contracts. Invalid plans stop before capability
mapping and invention planning. Valid parallel branches remain parallel.

### V9.1 explicit input and data-flow contracts

Semantic responses declare `task_inputs` separately from operation outputs.
Each task input has a stable ID, type, required status, constraints, evidence,
and an origin (`external` or `workspace_resource`). An external file-path input
is an abstract workflow parameter and may name a file that does not exist yet.
Workspace existence and permissions are execution-time checks; a resolved
workspace resource is recorded separately rather than inferred from the word
"file".

Every required operation input property has one explicit binding. A
`task_input` binding names a declared task input; an `operation_output`
binding names both an upstream operation ID and an exact output property.
Dependencies remain ordering edges, so a data binding from an operation also
requires a matching dependency edge. The validator rejects undeclared inputs,
unknown outputs, incompatible JSON types, missing edges, and unbound required
fields. It never infers bindings from matching names.

The versioned response and persisted planning schema are version 2. Retry
provenance records each response hash, validation outcome, and diagnostics.
Legacy plans receive safe in-memory defaults and their stored JSON is not
rewritten.

Capability mapping distinguishes a proposed execution mode from verified
executable coverage. Model reasoning may interpret requirements, but it does not
count as executable coverage for structured parsing, file manipulation,
transformations, validation, or deterministic calculations. Those require
evidence from registered tools, active capabilities, or valid compositions.
Composition is considered before invention. Only genuinely uncovered,
actionable operations reach the existing invention-worth analysis.

For compatibility, the synchronous planner API retains an explicitly identified
conservative regex fallback only for simple single file-action objectives. It
does not fall back for compound workflows, structured parsing, date/time work, or
deterministic computation; those requests block before capability mapping. The
production runtime uses the async semantic planner for execution objectives.
Explicit discovery, invention, and improvement requests receive `not_applicable`
decomposition metadata and continue through their existing intent-specific
routes, rather than being blocked on an irrelevant execution graph. Existing
stored plans remain readable: new fields have safe defaults at deserialization,
and existing SQLite records are not rewritten.

The V8.2 lifecycle remains unchanged after planning. Each new gap receives
separately generated and validated specification and categorized tests, an
independently compiled trusted oracle, and only then generated implementation
code. Specifications and oracle versions retain hashes and provenance. Candidate
and combined integration validation remain Docker/Podman-isolated and fail
closed; a passing validation creates a pending human review request, never
approval or activation. Human `/approve` and `/activate` remain separate actions.

The gap reasoner distinguishes an already-covered operation, composition of
multiple capabilities and bounded reasoning, an existing strategy for a missing
workflow, an unavailable registered capability, and a genuinely missing tool.
Composition is checked before invention planning. Only uncovered, clear,
worthwhile operations may create invention proposals. V8 groups all such proposals
for one objective into a stable, dependency-ordered batch. V8.2 separately generates
the tool specification and categorized cases, validates schema/coverage/dependency
consistency, and compiles a trusted oracle from those cases without implementation
access. Specifications and oracle source are stored as immutable versions with
content hashes and provenance. Only then does implementation generation run.
Candidate validation uses the persisted oracle and Docker/Podman isolation;
integration validation combines the per-candidate oracles against the combined
candidate sources. Each report is bound to the exact artifact hashes. A trusted
integration oracle must pass before any candidate enters human review. Batches fail
closed when designs, oracles, or integration validation are missing or inconsistent.

Human review remains per invention version: a human must separately run
`/approve ID` and `/activate ID`. Activation verifies the candidate's passing
individual and integration reports, their source hashes, explicit approval, and
active invention dependencies before changing the registry. Independent candidates
can survive another candidate's failure; downstream candidates remain blocked.
`/resume TASK_ID` waits for pending decisions, re-plans after rejection or failure,
and only continues once required versions are active and registered.

The additive `autonomous_plans`, `execution_traces`, `invention_batches`,
`invention_proposals`, `invention_dependencies`, and
`invention_integration_reports` SQLite tables persist planning, per-candidate
status and attempts, dependency edges, exact integration evidence, and execution
traces. `/plans [TASK_ID]`, `/traces TASK_ID`, and `/batches [TASK_ID]` inspect
these records. Stable IDs and bounded persisted attempts support restart recovery
without duplicating completed candidates. Objective analysis remains deterministic
and requests clarification for vague references. Semantic decomposition proposes
a graph but cannot decide capability availability, invention approval, or
execution success; deterministic validation and the existing lifecycle controls
retain those boundaries.

## Persistence

SQLite initialization uses additive `CREATE TABLE IF NOT EXISTS` statements.
Existing task and checkpoint records are preserved. The database stores plans,
capabilities, capability versions, inventions, versioned specification designs and
trusted oracles, reports, approvals, strategies, experiences and observations.

## Security limitation

Container support is host-dependent and fails closed if Docker or Podman is not
installed and usable. Normal Python subprocess execution is never used for
untrusted invention code. Container isolation is not a claim of universal
protection against runtime or kernel vulnerabilities.
