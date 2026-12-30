"""Persistence operations for tasks, checkpoints and tool executions."""
import hashlib
import json
import uuid
from datetime import datetime, timezone

from agent_harness.storage.database import TASK_STATUSES, get_connection
from agent_harness.tools.models import ToolResult

def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _autonomous_plan_defaults(plan_data: dict) -> dict:
    """Supply additive planning defaults without rewriting historical JSON."""
    plan_data.setdefault("planning_schema_version", 1)
    plan_data.setdefault("decomposition_method", "legacy_regex")
    plan_data.setdefault("decomposition_status", "fallback")
    plan_data.setdefault("validation_status", "not_run")
    plan_data.setdefault("planning_errors", [])
    plan_data.setdefault("decomposition_provenance", None)
    analysis = plan_data.setdefault("analysis", {})
    analysis.setdefault("task_inputs", [])
    for subtask in plan_data.get("subtasks", []):
        operation_type = subtask.get(
            "operation_type",
            "model_reasoning"
            if subtask.get("reasoning_operations") and not subtask.get("requirements")
            else "tool_execution",
        )
        subtask.setdefault("operation_type", operation_type)
        subtask.setdefault(
            "input_contract",
            {"description": "", "schema": {}, "source_operation_ids": []},
        )
        subtask.setdefault(
            "output_contract",
            {
                "description": "",
                "schema": {},
                "source_operation_ids": [],
                "input_bindings": [],
            },
        )
        subtask["input_contract"].setdefault("input_bindings", [])
        subtask["output_contract"].setdefault("input_bindings", [])
        subtask.setdefault("requires_deterministic_execution", False)
        subtask.setdefault("validation_requirements", [])
        subtask.setdefault("source_evidence", [])
    for mapping in plan_data.get("mappings", []):
        mapping.setdefault("proposed_execution_mode", mapping.get("execution_mode", "tool"))
        mapping.setdefault(
            "verified_executable_coverage",
            bool(mapping.get("selected"))
            and mapping.get("status") in {"available", "stale_metadata"},
        )
        mapping.setdefault("requires_deterministic_execution", False)
        mapping.setdefault(
            "operation_type",
            "model_reasoning"
            if mapping.get("execution_mode") == "model_reasoning"
            else None,
        )
    return plan_data


def insert_task(description: str) -> str:
    task_id = str(uuid.uuid4())
    now = _now()
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO tasks
               (task_id, description, status, created_at, updated_at)
               VALUES (?, ?, 'running', ?, ?)""",
            (task_id, description, now, now),
        )
    return task_id

def set_task_status(task_id: str, status: str) -> None:
    if status not in TASK_STATUSES:
        raise ValueError(f"Invalid task status: {status}")
    with get_connection() as connection:
        cursor = connection.execute(
            "UPDATE tasks SET status = ?, updated_at = ? WHERE task_id = ?",
            (status, _now(), task_id),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown task: {task_id}")

def insert_checkpoint(task_id: str, messages: list[dict]) -> str:
    checkpoint_id = str(uuid.uuid4())
    state = json.dumps(messages, ensure_ascii=False)
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO task_checkpoints
               (checkpoint_id, task_id, state, created_at)
               VALUES (?, ?, ?, ?)""",
            (checkpoint_id, task_id, state, _now()),
        )
    return checkpoint_id

def fetch_latest_checkpoint(task_id: str) -> list[dict] | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT state FROM task_checkpoints
               WHERE task_id = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (task_id,),
        ).fetchone()
    return json.loads(row[0]) if row else None

def fetch_recoverable_tasks() -> list[tuple]:
    with get_connection() as connection:
        return connection.execute(
            """SELECT task_id, description, status, updated_at
               FROM tasks WHERE status IN ('running', 'failed', 'awaiting_approval')
               ORDER BY updated_at DESC"""
        ).fetchall()

def fetch_task_description(task_id: str) -> str | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT description FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
    return row[0] if row else None


def fetch_task_status(task_id: str) -> str | None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT status FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
    return row[0] if row else None


def fetch_task_record(task_id: str) -> dict | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT task_id, description, status, created_at, updated_at
               FROM tasks WHERE task_id = ?""",
            (task_id,),
        ).fetchone()
    if row is None:
        return None
    return dict(
        zip(("task_id", "description", "status", "created_at", "updated_at"), row)
    )


def list_tasks(limit: int = 25) -> list[dict]:
    if limit < 1 or limit > 100:
        raise ValueError("Task list limit must be between 1 and 100.")
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT task_id, description, status, created_at, updated_at
               FROM tasks ORDER BY created_at DESC, rowid DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    return [
        dict(
            zip(
                ("task_id", "description", "status", "created_at", "updated_at"),
                row,
            )
        )
        for row in rows
    ]


def insert_autonomous_plan(plan) -> None:
    now = _now()
    plan_data = plan.to_dict()
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO autonomous_plans
               (plan_id, task_id, objective, decision, status, plan_json,
                created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                plan.plan_id,
                plan.task_id,
                plan.objective,
                plan.decision,
                plan.status,
                json.dumps(plan_data, ensure_ascii=False),
                now,
                now,
            ),
        )
        batch_id = plan_data.get("invention_batch_id")
        proposals = plan_data.get("invention_plans", [])
        if batch_id and proposals:
            connection.execute(
                """INSERT OR IGNORE INTO invention_batches
                   (batch_id, task_id, plan_id, objective, status,
                    integration_status, integration_result, created_at, updated_at)
                   VALUES (?, ?, ?, ?, 'planned', NULL, NULL, ?, ?)""",
                (batch_id, plan.task_id, plan.plan_id, plan.objective, now, now),
            )
            for proposal in proposals:
                connection.execute(
                    """INSERT OR IGNORE INTO invention_proposals
                       (proposal_id, batch_id, requirement, tool_name, invention_id,
                        version, status, specification, validation_result,
                        artifact_sha256, error, attempts, created_at, updated_at)
                       VALUES (?, ?, ?, ?, ?, NULL, 'planned', NULL, NULL,
                               NULL, NULL, 0, ?, ?)""",
                    (
                        proposal["proposal_id"], batch_id, proposal["requirement"],
                        proposal["tool_name"], proposal["invention_id"], now, now,
                    ),
                )
                for position, dependency in enumerate(proposal.get("dependency_refs", [])):
                    connection.execute(
                        """INSERT OR IGNORE INTO invention_dependencies
                           (proposal_id, dependency_kind, dependency_ref, position)
                           VALUES (?, ?, ?, ?)""",
                        (
                            proposal["proposal_id"], dependency["kind"],
                            dependency["id"], position,
                        ),
                    )


def fetch_invention_batch(batch_id: str) -> dict | None:
    with get_connection() as connection:
        batch = connection.execute(
            """SELECT batch_id, task_id, plan_id, objective, status,
                      integration_status, integration_result, created_at, updated_at
               FROM invention_batches WHERE batch_id = ?""",
            (batch_id,),
        ).fetchone()
        if batch is None:
            return None
        rows = connection.execute(
            """SELECT proposal_id, requirement, tool_name, invention_id, version,
                      status, specification, validation_result, artifact_sha256,
                      error, attempts
               FROM invention_proposals
               WHERE batch_id = ?
               ORDER BY created_at, rowid""",
            (batch_id,),
        ).fetchall()
        proposals = []
        for row in rows:
            dependencies = connection.execute(
                """SELECT dependency_kind, dependency_ref FROM invention_dependencies
                   WHERE proposal_id = ? ORDER BY position""",
                (row[0],),
            ).fetchall()
            proposals.append({
                "batch_id": batch[0],
                "proposal_id": row[0],
                "requirement": row[1],
                "tool_name": row[2],
                "invention_id": row[3],
                "version": row[4],
                "status": row[5],
                "specification": json.loads(row[6]) if row[6] else None,
                "validation_result": json.loads(row[7]) if row[7] else None,
                "artifact_sha256": row[8],
                "error": row[9],
                "attempts": row[10],
                "dependencies": [
                    {"kind": dependency[0], "id": dependency[1]}
                    for dependency in dependencies
                ],
            })
    return {
        "batch_id": batch[0],
        "task_id": batch[1],
        "plan_id": batch[2],
        "objective": batch[3],
        "status": batch[4],
        "integration_status": batch[5],
        "integration_result": json.loads(batch[6]) if batch[6] else None,
        "created_at": batch[7],
        "updated_at": batch[8],
        "proposals": proposals,
    }


def insert_specification_design(
    proposal_id: str,
    invention_id: str,
    version: int,
    specification: dict,
    specification_sha256: str,
    provenance: dict,
) -> str:
    """Persist an immutable specification artifact; conflicting same-version writes fail."""
    if version < 1:
        raise ValueError("Specification versions must be positive.")
    specification_json = json.dumps(
        specification, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    actual_hash = hashlib.sha256(specification_json.encode("utf-8")).hexdigest()
    if actual_hash != specification_sha256:
        raise ValueError("Specification design hash does not match its persisted content.")
    now = _now()
    with get_connection() as connection:
        existing = connection.execute(
            """SELECT specification_id, specification_sha256
               FROM specification_designs WHERE proposal_id = ? AND version = ?""",
            (proposal_id, version),
        ).fetchone()
        if existing:
            if existing[1] != specification_sha256:
                raise ValueError(
                    "A different specification is already persisted for this proposal version."
                )
            return existing[0]
        specification_id = str(uuid.uuid4())
        connection.execute(
            """INSERT INTO specification_designs
               (specification_id, proposal_id, invention_id, version,
                specification_json, specification_sha256, provenance_json,
                validation_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, '{}', ?)""",
            (
                specification_id,
                proposal_id,
                invention_id,
                version,
                specification_json,
                specification_sha256,
                json.dumps(provenance, ensure_ascii=False, sort_keys=True),
                now,
            ),
        )
    return specification_id


def update_specification_design_validation(
    proposal_id: str,
    version: int,
    validation: dict,
) -> None:
    with get_connection() as connection:
        cursor = connection.execute(
            """UPDATE specification_designs SET validation_json = ?
               WHERE proposal_id = ? AND version = ?""",
            (
                json.dumps(validation, ensure_ascii=False, sort_keys=True),
                proposal_id,
                version,
            ),
        )
        if cursor.rowcount == 0:
            raise ValueError("Specification design was not persisted before validation.")


def fetch_specification_design(proposal_id: str, version: int) -> dict | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT specification_id, invention_id, specification_json,
                      specification_sha256, provenance_json, validation_json, created_at
               FROM specification_designs WHERE proposal_id = ? AND version = ?""",
            (proposal_id, version),
        ).fetchone()
    if row is None:
        return None
    return {
        "specification_id": row[0],
        "invention_id": row[1],
        "specification": json.loads(row[2]),
        "specification_sha256": row[3],
        "provenance": json.loads(row[4]),
        "validation": json.loads(row[5]),
        "created_at": row[6],
    }


def insert_trusted_oracle(
    specification_id: str,
    proposal_id: str,
    version: int,
    source: str,
    source_sha256: str,
    provenance: dict,
) -> str:
    """Persist an immutable oracle artifact separately from its implementation."""
    actual_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if actual_hash != source_sha256:
        raise ValueError("Trusted oracle hash does not match its persisted source.")
    now = _now()
    with get_connection() as connection:
        existing = connection.execute(
            """SELECT oracle_record_id, oracle_sha256 FROM trusted_oracles
               WHERE proposal_id = ? AND version = ?""",
            (proposal_id, version),
        ).fetchone()
        if existing:
            if existing[1] != source_sha256:
                raise ValueError(
                    "A different trusted oracle is already persisted for this proposal version."
                )
            return existing[0]
        oracle_record_id = str(uuid.uuid4())
        connection.execute(
            """INSERT INTO trusted_oracles
               (oracle_record_id, specification_id, proposal_id, version,
                oracle_source, oracle_sha256, provenance_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                oracle_record_id,
                specification_id,
                proposal_id,
                version,
                source,
                source_sha256,
                json.dumps(provenance, ensure_ascii=False, sort_keys=True),
                now,
            ),
        )
    return oracle_record_id


def fetch_trusted_oracle(proposal_id: str, version: int) -> dict | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT oracle_record_id, specification_id, oracle_source,
                      oracle_sha256, provenance_json, created_at
               FROM trusted_oracles WHERE proposal_id = ? AND version = ?""",
            (proposal_id, version),
        ).fetchone()
    if row is None:
        return None
    return {
        "oracle_record_id": row[0],
        "specification_id": row[1],
        "source": row[2],
        "source_sha256": row[3],
        "provenance": json.loads(row[4]),
        "created_at": row[5],
    }


def list_invention_batches(
    task_id: str | None = None,
    limit: int = 25,
) -> list[dict]:
    if limit < 1 or limit > 100:
        raise ValueError("Invention batch limit must be between 1 and 100.")
    query = "SELECT batch_id FROM invention_batches"
    parameters: tuple = ()
    if task_id is not None:
        query += " WHERE task_id = ?"
        parameters = (task_id,)
    query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
    parameters += (limit,)
    with get_connection() as connection:
        rows = connection.execute(query, parameters).fetchall()
    batches = [
        fetch_invention_batch(row[0])
        for row in rows
    ]
    return [batch for batch in batches if batch is not None]


def fetch_invention_proposal_for_invention(
    invention_id: str,
    version: int | None = None,
) -> dict | None:
    query = """SELECT proposal_id, batch_id, version, status
               FROM invention_proposals WHERE invention_id = ?"""
    parameters: tuple = (invention_id,)
    if version is not None:
        query += " AND version = ?"
        parameters = (invention_id, version)
    with get_connection() as connection:
        row = connection.execute(query, parameters).fetchone()
    if row is None:
        return None
    batch = fetch_invention_batch(row[1])
    if batch is None:
        raise ValueError(f"Proposal {row[0]} references a missing batch.")
    proposal = next(
        (item for item in batch["proposals"] if item["proposal_id"] == row[0]),
        None,
    )
    if proposal is None:
        raise ValueError(f"Proposal {row[0]} is missing from its batch.")
    return {"batch": batch, "proposal": proposal}


def update_invention_proposal(
    proposal_id: str,
    *,
    status: str,
    specification: dict | None = None,
    validation_result: dict | None = None,
    version: int | None = None,
    artifact_sha256: str | None = None,
    error: str | None = None,
    increment_attempt: bool = False,
) -> None:
    with get_connection() as connection:
        cursor = connection.execute(
            """UPDATE invention_proposals
               SET status = ?,
                   specification = COALESCE(?, specification),
                   validation_result = COALESCE(?, validation_result),
                   version = COALESCE(?, version),
                   artifact_sha256 = COALESCE(?, artifact_sha256),
                   error = ?,
                   attempts = attempts + ?,
                   updated_at = ?
               WHERE proposal_id = ?""",
            (
                status,
                json.dumps(specification, ensure_ascii=False) if specification is not None else None,
                json.dumps(validation_result, ensure_ascii=False) if validation_result is not None else None,
                version,
                artifact_sha256,
                error,
                int(increment_attempt),
                _now(),
                proposal_id,
            ),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown invention proposal: {proposal_id}")


def update_invention_batch(
    batch_id: str,
    *,
    status: str,
    integration_status: str | None = None,
    integration_result: dict | None = None,
) -> None:
    with get_connection() as connection:
        cursor = connection.execute(
            """UPDATE invention_batches
               SET status = ?,
                   integration_status = COALESCE(?, integration_status),
                   integration_result = COALESCE(?, integration_result),
                   updated_at = ?
               WHERE batch_id = ?""",
            (
                status,
                integration_status,
                json.dumps(integration_result, ensure_ascii=False)
                if integration_result is not None else None,
                _now(),
                batch_id,
            ),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown invention batch: {batch_id}")


def insert_invention_integration_report(
    batch_id: str,
    *,
    status: str,
    oracle_id: str,
    oracle_sha256: str,
    source_hashes: dict[str, str],
    report: dict,
) -> str:
    integration_id = str(uuid.uuid4())
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO invention_integration_reports
               (integration_id, batch_id, status, oracle_id, oracle_sha256,
                source_hashes, report, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                integration_id,
                batch_id,
                status,
                oracle_id,
                oracle_sha256,
                json.dumps(source_hashes, ensure_ascii=False),
                json.dumps(report, ensure_ascii=False),
                _now(),
            ),
        )
    return integration_id


def update_autonomous_plan(
    plan_id: str,
    *,
    status: str,
    invention_id: str | None = None,
    invention_version: int | None = None,
    invention_refs: list[dict] | None = None,
) -> None:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT plan_json FROM autonomous_plans WHERE plan_id = ?",
            (plan_id,),
        ).fetchone()
        if row is None:
            raise ValueError(f"Unknown autonomous plan: {plan_id}")
        plan_data = json.loads(row[0])
        plan_data["status"] = status
        if invention_id is not None:
            plan_data["invention_ref"] = {
                "invention_id": invention_id,
                "version": invention_version,
            }
        if invention_refs is not None:
            plan_data["invention_refs"] = invention_refs
        connection.execute(
            """UPDATE autonomous_plans
               SET status = ?, plan_json = ?, updated_at = ?
               WHERE plan_id = ?""",
            (status, json.dumps(plan_data, ensure_ascii=False), _now(), plan_id),
        )


def fetch_latest_autonomous_plan(task_id: str) -> dict | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT plan_id, decision, status, plan_json, created_at, updated_at
               FROM autonomous_plans WHERE task_id = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (task_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "plan_id": row[0],
        "decision": row[1],
        "status": row[2],
        "plan": _autonomous_plan_defaults(json.loads(row[3])),
        "created_at": row[4],
        "updated_at": row[5],
    }


def list_autonomous_plans(
    task_id: str | None = None,
    limit: int = 25,
) -> list[dict]:
    if limit < 1 or limit > 100:
        raise ValueError("Planning record limit must be between 1 and 100.")
    query = """SELECT plan_id, task_id, objective, decision, status, plan_json,
                      created_at, updated_at
               FROM autonomous_plans"""
    parameters: tuple = ()
    if task_id is not None:
        query += " WHERE task_id = ?"
        parameters = (task_id,)
    query += " ORDER BY created_at DESC, rowid DESC LIMIT ?"
    parameters += (limit,)
    with get_connection() as connection:
        rows = connection.execute(query, parameters).fetchall()
    return [
        {
            "plan_id": row[0],
            "task_id": row[1],
            "objective": row[2],
            "decision": row[3],
            "status": row[4],
            "plan": _autonomous_plan_defaults(json.loads(row[5])),
            "created_at": row[6],
            "updated_at": row[7],
        }
        for row in rows
    ]


def insert_execution_trace(
    plan_id: str,
    task_id: str,
    event_type: str,
    details: dict,
) -> str:
    trace_id = str(uuid.uuid4())
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO execution_traces
               (trace_id, plan_id, task_id, event_type, details_json, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (
                trace_id,
                plan_id,
                task_id,
                event_type,
                json.dumps(details, ensure_ascii=False),
                _now(),
            ),
        )
    return trace_id


def fetch_execution_traces(task_id: str, limit: int = 100) -> list[dict]:
    if limit < 1 or limit > 500:
        raise ValueError("Execution trace limit must be between 1 and 500.")
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT trace_id, plan_id, event_type, details_json, created_at
               FROM execution_traces WHERE task_id = ?
               ORDER BY created_at ASC, rowid ASC LIMIT ?""",
            (task_id, limit),
        ).fetchall()
    return [
        {
            "trace_id": row[0],
            "plan_id": row[1],
            "event_type": row[2],
            "details": json.loads(row[3]),
            "created_at": row[4],
        }
        for row in rows
    ]

def insert_execution(result: ToolResult, tool_name: str, task_id: str | None) -> None:
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO executions
               (execution_id, task_id, tool_name, success, error_type,
                output, duration_ms, timestamp)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                result.execution_id, task_id, tool_name, int(result.success),
                result.error_type, result.content, result.duration_ms, _now(),
            ),
        )

def insert_plan(plan) -> None:
    import json
    plan_data = {
        "planning_schema_version": 2,
        "plan_id": plan.plan_id,
        "revision": plan.revision,
        "task_inputs": [item.to_dict() for item in plan.task_inputs],
        "steps": [
            {
                "step_id": step.step_id,
                "description": step.description,
                "expected_outcome": step.expected_outcome,
                "dependencies": step.dependencies,
                "status": step.status.value,
                "attempts": step.attempts,
                "failure": step.failure,
                "operation_type": (
                    step.operation_type.value if step.operation_type else None
                ),
                "input_contract": step.input_contract.to_dict(),
                "output_contract": step.output_contract.to_dict(),
                "requires_deterministic_execution": (
                    step.requires_deterministic_execution
                ),
                "validation_requirements": step.validation_requirements,
                "execution_constraints": step.execution_constraints,
                "source_evidence": step.source_evidence,
            }
            for step in plan.steps
        ],
    }
    now = _now()
    with get_connection() as connection:
        connection.execute(
            """INSERT OR REPLACE INTO plans
               (plan_id, task_id, objective, status, plan_json, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, COALESCE(
                   (SELECT created_at FROM plans WHERE plan_id = ?), ?), ?)""",
            (plan.plan_id, plan.task_id, plan.objective, plan.status,
             json.dumps(plan_data), plan.plan_id, now, now),
        )

def insert_experience(experience) -> None:
    import json
    with get_connection() as connection:
        connection.execute(
            """INSERT OR REPLACE INTO experiences
               (experience_id, task_id, objective, classification, content, created_at)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (experience.experience_id, experience.task_id, experience.objective,
             experience.classification, json.dumps(experience.content),
             experience.created_at),
        )

def _insert_approval(connection, record) -> None:
    connection.execute(
        """INSERT INTO approval_decisions
           (decision_id, invention_id, version, decision, reason, approver, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?)""",
        (record.decision_id, record.invention_id, record.version,
         record.decision.value, record.reason, record.approver, record.created_at),
    )


def _refresh_invention_batch_status(connection, batch_id: str) -> None:
    statuses = {
        row[0] for row in connection.execute(
            "SELECT status FROM invention_proposals WHERE batch_id = ?",
            (batch_id,),
        )
    }
    if not statuses:
        return
    if statuses <= {"active"}:
        status = "active"
    elif "pending_approval" in statuses:
        status = "awaiting_approval"
    elif statuses <= {"rejected"}:
        status = "rejected"
    elif "rejected" in statuses:
        status = "partially_rejected"
    elif "approved" in statuses:
        status = "partially_approved"
    elif statuses & {"failed", "blocked", "integration_failed"}:
        status = "partially_failed"
    else:
        status = "validated"
    connection.execute(
        """UPDATE invention_batches SET status = ?, updated_at = ?
           WHERE batch_id = ?""",
        (status, _now(), batch_id),
    )


def create_pending_approval(record) -> None:
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        invention = connection.execute(
            """SELECT state, artifact_sha256 FROM invention_versions
               WHERE invention_id = ? AND version = ?""",
            (record.invention_id, record.version),
        ).fetchone()
        if invention is None:
            raise ValueError(
                f"Unknown invention version: {record.invention_id} v{record.version}"
            )
        if invention[0] != "awaiting_approval":
            raise ValueError("Only an awaiting-approval version may be submitted.")
        report = connection.execute(
            """SELECT overall_assessment, source_sha256 FROM validation_reports
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (record.invention_id, record.version),
        ).fetchone()
        if report is None or report[0] != "passed":
            raise ValueError("Invention must pass validation before approval submission.")
        if report[1] != invention[1]:
            raise ValueError("Validation report does not match the stored artifact hash.")
        latest = connection.execute(
            """SELECT decision FROM approval_decisions
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (record.invention_id, record.version),
        ).fetchone()
        if latest is not None:
            raise ValueError("An approval record already exists for this invention version.")
        _insert_approval(connection, record)


def create_revalidation_pending_approval(record) -> None:
    """Re-open review for a disabled approved version after fresh validation."""
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        version = connection.execute(
            """SELECT state, implementation, artifact_sha256
               FROM invention_versions WHERE invention_id = ? AND version = ?""",
            (record.invention_id, record.version),
        ).fetchone()
        current = connection.execute(
            """SELECT state, version FROM inventions WHERE invention_id = ?""",
            (record.invention_id,),
        ).fetchone()
        if version is None or current is None or current[1] != record.version:
            raise ValueError("The revalidated invention version does not exist.")
        if version[0] != "disabled" or current[0] != "disabled":
            raise ValueError("Only a disabled approved version may be re-reviewed.")
        if hashlib.sha256(version[1].encode("utf-8")).hexdigest() != version[2]:
            raise ValueError("The invention artifact does not match its stored hash.")
        report = connection.execute(
            """SELECT overall_assessment, source_sha256 FROM validation_reports
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (record.invention_id, record.version),
        ).fetchone()
        if report is None or report[0] != "passed" or report[1] != version[2]:
            raise ValueError("A passing report for the exact artifact is required.")
        latest = connection.execute(
            """SELECT decision FROM approval_decisions
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (record.invention_id, record.version),
        ).fetchone()
        if latest is None or latest[0] != "approved":
            raise ValueError("A prior explicit approval is required for re-review.")
        _insert_approval(connection, record)
        connection.execute(
            """UPDATE invention_versions SET state = ?, updated_at = ?
               WHERE invention_id = ? AND version = ? AND state = 'disabled'""",
            ("awaiting_approval", _now(), record.invention_id, record.version),
        )
        connection.execute(
            """UPDATE inventions SET state = ?, updated_at = ?
               WHERE invention_id = ? AND version = ? AND state = 'disabled'""",
            ("awaiting_approval", _now(), record.invention_id, record.version),
        )


def record_human_approval_decision(record, *, invention_state: str) -> None:
    if record.decision.value not in {
        "approved", "rejected", "modification_requested",
    }:
        raise ValueError("Only explicit human review decisions may be recorded here.")
    if invention_state not in {"approved", "rejected", "modification_requested"}:
        raise ValueError(f"Invalid invention state for approval decision: {invention_state}")

    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        invention = connection.execute(
            """SELECT state, artifact_sha256 FROM invention_versions
               WHERE invention_id = ? AND version = ?""",
            (record.invention_id, record.version),
        ).fetchone()
        if invention is None:
            raise ValueError(
                f"Unknown invention version: {record.invention_id} v{record.version}"
            )
        if invention[0] != "awaiting_approval":
            raise ValueError("Only an awaiting-approval version may receive a review decision.")
        report = connection.execute(
            """SELECT overall_assessment, source_sha256 FROM validation_reports
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (record.invention_id, record.version),
        ).fetchone()
        if report is None or report[0] != "passed":
            raise ValueError("Only validated inventions may receive a review decision.")
        if report[1] != invention[1]:
            raise ValueError("Validation report does not match the stored artifact hash.")
        latest = connection.execute(
            """SELECT decision FROM approval_decisions
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (record.invention_id, record.version),
        ).fetchone()
        if latest is None or latest[0] != "pending":
            raise ValueError("A human review decision requires a pending approval.")
        _insert_approval(connection, record)
        cursor = connection.execute(
            """UPDATE invention_versions SET state = ?, updated_at = ?
               WHERE invention_id = ? AND version = ? AND state = 'awaiting_approval'""",
            (invention_state, _now(), record.invention_id, record.version),
        )
        if cursor.rowcount != 1:
            raise ValueError("The invention version changed during the approval decision.")
        connection.execute(
            """UPDATE inventions SET state = ?, updated_at = ?
               WHERE invention_id = ? AND version = ?""",
            (
                invention_state, _now(), record.invention_id, record.version,
            ),
        )
        proposal = connection.execute(
            """SELECT proposal_id, batch_id FROM invention_proposals
               WHERE invention_id = ? AND version = ?""",
            (record.invention_id, record.version),
        ).fetchone()
        if proposal is not None:
            connection.execute(
                """UPDATE invention_proposals SET status = ?, updated_at = ?
                   WHERE proposal_id = ?""",
                (record.decision.value, _now(), proposal[0]),
            )
            _refresh_invention_batch_status(connection, proposal[1])


def insert_invention(invention) -> None:
    specification = invention.specification
    if hasattr(specification, "model_dump"):
        specification = specification.model_dump(mode="json")
    now = _now()
    source = invention.implementation or ""
    artifact_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    with get_connection() as connection:
        existing = connection.execute(
            "SELECT version, state, implementation FROM inventions WHERE invention_id = ?",
            (invention.invention_id,),
        ).fetchone()
        if existing is not None and existing[0] != invention.version:
            raise ValueError(
                "insert_invention cannot replace another version; use "
                "insert_invention_version to preserve version history."
            )
        if (
            existing is not None
            and existing[1] in {
                "active", "awaiting_approval", "approved", "disabled",
            }
            and existing[2] != source
        ):
            raise ValueError(
                "A submitted or active invention artifact is immutable; create a new version."
            )
        connection.execute(
            """INSERT INTO inventions
               (invention_id, kind, name, rationale, specification, implementation,
                tests, state, version, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(invention_id) DO UPDATE SET
                   kind = excluded.kind,
                   name = excluded.name,
                   rationale = excluded.rationale,
                   specification = excluded.specification,
                   implementation = excluded.implementation,
                   tests = excluded.tests,
                   state = excluded.state,
                   version = excluded.version,
                   updated_at = excluded.updated_at""",
            (
                invention.invention_id,
                invention.kind,
                invention.name,
                invention.rationale,
                json.dumps(specification, ensure_ascii=False),
                invention.implementation,
                invention.tests,
                invention.state,
                invention.version,
                invention.created_at,
                now,
            ),
        )
        connection.execute(
            """INSERT INTO invention_versions
               (invention_id, version, kind, name, rationale, specification,
                implementation, tests, state, artifact_sha256, parent_version,
                improvement_reason, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
               ON CONFLICT(invention_id, version) DO UPDATE SET
                   kind = excluded.kind,
                   name = excluded.name,
                   rationale = excluded.rationale,
                   specification = excluded.specification,
                   implementation = excluded.implementation,
                   tests = excluded.tests,
                   state = excluded.state,
                   artifact_sha256 = excluded.artifact_sha256,
                   updated_at = excluded.updated_at""",
            (
                invention.invention_id,
                invention.version,
                invention.kind,
                invention.name,
                invention.rationale,
                json.dumps(specification, ensure_ascii=False),
                source,
                invention.tests or "",
                invention.state,
                artifact_sha256,
                invention.created_at,
                now,
            ),
        )

def insert_invention_version(
    invention,
    *,
    parent_version: int,
    improvement_reason: str,
) -> None:
    specification = invention.specification
    if hasattr(specification, "model_dump"):
        specification = specification.model_dump(mode="json")
    if not improvement_reason.strip():
        raise ValueError("A reason is required for a versioned improvement.")
    source = invention.implementation or ""
    artifact_sha256 = hashlib.sha256(source.encode("utf-8")).hexdigest()
    now = _now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        identity = connection.execute(
            "SELECT name FROM inventions WHERE invention_id = ?",
            (invention.invention_id,),
        ).fetchone()
        if identity is None:
            raise ValueError(f"Unknown invention: {invention.invention_id}")
        if identity[0] != invention.name:
            raise ValueError("A versioned improvement must preserve the invention identity.")
        parent = connection.execute(
            """SELECT state FROM invention_versions
               WHERE invention_id = ? AND version = ?""",
            (invention.invention_id, parent_version),
        ).fetchone()
        if parent is None or parent[0] != "active":
            raise ValueError("A versioned improvement must branch from the active version.")
        latest = connection.execute(
            "SELECT MAX(version) FROM invention_versions WHERE invention_id = ?",
            (invention.invention_id,),
        ).fetchone()[0]
        if invention.version != latest + 1:
            raise ValueError("The new version must use the next unused version number.")
        outstanding = connection.execute(
            """SELECT version FROM invention_versions
               WHERE invention_id = ?
                 AND state IN ('validating', 'awaiting_approval', 'approved')""",
            (invention.invention_id,),
        ).fetchone()
        if outstanding is not None:
            raise ValueError(
                f"Invention version {outstanding[0]} must be resolved before another improvement."
            )
        connection.execute(
            """INSERT INTO invention_versions
               (invention_id, version, kind, name, rationale, specification,
                implementation, tests, state, artifact_sha256, parent_version,
                improvement_reason, created_at, updated_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                invention.invention_id,
                invention.version,
                invention.kind,
                invention.name,
                invention.rationale,
                json.dumps(specification, ensure_ascii=False),
                source,
                invention.tests or "",
                invention.state,
                artifact_sha256,
                parent_version,
                improvement_reason,
                invention.created_at,
                now,
            ),
        )


def update_invention_validation_contract(
    invention_id: str,
    version: int,
    specification: dict,
    tests: str,
    *,
    expected_artifact_sha256: str,
) -> None:
    """Update only specification and tests for a hash-verified, unapproved artifact."""
    if not isinstance(tests, str):
        raise ValueError("Supplementary tests must be source text.")
    if hasattr(specification, "model_dump"):
        specification = specification.model_dump(mode="json")
    serialized_specification = json.dumps(specification, ensure_ascii=False)
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        current = connection.execute(
            """SELECT version, state, implementation FROM inventions
               WHERE invention_id = ?""",
            (invention_id,),
        ).fetchone()
        stored = connection.execute(
            """SELECT state, implementation, artifact_sha256
               FROM invention_versions WHERE invention_id = ? AND version = ?""",
            (invention_id, version),
        ).fetchone()
        approval = connection.execute(
            """SELECT decision FROM approval_decisions
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (invention_id, version),
        ).fetchone()
        if current is None or stored is None or current[0] != version:
            raise ValueError("The pending invention version does not exist.")
        if current[1] != stored[0] or current[1] not in {
            "validation_blocked", "validation_failed", "awaiting_approval", "disabled",
        }:
            raise ValueError(
                "Only a blocked, failed, pending, or disabled invention may update its validation contract."
            )
        if current[1] == "awaiting_approval":
            if approval is None or approval[0] != "pending":
                raise ValueError("A pending human approval is required.")
        elif current[1] == "disabled":
            if approval is None or approval[0] != "approved":
                raise ValueError("A previously approved disabled invention is required.")
        elif approval is not None:
            raise ValueError("An invention with an approval decision cannot be updated.")
        source = stored[1]
        if (
            not isinstance(source, str)
            or source != current[2]
            or hashlib.sha256(source.encode("utf-8")).hexdigest()
            != expected_artifact_sha256
            or stored[2] != expected_artifact_sha256
        ):
            raise ValueError("The implementation does not match the expected artifact hash.")
        now = _now()
        connection.execute(
            """UPDATE inventions SET specification = ?, tests = ?, updated_at = ?
               WHERE invention_id = ? AND version = ?""",
            (serialized_specification, tests, now, invention_id, version),
        )
        connection.execute(
            """UPDATE invention_versions
               SET specification = ?, tests = ?, updated_at = ?
               WHERE invention_id = ? AND version = ?""",
            (serialized_specification, tests, now, invention_id, version),
        )


def next_invention_version(invention_id: str) -> int:
    with get_connection() as connection:
        row = connection.execute(
            "SELECT MAX(version) FROM invention_versions WHERE invention_id = ?",
            (invention_id,),
        ).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"Unknown invention: {invention_id}")
    return row[0] + 1


def _invention_from_row(row, keys: tuple[str, ...]) -> dict:
    result = dict(zip(keys, row))
    result["specification"] = json.loads(result["specification"])
    return result


def set_invention_state(
    invention_id: str, state: str, *, version: int | None = None
) -> None:
    with get_connection() as connection:
        if version is None:
            row = connection.execute(
                "SELECT version FROM inventions WHERE invention_id = ?",
                (invention_id,),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown invention: {invention_id}")
            version = row[0]
        cursor = connection.execute(
            """UPDATE invention_versions SET state = ?, updated_at = ?
               WHERE invention_id = ? AND version = ?""",
            (state, _now(), invention_id, version),
        )
        if cursor.rowcount == 0:
            raise ValueError(f"Unknown invention version: {invention_id} v{version}")
        connection.execute(
            """UPDATE inventions SET state = ?, updated_at = ?
               WHERE invention_id = ? AND version = ?""",
            (state, _now(), invention_id, version),
        )


def fetch_invention(invention_id: str, version: int | None = None) -> dict | None:
    with get_connection() as connection:
        if version is None:
            row = connection.execute(
                """SELECT invention_id, kind, name, rationale, specification,
                          implementation, tests, state, version, created_at, updated_at
                   FROM inventions WHERE invention_id = ?""",
                (invention_id,),
            ).fetchone()
            keys = (
                "invention_id", "kind", "name", "rationale", "specification",
                "implementation", "tests", "state", "version", "created_at", "updated_at",
            )
        else:
            row = connection.execute(
                """SELECT invention_id, kind, name, rationale, specification,
                          implementation, tests, state, version, created_at, updated_at,
                          parent_version, improvement_reason, artifact_sha256
                   FROM invention_versions WHERE invention_id = ? AND version = ?""",
                (invention_id, version),
            ).fetchone()
            keys = (
                "invention_id", "kind", "name", "rationale", "specification",
                "implementation", "tests", "state", "version", "created_at", "updated_at",
                "parent_version", "improvement_reason", "artifact_sha256",
            )
    if row is None:
        return None
    return _invention_from_row(row, keys)


def list_invention_versions() -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT invention_id, kind, name, rationale, specification,
                      implementation, tests, state, version, created_at, updated_at,
                      parent_version, improvement_reason, artifact_sha256
               FROM invention_versions
               ORDER BY created_at DESC, rowid DESC"""
        ).fetchall()
    keys = (
        "invention_id", "kind", "name", "rationale", "specification",
        "implementation", "tests", "state", "version", "created_at", "updated_at",
        "parent_version", "improvement_reason", "artifact_sha256",
    )
    return [_invention_from_row(row, keys) for row in rows]


def list_inventions() -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT invention_id, kind, name, rationale, specification,
                      implementation, tests, state, version, created_at, updated_at
               FROM inventions ORDER BY created_at DESC, rowid DESC"""
        ).fetchall()
    keys = (
        "invention_id", "kind", "name", "rationale", "specification",
        "implementation", "tests", "state", "version", "created_at", "updated_at",
    )
    inventions = []
    for row in rows:
        item = dict(zip(keys, row))
        item["specification"] = json.loads(item["specification"])
        inventions.append(item)
    return inventions


def insert_validation_report(report) -> None:
    with get_connection() as connection:
        connection.execute(
            """INSERT INTO validation_reports
               (report_id, invention_id, version, requirements, test_results,
                security_results, performance, overall_assessment, source_sha256,
                created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                str(uuid.uuid4()),
                report.invention_id,
                report.version,
                json.dumps(report.requirements, ensure_ascii=False),
                json.dumps(report.test_results, ensure_ascii=False, default=str),
                json.dumps(report.security_results, ensure_ascii=False),
                json.dumps(report.performance, ensure_ascii=False),
                report.overall_assessment,
                report.source_sha256,
                report.timestamp,
            ),
        )


def fetch_validation_report(invention_id: str, version: int) -> dict | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT requirements, test_results, security_results, performance,
                      overall_assessment, source_sha256, created_at
               FROM validation_reports
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (invention_id, version),
        ).fetchone()
    if row is None:
        return None
    return {
        "requirements": json.loads(row[0]),
        "test_results": json.loads(row[1]),
        "security_results": json.loads(row[2]),
        "performance": json.loads(row[3]),
        "overall_assessment": row[4],
        "source_sha256": row[5],
        "created_at": row[6],
    }


def list_pending_approvals() -> list[dict]:
    with get_connection() as connection:
        rows = connection.execute(
            """SELECT i.invention_id, i.version, a.decision, a.reason,
                      a.approver, a.decision_id, a.created_at
               FROM invention_versions i
               JOIN approval_decisions a
                 ON a.invention_id = i.invention_id AND a.version = i.version
               JOIN validation_reports r
                 ON r.invention_id = i.invention_id AND r.version = i.version
               WHERE i.state = 'awaiting_approval'
                 AND a.decision = 'pending'
                 AND r.overall_assessment = 'passed'
                 AND r.source_sha256 = i.artifact_sha256
                 AND r.rowid = (
                     SELECT latest_report.rowid FROM validation_reports latest_report
                     WHERE latest_report.invention_id = i.invention_id
                       AND latest_report.version = i.version
                     ORDER BY latest_report.created_at DESC,
                              latest_report.rowid DESC
                     LIMIT 1
                 )
                 AND a.rowid = (
                     SELECT latest.rowid FROM approval_decisions latest
                     WHERE latest.invention_id = a.invention_id
                       AND latest.version = a.version
                     ORDER BY latest.created_at DESC, latest.rowid DESC LIMIT 1
                 )
               ORDER BY a.created_at DESC"""
        ).fetchall()
    keys = (
        "invention_id", "version", "decision", "reason",
        "approver", "decision_id", "created_at",
    )
    return [dict(zip(keys, row)) for row in rows]


def fetch_latest_approval(invention_id: str, version: int) -> dict | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT decision_id, decision, reason, approver, created_at
               FROM approval_decisions
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (invention_id, version),
        ).fetchone()
    if row is None:
        return None
    return dict(zip(("decision_id", "decision", "reason", "approver", "created_at"), row))


def fetch_latest_pending_version(invention_id: str) -> int | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT v.version FROM invention_versions v
               JOIN approval_decisions a
                 ON a.invention_id = v.invention_id AND a.version = v.version
               WHERE v.invention_id = ? AND v.state = 'awaiting_approval'
                 AND a.decision = 'pending'
                 AND a.rowid = (
                     SELECT latest.rowid FROM approval_decisions latest
                     WHERE latest.invention_id = a.invention_id
                       AND latest.version = a.version
                     ORDER BY latest.created_at DESC, latest.rowid DESC LIMIT 1
                 )
               ORDER BY v.version DESC LIMIT 1""",
            (invention_id,),
        ).fetchone()
    return row[0] if row else None


def fetch_latest_activatable_version(invention_id: str) -> int | None:
    with get_connection() as connection:
        row = connection.execute(
            """SELECT v.version FROM invention_versions v
               JOIN approval_decisions a
                 ON a.invention_id = v.invention_id AND a.version = v.version
               JOIN validation_reports r
                 ON r.invention_id = v.invention_id AND r.version = v.version
               WHERE v.invention_id = ? AND v.state IN ('approved', 'disabled')
                 AND a.decision = 'approved'
                 AND a.rowid = (
                     SELECT latest.rowid FROM approval_decisions latest
                     WHERE latest.invention_id = a.invention_id
                       AND latest.version = a.version
                     ORDER BY latest.created_at DESC, latest.rowid DESC LIMIT 1
                 )
                 AND r.overall_assessment = 'passed'
                 AND r.source_sha256 = v.artifact_sha256
                 AND r.rowid = (
                     SELECT latest_report.rowid FROM validation_reports latest_report
                     WHERE latest_report.invention_id = v.invention_id
                       AND latest_report.version = v.version
                     ORDER BY latest_report.created_at DESC,
                              latest_report.rowid DESC LIMIT 1
                 )
               ORDER BY v.version DESC LIMIT 1""",
            (invention_id,),
        ).fetchone()
    return row[0] if row else None


def activate_invention_version(invention_id: str, version: int) -> None:
    now = _now()
    with get_connection() as connection:
        connection.execute("BEGIN IMMEDIATE")
        target = connection.execute(
            """SELECT kind, name, rationale, specification, implementation,
                      tests, state, artifact_sha256
               FROM invention_versions
               WHERE invention_id = ? AND version = ?""",
            (invention_id, version),
        ).fetchone()
        if target is None:
            raise ValueError(f"Unknown invention version: {invention_id} v{version}")
        if target[6] not in {"approved", "disabled"}:
            raise ValueError("Only an explicitly approved inactive version may be activated.")
        report = connection.execute(
            """SELECT overall_assessment, test_results, security_results, source_sha256
               FROM validation_reports
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (invention_id, version),
        ).fetchone()
        approval = connection.execute(
            """SELECT decision FROM approval_decisions
               WHERE invention_id = ? AND version = ?
               ORDER BY created_at DESC, rowid DESC LIMIT 1""",
            (invention_id, version),
        ).fetchone()
        if (
            report is None
            or report[0] != "passed"
            or not json.loads(report[1]).get("passed")
            or json.loads(report[2]).get("findings")
            or report[3] != target[7]
        ):
            raise ValueError("The version lacks matching passing validation and artifact hash.")
        if approval is None or approval[0] != "approved":
            raise ValueError("The version requires explicit human approval before activation.")
        proposal = connection.execute(
            """SELECT proposal_id, batch_id FROM invention_proposals
               WHERE invention_id = ? AND version = ?""",
            (invention_id, version),
        ).fetchone()
        if proposal is not None:
            batch = connection.execute(
                """SELECT integration_status, integration_result
                   FROM invention_batches WHERE batch_id = ?""",
                (proposal[1],),
            ).fetchone()
            integration = json.loads(batch[1]) if batch and batch[1] else {}
            source_hashes = integration.get("source_hashes", {})
            persisted_integration = connection.execute(
                """SELECT status, source_hashes
                   FROM invention_integration_reports
                   WHERE batch_id = ?
                   ORDER BY created_at DESC, rowid DESC LIMIT 1""",
                (proposal[1],),
            ).fetchone()
            report_hashes = (
                json.loads(persisted_integration[1])
                if persisted_integration else {}
            )
            if (
                batch is None
                or batch[0] != "passed"
                or source_hashes.get(invention_id) != target[7]
                or persisted_integration is None
                or persisted_integration[0] != "passed"
                or report_hashes.get(invention_id) != target[7]
            ):
                raise ValueError(
                    "A passing integration report for this exact artifact is required."
                )
            dependency_rows = connection.execute(
                """SELECT dependency_ref FROM invention_dependencies
                   WHERE proposal_id = ? AND dependency_kind = 'proposal'""",
                (proposal[0],),
            ).fetchall()
            for (dependency_id,) in dependency_rows:
                dependency = connection.execute(
                    "SELECT status FROM invention_proposals WHERE proposal_id = ?",
                    (dependency_id,),
                ).fetchone()
                if dependency is None or dependency[0] != "active":
                    raise ValueError(
                        f"Required invention proposal is not active: {dependency_id}"
                    )
        connection.execute(
            """UPDATE invention_versions SET state = 'disabled', updated_at = ?
               WHERE invention_id = ? AND state = 'active' AND version != ?""",
            (now, invention_id, version),
        )
        cursor = connection.execute(
            """UPDATE invention_versions SET state = 'active', updated_at = ?
               WHERE invention_id = ? AND version = ?""",
            (now, invention_id, version),
        )
        if cursor.rowcount != 1:
            raise ValueError("The selected invention version changed during activation.")
        cursor = connection.execute(
            """UPDATE inventions
               SET kind = ?, name = ?, rationale = ?, specification = ?,
                   implementation = ?, tests = ?, state = 'active', version = ?,
                   updated_at = ?
               WHERE invention_id = ?""",
            (
                target[0], target[1], target[2], target[3], target[4],
                target[5], version, now, invention_id,
            ),
        )
        if cursor.rowcount != 1:
            raise ValueError(f"Unknown invention: {invention_id}")
        if proposal is not None:
            connection.execute(
                """UPDATE invention_proposals SET status = 'active', updated_at = ?
                   WHERE proposal_id = ?""",
                (_now(), proposal[0]),
            )
            _refresh_invention_batch_status(connection, proposal[1])


def list_active_inventions() -> list[dict]:
    with get_connection() as connection:
        active = connection.execute(
            """SELECT invention_id, version FROM invention_versions
               WHERE state = 'active' ORDER BY created_at"""
        ).fetchall()
    return [
        item
        for invention_id, version in active
        if (item := fetch_invention(invention_id, version))
    ]
