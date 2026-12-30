import hashlib
import sqlite3
import uuid
from types import SimpleNamespace

import pytest

from agent_harness.experimentation.sandbox import SandboxResult, SandboxStatus
from agent_harness.experimentation.sandbox import available_container_runtime
from agent_harness.invention import batches
from agent_harness.invention.oracle_generator import generate_trusted_oracle
from agent_harness.planning.invention_planner import (
    validate_invention_dependency_graph,
)
from agent_harness.planning.models import (
    AutonomousPlan,
    GapAssessment,
    GapCategory,
    InventionPlan,
    OperationContract,
    ObjectiveAnalysis,
    Subtask,
)
from agent_harness.storage import database
from agent_harness.storage.repositories import (
    fetch_invention_batch,
    fetch_specification_design,
    fetch_trusted_oracle,
    insert_specification_design,
    insert_trusted_oracle,
    insert_autonomous_plan,
    insert_invention_integration_report,
    insert_task,
    update_specification_design_validation,
    update_invention_proposal,
)
from agent_harness.validation.specification_design import (
    sha256_json,
    validate_specification_design,
)
from agent_harness.validation.integration_oracles import (
    TrustedIntegrationOracle,
    clear_trusted_integration_oracles,
    register_trusted_integration_oracle,
)


@pytest.fixture
def batch_environment(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "batches.sqlite3")
    database.initialize_database()
    clear_trusted_integration_oracles()
    yield
    clear_trusted_integration_oracles()


def _batch_plan(task_id, requirements, dependencies=None):
    batch_id = str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"test-batch:{task_id}:Build the missing workflow capabilities.",
    ))
    proposal_ids = {
        requirement: str(uuid.uuid5(
            uuid.UUID(batch_id), f"proposal:{requirement}"
        ))
        for requirement in requirements
    }
    proposals = []
    for requirement in requirements:
        proposal_id = proposal_ids[requirement]
        dependency_refs = []
        for dependency in (dependencies or {}).get(requirement, []):
            dependency = dict(dependency)
            if (
                dependency.get("kind") == "proposal"
                and dependency.get("id") in proposal_ids
            ):
                dependency["id"] = proposal_ids[dependency["id"]]
            dependency_refs.append(dependency)
        proposals.append(InventionPlan(
            tool_name=requirement.replace(" ", "_"),
            purpose=requirement,
            requirement=requirement,
            proposal_id=proposal_id,
            invention_id=str(uuid.uuid5(uuid.UUID(proposal_id), "invention")),
            dependency_refs=dependency_refs,
        ))
    plan = AutonomousPlan(
        plan_id=str(uuid.uuid4()),
        task_id=task_id,
        objective="Build the missing workflow capabilities.",
        analysis=ObjectiveAnalysis(
            objective="Build the missing workflow capabilities.",
            confidence=0.9,
        ),
        subtasks=[],
        mappings=[],
        gap_assessment=GapAssessment(
            category=GapCategory.GENUINELY_MISSING_TOOL,
            requirements=requirements,
            rationale="Missing operations.",
            confidence=0.9,
            invention_warranted=True,
        ),
        invention_plan=proposals[0],
        decision="invent",
        invention_plans=proposals,
        invention_batch_id=batch_id,
    )
    insert_autonomous_plan(plan)
    return plan


def _specification(proposal, version=1):
    return {
        "invention_id": proposal["invention_id"],
        "version": version,
        "tool_name": proposal["tool_name"],
        "description": f"Implements {proposal['requirement']}.",
        "purpose": proposal["requirement"],
        "inputs": {
            "type": "object",
            "description": "Input values.",
            "properties": {
                "values": {
                    "type": "array",
                    "description": "Integer values.",
                    "items": {"type": "integer"},
                },
            },
            "required": ["values"],
            "additionalProperties": False,
        },
        "outputs": {
            "type": "array",
            "description": "Sorted unique integers.",
            "items": {"type": "integer"},
        },
        "functional_requirements": ["Return the transformed values."],
        "validation_requirements": ["Preserve the expected values."],
        "error_handling_requirements": ["Reject invalid values."],
        "test_cases": [],
        "original_request_reference": "Build the missing workflow capabilities.",
    }


def test_batch_persistence_is_stable_and_migration_is_additive(batch_environment):
    task_id = insert_task("Build two capabilities.")
    first = _batch_plan(task_id, ["first capability", "second capability"])
    batch_id = first.invention_batch_id
    proposals = fetch_invention_batch(batch_id)["proposals"]

    replacement = _batch_plan(
        task_id,
        ["first capability", "second capability"],
    )
    assert replacement.invention_batch_id == batch_id
    assert len(fetch_invention_batch(batch_id)["proposals"]) == 2
    assert all(item["status"] == "planned" for item in proposals)
    with database.get_connection() as connection:
        migrations = {
            row[0] for row in connection.execute(
                "SELECT migration_id FROM schema_migrations"
            )
        }
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
    assert "v8_coordinated_invention_batches" in migrations
    assert "v8_2_autonomous_specification_design" in migrations
    assert {
        "invention_batches",
        "invention_proposals",
        "invention_dependencies",
        "invention_integration_reports",
        "specification_designs",
        "trusted_oracles",
    } <= tables


def test_specification_and_oracle_versions_are_persisted_with_immutable_hashes(
    batch_environment,
):
    task_id = insert_task("Build one validated capability.")
    plan = _batch_plan(task_id, ["first capability"])
    proposal = fetch_invention_batch(plan.invention_batch_id)["proposals"][0]
    specification_data = _specification(proposal)
    specification_data["test_cases"] = [
        {
            "category": "normal",
            "inputs": {"values": [2, 1, 2]},
            "expected_output": [1, 2],
        },
        {
            "category": "boundary",
            "inputs": {"values": []},
            "expected_output": [],
        },
        {
            "category": "malformed",
            "inputs": {"values": "2,1"},
            "expected_error": "values must be integer values",
        },
        {
            "category": "adversarial",
            "inputs": {"values": [2147483648]},
            "expected_output": [2147483648],
        },
    ]
    specification, validation = validate_specification_design(
        specification_data,
        invention_id=proposal["invention_id"],
        version=1,
        tool_name=proposal["tool_name"],
        objective="Build the missing workflow capabilities.",
        dependency_refs=[],
    )
    specification_hash = sha256_json(specification_data)
    specification_id = insert_specification_design(
        proposal["proposal_id"],
        proposal["invention_id"],
        1,
        specification_data,
        specification_hash,
        {"component": "test-designer", "model": "test-model"},
    )
    update_specification_design_validation(
        proposal["proposal_id"], 1, validation
    )
    oracle_source, oracle_provenance = generate_trusted_oracle(specification)
    oracle_hash = hashlib.sha256(oracle_source.encode("utf-8")).hexdigest()
    insert_trusted_oracle(
        specification_id,
        proposal["proposal_id"],
        1,
        oracle_source,
        oracle_hash,
        oracle_provenance,
    )

    persisted_design = fetch_specification_design(proposal["proposal_id"], 1)
    persisted_oracle = fetch_trusted_oracle(proposal["proposal_id"], 1)
    assert persisted_design["specification_sha256"] == specification_hash
    assert persisted_design["provenance"]["component"] == "test-designer"
    assert persisted_oracle["source_sha256"] == oracle_hash
    assert "test_normal_" in persisted_oracle["source"]

    changed = dict(specification_data)
    changed["purpose"] = "Contradict the original design."
    with pytest.raises(ValueError, match="different specification"):
        insert_specification_design(
            proposal["proposal_id"],
            proposal["invention_id"],
            1,
            changed,
            sha256_json(changed),
            {"component": "changed"},
        )
    with pytest.raises(ValueError, match="hash does not match"):
        insert_trusted_oracle(
            specification_id,
            proposal["proposal_id"],
            1,
            oracle_source + "\n# changed",
            oracle_hash,
            oracle_provenance,
        )


def test_v7_database_migrates_without_losing_existing_tasks(
    monkeypatch, tmp_path,
):
    database_path = tmp_path / "v7.sqlite3"
    monkeypatch.setattr(database, "DATABASE_FILE", database_path)
    legacy_statements = [
        statement for statement in database.SCHEMA
        if not any(
            table in statement
            for table in (
                "schema_migrations",
                "invention_batches",
                "invention_proposals",
                "invention_dependencies",
                "invention_integration_reports",
            )
        )
    ]
    with sqlite3.connect(database_path) as connection:
        for statement in legacy_statements:
            connection.execute(statement)
        connection.execute(
            """INSERT INTO tasks
               (task_id, description, status, created_at, updated_at)
               VALUES ('legacy-task', 'Existing V7 task', 'completed',
                       '2026-01-01', '2026-01-01')"""
        )

    database.initialize_database()

    with database.get_connection() as connection:
        task = connection.execute(
            "SELECT description, status FROM tasks WHERE task_id = 'legacy-task'"
        ).fetchone()
    assert task == ("Existing V7 task", "completed")
    assert database.verify_v8_schema() == database.V8_MIGRATION_ID


def test_dependency_cycles_are_rejected():
    first = InventionPlan(
        "first_tool", "first", "first", proposal_id="first",
        invention_id="first-id",
        dependency_refs=[{"kind": "proposal", "id": "second"}],
    )
    second = InventionPlan(
        "second_tool", "second", "second", proposal_id="second",
        invention_id="second-id",
        dependency_refs=[{"kind": "proposal", "id": "first"}],
    )
    with pytest.raises(ValueError, match="Circular"):
        validate_invention_dependency_graph([first, second])


@pytest.mark.asyncio
@pytest.mark.parametrize("integration_status", ["passed", "failed"])
async def test_successful_independent_candidate_survives_sibling_failure(
    batch_environment, monkeypatch, integration_status
):
    task_id = insert_task("Build two independent capabilities.")
    plan = _batch_plan(task_id, ["failed capability", "working capability"])
    proposals = fetch_invention_batch(plan.invention_batch_id)["proposals"]
    successful = proposals[1]
    source = "def run(values):\n    return sorted(set(values))\n"
    source_hash = hashlib.sha256(source.encode()).hexdigest()

    async def generate(proposal, _objective, _client, _model):
        if proposal["proposal_id"] == proposals[0]["proposal_id"]:
            update_invention_proposal(
                proposal["proposal_id"],
                status="failed",
                error="generation:ToolGenerationError",
                increment_attempt=True,
            )
            return
        spec = _specification(proposal)
        update_invention_proposal(
            proposal["proposal_id"],
            status="validated",
            specification=spec,
            version=1,
            artifact_sha256=source_hash,
            validation_result={
                "overall_assessment": "passed",
                "source_sha256": source_hash,
                "test_results": {"passed": True},
                "security_results": {"findings": []},
                "sandbox_status": "passed",
            },
            increment_attempt=True,
        )

    def persisted(proposal):
        if proposal["status"] != "validated":
            return None
        return (
            {
                "implementation": source,
                "artifact_sha256": source_hash,
                "specification": proposal["specification"],
                "version": 1,
                "dependencies": [],
            },
            {
                "overall_assessment": "passed",
                "source_sha256": source_hash,
                "test_results": {"passed": True},
                "security_results": {"findings": []},
                "performance": {},
            },
        )

    monkeypatch.setattr(batches, "_generate_and_validate_candidate", generate)
    monkeypatch.setattr(batches, "_persisted_candidate", persisted)
    sandbox_status = (
        SandboxStatus.PASSED
        if integration_status == "passed" else SandboxStatus.FAILED
    )
    monkeypatch.setattr(
        batches, "run_experiment",
        lambda *_args, **_kwargs: SandboxResult(sandbox_status),
    )
    monkeypatch.setattr(batches, "set_invention_state", lambda *_args, **_kwargs: None)
    submitted = []
    monkeypatch.setattr(
        batches,
        "submit_for_approval",
        lambda invention_id, *_args, **_kwargs: submitted.append(invention_id),
    )
    register_trusted_integration_oracle(TrustedIntegrationOracle(
        oracle_id="working-capability-integration",
        requirements=(successful["requirement"],),
        test_source="def test_combined_workflow():\n    assert True\n",
        description="Trusted test for the surviving independent candidate.",
    ))

    result = await batches.process_invention_batch(
        plan,
        client=SimpleNamespace(),
        model="test-model",
    )
    statuses = {item["requirement"]: item["status"] for item in result["proposals"]}
    assert result["integration_status"] == integration_status
    assert statuses["failed capability"] == "failed"
    assert statuses["working capability"] == (
        "pending_approval" if integration_status == "passed" else "validated"
    )
    assert submitted == (
        [successful["invention_id"]] if integration_status == "passed" else []
    )
    assert result["proposals"][0]["attempts"] == 1
    assert result["proposals"][1]["artifact_sha256"] == source_hash
    if integration_status == "passed":
        assert result["integration_result"]["oracle_source"] == (
            "def test_combined_workflow():\n    assert True\n"
        )
        assert result["integration_result"]["oracle_source_sha256"] == (
            result["integration_result"]["oracle_sha256"]
        )


@pytest.mark.asyncio
async def test_failed_prerequisite_blocks_dependent_candidate(batch_environment, monkeypatch):
    task_id = insert_task("Build dependent capabilities.")
    plan2 = _batch_plan(
        task_id,
        ["prerequisite", "dependent"],
        {
            "dependent": [{
                "kind": "proposal",
                "id": "prerequisite",
            }],
        },
    )
    proposals = fetch_invention_batch(plan2.invention_batch_id)["proposals"]
    calls = []

    async def fail_prerequisite(proposal, *_args):
        calls.append(proposal["tool_name"])
        update_invention_proposal(
            proposal["proposal_id"],
            status="failed",
            error="generation:ToolGenerationError",
            increment_attempt=True,
        )

    monkeypatch.setattr(
        batches, "_generate_and_validate_candidate", fail_prerequisite
    )
    result = await batches.process_invention_batch(
        plan2, client=SimpleNamespace(), model="test-model"
    )
    assert calls == ["prerequisite"]
    assert [item["status"] for item in result["proposals"]] == ["failed", "blocked"]
    assert "failed proposal dependency" in result["proposals"][1]["error"]


@pytest.mark.asyncio
async def test_generation_failure_reason_is_persisted(batch_environment, monkeypatch):
    task_id = insert_task("Build one missing capability.")
    plan = _batch_plan(task_id, ["first capability"])
    proposal = fetch_invention_batch(plan.invention_batch_id)["proposals"][0]

    async def fail_generation(*_args):
        raise batches.ToolGenerationError(
            "Generated artifacts remained invalid after 3 attempts: invalid run signature."
        )

    monkeypatch.setattr(
        batches, "_generate_and_validate_candidate", fail_generation
    )
    result = await batches.process_invention_batch(
        plan, client=SimpleNamespace(), model="test-model"
    )

    assert result["proposals"][0]["status"] == "failed"
    assert result["proposals"][0]["error"] == (
        "generation:ToolGenerationError: Generated artifacts remained invalid "
        "after 3 attempts: invalid run signature."
    )


@pytest.mark.asyncio
async def test_invalid_specification_is_persisted_and_blocks_implementation(
    batch_environment, monkeypatch
):
    task_id = insert_task("Build one missing capability.")
    plan = _batch_plan(task_id, ["first capability"])
    designer_calls = []

    async def incomplete_design(*_args, **_kwargs):
        designer_calls.append(True)
        return _specification(
            fetch_invention_batch(plan.invention_batch_id)["proposals"][0]
        ), {"component": "test-designer"}

    def implementation_must_not_run(*_args, **_kwargs):
        pytest.fail("Implementation generation ran before design validation.")

    monkeypatch.setattr(batches, "generate_specification_design", incomplete_design)
    monkeypatch.setattr(batches, "invent_tool", implementation_must_not_run)

    result = await batches.process_invention_batch(
        plan,
        client=SimpleNamespace(),
        model="test-model",
    )

    proposal = result["proposals"][0]
    design = fetch_specification_design(proposal["proposal_id"], 1)
    assert proposal["status"] == "failed"
    assert design["validation"]["status"] == "failed"
    assert "categorized test cases" in design["validation"]["error"]
    assert fetch_trusted_oracle(proposal["proposal_id"], 1) is None
    assert proposal["attempts"] == 1

    retried = await batches.process_invention_batch(
        plan,
        client=SimpleNamespace(),
        model="test-model",
    )
    assert retried["proposals"][0]["status"] == "failed"
    assert retried["proposals"][0]["attempts"] == 2
    assert len(designer_calls) == 1


@pytest.mark.asyncio
async def test_specification_retry_diagnostics_are_persisted_on_failed_proposal(
    batch_environment, monkeypatch
):
    task_id = insert_task("Build one missing capability.")
    plan = _batch_plan(task_id, ["first capability"])
    plan.invention_plans[0].subtask_id = "overlap"
    input_schema = {
        "type": "object",
        "description": "Events to compare.",
        "properties": {
            "events": {
                "type": "array",
                "description": "Normalized events.",
                "items": {"type": "object"},
            },
        },
        "required": ["events"],
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "description": "Overlap results.",
        "properties": {
            "conflicts": {
                "type": "array",
                "description": "Conflicting pairs only.",
                "items": {"type": "object"},
            },
        },
        "required": ["conflicts"],
        "additionalProperties": False,
    }
    plan.subtasks = [Subtask(
        subtask_id="overlap",
        description="Identify overlapping events.",
        expected_outcome="Return conflicting event pairs.",
        requirements=["first capability"],
        input_contract=OperationContract(
            description="Events to compare.",
            schema=input_schema,
        ),
        output_contract=OperationContract(
            description="Conflict pairs.",
            schema=output_schema,
        ),
    )]
    diagnostics = {
        "attempt_count": 3,
        "validation_outcome": "failed",
        "attempt_history": [
            {
                "attempt": 1,
                "validation_outcome": "failed",
                "invalid_fields": ["inputs", "outputs"],
            }
        ],
    }
    design_kwargs = {}

    async def fail_design(*_args, **kwargs):
        design_kwargs.update(kwargs)
        raise batches.SpecificationDesignError(
            "Generated specification remained invalid.",
            invalid_fields=("inputs", "outputs"),
            provenance=diagnostics,
        )

    monkeypatch.setattr(batches, "generate_specification_design", fail_design)
    result = await batches.process_invention_batch(
        plan,
        client=SimpleNamespace(),
        model="test-model",
    )

    proposal = result["proposals"][0]
    assert proposal["status"] == "failed"
    assert proposal["validation_result"]["specification_design"] == diagnostics
    assert design_kwargs["input_contract"]["schema"] == input_schema
    assert design_kwargs["output_contract"]["schema"] == output_schema


def test_additive_schema_migration_keeps_legacy_data(
    batch_environment, monkeypatch, tmp_path
):
    legacy_path = tmp_path / "legacy.sqlite3"
    monkeypatch.setattr(database, "DATABASE_FILE", legacy_path)
    with sqlite3.connect(legacy_path) as connection:
        connection.executescript(
            """
            CREATE TABLE tasks (
                task_id TEXT PRIMARY KEY, description TEXT NOT NULL,
                status TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE autonomous_plans (
                plan_id TEXT PRIMARY KEY, task_id TEXT NOT NULL,
                objective TEXT NOT NULL, decision TEXT NOT NULL,
                status TEXT NOT NULL, plan_json TEXT NOT NULL,
                created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE inventions (
                invention_id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL,
                rationale TEXT NOT NULL, specification TEXT NOT NULL,
                implementation TEXT, tests TEXT, state TEXT NOT NULL,
                version INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
            );
            CREATE TABLE validation_reports (
                report_id TEXT PRIMARY KEY, invention_id TEXT NOT NULL,
                version INTEGER NOT NULL, requirements TEXT NOT NULL,
                test_results TEXT NOT NULL, security_results TEXT NOT NULL,
                performance TEXT NOT NULL, overall_assessment TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            CREATE TABLE approval_decisions (
                decision_id TEXT PRIMARY KEY, invention_id TEXT NOT NULL,
                version INTEGER NOT NULL, decision TEXT NOT NULL, reason TEXT,
                approver TEXT, created_at TEXT NOT NULL
            );
            INSERT INTO tasks VALUES ('legacy-task', 'legacy preserved',
                'completed', 'now', 'now');
            INSERT INTO inventions VALUES ('legacy-invention', 'tool', 'legacy_tool',
                'legacy', '{}', 'def run():\n    return 1\n', '', 'active',
                1, 'now', 'now');
            """
        )
    database.initialize_database()
    with database.get_connection() as connection:
        description = connection.execute(
            "SELECT description FROM tasks WHERE task_id = 'legacy-task'"
        ).fetchone()[0]
        batch_table = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' "
            "AND name = 'invention_batches'"
        ).fetchone()
        version = connection.execute(
            """SELECT state, artifact_sha256 FROM invention_versions
               WHERE invention_id = 'legacy-invention' AND version = 1"""
        ).fetchone()
        report_columns = {
            row[1] for row in connection.execute(
                "PRAGMA table_info(validation_reports)"
            )
        }
    assert description == "legacy preserved"
    assert batch_table == ("invention_batches",)
    assert version[0] == "active"
    assert version[1] == hashlib.sha256(
        b"def run():\n    return 1\n"
    ).hexdigest()
    assert "source_sha256" in report_columns


@pytest.mark.asyncio
@pytest.mark.skipif(
    available_container_runtime() is None,
    reason="Docker or Podman is unavailable; integration validation fails closed.",
)
async def test_combined_candidates_run_in_fail_closed_docker_sandbox(
    batch_environment, monkeypatch
):
    task_id = insert_task("Compose two validated operations.")
    plan = _batch_plan(task_id, ["first capability", "second capability"])
    proposals = fetch_invention_batch(plan.invention_batch_id)["proposals"]
    sources = {
        proposals[0]["tool_name"]: (
            "def run(values):\n"
            "    if not isinstance(values, list):\n"
            "        raise ValueError('values must be integer values')\n"
            "    return [value + 1 for value in values]\n"
        ),
        proposals[1]["tool_name"]: (
            "def run(values):\n"
            "    if not isinstance(values, list):\n"
            "        raise ValueError('values must be integer values')\n"
            "    return [value * 2 for value in values]\n"
        ),
    }

    async def generate(proposal, *_args):
        source = sources[proposal["tool_name"]]
        source_hash = hashlib.sha256(source.encode()).hexdigest()
        specification_data = _specification(proposal)
        if proposal["tool_name"] == proposals[0]["tool_name"]:
            normal_output = [3]
            adversarial_output = [2147483649]
        else:
            normal_output = [6]
            adversarial_output = [4294967296]
        specification_data["test_cases"] = [
            {
                "category": "normal",
                "inputs": {"values": [2 if proposal["tool_name"] == proposals[0]["tool_name"] else 3]},
                "expected_output": normal_output,
            },
            {
                "category": "boundary",
                "inputs": {"values": []},
                "expected_output": [],
            },
            {
                "category": "malformed",
                "inputs": {"values": "invalid"},
                "expected_error": "values must be integer values",
            },
            {
                "category": "adversarial",
                "inputs": {"values": [2147483648]},
                "expected_output": adversarial_output,
            },
        ]
        specification, design_validation = validate_specification_design(
            specification_data,
            invention_id=proposal["invention_id"],
            version=1,
            tool_name=proposal["tool_name"],
            objective="Compose two validated operations.",
            dependency_refs=[],
        )
        specification_hash = sha256_json(specification_data)
        specification_id = insert_specification_design(
            proposal["proposal_id"],
            proposal["invention_id"],
            1,
            specification_data,
            specification_hash,
            {"component": "test-specification-designer"},
        )
        update_specification_design_validation(
            proposal["proposal_id"], 1, design_validation
        )
        oracle_source, oracle_provenance = generate_trusted_oracle(specification)
        oracle_hash = hashlib.sha256(oracle_source.encode()).hexdigest()
        insert_trusted_oracle(
            specification_id,
            proposal["proposal_id"],
            1,
            oracle_source,
            oracle_hash,
            oracle_provenance,
        )
        update_invention_proposal(
            proposal["proposal_id"],
            status="validated",
            specification=specification.model_dump(mode="json"),
            version=1,
            artifact_sha256=source_hash,
            validation_result={
                "overall_assessment": "passed",
                "source_sha256": source_hash,
                "test_results": {"passed": True},
                "security_results": {"findings": []},
                "sandbox_status": "passed",
            },
            increment_attempt=True,
        )

    def persisted(proposal):
        source = sources[proposal["tool_name"]]
        source_hash = hashlib.sha256(source.encode()).hexdigest()
        return (
            {
                "implementation": source,
                "artifact_sha256": source_hash,
                "specification": _specification(proposal),
                "version": 1,
                "dependencies": [],
            },
            {
                "overall_assessment": "passed",
                "source_sha256": source_hash,
                "test_results": {"passed": True},
                "security_results": {"findings": []},
                "performance": {},
            },
        ) if proposal["status"] == "validated" else None

    monkeypatch.setattr(batches, "_generate_and_validate_candidate", generate)
    monkeypatch.setattr(batches, "_persisted_candidate", persisted)
    monkeypatch.setattr(batches, "set_invention_state", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(batches, "submit_for_approval", lambda *_args, **_kwargs: None)

    result = await batches.process_invention_batch(
        plan,
        client=SimpleNamespace(),
        model="test-model",
    )

    assert result["integration_status"] == "passed"
    assert result["status"] == "awaiting_approval"
    assert result["integration_result"]["sandbox_status"] == "passed"
    assert result["integration_result"]["oracle_source_provenance"]["component"] == (
        "combined_persisted_v82_oracles"
    )
    assert result["integration_result"]["oracle_source_sha256"]
    assert all(
        item["status"] == "pending_approval" for item in result["proposals"]
    )
