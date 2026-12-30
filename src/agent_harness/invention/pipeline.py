"""End-to-end, persistence-backed tool invention and validation workflow."""
import asyncio
import hashlib
import sqlite3

from groq import GroqError

from agent_harness.approval.manager import (
    ApprovalDecision,
    ApprovalRecord,
    resubmit_for_approval_after_revalidation,
    submit_for_approval,
)
from agent_harness.experimentation.evaluator import evaluate_sandbox_result
from agent_harness.experimentation.runner import run_experiment
from agent_harness.experimentation.sandbox import SandboxResult, SandboxStatus
from agent_harness.invention.groq_retry import provider_error_message
from agent_harness.invention.models import Invention
from agent_harness.invention.oracle_generator import validate_trusted_oracle
from agent_harness.invention.specification import (
    ToolSpecification,
    ToolSpecificationError,
    closed_error_response_schema,
)
from agent_harness.invention.tool_generator import (
    ToolGenerationError,
    generate_tool_artifacts,
    static_security_check,
    validate_generated_artifacts,
)
from agent_harness.storage.repositories import (
    fetch_invention,
    fetch_latest_approval,
    insert_invention,
    insert_invention_version,
    insert_validation_report,
    next_invention_version,
    set_invention_state,
    update_invention_validation_contract,
)
from agent_harness.validation.contract_test_factory import (
    generate_validation_tests,
    make_csv_tests_sandbox_compatible,
)
from agent_harness.validation.validator import validate_invention


class InventionWorkflowError(RuntimeError):
    def __init__(self, message: str, *, stage: str):
        super().__init__(message)
        self.stage = stage


def create_versioned_improvement(
    invention_id: str,
    implementation: str,
    reason: str,
    *,
    revised_specification: ToolSpecification | dict | None = None,
    additional_validation_tests: str = "",
    validation_files: dict[str, bytes] | None = None,
) -> dict:
    """Validate and submit an implementation and optional contract revision."""
    if not reason.strip():
        raise ValueError("A reason is required for a versioned improvement.")
    if not isinstance(additional_validation_tests, str):
        raise ValueError("Additional validation tests must be source text.")
    if validation_files is not None and (
        not isinstance(validation_files, dict)
        or any(
            not isinstance(name, str) or not isinstance(content, bytes)
            for name, content in validation_files.items()
        )
    ):
        raise ValueError(
            "Additional validation files must map relative path strings to bytes."
        )
    parent = fetch_invention(invention_id)
    if parent is None:
        raise ValueError(f"Unknown invention: {invention_id}")
    if parent["state"] != "active":
        raise ValueError("Improvements must be based on the currently active version.")
    parent_version = parent["version"]
    version = next_invention_version(invention_id)
    if revised_specification is None:
        specification_data = dict(parent["specification"])
    elif isinstance(revised_specification, ToolSpecification):
        specification_data = revised_specification.model_dump(mode="json")
    elif isinstance(revised_specification, dict):
        specification_data = dict(revised_specification)
    else:
        raise ValueError(
            "A revised specification must be a ToolSpecification or object."
        )
    if specification_data.get("tool_name", parent["name"]) != parent["name"]:
        raise ValueError("A versioned improvement must preserve the tool name.")
    specification_data.update(
        tool_name=parent["name"],
        original_request_reference=parent["rationale"],
        version=version,
        invention_id=invention_id,
    )
    specification = ToolSpecification.model_validate(specification_data)
    try:
        trusted_tests = generate_validation_tests(specification)
    except (TypeError, ValueError, KeyError) as exc:
        trusted_tests = None
        test_source_error = f"{type(exc).__name__}: {exc}"
    else:
        test_source_error = ""
    if validation_files and not additional_validation_tests:
        raise ValueError(
            "Additional validation files require an additional validation test."
        )

    invention = Invention(
        kind=parent["kind"],
        name=parent["name"],
        rationale=reason,
        specification=specification.model_dump(mode="json"),
        implementation=implementation,
        tests=trusted_tests or "",
        state="validating",
        version=version,
        invention_id=invention_id,
    )
    insert_invention_version(
        invention,
        parent_version=parent_version,
        improvement_reason=reason,
    )

    findings = static_security_check(implementation)
    failure_stage = None
    if findings:
        sandbox = SandboxResult(
            SandboxStatus.BLOCKED,
            detail="Static security check failed: " + "; ".join(findings),
            failure_kind="security_findings",
        )
        failure_stage = "security"
    elif trusted_tests is None:
        sandbox = SandboxResult(
            SandboxStatus.FAILED,
            detail=f"Could not construct independent tests: {test_source_error}",
            failure_kind="test_construction",
        )
        failure_stage = "validation"
    else:
        try:
            validate_generated_artifacts(implementation, trusted_tests, specification)
        except ToolGenerationError as exc:
            sandbox = SandboxResult(
                SandboxStatus.BLOCKED,
                detail=f"Generated artifact contract failed: {exc}",
                failure_kind="artifact_contract",
            )
            failure_stage = "contract"
        else:
            restrictions = specification.sandbox_restrictions
            try:
                sandbox = run_experiment(
                    implementation,
                    trusted_tests + (
                        f"\n\n{additional_validation_tests}"
                        if additional_validation_tests else ""
                    ),
                    trusted_tests=trusted_tests,
                    timeout_seconds=restrictions.get("timeout_seconds", 10),
                    memory_mb=restrictions.get("memory_mb", 128),
                    cpu_limit=restrictions.get("cpu_limit", 1.0),
                    dependencies=specification.dependencies,
                    workspace_files=validation_files,
                )
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                sandbox = SandboxResult(
                    SandboxStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                    failure_kind="sandbox_exception",
                )
                failure_stage = "sandbox"

    if sandbox.status != SandboxStatus.PASSED and failure_stage is None:
        failure_stage = "sandbox"
    evaluation = evaluate_sandbox_result(sandbox)
    additional_validation = None
    if additional_validation_tests or validation_files:
        additional_validation = {
            "status": "passed" if sandbox.status == SandboxStatus.PASSED else "failed",
            "test_source_sha256": hashlib.sha256(
                additional_validation_tests.encode("utf-8")
            ).hexdigest(),
            "workspace_files_sha256": {
                name: hashlib.sha256(content).hexdigest()
                for name, content in (validation_files or {}).items()
            },
        }
    report = validate_invention(
        invention_id,
        version,
        implementation,
        evaluation,
        findings,
        performance={
            "duration_ms": sandbox.duration_ms,
            "failure_kind": sandbox.failure_kind,
            "exit_code": sandbox.exit_code,
            "failure_stage": failure_stage,
            "trusted_test_source": trusted_tests,
            "trusted_test_source_provenance": (
                "Generated by the host-owned contract test factory from the "
                "persisted specification."
            ),
            "additional_validation": additional_validation,
        },
        requirements=specification.validation_requirements,
    )
    insert_validation_report(report)

    approval: ApprovalRecord | None = None
    if report.overall_assessment == "passed":
        set_invention_state(invention_id, "awaiting_approval", version=version)
        try:
            approval = submit_for_approval(invention_id, version)
        except (sqlite3.Error, ValueError) as exc:
            set_invention_state(
                invention_id, "approval_submission_failed", version=version
            )
            raise InventionWorkflowError(
                f"Approval submission stage failed: {type(exc).__name__}: {exc}",
                stage="approval",
            ) from exc
    else:
        set_invention_state(invention_id, "validation_failed", version=version)

    return {
        "invention": fetch_invention(invention_id, version),
        "report": report,
        "sandbox": sandbox,
        "approval": approval,
        "failure_stage": failure_stage,
    }


def validate_existing_invention(invention_id: str) -> dict:
    """Revalidate a persisted artifact without regenerating or replacing its code."""
    current = fetch_invention(invention_id)
    if current is None:
        raise InventionWorkflowError(
            f"Unknown invention: {invention_id}", stage="validation"
        )
    if current["state"] not in {
        "validation_blocked", "validation_failed", "awaiting_approval", "disabled",
    }:
        raise InventionWorkflowError(
            "Only a blocked, failed, pending, or disabled invention may be revalidated in place.",
            stage="validation",
        )
    latest_approval = fetch_latest_approval(invention_id, current["version"])
    if current["state"] == "awaiting_approval":
        if (
            latest_approval is None
            or latest_approval["decision"] != ApprovalDecision.PENDING.value
        ):
            raise InventionWorkflowError(
                "Only a pending human approval may be revalidated in place.",
                stage="validation",
            )
    elif current["state"] == "disabled":
        if (
            latest_approval is None
            or latest_approval["decision"] != ApprovalDecision.APPROVED.value
        ):
            raise InventionWorkflowError(
                "Only a previously approved disabled invention may be revalidated.",
                stage="validation",
            )
    elif latest_approval is not None:
        raise InventionWorkflowError(
            "An invention with an approval decision cannot be revalidated in place.",
            stage="validation",
        )

    invention = fetch_invention(invention_id, current["version"])
    if invention is None or invention["version"] != current["version"]:
        raise InventionWorkflowError(
            "The persisted invention version is unavailable.", stage="validation"
        )
    source = invention["implementation"]
    if (
        not isinstance(source, str)
        or not source
        or source != current["implementation"]
        or hashlib.sha256(source.encode("utf-8")).hexdigest()
        != invention["artifact_sha256"]
    ):
        raise InventionWorkflowError(
            "The persisted artifact does not match its stored hash.",
            stage="validation",
        )

    try:
        specification = ToolSpecification.model_validate(invention["specification"])
        supplementary_tests = invention["tests"] or ""
        if specification.tool_name == "csv_profile":
            specification_data = specification.model_dump(mode="json")
            specification_data["outputs"] = closed_error_response_schema(
                specification.outputs
            )
            specification = ToolSpecification.model_validate(specification_data)
            supplementary_tests = make_csv_tests_sandbox_compatible(
                supplementary_tests
            )
            if (
                specification.model_dump(mode="json") != invention["specification"]
                or supplementary_tests != invention["tests"]
            ):
                update_invention_validation_contract(
                    invention_id,
                    invention["version"],
                    specification,
                    supplementary_tests,
                    expected_artifact_sha256=invention["artifact_sha256"],
                )
                invention = fetch_invention(invention_id, current["version"])
                if invention is None:
                    raise ValueError("The invention disappeared during reconciliation.")
        trusted_tests = generate_validation_tests(specification)
    except (TypeError, ValueError, KeyError) as exc:
        raise InventionWorkflowError(
            f"Could not construct trusted validation: {type(exc).__name__}: {exc}",
            stage="validation",
        ) from exc
    if trusted_tests is None:
        raise InventionWorkflowError(
            "No trusted validation profile is available for this invention.",
            stage="validation",
        )
    if supplementary_tests:
        try:
            validate_generated_artifacts(
                source, supplementary_tests, specification
            )
        except ToolGenerationError as exc:
            sandbox = SandboxResult(
                SandboxStatus.BLOCKED,
                detail=f"Supplementary artifact contract failed: {exc}",
                failure_kind="supplementary_test_contract",
            )
            failure_stage = "contract"
        else:
            failure_stage = None
    else:
        failure_stage = None

    findings = static_security_check(source)
    if findings:
        sandbox = SandboxResult(
            SandboxStatus.BLOCKED,
            detail="Static security check failed: " + "; ".join(findings),
            failure_kind="security_findings",
        )
        failure_stage = "security"
    elif failure_stage == "contract":
        pass
    else:
        try:
            validate_generated_artifacts(source, trusted_tests, specification)
        except ToolGenerationError as exc:
            sandbox = SandboxResult(
                SandboxStatus.BLOCKED,
                detail=f"Artifact contract failed: {exc}",
                failure_kind="artifact_contract",
            )
            failure_stage = "contract"
        else:
            restrictions = specification.sandbox_restrictions
            try:
                sandbox = run_experiment(
                    source,
                    supplementary_tests,
                    trusted_tests=trusted_tests,
                    timeout_seconds=restrictions.get("timeout_seconds", 10),
                    memory_mb=restrictions.get("memory_mb", 128),
                    cpu_limit=restrictions.get("cpu_limit", 1.0),
                    dependencies=specification.dependencies,
                )
            except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
                sandbox = SandboxResult(
                    SandboxStatus.FAILED,
                    detail=f"{type(exc).__name__}: {exc}",
                    failure_kind="sandbox_exception",
                )
                failure_stage = "sandbox"

    if sandbox.status != SandboxStatus.PASSED and failure_stage is None:
        failure_stage = "sandbox"
    evaluation = evaluate_sandbox_result(sandbox)
    report = validate_invention(
        invention_id,
        invention["version"],
        source,
        evaluation,
        findings,
        performance={
            "duration_ms": sandbox.duration_ms,
            "failure_kind": sandbox.failure_kind,
            "exit_code": sandbox.exit_code,
            "failure_stage": failure_stage,
            "trusted_test_source_sha256": hashlib.sha256(
                trusted_tests.encode("utf-8")
            ).hexdigest(),
            "trusted_test_source": trusted_tests,
            "trusted_test_source_provenance": (
                "Generated by the host-owned contract test factory from the "
                "persisted specification."
            ),
            "supplementary_test_source_sha256": hashlib.sha256(
                supplementary_tests.encode("utf-8")
            ).hexdigest(),
            "test_oracle": specification.tool_name,
        },
        requirements=specification.validation_requirements,
    )
    if report.source_sha256 != invention["artifact_sha256"]:
        raise InventionWorkflowError(
            "Validation report hash does not match the persisted artifact.",
            stage="validation",
        )
    insert_validation_report(report)

    approval: ApprovalRecord | None = None
    if report.overall_assessment == "passed":
        if current["state"] == "disabled":
            try:
                approval = resubmit_for_approval_after_revalidation(
                    invention_id, invention["version"]
                )
            except (sqlite3.Error, ValueError) as exc:
                raise InventionWorkflowError(
                    f"Approval resubmission stage failed: {type(exc).__name__}: {exc}",
                    stage="approval",
                ) from exc
        elif latest_approval is not None:
            set_invention_state(
                invention_id, "awaiting_approval", version=invention["version"]
            )
            approval = ApprovalRecord(
                invention_id=invention_id,
                version=invention["version"],
                decision=ApprovalDecision(latest_approval["decision"]),
                reason=latest_approval["reason"],
                approver=latest_approval["approver"],
                decision_id=latest_approval["decision_id"],
                created_at=latest_approval["created_at"],
            )
        else:
            set_invention_state(
                invention_id, "awaiting_approval", version=invention["version"]
            )
            try:
                approval = submit_for_approval(invention_id, invention["version"])
            except (sqlite3.Error, ValueError) as exc:
                set_invention_state(
                    invention_id,
                    "approval_submission_failed",
                    version=invention["version"],
                )
                raise InventionWorkflowError(
                    f"Approval submission stage failed: {type(exc).__name__}: {exc}",
                    stage="approval",
                ) from exc
    else:
        if latest_approval is None:
            blocked = sandbox.status in {
                SandboxStatus.BLOCKED, SandboxStatus.UNSUPPORTED,
            }
            set_invention_state(
                invention_id,
                "validation_blocked" if blocked else "validation_failed",
                version=invention["version"],
            )

    return {
        "invention": fetch_invention(invention_id, invention["version"]),
        "report": report,
        "sandbox": sandbox,
        "approval": approval,
        "failure_stage": failure_stage,
    }


async def invent_tool(
    specification: ToolSpecification,
    client,
    model: str,
    *,
    submit_for_approval_after_validation: bool = True,
    trusted_oracle_source: str | None = None,
    trusted_oracle_provenance: dict | None = None,
    specification_design_metadata: dict | None = None,
) -> dict:
    """Generate, independently validate and queue a proposed tool without activating it."""
    missing = specification.missing_information()
    if missing:
        raise ToolSpecificationError(
            "Cannot invent this tool until these details are supplied: "
            + ", ".join(missing),
            invalid_fields=tuple(missing),
        )

    existing = fetch_invention(specification.invention_id)
    if existing is not None:
        retryable_states = {
            "generation_failed",
            "validation_failed",
            "validation_blocked",
        }
        retry_same_version = (
            specification.version == existing["version"]
            and existing["state"] in retryable_states
        )
        previous_review = fetch_latest_approval(
            specification.invention_id, existing["version"]
        )
        continue_after_changes = (
            specification.version == existing["version"] + 1
            and existing["state"] == "modification_requested"
            and previous_review is not None
            and previous_review["decision"]
            == ApprovalDecision.MODIFICATION_REQUESTED.value
        )
        if not (retry_same_version or continue_after_changes):
            raise InventionWorkflowError(
                "This invention ID already has a record. Retry only a failed version "
                "or submit the next version after an explicit modification request.",
                stage="generation",
            )

    invention = Invention(
        kind="tool",
        name=specification.tool_name,
        rationale=specification.original_request_reference,
        specification=specification.model_dump(mode="json"),
        state="generating",
        version=specification.version,
        invention_id=specification.invention_id,
    )
    insert_invention(invention)

    try:
        source, generated_tests = await generate_tool_artifacts(
            specification, client, model
        )
    except GroqError as exc:
        invention.state = "generation_failed"
        try:
            insert_invention(invention)
        except sqlite3.Error as persistence_error:
            exc.add_note(f"Could not persist generation failure state: {persistence_error}")
        raise ToolGenerationError(
            "The configured model failed while generating code: "
            f"{provider_error_message(exc)}",
            stage="generation",
        ) from exc
    except (ToolGenerationError, ToolSpecificationError) as exc:
        invention.state = "generation_failed"
        try:
            insert_invention(invention)
        except sqlite3.Error as persistence_error:
            exc.add_note(f"Could not persist generation failure state: {persistence_error}")
        raise

    invention.implementation = source
    invention.tests = generated_tests
    invention.state = "validating"
    insert_invention(invention)

    findings = static_security_check(source)
    failure_stage = None
    try:
        if trusted_oracle_source is not None:
            validate_trusted_oracle(trusted_oracle_source, specification.test_cases)
            trusted_tests = trusted_oracle_source
        else:
            trusted_tests = generate_validation_tests(specification)
    except (TypeError, ValueError, KeyError) as exc:
        trusted_tests = None
        failure_stage = "validation"
        detail = f"Could not construct independent tests: {type(exc).__name__}: {exc}"
    else:
        detail = ""
    if findings:
        sandbox = SandboxResult(
            SandboxStatus.BLOCKED,
            detail="Static security check failed: " + "; ".join(findings),
            failure_kind="security_findings",
        )
        failure_stage = "security"
    elif failure_stage:
        sandbox = SandboxResult(
            SandboxStatus.FAILED,
            detail=detail,
            failure_kind="test_construction",
        )
    elif trusted_tests is None:
        sandbox = SandboxResult(
            SandboxStatus.BLOCKED,
            detail=(
                "No independent functional test oracle is available. Provide explicit "
                "test examples or a built-in trusted test profile before validation."
            ),
            failure_kind="missing_test_oracle",
        )
        failure_stage = failure_stage or "validation"
    else:
        restrictions = specification.sandbox_restrictions
        try:
            sandbox = await asyncio.to_thread(
                run_experiment,
                source,
                generated_tests,
                trusted_tests=trusted_tests,
                timeout_seconds=restrictions.get("timeout_seconds", 10),
                memory_mb=restrictions.get("memory_mb", 128),
                cpu_limit=restrictions.get("cpu_limit", 1.0),
                dependencies=specification.dependencies,
            )
        except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
            sandbox = SandboxResult(
                SandboxStatus.FAILED,
                detail=f"{type(exc).__name__}: {exc}",
                failure_kind="sandbox_exception",
            )
            failure_stage = "sandbox"

    if sandbox.status != SandboxStatus.PASSED and failure_stage is None:
        failure_stage = "sandbox"

    evaluation = evaluate_sandbox_result(sandbox)
    try:
        report = validate_invention(
            invention.invention_id,
            invention.version,
            source,
            evaluation,
            findings,
            performance={
                "duration_ms": sandbox.duration_ms,
                "failure_kind": sandbox.failure_kind,
                "exit_code": sandbox.exit_code,
                "failure_stage": failure_stage,
                "trusted_test_source_sha256": (
                    hashlib.sha256(trusted_tests.encode("utf-8")).hexdigest()
                    if trusted_tests is not None else None
                ),
                "trusted_test_source": trusted_tests,
                "trusted_test_source_provenance": (
                    trusted_oracle_provenance
                    or (
                        "Generated by the host-owned contract test factory from "
                        "the persisted specification."
                    )
                ),
                "specification_design": specification_design_metadata,
            },
            requirements=specification.validation_requirements,
        )
        insert_validation_report(report)
    except (sqlite3.Error, TypeError, ValueError) as exc:
        invention.state = "validation_failed"
        try:
            insert_invention(invention)
        except sqlite3.Error as persistence_error:
            exc.add_note(f"Could not persist validation failure state: {persistence_error}")
        raise InventionWorkflowError(
            f"Validation stage failed: {type(exc).__name__}: {exc}",
            stage="validation",
        ) from exc

    approval: ApprovalRecord | None = None
    if report.overall_assessment == "passed":
        invention.state = (
            "awaiting_approval"
            if submit_for_approval_after_validation else "validated"
        )
        insert_invention(invention)
        if submit_for_approval_after_validation:
            try:
                approval = submit_for_approval(invention.invention_id, invention.version)
            except (sqlite3.Error, ValueError) as exc:
                invention.state = "approval_submission_failed"
                insert_invention(invention)
                raise InventionWorkflowError(
                    f"Approval submission stage failed: {type(exc).__name__}: {exc}",
                    stage="approval",
                ) from exc
    else:
        invention.state = (
            "validation_blocked"
            if (
                not findings
                and sandbox.status in {SandboxStatus.BLOCKED, SandboxStatus.UNSUPPORTED}
            )
            else "validation_failed"
        )
        insert_invention(invention)

    return {
        "invention": invention,
        "report": report,
        "sandbox": sandbox,
        "approval": approval,
        "failure_stage": failure_stage,
    }
