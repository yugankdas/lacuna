"""Coordinated generation, validation, and review for invention batches."""
import asyncio
import hashlib
import sqlite3

from agent_harness.approval.manager import submit_for_approval
from agent_harness.approval.policies import validation_passed
from agent_harness.capabilities.models import CapabilityState
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.experimentation.runner import run_experiment
from agent_harness.experimentation.sandbox import SandboxResult, SandboxStatus
from agent_harness.invention.pipeline import (
    InventionWorkflowError,
    invent_tool,
)
from agent_harness.invention.oracle_generator import (
    generate_trusted_oracle,
    validate_trusted_oracle,
)
from agent_harness.invention.specification import ToolSpecification
from agent_harness.invention.specification_designer import (
    SpecificationDesignError,
    generate_specification_design,
)
from agent_harness.invention.tool_generator import ToolGenerationError
from agent_harness.runtime.understanding import (
    RequestUnderstandingError,
)
from agent_harness.storage.repositories import (
    fetch_invention,
    fetch_invention_batch,
    fetch_specification_design,
    fetch_trusted_oracle,
    fetch_validation_report,
    insert_invention_integration_report,
    insert_specification_design,
    insert_trusted_oracle,
    set_invention_state,
    update_specification_design_validation,
    update_invention_batch,
    update_invention_proposal,
)
from agent_harness.tools.registry import get_tool
from agent_harness.validation.integration_oracles import (
    TrustedIntegrationOracle,
    find_trusted_integration_oracle,
)
from agent_harness.validation.specification_design import (
    sha256_json,
    validate_specification_design,
)

_READY_FOR_INTEGRATION = {
    "validated", "pending_approval", "approved", "active",
}
_MAX_PROPOSAL_ATTEMPTS = 2


def _failure_name(error: Exception) -> str:
    stage = getattr(error, "stage", None)
    prefix = f"{stage or 'generation'}:{type(error).__name__}"
    detail = " ".join(str(error).split())
    return f"{prefix}: {detail[:500]}" if detail else prefix


def _validation_result(report: dict, sandbox_status: str, failure_stage=None) -> dict:
    return {
        "overall_assessment": report["overall_assessment"],
        "source_sha256": report["source_sha256"],
        "test_results": report["test_results"],
        "security_results": report["security_results"],
        "sandbox_status": sandbox_status,
        "failure_stage": failure_stage,
    }


def _persisted_candidate(proposal: dict) -> tuple[dict, dict] | None:
    if proposal.get("version") is None:
        return None
    invention = fetch_invention(proposal["invention_id"], proposal["version"])
    report = fetch_validation_report(proposal["invention_id"], proposal["version"])
    if invention is None or report is None:
        return None
    artifact_hash = hashlib.sha256(
        (invention.get("implementation") or "").encode("utf-8")
    ).hexdigest()
    if (
        report["source_sha256"] != artifact_hash
        or invention.get("artifact_sha256") != artifact_hash
    ):
        return None
    if (
        validation_passed(report["overall_assessment"])
        and report["test_results"].get("passed")
        and not report["security_results"].get("findings")
    ):
        return invention, report
    return None


def _dependency_state(
    proposal: dict,
    proposals_by_id: dict[str, dict],
) -> tuple[bool, str | None]:
    for dependency in proposal["dependencies"]:
        if dependency["kind"] == "proposal":
            prerequisite = proposals_by_id.get(dependency["id"])
            if prerequisite is None:
                return False, f"unknown proposal dependency:{dependency['id']}"
            if prerequisite["status"] in {
                "failed", "validation_failed", "blocked", "rejected",
                "integration_failed", "modification_requested",
            }:
                return False, f"failed proposal dependency:{dependency['id']}"
            if prerequisite["status"] not in _READY_FOR_INTEGRATION:
                return False, f"unresolved proposal dependency:{dependency['id']}"
        elif dependency["kind"] == "capability":
            tool = get_tool(dependency["id"])
            capability = next(
                (
                    item for item in find_capabilities()
                    if item.capability_id == dependency["id"]
                    or item.name == dependency["id"]
                ),
                None,
            )
            tool_available = tool is not None and tool.enabled
            capability_available = (
                capability is not None
                and capability.state == CapabilityState.ACTIVE
            )
            if not (tool_available or capability_available):
                return False, f"unavailable capability dependency:{dependency['id']}"
    return True, None


async def _generate_and_validate_candidate(
    proposal: dict,
    objective: str,
    client,
    model: str,
) -> None:
    version = proposal.get("version") or 1
    update_invention_proposal(
        proposal["proposal_id"],
        status="specifying",
        error=None,
        increment_attempt=True,
    )
    existing_design = fetch_specification_design(proposal["proposal_id"], version)
    if existing_design is None:
        if proposal.get("specification") is not None:
            raise SpecificationDesignError(
                "A legacy specification without V8.2 provenance cannot be regenerated "
                "at the same proposal version; create a new proposal version."
            )
        batch = fetch_invention_batch(proposal["batch_id"])
        if batch is None:
            raise ValueError(f"Unknown invention batch: {proposal['batch_id']}")
        proposals_by_id = {item["proposal_id"]: item for item in batch["proposals"]}
        ready, dependency_error = _dependency_state(proposal, proposals_by_id)
        if not ready:
            raise SpecificationDesignError(
                f"Capability dependencies are not compatible: {dependency_error}"
            )
        raw_specification, specification_provenance = (
            await generate_specification_design(
                proposal["requirement"],
                objective,
                proposal["tool_name"],
                proposal["dependencies"],
                input_contract=proposal.get("input_contract"),
                output_contract=proposal.get("output_contract"),
                client=client,
                model=model,
                invention_id=proposal["invention_id"],
                version=version,
            )
        )
        raw_specification.update({
            "invention_id": proposal["invention_id"],
            "version": version,
            "tool_name": proposal["tool_name"],
            "original_request_reference": objective,
            "activation_constraint": "inactive_until_explicit",
        })
        specification_hash = sha256_json(raw_specification)
        specification_id = insert_specification_design(
            proposal["proposal_id"],
            proposal["invention_id"],
            version,
            raw_specification,
            specification_hash,
            specification_provenance,
        )
        try:
            specification, design_validation = validate_specification_design(
                raw_specification,
                invention_id=proposal["invention_id"],
                version=version,
                tool_name=proposal["tool_name"],
                objective=objective,
                dependency_refs=proposal["dependencies"],
            )
        except SpecificationDesignError as exc:
            update_specification_design_validation(
                proposal["proposal_id"],
                version,
                {"status": "failed", "error": str(exc)},
            )
            raise
        update_specification_design_validation(
            proposal["proposal_id"], version, design_validation
        )
        oracle_source, oracle_provenance = generate_trusted_oracle(specification)
        oracle_provenance.update({
            "specification_id": specification_id,
            "specification_sha256": specification_hash,
        })
        oracle_hash = hashlib.sha256(oracle_source.encode("utf-8")).hexdigest()
        insert_trusted_oracle(
            specification_id,
            proposal["proposal_id"],
            version,
            oracle_source,
            oracle_hash,
            oracle_provenance,
        )
        existing_design = fetch_specification_design(proposal["proposal_id"], version)
    else:
        if existing_design["invention_id"] != proposal["invention_id"]:
            raise SpecificationDesignError(
                "Persisted V8.2 design identity does not match its proposal."
            )
        if sha256_json(existing_design["specification"]) != existing_design[
            "specification_sha256"
        ]:
            raise SpecificationDesignError("Persisted specification hash mismatch.")
        if existing_design["validation"].get("status") != "passed":
            raise SpecificationDesignError(
                "Persisted specification design did not pass V8.2 validation."
            )
        specification, design_validation = validate_specification_design(
            existing_design["specification"],
            invention_id=proposal["invention_id"],
            version=version,
            tool_name=proposal["tool_name"],
            objective=objective,
            dependency_refs=proposal["dependencies"],
        )
        oracle_record = fetch_trusted_oracle(proposal["proposal_id"], version)
        if oracle_record is None:
            oracle_source, oracle_provenance = generate_trusted_oracle(specification)
            oracle_provenance.update({
                "specification_id": existing_design["specification_id"],
                "specification_sha256": existing_design["specification_sha256"],
            })
            oracle_hash = hashlib.sha256(oracle_source.encode("utf-8")).hexdigest()
            insert_trusted_oracle(
                existing_design["specification_id"],
                proposal["proposal_id"],
                version,
                oracle_source,
                oracle_hash,
                oracle_provenance,
            )

    oracle_record = fetch_trusted_oracle(proposal["proposal_id"], version)
    if oracle_record is None:
        raise SpecificationDesignError("The trusted oracle was not persisted.")
    if hashlib.sha256(oracle_record["source"].encode("utf-8")).hexdigest() != (
        oracle_record["source_sha256"]
    ):
        raise SpecificationDesignError("Persisted trusted oracle hash mismatch.")
    validate_trusted_oracle(oracle_record["source"], specification.test_cases)
    specification_data = specification.model_dump(mode="json")

    update_invention_proposal(
        proposal["proposal_id"],
        status="generating",
        specification=specification_data,
        version=version,
        error=None,
    )
    outcome = await invent_tool(
        specification,
        client=client,
        model=model,
        submit_for_approval_after_validation=False,
        trusted_oracle_source=oracle_record["source"],
        trusted_oracle_provenance={
            **oracle_record["provenance"],
            "oracle_sha256": oracle_record["source_sha256"],
            "specification_sha256": existing_design["specification_sha256"],
        },
        specification_design_metadata={
            "specification_sha256": existing_design["specification_sha256"],
            "provenance": existing_design["provenance"],
            "validation": design_validation,
            "oracle_sha256": oracle_record["source_sha256"],
            "oracle_provenance": oracle_record["provenance"],
        },
    )
    invention = outcome["invention"]
    report = outcome["report"]
    sandbox = outcome["sandbox"]
    artifact_hash = hashlib.sha256(
        invention.implementation.encode("utf-8")
    ).hexdigest()
    passed = (
        report.overall_assessment == "passed"
        and report.source_sha256 == artifact_hash
        and sandbox.status == SandboxStatus.PASSED
    )
    update_invention_proposal(
        proposal["proposal_id"],
        status="validated" if passed else (
            "blocked" if invention.state == "validation_blocked" else "validation_failed"
        ),
        specification=specification_data,
        validation_result={
            "overall_assessment": report.overall_assessment,
            "source_sha256": report.source_sha256,
            "test_results": report.test_results,
            "security_results": report.security_results,
            "sandbox_status": sandbox.status.value,
            "failure_stage": outcome.get("failure_stage"),
        },
        version=invention.version,
        artifact_sha256=artifact_hash,
        error=None if passed else (
            f"{outcome.get('failure_stage') or 'validation'}:"
            f"{sandbox.failure_kind or sandbox.status.value}"
        ),
    )


async def process_invention_batch(
    autonomous_plan,
    *,
    client,
    model: str,
) -> dict:
    """Run each candidate once per stable proposal and gate review on integration."""
    batch_id = autonomous_plan.invention_batch_id
    if not batch_id:
        raise ValueError("The autonomous plan does not reference an invention batch.")
    batch = fetch_invention_batch(batch_id)
    if batch is None:
        raise ValueError(f"Persisted invention batch {batch_id} was not found.")

    plan_by_proposal = {
        item.proposal_id: item for item in autonomous_plan.invention_plans
    }
    subtasks_by_id = {
        item.subtask_id: item for item in autonomous_plan.subtasks
    }
    update_invention_batch(batch_id, status="validating")
    for proposal_id, plan_item in plan_by_proposal.items():
        batch = fetch_invention_batch(batch_id)
        proposal = next(
            (item for item in batch["proposals"] if item["proposal_id"] == proposal_id),
            None,
        )
        if proposal is None:
            raise ValueError(f"Proposal {proposal_id} was not persisted in its batch.")
        if proposal["status"] in {
            "validated", "pending_approval", "approved", "active", "rejected",
            "modification_requested",
        }:
            continue
        if proposal["attempts"] >= _MAX_PROPOSAL_ATTEMPTS:
            update_invention_proposal(
                proposal_id,
                status="failed",
                error="retry_limit_exceeded",
            )
            continue

        proposals_by_id = {
            item["proposal_id"]: item for item in batch["proposals"]
        }
        dependencies_ready, dependency_error = _dependency_state(
            proposal, proposals_by_id
        )
        if not dependencies_ready:
            update_invention_proposal(
                proposal_id,
                status="blocked",
                error=dependency_error,
            )
            continue

        recovered = _persisted_candidate(proposal)
        if recovered is not None:
            invention, report = recovered
            update_invention_proposal(
                proposal_id,
                status="validated",
                validation_result=_validation_result(
                    report,
                    report["performance"].get("sandbox_status", "recovered"),
                    report["performance"].get("failure_stage"),
                ),
                version=invention["version"],
                artifact_sha256=report["source_sha256"],
                error=None,
            )
            continue

        try:
            proposal_for_generation = proposal
            operation = subtasks_by_id.get(plan_item.subtask_id)
            if (
                operation is not None
                and operation.input_contract.schema
                and operation.output_contract.schema
            ):
                proposal_for_generation = {
                    **proposal,
                    "input_contract": {
                        "description": operation.input_contract.description,
                        "schema": operation.input_contract.schema,
                    },
                    "output_contract": {
                        "description": operation.output_contract.description,
                        "schema": operation.output_contract.schema,
                    },
                }
            await _generate_and_validate_candidate(
                proposal_for_generation,
                autonomous_plan.objective,
                client,
                model,
            )
        except RequestUnderstandingError as exc:
            update_invention_proposal(
                proposal_id,
                status="needs_clarification",
                error=(
                    f"{_failure_name(exc)}:"
                    f"{','.join(exc.invalid_fields) or 'unspecified'}"
                ),
            )
            update_invention_batch(batch_id, status="needs_clarification")
            return fetch_invention_batch(batch_id)
        except (
            ToolGenerationError,
            InventionWorkflowError,
            sqlite3.Error,
            TypeError,
            ValueError,
        ) as exc:
            update_invention_proposal(
                proposal_id,
                status="failed",
                validation_result=(
                    {"specification_design": exc.provenance}
                    if isinstance(exc, SpecificationDesignError)
                    and exc.provenance
                    else None
                ),
                error=_failure_name(exc),
            )

    batch = fetch_invention_batch(batch_id)
    proposals_by_id = {item["proposal_id"]: item for item in batch["proposals"]}
    eligible = []
    for plan_item in autonomous_plan.invention_plans:
        proposal = proposals_by_id.get(plan_item.proposal_id)
        if proposal is None or proposal["status"] not in _READY_FOR_INTEGRATION:
            continue
        dependencies_ready, _ = _dependency_state(proposal, proposals_by_id)
        candidate = _persisted_candidate(proposal)
        if dependencies_ready and candidate is not None:
            eligible.append((proposal, candidate[0]))

    if not eligible:
        terminal = any(
            item["status"] in {"failed", "validation_failed", "blocked"}
            for item in batch["proposals"]
        )
        update_invention_batch(
            batch_id,
            status="partially_failed" if terminal else "blocked",
            integration_status="not_run",
            integration_result={
                "status": "not_run",
                "reason": "No dependency-ready, independently validated candidates.",
            },
        )
        return fetch_invention_batch(batch_id)

    requirements = [proposal["requirement"] for proposal, _ in eligible]
    oracle = find_trusted_integration_oracle(requirements)
    oracle_provenance = {
        "component": "host_registered_integration_oracle",
    }
    if oracle is None:
        generated_oracle_sources = []
        design_provenance = []
        for proposal, _ in eligible:
            specification_design = fetch_specification_design(
                proposal["proposal_id"], proposal["version"]
            )
            oracle_record = fetch_trusted_oracle(
                proposal["proposal_id"], proposal["version"]
            )
            if specification_design is None or oracle_record is None:
                generated_oracle_sources = []
                break
            if sha256_json(specification_design["specification"]) != (
                specification_design["specification_sha256"]
            ):
                generated_oracle_sources = []
                break
            if hashlib.sha256(oracle_record["source"].encode("utf-8")).hexdigest() != (
                oracle_record["source_sha256"]
            ):
                generated_oracle_sources = []
                break
            specification = ToolSpecification.model_validate(
                specification_design["specification"]
            )
            validate_trusted_oracle(
                oracle_record["source"], specification.test_cases
            )
            module_oracle = oracle_record["source"].replace(
                "from tool import run",
                f"from {proposal['tool_name']} import run as run_{proposal['tool_name']}",
                1,
            ).replace(
                "run(",
                f"run_{proposal['tool_name']}(",
            )
            module_oracle = module_oracle.replace(
                "CASES =", f"CASES_{proposal['tool_name']} =", 1
            ).replace(
                "_assert_case", f"_assert_case_{proposal['tool_name']}"
            ).replace(
                "_run_case", f"_run_case_{proposal['tool_name']}"
            ).replace(
                "PATH_FIELDS", f"PATH_FIELDS_{proposal['tool_name']}"
            ).replace(
                "CASES[", f"CASES_{proposal['tool_name']}["
            ).replace(
                "def test_", f"def test_{proposal['tool_name']}_"
            )
            generated_oracle_sources.append(module_oracle)
            design_provenance.append({
                "proposal_id": proposal["proposal_id"],
                "specification_sha256": specification_design["specification_sha256"],
                "oracle_sha256": oracle_record["source_sha256"],
                "oracle_provenance": oracle_record["provenance"],
            })
        if generated_oracle_sources and len(generated_oracle_sources) == len(eligible):
            combined_source = "\n".join(generated_oracle_sources)
            oracle = TrustedIntegrationOracle(
                oracle_id=f"v82-independent-oracles:{batch_id}",
                requirements=tuple(requirements),
                test_source=combined_source,
                description=(
                    "Combined host-compiled oracles generated independently from "
                    "each persisted specification."
                ),
            )
            oracle_provenance = {
                "component": "combined_persisted_v82_oracles",
                "designs": design_provenance,
            }
    if oracle is None:
        result = {
            "status": "blocked",
            "failure_kind": "trusted_integration_oracle_unavailable",
            "detail": "No host-registered trusted integration oracle matches this validated proposal set.",
        }
        update_invention_batch(
            batch_id,
            status="integration_blocked",
            integration_status="blocked",
            integration_result=result,
        )
        return fetch_invention_batch(batch_id)

    sources = {
        f"{proposal['tool_name']}.py": invention["implementation"]
        for proposal, invention in eligible
    }
    source_hashes = {
        proposal["invention_id"]: proposal["artifact_sha256"]
        for proposal, _ in eligible
    }
    dependencies = sorted({
        dependency
        for _, invention in eligible
        for dependency in (
            ToolSpecification.model_validate(invention["specification"]).dependencies
        )
    })
    specifications = [
        ToolSpecification.model_validate(invention["specification"])
        for _, invention in eligible
    ]
    try:
        result = await asyncio.to_thread(
            run_experiment,
            next(iter(sources.values())),
            "",
            trusted_tests=oracle.test_source,
            timeout_seconds=min(
                item.sandbox_restrictions.get("timeout_seconds", 10)
                for item in specifications
            ),
            memory_mb=min(
                item.sandbox_restrictions.get("memory_mb", 128)
                for item in specifications
            ),
            cpu_limit=min(
                item.sandbox_restrictions.get("cpu_limit", 1.0)
                for item in specifications
            ),
            dependencies=dependencies,
            additional_sources=sources,
            run_generated_tests=False,
        )
    except (OSError, RuntimeError, TimeoutError, ValueError) as exc:
        result = SandboxResult(
            SandboxStatus.FAILED,
            detail=f"Integration sandbox raised {type(exc).__name__}.",
            failure_kind="integration_runner_exception",
        )
    passed = result.status == SandboxStatus.PASSED
    report_data = {
        "status": "passed" if passed else "failed",
        "oracle_description": oracle.description,
        "oracle_source": oracle.test_source,
        "oracle_source_sha256": oracle.source_sha256,
        "oracle_source_provenance": (
            oracle_provenance
        ),
        "sandbox_status": result.status.value,
        "failure_kind": result.failure_kind,
        "stdout": result.stdout[-4000:],
        "stderr": result.stderr[-4000:],
        "detail": result.detail,
        "proposal_ids": [proposal["proposal_id"] for proposal, _ in eligible],
    }
    insert_invention_integration_report(
        batch_id,
        status="passed" if passed else "failed",
        oracle_id=oracle.oracle_id,
        oracle_sha256=oracle.source_sha256,
        source_hashes=source_hashes,
        report=report_data,
    )
    update_invention_batch(
        batch_id,
        status="integration_passed" if passed else "integration_failed",
        integration_status="passed" if passed else "failed",
        integration_result={
            **report_data,
            "oracle_id": oracle.oracle_id,
            "oracle_sha256": oracle.source_sha256,
            "source_hashes": source_hashes,
        },
    )
    if not passed:
        return fetch_invention_batch(batch_id)

    submission_failures = False
    for proposal, invention in eligible:
        if proposal["status"] != "validated":
            continue
        try:
            set_invention_state(
                proposal["invention_id"],
                "awaiting_approval",
                version=invention["version"],
            )
            submit_for_approval(proposal["invention_id"], invention["version"])
            update_invention_proposal(
                proposal["proposal_id"],
                status="pending_approval",
                version=invention["version"],
                artifact_sha256=proposal["artifact_sha256"],
                error=None,
            )
        except (sqlite3.Error, ValueError) as exc:
            submission_failures = True
            update_invention_proposal(
                proposal["proposal_id"],
                status="failed",
                error=_failure_name(exc),
            )
    batch = fetch_invention_batch(batch_id)
    awaiting = any(
        item["status"] == "pending_approval" for item in batch["proposals"]
    )
    status = (
        "approval_submission_failed"
        if submission_failures else
        "partially_awaiting_approval"
        if awaiting and any(
            item["status"] in {"failed", "validation_failed", "blocked"}
            for item in batch["proposals"]
        ) else
        "awaiting_approval" if awaiting else
        "integration_passed"
    )
    update_invention_batch(batch_id, status=status)
    return fetch_invention_batch(batch_id)
