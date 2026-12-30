"""Explicit activation of approved, sandboxed generated tools."""
import hashlib
from pathlib import Path
import sqlite3

from pydantic import ValidationError

from agent_harness.approval.manager import ApprovalDecision
from agent_harness.approval.policies import validation_passed
from agent_harness.capabilities.models import CapabilityState
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.config import WORKSPACE
from agent_harness.experimentation.runner import execute_approved_tool
from agent_harness.experimentation.sandbox import available_container_runtime
from agent_harness.invention.specification import (
    ToolSpecification,
    path_access_for_schema,
)
from agent_harness.invention.tool_generator import (
    ToolGenerationError,
    static_security_check,
    validate_generated_artifacts,
)
from agent_harness.storage.repositories import (
    activate_invention_version,
    fetch_invention,
    fetch_latest_activatable_version,
    fetch_latest_approval,
    fetch_validation_report,
    list_active_inventions,
    fetch_invention_proposal_for_invention,
    set_invention_state,
)
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import (
    TOOL_REGISTRY,
    disable_tool,
    get_tool,
    register_tool,
    swap_tool,
    unregister_tool,
)


def _artifact_sha256(source: str | None) -> str:
    return hashlib.sha256((source or "").encode("utf-8")).hexdigest()


def _registry_matches_invention(tool: Tool, invention: dict) -> bool:
    return (
        tool.source == "invention"
        and tool.tags is not None
        and invention["invention_id"] in tool.tags
        and tool.version == invention["version"]
        and tool.artifact_sha256 == _artifact_sha256(invention["implementation"])
    )


def _tool_for(invention: dict) -> Tool:
    try:
        specification = ToolSpecification.model_validate(invention["specification"])
    except ValidationError as exc:
        raise ValueError(f"Stored invention specification is invalid: {exc}") from exc
    if (
        specification.invention_id != invention["invention_id"]
        or specification.version != invention["version"]
    ):
        raise ValueError("Stored specification does not match the approved invention version.")
    if specification.network_requirements:
        raise ValueError("Generated tools requiring network access cannot be activated.")
    path_access = path_access_for_schema(specification.inputs)
    if (
        specification.tool_name == "png_to_grayscale"
        and path_access != {
            "source_path": "read",
            "destination_path": "write",
        }
    ):
        raise ValueError(
            "PNG grayscale activation requires source_path read and "
            "destination_path write access within the sandbox workspace."
        )
    try:
        validate_generated_artifacts(
            invention["implementation"] or "",
            invention["tests"] or "",
            specification,
        )
    except ToolGenerationError as exc:
        raise ValueError(
            f"Stored generated artifact no longer satisfies its approved contract: {exc}"
        ) from exc
    findings = static_security_check(invention["implementation"] or "")
    if findings:
        raise ValueError("Generated source failed the security check: " + "; ".join(findings))
    if available_container_runtime() is None:
        raise ValueError(
            "Docker or Podman is required to activate generated tools; "
            "execution remains fail-closed."
        )
    restrictions = specification.sandbox_restrictions
    tool: Tool

    def execute(**arguments):
        return execute_approved_tool(
            invention["implementation"],
            arguments,
            specification.inputs,
            specification.outputs,
            WORKSPACE,
            timeout_seconds=restrictions.get("timeout_seconds", 10),
            memory_mb=restrictions.get("memory_mb", 128),
            cpu_limit=restrictions.get("cpu_limit", 1.0),
            verification_profile=specification.verification_profile,
            dependencies=tool.runtime_dependencies or [],
        )

    tags = ["generated", invention["invention_id"]]
    if specification.verification_profile:
        tags.append(f"verification:{specification.verification_profile}")
    tool = Tool(
        name=specification.tool_name,
        description=specification.description,
        parameters=specification.inputs,
        source="invention",
        executor=execute,
        execution_policy="auto",
        version=invention["version"],
        tags=tags,
        supported_operations=specification.functional_requirements,
        dependencies=[],
        permissions=[],
        output_expectations=specification.outputs,
        runtime_dependencies=list(specification.dependencies),
        artifact_sha256=_artifact_sha256(invention["implementation"]),
    )
    return tool


def _require_approved(invention_id: str, version: int | None = None) -> dict:
    if version is None:
        version = fetch_latest_activatable_version(invention_id)
    if version is None:
        current = fetch_invention(invention_id)
        if current is None:
            raise ValueError(f"Unknown invention: {invention_id}")
        version = current["version"]
    invention = fetch_invention(invention_id, version)
    if invention is None:
        raise ValueError(f"Unknown invention version: {invention_id} v{version}")
    report = fetch_validation_report(invention_id, version)
    approval = fetch_latest_approval(invention_id, version)
    if (
        report is None
        or not validation_passed(report["overall_assessment"])
        or not isinstance(report.get("test_results"), dict)
        or not report["test_results"].get("passed")
        or not isinstance(report.get("security_results"), dict)
        or report["security_results"].get("findings")
        or report.get("source_sha256") != invention.get("artifact_sha256")
    ):
        raise ValueError("Invention version must have matching passing validation.")
    if approval is None or approval["decision"] != ApprovalDecision.APPROVED.value:
        raise ValueError("Invention version requires explicit human approval before activation.")
    if invention["state"] not in {"approved", "disabled"}:
        raise ValueError("Only explicitly approved, inactive versions may be activated.")
    batch_proposal = fetch_invention_proposal_for_invention(
        invention_id, invention["version"]
    )
    if batch_proposal is not None:
        batch = batch_proposal["batch"]
        proposal = batch_proposal["proposal"]
        integration = batch.get("integration_result") or {}
        if (
            batch.get("integration_status") != "passed"
            or integration.get("source_hashes", {}).get(invention_id)
            != invention.get("artifact_sha256")
        ):
            raise ValueError(
                "The invention batch lacks passing integration validation for this artifact."
            )
        for dependency in proposal["dependencies"]:
            if dependency["kind"] != "capability":
                continue
            tool = get_tool(dependency["id"])
            capability = next(
                (
                    item for item in find_capabilities()
                    if item.capability_id == dependency["id"]
                    or item.name == dependency["id"]
                ),
                None,
            )
            tool_available = (
                tool is not None
                and tool.enabled
                and tool.execution_policy in {"auto", "approval"}
            )
            capability_available = (
                capability is not None
                and capability.state == CapabilityState.ACTIVE
            )
            if not (tool_available or capability_available):
                raise ValueError(
                    f"Required existing capability is not active: {dependency['id']}"
                )
    return invention


def activate_invention(invention_id: str, version: int | None = None) -> Tool:
    invention = _require_approved(invention_id, version)
    existing = get_tool(invention["name"])
    if existing is not None:
        if (
            existing.source != "invention"
            or not existing.tags
            or invention_id not in existing.tags
        ):
            raise ValueError(f"A tool named '{invention['name']}' is already registered.")
    tool = _tool_for(invention)
    if existing is not None:
        swap_tool(tool, existing)
    else:
        register_tool(tool)
    try:
        activate_invention_version(invention_id, invention["version"])
    except (sqlite3.Error, ValueError):
        if existing is not None:
            swap_tool(existing, tool)
        else:
            unregister_tool(tool.name)
        raise
    return tool


def deactivate_invention(invention_id: str) -> None:
    invention = fetch_invention(invention_id)
    if invention is None:
        raise ValueError(f"Unknown invention: {invention_id}")
    if invention["state"] != "active":
        raise ValueError("Invention is not active.")
    set_invention_state(invention_id, "disabled", version=invention["version"])
    registered = get_tool(invention["name"])
    if registered is not None and registered.source == "invention":
        disable_tool(invention["name"])


def load_active_inventions() -> list[str]:
    """Re-register persisted active tools for this process; never execute on host."""
    loaded: list[str] = []
    for invention in list_active_inventions():
        report = fetch_validation_report(invention["invention_id"], invention["version"])
        approval = fetch_latest_approval(invention["invention_id"], invention["version"])
        if (
            report is None
            or not validation_passed(report["overall_assessment"])
            or not isinstance(report.get("test_results"), dict)
            or not report["test_results"].get("passed")
            or not isinstance(report.get("security_results"), dict)
            or report["security_results"].get("findings")
            or report.get("source_sha256") != invention.get("artifact_sha256")
            or approval is None
            or approval["decision"] != ApprovalDecision.APPROVED.value
        ):
            raise ValueError(
                f"Active invention '{invention['name']}' lacks matching approved validation."
            )
        existing = get_tool(invention["name"])
        if existing is not None:
            if (
                existing.source == "invention"
                and existing.tags
                and invention["invention_id"] in existing.tags
            ):
                if not _registry_matches_invention(existing, invention):
                    raise ValueError(
                        f"Active invention '{invention['name']}' has a registered "
                        "artifact that differs from the persisted version."
                    )
                loaded.append(invention["invention_id"])
                continue
            raise ValueError(
                f"Active invention '{invention['name']}' conflicts with a registered tool."
            )
        tool = _tool_for(invention)
        register_tool(tool)
        loaded.append(invention["invention_id"])
    return loaded
