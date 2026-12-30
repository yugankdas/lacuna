"""Map decomposed requirements to executable tools, capabilities, and strategies."""
import re

from agent_harness.capabilities.matcher import analyze_capabilities
from agent_harness.capabilities.models import CapabilityState
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.planning.models import (
    CapabilityMapping,
    OperationType,
    Subtask,
)
from agent_harness.strategies.registry import list_strategies
from agent_harness.tools.registry import list_tools


def _terms(value: str) -> set[str]:
    return {
        term for term in re.findall(r"[a-z0-9]+", value.lower())
        if len(term) > 2
    }


def _matching_strategies(requirement: str, objective: str = "") -> list[dict]:
    required = _terms(requirement)
    objective_terms = _terms(objective)
    if not required and not objective_terms:
        return []
    available_capabilities = {
        tool.name for tool in list_tools(enabled_only=True)
        if tool.execution_policy in {"auto", "approval"}
    }
    for capability in find_capabilities():
        state = getattr(capability.state, "value", capability.state)
        if state == CapabilityState.ACTIVE.value:
            available_capabilities.update(
                {capability.name, capability.capability_id}
            )
    matches = []
    for strategy in list_strategies():
        if strategy.state not in {"active", "validated"}:
            continue
        if not set(strategy.required_capabilities) <= available_capabilities:
            continue
        searchable = " ".join(
            [strategy.name, strategy.description, *strategy.applicable_problem_types]
        )
        terms = _terms(searchable)
        requirement_score = (
            len(required & terms) / len(required) if required else 0.0
        )
        objective_score = (
            len(objective_terms & terms) / len(objective_terms)
            if objective_terms else 0.0
        )
        score = max(requirement_score, objective_score)
        if score >= 0.6:
            matches.append({
                "strategy_id": strategy.strategy_id,
                "name": strategy.name,
                "score": round(score, 3),
            })
    return sorted(matches, key=lambda item: (-item["score"], item["name"]))


def map_capabilities(
    objective: str,
    subtasks: list[Subtask],
    *,
    available_permissions: set[str] | None = None,
) -> tuple[list[CapabilityMapping], object]:
    requirements = list(dict.fromkeys(
        requirement
        for subtask in subtasks
        if not (
            subtask.operation_type == OperationType.MODEL_REASONING
            and not subtask.requires_deterministic_execution
        )
        for requirement in subtask.requirements
    ))
    analysis = analyze_capabilities(
        objective,
        available_permissions,
        requirements=requirements,
    )
    mappings = []
    for subtask in subtasks:
        proposed_mode = (
            subtask.operation_type.value
            if subtask.operation_type is not None else "tool_execution"
        )
        if (
            subtask.operation_type != OperationType.MODEL_REASONING
            and subtask.reasoning_operations
        ):
            mappings.extend(
                CapabilityMapping(
                    requirement=requirement,
                    strategies=_matching_strategies(requirement, objective),
                    status="reasoning_available",
                    subtask_id=subtask.subtask_id,
                    execution_mode="model_reasoning",
                    verified_executable_coverage=False,
                    requires_deterministic_execution=False,
                    operation_type=OperationType.MODEL_REASONING,
                    proposed_execution_mode=proposed_mode,
                )
                for requirement in subtask.reasoning_operations
            )
        if (
            subtask.operation_type == OperationType.MODEL_REASONING
            and not subtask.requires_deterministic_execution
        ):
            mappings.append(CapabilityMapping(
                requirement=", ".join(
                    subtask.reasoning_operations or subtask.requirements
                ) or subtask.description,
                strategies=_matching_strategies(
                    subtask.description, objective
                ),
                status="reasoning_available",
                subtask_id=subtask.subtask_id,
                execution_mode="model_reasoning",
                verified_executable_coverage=False,
                requires_deterministic_execution=False,
                operation_type=subtask.operation_type,
                proposed_execution_mode=proposed_mode,
            ))
        for requirement in subtask.requirements:
            if (
                subtask.operation_type == OperationType.MODEL_REASONING
                and not subtask.requires_deterministic_execution
            ):
                continue
            match = analysis.matches[requirement]
            selected = match.selected
            candidates = [
                {
                    "name": item.name,
                    "source": item.source,
                    "status": item.status,
                    "score": item.score,
                    "reason": item.reason,
                }
                for item in match.candidates
            ]
            mappings.append(CapabilityMapping(
                requirement=requirement,
                selected=(
                    [{
                        "name": selected.name,
                        "source": selected.source,
                        "status": selected.status,
                        "score": selected.score,
                        "reason": selected.reason,
                    }]
                    if selected is not None else []
                ),
                candidates=candidates,
                strategies=_matching_strategies(requirement, objective),
                status=match.status,
                subtask_id=subtask.subtask_id,
                execution_mode="tool",
                verified_executable_coverage=(
                    selected is not None
                    and selected.status in {"available", "stale_metadata"}
                ),
                requires_deterministic_execution=(
                    subtask.requires_deterministic_execution
                ),
                operation_type=subtask.operation_type,
                proposed_execution_mode=proposed_mode,
            ))
    return mappings, analysis
