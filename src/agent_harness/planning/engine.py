"""Validated capability planning used before agent execution."""
import uuid
from pathlib import Path

from agent_harness.capabilities.models import CapabilityAnalysis
from agent_harness.config import MODEL, WORKSPACE
from agent_harness.planning.capability_mapper import map_capabilities
from agent_harness.planning.gap_reasoner import reason_about_gaps
from agent_harness.planning.input_resolver import resolve_workspace_inputs
from agent_harness.planning.invention_planner import plan_inventions
from agent_harness.planning.models import (
    AutonomousPlan,
    DecompositionStatus,
    GapAssessment,
    GapCategory,
    ObjectiveAnalysis,
    PlanValidationStatus,
    Subtask,
)
from agent_harness.planning.objective_analyzer import analyze_objective
from agent_harness.planning.plan_validator import validate_plan
from agent_harness.planning.semantic_decomposer import SemanticDecompositionError
from agent_harness.planning.task_decomposer import (
    decompose_tasks,
    decompose_tasks_semantically,
)


def _clarification_plan(
    objective: str,
    task_id: str,
    analysis: ObjectiveAnalysis,
) -> tuple[AutonomousPlan, CapabilityAnalysis]:
    plan = AutonomousPlan(
        plan_id=str(uuid.uuid4()),
        task_id=task_id,
        objective=objective,
        analysis=analysis,
        subtasks=[],
        mappings=[],
        gap_assessment=GapAssessment(
            GapCategory.AMBIGUOUS_OBJECTIVE,
            rationale="The objective lacks information needed for a safe plan.",
            confidence=1.0,
        ),
        decision="clarify",
        status="needs_clarification",
        decomposition_method="not_run",
        decomposition_status=DecompositionStatus.BLOCKED,
        planning_errors=list(analysis.clarification_questions),
    )
    return plan, CapabilityAnalysis([], {}, [])


def build_non_execution_plan(
    objective: str,
    task_id: str,
) -> tuple[AutonomousPlan, CapabilityAnalysis]:
    """Create metadata for explicit non-execution requests without task planning."""
    analysis = analyze_objective(objective)
    plan = AutonomousPlan(
        plan_id=str(uuid.uuid4()),
        task_id=task_id,
        objective=objective,
        analysis=analysis,
        subtasks=[],
        mappings=[],
        gap_assessment=GapAssessment(
            GapCategory.EXISTING_CAPABILITY,
            rationale="Capability execution planning is not applicable to this request.",
            confidence=1.0,
        ),
        decision="not_applicable",
        status="not_applicable",
        decomposition_method="not_applicable",
        decomposition_status=DecompositionStatus.NOT_APPLICABLE,
        validation_status=PlanValidationStatus.NOT_RUN,
    )
    return plan, CapabilityAnalysis([], {}, [])


def _blocked_plan(
    objective: str,
    task_id: str,
    analysis: ObjectiveAnalysis,
    error: str,
    *,
    method: str,
    provenance: dict | None = None,
) -> tuple[AutonomousPlan, CapabilityAnalysis]:
    plan = AutonomousPlan(
        plan_id=str(uuid.uuid4()),
        task_id=task_id,
        objective=objective,
        analysis=analysis,
        subtasks=[],
        mappings=[],
        gap_assessment=GapAssessment(
            GapCategory.INVALID_PLAN,
            rationale=(
                "Planning was blocked before capability mapping or invention: "
                + error
            ),
            confidence=1.0,
        ),
        decision="blocked",
        status="blocked",
        decomposition_method=method,
        decomposition_status=DecompositionStatus.BLOCKED,
        validation_status=PlanValidationStatus.FAILED,
        planning_errors=[error],
        decomposition_provenance=provenance,
    )
    return plan, CapabilityAnalysis([], {}, [])


def _complete_plan(
    objective: str,
    task_id: str,
    analysis: ObjectiveAnalysis,
    subtasks: list[Subtask],
    *,
    known_names: set[str] | None,
    decomposition_method: str,
    decomposition_status: DecompositionStatus,
    validation_status: PlanValidationStatus,
    provenance: dict | None = None,
) -> tuple[AutonomousPlan, CapabilityAnalysis]:
    mappings, capability_analysis = map_capabilities(objective, subtasks)
    assessment = reason_about_gaps(analysis, mappings, capability_analysis)
    batch_id, inventions = plan_inventions(
        objective,
        task_id,
        analysis,
        subtasks,
        mappings,
        assessment,
        known_names=known_names,
    )

    if inventions:
        decision, status = "invent", "planned"
    elif assessment.category in {
        GapCategory.GENUINELY_MISSING_TOOL,
        GapCategory.CAPABILITY_UNAVAILABLE,
        GapCategory.INVALID_PLAN,
    }:
        decision, status = "blocked", "blocked"
    else:
        decision, status = "execute", "planned"

    plan = AutonomousPlan(
        plan_id=str(uuid.uuid4()),
        task_id=task_id,
        objective=objective,
        analysis=analysis,
        subtasks=subtasks,
        mappings=mappings,
        gap_assessment=assessment,
        invention_plan=inventions[0] if inventions else None,
        decision=decision,
        status=status,
        invention_plans=inventions,
        invention_batch_id=batch_id if inventions else None,
        decomposition_method=decomposition_method,
        decomposition_status=decomposition_status,
        validation_status=validation_status,
        decomposition_provenance=provenance,
    )
    return plan, capability_analysis


def _prepare_analysis(objective: str, workspace: Path | None) -> ObjectiveAnalysis:
    return resolve_workspace_inputs(
        analyze_objective(objective),
        workspace or WORKSPACE,
    )


def build_autonomous_plan(
    objective: str,
    task_id: str,
    *,
    known_names: set[str] | None = None,
    workspace: Path | None = None,
) -> tuple[AutonomousPlan, object]:
    """Compatibility API limited to conservative single-file-action fallback."""
    analysis = _prepare_analysis(objective, workspace)
    if analysis.needs_clarification:
        return _clarification_plan(objective, task_id, analysis)
    try:
        subtasks = decompose_tasks(objective, analysis)
    except SemanticDecompositionError as exc:
        return _blocked_plan(
            objective,
            task_id,
            analysis,
            str(exc),
            method="regex_conservative",
        )
    validation = validate_plan(objective, analysis, subtasks)
    if not validation.valid:
        return _blocked_plan(
            objective,
            task_id,
            analysis,
            "; ".join(validation.errors),
            method="regex_conservative",
        )
    return _complete_plan(
        objective,
        task_id,
        analysis,
        validation.ordered_subtasks,
        known_names=known_names,
        decomposition_method="regex_conservative",
        decomposition_status=DecompositionStatus.FALLBACK,
        validation_status=PlanValidationStatus.PASSED,
    )


async def build_autonomous_plan_semantic(
    objective: str,
    task_id: str,
    *,
    client,
    model: str = MODEL,
    known_names: set[str] | None = None,
    workspace: Path | None = None,
) -> tuple[AutonomousPlan, object]:
    """Build only from a semantically proposed and deterministically validated DAG."""
    analysis = _prepare_analysis(objective, workspace)
    if analysis.needs_clarification:
        return _clarification_plan(objective, task_id, analysis)
    try:
        decomposition, validation = await decompose_tasks_semantically(
            objective,
            analysis,
            client=client,
            model=model,
        )
    except SemanticDecompositionError as exc:
        fallback_error = None
        if (
            exc.provenance
            and exc.provenance.get("provider_rate_limited") is True
        ):
            try:
                fallback_subtasks = decompose_tasks(objective, analysis)
            except SemanticDecompositionError as fallback_exc:
                fallback_error = str(fallback_exc)
            else:
                return _complete_plan(
                    objective,
                    task_id,
                    analysis,
                    fallback_subtasks,
                    known_names=known_names,
                    decomposition_method="regex_conservative",
                    decomposition_status=DecompositionStatus.FALLBACK,
                    validation_status=PlanValidationStatus.PASSED,
                    provenance={
                        "provider": "groq",
                        "provider_rate_limited": True,
                        "fallback_reason": str(exc),
                    },
                )
        return _blocked_plan(
            objective,
            task_id,
            analysis,
            str(exc),
            method="groq_semantic",
            provenance={
                **(exc.provenance or {}),
                **(
                    {"fallback_error": fallback_error}
                    if fallback_error
                    else {}
                ),
            },
        )
    if not validation.valid:
        return _blocked_plan(
            objective,
            task_id,
            analysis,
            "; ".join(validation.errors),
            method="groq_semantic",
            provenance=decomposition.provenance,
        )
    return _complete_plan(
        objective,
        task_id,
        analysis,
        decomposition.subtasks,
        known_names=known_names,
        decomposition_method="groq_semantic",
        decomposition_status=DecompositionStatus.COMPLETED,
        validation_status=PlanValidationStatus.PASSED,
        provenance=decomposition.provenance,
    )
