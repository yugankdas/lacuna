"""Classify capability findings before deciding whether invention is justified."""
from agent_harness.planning.models import (
    CapabilityMapping,
    GapAssessment,
    GapCategory,
    ObjectiveAnalysis,
    OperationType,
)


def reason_about_gaps(
    analysis: ObjectiveAnalysis,
    mappings: list[CapabilityMapping],
    capability_analysis,
) -> GapAssessment:
    if analysis.needs_clarification:
        return GapAssessment(
            GapCategory.AMBIGUOUS_OBJECTIVE,
            rationale="The objective lacks information needed for a safe plan.",
            confidence=1.0,
        )

    gaps = capability_analysis.gaps
    missing_tools = [gap for gap in gaps if gap.gap_type == "missing tool"]
    unavailable = [gap for gap in gaps if gap.gap_type != "missing tool"]
    if unavailable:
        return GapAssessment(
            GapCategory.CAPABILITY_UNAVAILABLE,
            requirements=[gap.requirement for gap in unavailable],
            rationale="A matching capability exists but is disabled, unauthorized, or unavailable.",
            confidence=1.0,
        )

    missing_workflows = {
        mapping.requirement
        for mapping in mappings
        if mapping.status == "missing" and mapping.strategies
    }
    uncovered_tools = [
        gap for gap in missing_tools
        if gap.requirement not in missing_workflows
    ]
    if missing_tools and not uncovered_tools:
        return GapAssessment(
            GapCategory.MISSING_WORKFLOW,
            requirements=sorted(missing_workflows),
            rationale=(
                "A registered reusable strategy covers the workflow; compose its "
                "declared capabilities rather than inventing a tool."
            ),
            confidence=0.85,
        )

    if uncovered_tools:
        all_requirements = [gap.requirement for gap in uncovered_tools]
        confidence = min(gap.confidence for gap in uncovered_tools)
        actionable = bool(analysis.goals) and confidence >= 0.75
        return GapAssessment(
            GapCategory.GENUINELY_MISSING_TOOL,
            requirements=all_requirements,
            rationale="No enabled registered tool or active capability covers this operation.",
            confidence=confidence,
            invention_warranted=actionable,
        )

    composed_count = sum(
        item.verified_executable_coverage
        or (
            item.operation_type == OperationType.MODEL_REASONING
            and item.status == "reasoning_available"
            and not item.requires_deterministic_execution
        )
        or bool(item.strategies)
        for item in mappings
    )
    if mappings and composed_count < len(mappings):
        return GapAssessment(
            GapCategory.CAPABILITY_UNAVAILABLE,
            requirements=[
                item.requirement for item in mappings
                if not item.verified_executable_coverage
                and not (
                    item.operation_type == OperationType.MODEL_REASONING
                    and item.status == "reasoning_available"
                    and not item.requires_deterministic_execution
                )
            ],
            rationale=(
                "At least one operation lacks verified executable coverage; "
                "model reasoning cannot replace a required deterministic capability."
            ),
            confidence=1.0,
        )
    if composed_count > 1:
        return GapAssessment(
            GapCategory.COMBINABLE_CAPABILITIES,
            requirements=[item.requirement for item in mappings],
            rationale=(
                "Verified capabilities, registered strategies, and explicitly "
                "bounded model reasoning cover the subtasks and can be composed."
            ),
            confidence=0.95,
        )
    return GapAssessment(
        GapCategory.EXISTING_CAPABILITY,
        requirements=[item.requirement for item in mappings],
        rationale=(
            "The objective is covered by an enabled capability or explicitly "
            "bounded model reasoning."
            if mappings else
            "No tool-specific capability is required; leave the request to normal agent execution."
        ),
        confidence=0.9 if mappings else analysis.confidence,
    )
