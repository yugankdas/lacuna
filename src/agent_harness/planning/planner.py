"""Deterministic planning helpers."""
from agent_harness.planning.models import PlanStep, TaskPlan


def decompose_objective(objective: str) -> TaskPlan:
    """Create a conservative three-phase plan; execution evidence controls completion."""
    understand = PlanStep("Understand requirements and constraints", "Requirements are explicit.")
    discover = PlanStep(
        "Discover capabilities needed to execute the objective",
        "Required capabilities and gaps are identified.",
        dependencies=[understand.step_id],
    )
    execute = PlanStep(
        "Execute with selected capabilities",
        "Each requirement has demonstrable execution evidence.",
        dependencies=[discover.step_id],
    )
    evaluate = PlanStep(
        "Evaluate outcome and record an experience",
        "A classification and evidence summary are persisted.",
        dependencies=[execute.step_id],
    )
    return TaskPlan(objective=objective, steps=[understand, discover, execute, evaluate])
