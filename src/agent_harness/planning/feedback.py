"""Execution feedback and replanning."""
from agent_harness.planning.models import TaskPlan


def apply_feedback(plan: TaskPlan, feedback: str) -> TaskPlan:
    if not feedback or not feedback.strip():
        return plan
    plan.status = "needs-replan"
    plan.revision += 1
    return plan
