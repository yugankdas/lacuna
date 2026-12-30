"""Plan lifecycle operations."""
from agent_harness.planning.models import TaskPlan, StepStatus


class PlanningService:
    def revise(self, plan: TaskPlan, new_steps: list) -> TaskPlan:
        plan.steps = new_steps
        plan.revision += 1
        plan.status = "revised"
        return plan

    def mark_running(self, plan: TaskPlan, step_id: str) -> None:
        step = next((item for item in plan.steps if item.step_id == step_id), None)
        if step is None:
            raise ValueError("Unknown plan step")
        step.status = StepStatus.RUNNING
        step.attempts += 1

    def mark_completed(self, plan: TaskPlan, step_id: str) -> None:
        step = next((item for item in plan.steps if item.step_id == step_id), None)
        if step is None:
            raise ValueError("Unknown plan step")
        step.status = StepStatus.COMPLETED

    def mark_failed(self, plan: TaskPlan, step_id: str, failure: str) -> None:
        step = next((item for item in plan.steps if item.step_id == step_id), None)
        if step is None:
            raise ValueError("Unknown plan step")
        step.status = StepStatus.FAILED
        step.failure = failure
