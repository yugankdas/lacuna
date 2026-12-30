"""Strategy invention helpers."""
from agent_harness.strategies.models import Strategy


def generate_strategy(name: str, description: str, problem_types: list[str]) -> Strategy:
    return Strategy(
        name=name,
        description=description,
        applicable_problem_types=problem_types,
        steps=["Inspect requirements", "Select capabilities", "Execute", "Evaluate evidence"],
    )
