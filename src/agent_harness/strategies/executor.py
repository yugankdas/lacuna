"""Deterministic strategy step execution."""


def execute_strategy(strategy, capabilities: dict) -> dict:
    completed = []
    for step in strategy.steps:
        completed.append({"step": step, "status": "recorded"})
    return {"completed": completed, "capabilities": sorted(capabilities)}
