"""Strategy registry."""
from agent_harness.strategies.models import Strategy

STRATEGY_REGISTRY: dict[str, Strategy] = {}


def register_strategy(strategy: Strategy) -> Strategy:
    STRATEGY_REGISTRY[strategy.strategy_id] = strategy
    return strategy


def list_strategies() -> list[Strategy]:
    return list(STRATEGY_REGISTRY.values())
