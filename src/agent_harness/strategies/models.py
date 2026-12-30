"""Reusable strategy model."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid


@dataclass
class Strategy:
    name: str
    description: str
    applicable_problem_types: list[str]
    steps: list[str]
    strategy_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    prerequisites: list[str] = field(default_factory=list)
    required_capabilities: list[str] = field(default_factory=list)
    expected_outcomes: list[str] = field(default_factory=list)
    failure_conditions: list[str] = field(default_factory=list)
    version: int = 1
    state: str = "proposed"
    evaluation_history: list[dict] = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
