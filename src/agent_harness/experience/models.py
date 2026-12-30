"""Reusable experience model."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid


@dataclass
class Experience:
    objective: str
    classification: str
    content: dict = field(default_factory=dict)
    experience_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_id: str | None = None
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
