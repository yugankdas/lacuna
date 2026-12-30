"""Invention lifecycle record."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
import uuid


@dataclass
class Invention:
    kind: str
    name: str
    rationale: str
    specification: dict
    implementation: str = ""
    tests: str = ""
    state: str = "proposed"
    version: int = 1
    invention_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
