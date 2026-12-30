"""Capability metadata and gap models."""
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
import uuid


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CapabilityState(str, Enum):
    PROPOSED = "proposed"
    EXPERIMENTAL = "experimental"
    VALIDATED = "validated"
    AWAITING_APPROVAL = "awaiting_approval"
    ACTIVE = "active"
    DISABLED = "disabled"
    DEPRECATED = "deprecated"
    REJECTED = "rejected"


@dataclass
class Capability:
    name: str
    description: str
    category: str
    capability_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    input_requirements: dict = field(default_factory=dict)
    output_expectations: dict = field(default_factory=dict)
    dependencies: list[str] = field(default_factory=list)
    implementation: str | None = None
    version: int = 1
    validation_status: str = "unvalidated"
    performance_metrics: dict = field(default_factory=dict)
    reliability_metrics: dict = field(default_factory=dict)
    permissions: list[str] = field(default_factory=list)
    supported_operations: list[str] = field(default_factory=list)
    state: CapabilityState = CapabilityState.PROPOSED
    created_at: str = field(default_factory=_now)


@dataclass
class CapabilityGap:
    requirement: str
    gap_type: str
    reason: str
    confidence: float
    existing_candidates: list[str] = field(default_factory=list)


@dataclass
class CapabilityCandidate:
    name: str
    source: str
    status: str
    score: float
    reason: str = ""
    metadata: str = ""

    @property
    def available(self) -> bool:
        return self.status in {"available", "approval_required", "stale_metadata"}


@dataclass
class RequirementMatch:
    requirement: str
    candidates: list[CapabilityCandidate] = field(default_factory=list)

    @property
    def selected(self) -> CapabilityCandidate | None:
        return next((candidate for candidate in self.candidates if candidate.available), None)

    @property
    def status(self) -> str:
        if self.selected is not None:
            return self.selected.status
        statuses = {candidate.status for candidate in self.candidates}
        for status in (
            "missing_dependency",
            "stale_metadata",
            "insufficient_permission",
            "disabled",
            "not_active",
        ):
            if status in statuses:
                return status
        return "missing"


@dataclass
class CapabilityAnalysis:
    requirements: list[str]
    matches: dict[str, RequirementMatch]
    gaps: list[CapabilityGap]
