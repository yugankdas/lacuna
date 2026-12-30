"""Persistent, validation-gated human approval workflow."""
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
import uuid

from agent_harness.approval.policies import validation_passed
from agent_harness.storage.repositories import (
    fetch_invention,
    fetch_latest_approval,
    fetch_latest_pending_version,
    fetch_validation_report,
    create_pending_approval,
    create_revalidation_pending_approval,
    list_pending_approvals,
    record_human_approval_decision,
)


class ApprovalDecision(str, Enum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"
    MODIFICATION_REQUESTED = "modification_requested"


@dataclass
class ApprovalRecord:
    invention_id: str
    version: int
    decision: ApprovalDecision
    reason: str = ""
    approver: str = "human"
    decision_id: str = ""
    created_at: str = ""


def _record(
    invention_id: str,
    version: int,
    decision: ApprovalDecision,
    reason: str,
    approver: str = "human",
) -> ApprovalRecord:
    return ApprovalRecord(
        invention_id=invention_id,
        version=version,
        decision=decision,
        reason=reason,
        approver=approver,
        decision_id=str(uuid.uuid4()),
        created_at=datetime.now(timezone.utc).isoformat(),
    )


def _require_validated_invention(
    invention_id: str,
    *,
    pending: bool,
    version: int | None = None,
) -> dict:
    if version is None:
        if pending:
            version = fetch_latest_pending_version(invention_id)
        if version is None:
            current = fetch_invention(invention_id)
            if current is None:
                raise ValueError(f"Unknown invention: {invention_id}")
            version = current["version"]
    if version is None:
        raise ValueError(f"No matching invention version found: {invention_id}")
    invention = fetch_invention(invention_id, version)
    if invention is None:
        raise ValueError(f"Unknown invention version: {invention_id} v{version}")
    report = fetch_validation_report(invention_id, version)
    if report is None or not validation_passed(report["overall_assessment"]):
        raise ValueError("Only inventions with a passing validation report may be approved.")
    if report["source_sha256"] != invention["artifact_sha256"]:
        raise ValueError("Validation report does not match the stored artifact hash.")
    if pending:
        latest = fetch_latest_approval(invention_id, version)
        if (
            invention["state"] != "awaiting_approval"
            or latest is None
            or latest["decision"] != ApprovalDecision.PENDING.value
        ):
            raise ValueError("Invention is not awaiting human approval.")
    return invention


def submit_for_approval(invention_id: str, version: int) -> ApprovalRecord:
    record = _record(
        invention_id, version, ApprovalDecision.PENDING, "",
    )
    create_pending_approval(record)
    return record


def resubmit_for_approval_after_revalidation(
    invention_id: str, version: int
) -> ApprovalRecord:
    record = _record(
        invention_id, version, ApprovalDecision.PENDING, "",
    )
    create_revalidation_pending_approval(record)
    return record


def approve(
    invention_id: str,
    reason: str = "",
    *,
    version: int | None = None,
) -> ApprovalRecord:
    invention = _require_validated_invention(
        invention_id, pending=True, version=version
    )
    record = _record(
        invention_id, invention["version"], ApprovalDecision.APPROVED, reason
    )
    record_human_approval_decision(record, invention_state="approved")
    return record


def reject(
    invention_id: str,
    reason: str = "",
    *,
    version: int | None = None,
) -> ApprovalRecord:
    invention = _require_validated_invention(
        invention_id, pending=True, version=version
    )
    record = _record(
        invention_id, invention["version"], ApprovalDecision.REJECTED, reason
    )
    record_human_approval_decision(record, invention_state="rejected")
    return record


def request_modifications(
    invention_id: str,
    reason: str,
    approver: str = "human",
    *,
    version: int | None = None,
) -> ApprovalRecord:
    if not reason.strip():
        raise ValueError("A reason is required when requesting modifications.")
    invention = _require_validated_invention(
        invention_id, pending=True, version=version
    )
    record = _record(
        invention_id,
        invention["version"],
        ApprovalDecision.MODIFICATION_REQUESTED,
        reason,
        approver,
    )
    record_human_approval_decision(
        record, invention_state="modification_requested"
    )
    return record


def list_approval_queue() -> list[ApprovalRecord]:
    return [
        ApprovalRecord(
            invention_id=row["invention_id"],
            version=row["version"],
            decision=ApprovalDecision(row["decision"]),
            reason=row["reason"] or "",
            approver=row["approver"] or "human",
            decision_id=row["decision_id"],
            created_at=row["created_at"],
        )
        for row in list_pending_approvals()
    ]
