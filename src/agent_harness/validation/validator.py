"""Independent validation reports."""
from datetime import datetime, timezone
from dataclasses import dataclass
import hashlib
from agent_harness.validation.requirements import default_requirements
from agent_harness.validation.scoring import overall_score


@dataclass
class ValidationReport:
    invention_id: str
    version: int
    requirements: list[str]
    test_results: dict
    security_results: dict
    performance: dict
    overall_assessment: str
    timestamp: str
    source_sha256: str = ""


def validate_invention(invention_id: str, version: int, source: str,
                       test_results: dict, security_findings: list[str],
                       performance: dict | None = None,
                       requirements: list[str] | None = None) -> ValidationReport:
    score = overall_score(security_findings, test_results)
    assessment = "passed" if score >= 1.0 and not security_findings else "failed"
    return ValidationReport(
        invention_id=invention_id,
        version=version,
        requirements=requirements or default_requirements(),
        test_results=test_results,
        security_results={"findings": security_findings},
        performance=performance or {},
        overall_assessment=assessment,
        timestamp=datetime.now(timezone.utc).isoformat(),
        source_sha256=hashlib.sha256(source.encode("utf-8")).hexdigest(),
    )
