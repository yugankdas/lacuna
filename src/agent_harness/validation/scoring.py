"""Validation scoring."""


def overall_score(security_findings: list[str], sandbox_evaluation: dict) -> float:
    if security_findings:
        return 0.0
    return 1.0 if sandbox_evaluation.get("passed") else 0.0
