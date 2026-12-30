"""Approval policy rules."""


def validation_passed(validation_assessment: str) -> bool:
    return validation_assessment.lower() == "passed"
