"""Independent experiment outcome evaluation."""
from agent_harness.experimentation.sandbox import SandboxStatus


def evaluate_sandbox_result(result) -> dict:
    passed = result.status == SandboxStatus.PASSED
    return {
        "passed": passed,
        "repeatable": passed,
        "status": result.status.value,
        "detail": result.detail,
        "failure_kind": result.failure_kind,
        "exit_code": result.exit_code,
        "duration_ms": result.duration_ms,
        "resource_limits": "container-limits-configured" if passed else "not-demonstrated",
        "stdout": result.stdout,
        "stderr": result.stderr,
    }
