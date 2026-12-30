"""Sandbox runner facade."""
from pathlib import Path

from agent_harness.experimentation.sandbox import run_in_sandbox, run_generated_tool


def run_experiment(
    source: str,
    tests: str,
    *,
    trusted_tests: str,
    timeout_seconds: float = 10,
    memory_mb: int = 128,
    cpu_limit: float = 1.0,
    dependencies: list[str] | None = None,
    workspace_files: dict[str, bytes] | None = None,
    additional_sources: dict[str, str] | None = None,
    run_generated_tests: bool = True,
):
    return run_in_sandbox(
        source,
        tests,
        timeout_seconds,
        trusted_test_source=trusted_tests,
        dependencies=dependencies,
        workspace_files=workspace_files,
        additional_sources=additional_sources,
        run_generated_tests=run_generated_tests,
        memory_mb=memory_mb,
        cpu_limit=cpu_limit,
    )


def execute_approved_tool(
    source: str,
    arguments: dict,
    input_schema: dict,
    output_schema: dict,
    workspace: str | Path,
    *,
    timeout_seconds: float = 10,
    memory_mb: int = 128,
    cpu_limit: float = 1.0,
    verification_profile: str | None = None,
    dependencies: list[str] | None = None,
) -> str:
    return run_generated_tool(
        source,
        arguments,
        input_schema,
        output_schema,
        workspace,
        timeout_seconds=timeout_seconds,
        memory_mb=memory_mb,
        cpu_limit=cpu_limit,
        verification_profile=verification_profile,
        dependencies=dependencies,
    )
