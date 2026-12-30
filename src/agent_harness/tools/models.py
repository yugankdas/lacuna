"""Shared tool data models."""
from dataclasses import dataclass
from typing import Any, Callable

@dataclass
class Tool:
    name: str
    description: str
    parameters: dict
    source: str
    executor: Callable[..., Any]
    execution_policy: str = "auto"
    version: int = 1
    enabled: bool = True
    tags: list[str] | None = None
    supported_operations: list[str] | None = None
    dependencies: list[str] | None = None
    permissions: list[str] | None = None
    output_expectations: dict | None = None
    runtime_dependencies: list[str] | None = None
    artifact_sha256: str | None = None

@dataclass
class ToolResult:
    success: bool
    content: str
    error_type: str | None = None
    execution_id: str = ""
    duration_ms: float = 0.0
