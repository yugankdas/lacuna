"""Host-owned compilation of designed cases into an independent test oracle."""
import ast
import hashlib
import json

from agent_harness.invention.specification import (
    ToolSpecification,
    path_access_for_schema,
)
from agent_harness.validation.contract_test_factory import case_file_runner_source


class OracleGenerationError(ValueError):
    def __init__(self, message: str):
        super().__init__(message)
        self.stage = "oracle"


def generate_trusted_oracle(specification: ToolSpecification) -> tuple[str, dict]:
    """Compile specification cases without accepting or inspecting implementation code."""
    cases = specification.test_cases
    if not cases:
        raise OracleGenerationError("Cannot generate an oracle without designed cases.")
    cases_json = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    embedded_cases = repr(cases_json)
    lines = [
        "import base64",
        "import json",
        "import tempfile",
        "from pathlib import Path",
        "from tool import run",
        "",
        f"CASES = json.loads({embedded_cases})",
        "",
    ]
    lines.extend(case_file_runner_source(
        list(path_access_for_schema(specification.inputs)),
        list(specification.inputs.get("properties", {})),
    ).rstrip().splitlines())
    lines.extend((
        "",
        "def _assert_case(case):",
        '    if "expected_error" in case:',
        "        try:",
        "            _run_case(case)",
        "        except (TypeError, ValueError, OSError, RuntimeError) as error:",
        '            assert case["expected_error"].lower() in str(error).lower()',
        "            return",
        '        raise AssertionError("invalid input was not rejected")',
        "    actual = _run_case(case)",
        '    assert actual == case["expected_output"], "unexpected tool output"',
        "",
    ))
    counts: dict[str, int] = {}
    for index, case in enumerate(cases):
        category = case["category"]
        counts[category] = counts.get(category, 0) + 1
        lines.extend((
            f"def test_{category}_{index + 1}():",
            f"    _assert_case(CASES[{index}])",
            "",
        ))
    source = "\n".join(lines)
    validate_trusted_oracle(source, cases)
    return source, {
        "component": "host_structured_case_oracle_compiler",
        "case_count": len(cases),
        "category_counts": counts,
        "source_sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
    }


def validate_trusted_oracle(source: str, cases: list[dict]) -> None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OracleGenerationError(f"Trusted oracle is invalid Python: {exc.msg}") from exc

    imports_tool_run = False
    function_names: set[str] = set()
    has_runner = False
    has_assertion = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(
                alias.name not in {"base64", "json", "tempfile"}
                for alias in node.names
            ):
                raise OracleGenerationError("Trusted oracle imports an unsupported module.")
        elif isinstance(node, ast.ImportFrom):
            if (
                node.module == "tool"
                and len(node.names) == 1
                and node.names[0].name == "run"
            ):
                imports_tool_run = True
            elif (
                node.module == "pathlib"
                and len(node.names) == 1
                and node.names[0].name == "Path"
            ):
                pass
            else:
                raise OracleGenerationError("Trusted oracle imports an unsupported module.")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith("test_"):
                function_names.add(node.name)
            if node.name == "_assert_case":
                has_runner = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in {"eval", "exec", "compile", "__import__", "open"}:
                raise OracleGenerationError(
                    f"Trusted oracle uses a forbidden call: {node.func.id}."
                )
        elif isinstance(node, ast.Assert):
            has_assertion = True

    required_categories = {"normal", "boundary", "malformed", "adversarial"}
    for category in required_categories:
        expected = sum(case["category"] == category for case in cases)
        actual = sum(name.startswith(f"test_{category}_") for name in function_names)
        if actual != expected:
            raise OracleGenerationError(
                f"Trusted oracle does not cover every {category} case."
            )
    if not imports_tool_run or not has_runner or not has_assertion:
        raise OracleGenerationError(
            "Trusted oracle must import and exercise run with assertions."
        )
