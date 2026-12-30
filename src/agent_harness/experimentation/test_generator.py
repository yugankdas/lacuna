"""Generated test artifact helpers."""
import json
import keyword
from typing import Any


def generate_test(name: str, arguments: dict[str, Any]) -> str:
    if not arguments:
        raise ValueError("Sample input arguments are required to test run.")
    if any(
        not isinstance(key, str)
        or not key.isidentifier()
        or keyword.iskeyword(key)
        for key in arguments
    ):
        raise ValueError("Test input names must be valid Python keyword arguments.")
    sample_arguments = json.loads(
        json.dumps(arguments, ensure_ascii=False, allow_nan=False)
    )
    invocation = ", ".join(
        f"{key}={value!r}" for key, value in sample_arguments.items()
    )
    return (
        "from tool import run\n"
        "\n"
        f"def test_{name}_is_callable():\n"
        "    assert callable(run)\n"
        f"    assert run({invocation}) is not None\n"
    )
