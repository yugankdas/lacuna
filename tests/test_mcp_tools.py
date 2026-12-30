from copy import deepcopy
from types import SimpleNamespace

import pytest

from agent_harness.tools.mcp_tools import (
    MAX_FETCH_RESULT_CHARS,
    discover_mcp_tools,
)


@pytest.mark.asyncio
async def test_fetch_tool_schema_and_execution_bound_requested_result_size():
    schema = {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "max_length": {
                "type": "integer",
                "default": 5000,
                "maximum": 999999,
                "description": "Maximum number of characters to return.",
            },
        },
        "required": ["url"],
    }
    captured = {}

    class FakeSession:
        async def list_tools(self):
            return SimpleNamespace(tools=[SimpleNamespace(
                name="fetch",
                description="Fetch a URL.",
                input_schema=deepcopy(schema),
            )])

        async def call_tool(self, name, arguments):
            captured["name"] = name
            captured["arguments"] = arguments
            return SimpleNamespace(
                content=[SimpleNamespace(text="Fetched page excerpt.")],
                is_error=False,
            )

    tools = await discover_mcp_tools(FakeSession(), source="mcp:fetch")
    fetch = tools[0]

    assert fetch.parameters["properties"]["max_length"]["maximum"] == (
        MAX_FETCH_RESULT_CHARS
    )
    assert schema["properties"]["max_length"]["maximum"] == 999999
    output = await fetch.executor(
        url="https://example.test/",
        max_length=200000,
    )

    assert captured["name"] == "fetch"
    assert captured["arguments"]["max_length"] == MAX_FETCH_RESULT_CHARS
    assert "capped this fetch" in output
