from agent_harness.tools.models import Tool
from agent_harness.tools.registry import (
    TOOL_REGISTRY, register_tool, get_tool, disable_tool, enable_tool,
    unregister_tool, replace_tool, get_tool_schemas,
)

def setup_function():
    TOOL_REGISTRY.clear()

def sample(name="sample"):
    return Tool(name, "sample tool", {"type": "object", "properties": {}},
                "test", lambda: "ok")

def test_register_and_lookup():
    tool = sample()
    register_tool(tool)
    assert get_tool("sample") is tool

def test_duplicate_rejected():
    register_tool(sample())
    try:
        register_tool(sample())
    except ValueError:
        pass
    else:
        raise AssertionError("Duplicate registration should fail.")

def test_enable_disable_and_schema_filter():
    register_tool(sample())
    disable_tool("sample")
    assert get_tool_schemas() == []
    enable_tool("sample")
    assert len(get_tool_schemas()) == 1

def test_replace_increments_version():
    register_tool(sample())
    replacement = sample()
    replace_tool(replacement)
    assert get_tool("sample").version == 2

def test_unregister():
    register_tool(sample())
    unregister_tool("sample")
    assert get_tool("sample") is None


def test_provider_tool_schema_omits_lacuna_local_path_metadata():
    register_tool(Tool(
        "read_path",
        "Read a workspace path.",
        {"type": "object", "properties": {
            "filename": {
                "type": "string",
                "format": "path",
                "x-lacuna-path-access": "read",
            },
        }},
        "invention",
        lambda filename: filename,
    ))

    schema = get_tool_schemas()[0]["function"]["parameters"]

    assert schema["properties"]["filename"] == {"type": "string"}
