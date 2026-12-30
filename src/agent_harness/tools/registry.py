"""Unified in-memory tool registry."""
from agent_harness.tools.models import Tool

TOOL_REGISTRY: dict[str, Tool] = {}
POLICIES = {"auto", "approval", "disabled"}

def register_tool(tool: Tool) -> None:
    if tool.name in TOOL_REGISTRY:
        raise ValueError(f"Tool already registered: {tool.name}")
    if tool.execution_policy not in POLICIES:
        raise ValueError(f"Invalid execution policy: {tool.execution_policy}")
    TOOL_REGISTRY[tool.name] = tool

def get_tool(name: str) -> Tool | None:
    return TOOL_REGISTRY.get(name)

def list_tools(source: str | None = None, enabled_only: bool = False) -> list[Tool]:
    tools = list(TOOL_REGISTRY.values())
    if source is not None:
        tools = [tool for tool in tools if tool.source == source]
    if enabled_only:
        tools = [tool for tool in tools if tool.enabled]
    return tools

def enable_tool(name: str) -> None:
    tool = get_tool(name)
    if tool is None:
        raise ValueError(f"Unknown tool: {name}")
    tool.enabled = True

def disable_tool(name: str) -> None:
    tool = get_tool(name)
    if tool is None:
        raise ValueError(f"Unknown tool: {name}")
    tool.enabled = False

def unregister_tool(name: str) -> None:
    if name not in TOOL_REGISTRY:
        raise ValueError(f"Unknown tool: {name}")
    del TOOL_REGISTRY[name]

def replace_tool(tool: Tool) -> None:
    existing = get_tool(tool.name)
    if existing is None:
        raise ValueError(f"Cannot replace unknown tool: {tool.name}")
    if tool.execution_policy not in POLICIES:
        raise ValueError(f"Invalid execution policy: {tool.execution_policy}")
    tool.version = existing.version + 1
    TOOL_REGISTRY[tool.name] = tool


def swap_tool(tool: Tool, expected_existing: Tool) -> None:
    """Atomically replace a registry entry if it still matches the expected object."""
    if tool.execution_policy not in POLICIES:
        raise ValueError(f"Invalid execution policy: {tool.execution_policy}")
    if TOOL_REGISTRY.get(tool.name) is not expected_existing:
        raise ValueError(f"Tool changed during version switch: {tool.name}")
    TOOL_REGISTRY[tool.name] = tool


def get_tool_schemas() -> list[dict]:
    def provider_schema(schema):
        if isinstance(schema, list):
            return [provider_schema(item) for item in schema]
        if not isinstance(schema, dict):
            return schema
        result = {
            key: provider_schema(value)
            for key, value in schema.items()
            if key != "x-lacuna-path-access"
            and not (key == "format" and value == "path")
        }
        return result

    return [
        {"type": "function", "function": {
            "name": tool.name, "description": tool.description,
            "parameters": provider_schema(tool.parameters),
        }}
        for tool in TOOL_REGISTRY.values() if tool.enabled
    ]

def inspect_registry() -> None:
    print("\n--- TOOL REGISTRY ---")
    for tool in TOOL_REGISTRY.values():
        status = "ENABLED" if tool.enabled else "DISABLED"
        print(
            f"{tool.name} | v{tool.version} | {status} | "
            f"source={tool.source} | policy={tool.execution_policy} | "
            f"tags={tool.tags}"
        )
    print(f"\nTotal registered tools: {len(TOOL_REGISTRY)}")
    print(f"Enabled tools: {len(list_tools(enabled_only=True))}")
