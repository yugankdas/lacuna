"""MCP server connection and tool discovery."""
from copy import deepcopy
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from agent_harness.config import MCP_SERVERS
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import register_tool

MAX_FETCH_RESULT_CHARS = 8_000


async def discover_mcp_tools(session: ClientSession, source: str) -> list[Tool]:
    discovered = []
    remote_tools = (await session.list_tools()).tools
    for remote_tool in remote_tools:
        async def execute_mcp_tool(_session=session, _tool_name=remote_tool.name, **args):
            tool_arguments = args
            fetch_was_capped = (
                _tool_name == "fetch"
                and isinstance(args.get("max_length"), int)
                and not isinstance(args.get("max_length"), bool)
                and args["max_length"] > MAX_FETCH_RESULT_CHARS
            )
            if fetch_was_capped:
                tool_arguments = {
                    **args,
                    "max_length": MAX_FETCH_RESULT_CHARS,
                }
            result = await _session.call_tool(
                _tool_name,
                arguments=tool_arguments,
            )
            text_parts = [
                item.text for item in result.content if hasattr(item, "text")
            ]
            output = "\n".join(text_parts)
            if result.is_error:
                raise RuntimeError(output or "MCP tool returned an error.")
            if fetch_was_capped:
                output += (
                    f"\n\n[Lacuna capped this fetch at "
                    f"{MAX_FETCH_RESULT_CHARS} characters for model context.]"
                )
            return output or "(MCP tool returned no text content.)"

        parameters = remote_tool.input_schema
        if remote_tool.name == "fetch":
            parameters = deepcopy(remote_tool.input_schema)
            max_length = parameters.get("properties", {}).get("max_length")
            if isinstance(max_length, dict):
                max_length["maximum"] = min(
                    max_length.get("maximum", MAX_FETCH_RESULT_CHARS),
                    MAX_FETCH_RESULT_CHARS,
                )
                max_length["default"] = min(
                    max_length.get("default", MAX_FETCH_RESULT_CHARS),
                    MAX_FETCH_RESULT_CHARS,
                )
                max_length["description"] = (
                    f"{max_length.get('description', 'Maximum number of characters to return.')} "
                    f"Lacuna caps this value at {MAX_FETCH_RESULT_CHARS} characters "
                    "to keep results within the model context."
                )
        discovered.append(Tool(
            name=remote_tool.name,
            description=remote_tool.description or "",
            parameters=parameters,
            source=source,
            executor=execute_mcp_tool,
            tags=["mcp"],
        ))
    return discovered

async def connect_mcp(stack: AsyncExitStack) -> list[str]:
    connected = []
    for server_name, (command, args) in MCP_SERVERS.items():
        params = StdioServerParameters(command=command, args=args)
        read_stream, write_stream = await stack.enter_async_context(stdio_client(params))
        session = await stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await session.initialize()
        tools = await discover_mcp_tools(session, source=f"mcp:{server_name}")
        for tool in tools:
            register_tool(tool)
        connected.extend(tool.name for tool in tools)
        print(f"[mcp] connected '{server_name}': {[tool.name for tool in tools]}")
    return connected
