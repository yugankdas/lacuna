"""Prompt and message helpers."""
from agent_harness.memory.manager import load_memory

MAX_TOOL_RESULT_CHARS = 8_000
_TOOL_RESULT_TRUNCATION_NOTICE = (
    "\n\n[Tool output truncated by Lacuna to fit the model context. "
    "Summarize only the returned portion; request a narrower result or "
    "continue from an offset if the tool supports it.]"
)

SYSTEM_PROMPT = """You are a helpful personal assistant.

Here is what you remember about the user:

{memory}

When you learn something new about the user, you can save it to memory using the save_memory tool.

Use concise, natural language for final answers. Use Markdown headings, lists, tables, or code blocks when they improve readability. Do not output raw JSON, tool payloads, or schemas unless the user explicitly requests a machine-readable format. When tools return structured data, explain the useful result in readable prose or a Markdown table. Tool output may be truncated to fit the model context; disclose when that limits the completeness of your answer."""

def initial_messages(user_message: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(memory=load_memory())},
        {"role": "user", "content": user_message},
    ]


def _value(item, key: str, default=None):
    if isinstance(item, dict):
        return item.get(key, default)
    return getattr(item, key, default)


def serialize_assistant_tool_calls(
    message, tool_calls=None, name_overrides: dict[str, str] | None = None
) -> dict:
    """Serialize only fields supported by Chat Completions tool-call messages."""
    calls = message.tool_calls if tool_calls is None else tool_calls
    serialized_calls = []
    for call in calls:
        function = _value(call, "function")
        call_id = _value(call, "id")
        name = _value(function, "name")
        if name_overrides is not None:
            name = name_overrides.get(call_id, name)
        serialized_calls.append({
            "id": call_id,
            "type": _value(call, "type") or "function",
            "function": {
                "name": name,
                "arguments": _value(function, "arguments") or "{}",
            },
        })

    content = _value(message, "content")
    serialized = {"role": "assistant", "tool_calls": serialized_calls}
    if content is not None:
        serialized["content"] = content
    return serialized


def serialize_tool_result(tool_call_id: str, content: str) -> dict:
    """Create the matching Chat Completions tool-result message."""
    if len(content) > MAX_TOOL_RESULT_CHARS:
        content = content[:MAX_TOOL_RESULT_CHARS] + _TOOL_RESULT_TRUNCATION_NOTICE
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "content": content,
    }


def limit_tool_result_messages(messages: list[dict]) -> list[dict]:
    """Bound tool results restored from old, potentially oversized checkpoints."""
    bounded_messages = []
    for message in messages:
        content = message.get("content")
        if message.get("role") == "tool" and isinstance(content, str):
            bounded_messages.append(
                serialize_tool_result(message.get("tool_call_id", ""), content)
            )
        else:
            bounded_messages.append(message)
    return bounded_messages
