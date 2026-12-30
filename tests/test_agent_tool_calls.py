import copy
import json
import re
import uuid
from types import SimpleNamespace

import httpx
import pytest
from groq import BadRequestError, RateLimitError

from agent_harness.capabilities.registry import CAPABILITY_REGISTRY
from agent_harness.capabilities.models import CapabilityAnalysis
from agent_harness.invention import groq_retry
from agent_harness.planning.models import (
    AutonomousPlan,
    CapabilityMapping,
    DecompositionStatus,
    GapAssessment,
    GapCategory,
    PlanValidationStatus,
)
from agent_harness.planning.objective_analyzer import analyze_objective
from agent_harness.runtime import agent
from agent_harness.runtime.messages import (
    MAX_TOOL_RESULT_CHARS,
    limit_tool_result_messages,
)
from agent_harness.storage import database
from agent_harness.tools import executor, local_tools
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import TOOL_REGISTRY, register_tool


def tool_call(call_id, name, arguments):
    return SimpleNamespace(
        id=call_id,
        type="function",
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def response(*calls, content=None):
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=content, tool_calls=list(calls) or None)
        )]
    )


class MockCompletions:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    async def create(self, **kwargs):
        self.requests.append(copy.deepcopy(kwargs))
        value = self.responses.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


@pytest.fixture
def agent_harness(monkeypatch, tmp_path):
    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "agent.sqlite3")
    database.initialize_database()
    with database.get_connection() as connection:
        for task_id in ("test-task", "existing-task"):
            connection.execute(
                """INSERT INTO tasks
                   (task_id, description, status, created_at, updated_at)
                   VALUES (?, ?, 'running', 'test', 'test')""",
                (task_id, task_id),
            )
    TOOL_REGISTRY.clear()
    CAPABILITY_REGISTRY.clear()
    monkeypatch.setattr(local_tools, "WORKSPACE", tmp_path)
    local_tools.register_local_tools()

    saved_checkpoints = []
    statuses = []
    executions = []

    monkeypatch.setattr(agent, "create_task", lambda _description: "test-task")
    monkeypatch.setattr(agent, "update_task_status", lambda _task, status: statuses.append(status))
    monkeypatch.setattr(agent, "insert_plan", lambda _plan: None)
    monkeypatch.setattr(agent, "record_experience", lambda _experience: None)
    monkeypatch.setattr(agent, "initial_messages", lambda prompt: [{"role": "user", "content": prompt}])
    monkeypatch.setattr(agent, "save_checkpoint", lambda _task, messages: saved_checkpoints.append(copy.deepcopy(messages)))
    monkeypatch.setattr(agent, "insert_execution", lambda result, name, task: executions.append((result, name, task)))
    monkeypatch.setattr(executor, "insert_execution", lambda *_args: None)

    async def execution_plan_fixture(objective, task_id, **_kwargs):
        mappings = []
        for tool_name, pattern, requirement in (
            ("read_file", r"\bread\b", "read file"),
            ("write_file", r"\b(?:write|create|save)\b", "write file"),
            ("list_files", r"\blist\b", "list files"),
        ):
            if re.search(pattern, objective, re.IGNORECASE):
                mappings.append(CapabilityMapping(
                    requirement=requirement,
                    selected=[{"name": tool_name}],
                    status="available",
                    subtask_id=tool_name,
                    verified_executable_coverage=True,
                ))
        plan = AutonomousPlan(
            plan_id=str(uuid.uuid4()),
            task_id=task_id,
            objective=objective,
            analysis=analyze_objective(objective),
            subtasks=[],
            mappings=mappings,
            gap_assessment=GapAssessment(
                GapCategory.EXISTING_CAPABILITY,
                rationale="The runtime execution test uses a stub plan.",
                confidence=1.0,
            ),
            decomposition_method="test_fixture",
            decomposition_status=DecompositionStatus.COMPLETED,
            validation_status=PlanValidationStatus.PASSED,
        )
        return plan, CapabilityAnalysis([], {}, [])

    monkeypatch.setattr(agent, "build_autonomous_plan_semantic", execution_plan_fixture)

    return SimpleNamespace(
        statuses=statuses,
        checkpoints=saved_checkpoints,
        executions=executions,
        workspace=tmp_path,
    )


def attach_responses(monkeypatch, responses):
    completions = MockCompletions(responses)
    mock_client = SimpleNamespace(
        chat=SimpleNamespace(completions=completions)
    )
    monkeypatch.setattr(agent, "client", mock_client)
    return completions


def test_json_answer_is_rendered_as_readable_text_unless_requested():
    raw = json.dumps({
        ".png": {"count": 2, "total_size": 5_459_800},
        ".txt": {"count": 1, "total_size": 38},
    })

    readable = agent._present_answer(
        raw,
        "List files and summarize their extensions and sizes.",
    )

    assert readable.startswith("File summary by extension:")
    assert ".png: 2 files, 5,459,800 bytes total" in readable
    assert ".txt: 1 file, 38 bytes total" in readable
    assert agent._present_answer(
        raw,
        "Return the summary as JSON.",
    ) == raw
    assert agent._present_answer(
        raw,
        "Do not output JSON; summarize the result.",
    ).startswith("File summary by extension:")


@pytest.mark.asyncio
async def test_valid_read_file_call(agent_harness, monkeypatch):
    (agent_harness.workspace / "hello.txt").write_text("hello", encoding="utf-8")
    call = tool_call("read-id", "read_file", '{"filename":"hello.txt"}')
    attach_responses(monkeypatch, [response(call), response(content="read")])

    assert await agent.run_agent("read hello.txt") == "read"

    request_messages = agent.client.chat.completions.requests[1]["messages"]
    assert request_messages[-2]["role"] == "assistant"
    assert request_messages[-2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert request_messages[-1] == {
        "role": "tool", "tool_call_id": "read-id", "content": "hello",
    }


@pytest.mark.asyncio
async def test_runtime_retries_rate_limited_tool_followup(
    agent_harness, monkeypatch
):
    (agent_harness.workspace / "hello.txt").write_text("hello", encoding="utf-8")
    call = tool_call("read-id", "read_file", '{"filename":"hello.txt"}')
    rate_limit = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "0"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    completions = attach_responses(
        monkeypatch,
        [response(call), rate_limit, response(content="read")],
    )
    delays = []

    async def record_sleep(delay):
        delays.append(delay)

    async def execution_request(*_args, **_kwargs):
        return SimpleNamespace(intent=agent.RequestIntent.EXECUTE)

    monkeypatch.setattr(agent, "understand_request", execution_request)
    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    assert await agent.run_agent("read hello.txt") == "read"
    assert len(completions.requests) == 3
    assert delays == [groq_retry._MIN_RATE_LIMIT_DELAY_SECONDS]


@pytest.mark.asyncio
async def test_runtime_reports_tool_failure_when_followup_rate_limit_exhausts(
    agent_harness, monkeypatch
):
    call = tool_call("read-id", "read_file", '{"filename":"missing.ics"}')
    rate_limit = RateLimitError(
        "Rate limit reached.",
        response=httpx.Response(
            429,
            headers={"retry-after": "0"},
            request=httpx.Request("POST", "https://api.groq.com"),
        ),
        body={"error": {"message": "Rate limit reached."}},
    )
    completions = attach_responses(
        monkeypatch, [response(call), *([rate_limit] * 4)]
    )

    async def record_sleep(_delay):
        return None

    async def execution_request(*_args, **_kwargs):
        return SimpleNamespace(intent=agent.RequestIntent.EXECUTE)

    monkeypatch.setattr(agent, "understand_request", execution_request)
    monkeypatch.setattr(groq_retry, "async_sleep", record_sleep)

    with pytest.raises(
        agent.AgentExecutionError,
        match=r"read_file: FileNotFoundError - No file named 'missing.ics'",
    ):
        await agent.run_agent("read missing.ics")

    assert len(completions.requests) == (
        2 + groq_retry.MAX_RATE_LIMIT_RETRIES
    )


@pytest.mark.asyncio
async def test_question_needing_workspace_access_uses_workflow_pipeline(
    agent_harness, monkeypatch
):
    (agent_harness.workspace / "hello.txt").write_text("hello", encoding="utf-8")
    route = response(content="WORKFLOW")
    call = tool_call("read-id", "read_file", '{"filename":"hello.txt"}')
    completions = attach_responses(
        monkeypatch, [route, response(call), response(content="Read completed.")]
    )

    answer = await agent.run_agent("Can you read hello.txt?")

    assert answer == "Read completed."
    assert len(completions.requests) == 3
    assert "tools" not in completions.requests[0]
    assert completions.requests[1]["tools"]


@pytest.mark.asyncio
async def test_binary_png_is_blocked_before_text_reader_runs(agent_harness, monkeypatch):
    image = agent_harness.workspace / "image.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\nnot text")
    monkeypatch.setattr(
        local_tools, "read_file",
        lambda **_arguments: pytest.fail("Binary data reached the text reader."),
    )

    result = await executor.call_tool("read_file", {"filename": "image.png"})

    assert result.success is False
    assert result.error_type == "BinaryFileReadBlocked"
    assert "inspect_png" in result.content
    inspector = TOOL_REGISTRY["inspect_png"]
    assert inspector.runtime_dependencies == ["Pillow==13.0.0"]


@pytest.mark.asyncio
async def test_empty_run_agent_does_not_create_task(agent_harness, monkeypatch):
    monkeypatch.setattr(agent, "client", SimpleNamespace())
    monkeypatch.setattr(
        agent, "create_task",
        lambda _message: pytest.fail("Empty submission must not create a task."),
    )
    monkeypatch.setattr(
        agent, "analyze_capabilities",
        lambda _message: pytest.fail("Empty submission must not analyze capabilities."),
    )
    assert await agent.run_agent(" \n\t ") == ""
    assert agent_harness.statuses == []


@pytest.mark.asyncio
async def test_conversational_question_is_answered_without_planning_or_tools(
    agent_harness, monkeypatch
):
    completions = attach_responses(
        monkeypatch,
        [response(content=(
            "DIRECT\nUTC is a fixed global time standard; local time depends on a time zone."
        ))],
    )
    monkeypatch.setattr(
        agent,
        "build_autonomous_plan_semantic",
        lambda *_args, **_kwargs: pytest.fail(
            "A direct answer must not enter workflow planning."
        ),
    )
    events = []

    answer = await agent.run_agent(
        "What is the difference between UTC and local time?",
        invocation_source="web",
        event_callback=events.append,
    )

    assert answer.startswith("UTC is a fixed global time standard")
    assert agent_harness.statuses == ["completed"]
    assert len(completions.requests) == 1
    assert "tools" not in completions.requests[0]
    assert "response_format" not in completions.requests[0]
    assert events[-1]["event_type"] == "assistant"
    assert events[-1]["details"] == {"mode": "direct"}
    assert any(
        event["details"].get("stage") == "request_routing"
        for event in events
    )


@pytest.mark.asyncio
async def test_workflow_progress_is_emitted_before_request_interpretation(
    agent_harness, monkeypatch
):
    events = []
    monkeypatch.setattr(agent, "client", SimpleNamespace())

    async def workflow_route(*_args, **_kwargs):
        return None

    async def stalled_interpretation(*_args, **_kwargs):
        assert events[-1]["details"]["stage"] == "request_understanding"
        raise agent.RequestUnderstandingError(
            "The request interpretation timed out.",
            stage="classification",
        )

    monkeypatch.setattr(agent, "answer_conversational_query", workflow_route)
    monkeypatch.setattr(agent, "understand_request", stalled_interpretation)

    with pytest.raises(agent.AgentExecutionError, match="timed out"):
        await agent.run_agent(
            "List all files currently in workspace and summarize their file extensions and sizes.",
            invocation_source="web",
            event_callback=events.append,
        )

    assert any(
        event["details"].get("stage") == "request_understanding"
        for event in events
    )
    assert agent_harness.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_how_to_question_about_capabilities_is_not_an_invention_request(
    agent_harness, monkeypatch
):
    attach_responses(
        monkeypatch,
        [response(content=(
            "DIRECT\nStart with a clear contract, then validate the implementation before review."
        ))],
    )
    monkeypatch.setattr(
        agent,
        "build_autonomous_plan_semantic",
        lambda *_args, **_kwargs: pytest.fail(
            "A how-to question must not enter capability invention."
        ),
    )

    answer = await agent.run_agent("How do I create a new tool?")

    assert answer.startswith("Start with a clear contract")


@pytest.mark.asyncio
async def test_structured_clarification_persists_state_and_returns_to_caller(
    agent_harness, monkeypatch, capsys
):
    async def understand_request(*_args, **_kwargs):
        return SimpleNamespace(intent=agent.RequestIntent.INVENT)

    async def orchestrate_objective(*_args, **_kwargs):
        return {
            "outcome": {
                "status": "needs_clarification",
                "missing": ["input and output formats"],
            }
        }

    monkeypatch.setattr(agent, "client", SimpleNamespace())
    monkeypatch.setattr(agent, "understand_request", understand_request)
    monkeypatch.setattr(
        agent, "decompose_objective",
        lambda objective: SimpleNamespace(plan_id="plan-1", steps=[]),
    )
    monkeypatch.setattr(
        agent, "analyze_capabilities",
        lambda _objective: SimpleNamespace(gaps=[], matches={}),
    )
    monkeypatch.setattr(agent, "orchestrate_objective", orchestrate_objective)

    answer = await agent.run_agent(
        "Generate an image tool.", invocation_source="normal_input"
    )

    assert answer == (
        "I need more information before I can generate a safe tool: "
        "input and output formats."
    )
    assert agent_harness.statuses == ["needs_clarification"]
    assert "[task-trace] source=normal_input action=created task_id=test-task" in (
        capsys.readouterr().out
    )


@pytest.mark.asyncio
async def test_incomplete_named_capability_stays_in_clarification_route(
    agent_harness, monkeypatch
):
    from agent_harness.runtime.understanding import understand_request as parse_request

    async def offline_understanding(text, **_kwargs):
        return await parse_request(text)

    async def no_completion(**_kwargs):
        pytest.fail("An incomplete invention must not enter ordinary tool execution.")

    monkeypatch.setattr(
        agent, "client",
        SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=no_completion
        ))),
    )
    monkeypatch.setattr(agent, "understand_request", offline_understanding)
    monkeypatch.setattr(
        "agent_harness.runtime.orchestrator.record_experience",
        lambda experience: experience,
    )

    answer = await agent.run_agent(
        "Create a reusable capability called `csv_profile`."
    )

    assert "I need more information" in answer
    assert agent_harness.statuses == ["needs_clarification"]
    assert agent_harness.executions == []


@pytest.mark.asyncio
async def test_resume_reuses_task_id_without_creating_a_task(
    agent_harness, monkeypatch, capsys
):
    async def understand_request(*_args, **_kwargs):
        return SimpleNamespace(intent=agent.RequestIntent.EXECUTE)

    monkeypatch.setattr(agent, "client", SimpleNamespace())
    monkeypatch.setattr(agent, "understand_request", understand_request)
    monkeypatch.setattr(
        agent, "decompose_objective",
        lambda objective: SimpleNamespace(plan_id="plan-1", steps=[]),
    )
    monkeypatch.setattr(
        agent, "analyze_capabilities",
        lambda _objective: SimpleNamespace(gaps=[], matches={}),
    )
    monkeypatch.setattr(
        agent, "create_task",
        lambda _description: pytest.fail("Resume must reuse its existing task ID."),
    )
    monkeypatch.setattr(
        agent, "load_latest_checkpoint",
        lambda task_id: [{"role": "user", "content": f"checkpoint for {task_id}"}],
    )
    attach_responses(monkeypatch, [response(content="Resumed successfully.")])

    result = await agent.run_agent(
        "Saved objective",
        task_id="existing-task",
        resume=True,
        invocation_source="resume",
    )

    assert result == "Resumed successfully."
    assert agent_harness.statuses == ["running", "completed"]
    assert (
        "[task-trace] source=resume action=reused task_id=existing-task"
        in capsys.readouterr().out
    )


@pytest.mark.asyncio
async def test_valid_write_file_call(agent_harness, monkeypatch):
    call = tool_call(
        "write-id", "write_file",
        '{"filename":"hello.txt","content":"Hello from Lacuna"}',
    )
    attach_responses(monkeypatch, [response(call), response(content="written")])

    assert await agent.run_agent("write a file") == "written"
    assert (agent_harness.workspace / "hello.txt").read_text(encoding="utf-8") == "Hello from Lacuna"


@pytest.mark.asyncio
async def test_successful_file_task_reports_match_without_gap(
    agent_harness, monkeypatch, capsys
):
    call = tool_call(
        "create-id", "write_file",
        '{"filename":"test1.txt","content":"Lacuna test one"}',
    )
    attach_responses(
        monkeypatch, [response(call), response(content="The file was created successfully.")]
    )

    answer = await agent.run_agent(
        "Create test1.txt in the workspace. Write 'Lacuna test one' into it."
    )
    output = capsys.readouterr().out

    assert "[capability-match] write_file" in output
    assert "[capability-gap]" not in output
    assert (agent_harness.workspace / "test1.txt").read_text(encoding="utf-8") == "Lacuna test one"
    assert answer == "The file was created successfully."


@pytest.mark.asyncio
async def test_sequential_write_then_read_calls(agent_harness, monkeypatch):
    write = tool_call(
        "write-id", "write_file",
        '{"filename":"hello.txt","content":"Hello from Lacuna"}',
    )
    read = tool_call("read-id", "read_file", '{"filename":"hello.txt"}')
    completions = attach_responses(
        monkeypatch, [response(write), response(read), response(content="verified")]
    )

    assert await agent.run_agent("write and read a file") == "verified"

    assert len(completions.requests) == 3
    second_request = completions.requests[1]["messages"]
    assert second_request[-1]["tool_call_id"] == "write-id"
    third_request = completions.requests[2]["messages"]
    assert third_request[-1] == {
        "role": "tool", "tool_call_id": "read-id", "content": "Hello from Lacuna",
    }


@pytest.mark.asyncio
async def test_multiple_tool_calls_keep_ids_and_order(agent_harness, monkeypatch):
    (agent_harness.workspace / "one.txt").write_text("one", encoding="utf-8")
    calls = [
        tool_call("first-id", "read_file", '{"filename":"one.txt"}'),
        tool_call("second-id", "list_files", "{}"),
    ]
    completions = attach_responses(monkeypatch, [response(*calls), response(content="done")])

    await agent.run_agent("read one and list")

    history = completions.requests[1]["messages"]
    assistant_call = history[-3]
    assert assistant_call["role"] == "assistant"
    assert [call["id"] for call in assistant_call["tool_calls"]] == ["first-id", "second-id"]
    assert [message["tool_call_id"] for message in history[-2:]] == ["first-id", "second-id"]


@pytest.mark.asyncio
async def test_unknown_harmony_metadata_name_is_rejected_without_rewriting(agent_harness, monkeypatch):
    unexpected_name = "read_file<|channel|>analysis"
    bad_call = tool_call("bad-id", unexpected_name, '{"filename":"hello.txt"}')
    completions = attach_responses(monkeypatch, [response(bad_call), response(content="recovered")])

    answer = await agent.run_agent("read a file")

    assert answer.startswith("Task not verified:")
    assert "UnknownTool" in answer
    assert agent_harness.executions[0][1] == unexpected_name
    second_history = completions.requests[1]["messages"]
    assert all(
        call["function"]["name"] != unexpected_name
        for message in second_history
        for call in message.get("tool_calls", [])
    )
    assert '"type": "tool_call_rejected"' in second_history[-1]["content"]


@pytest.mark.asyncio
async def test_unknown_tool_retry_limit_marks_task_failed(agent_harness, monkeypatch):
    bad_responses = [
        response(tool_call(f"bad-{index}", "not_registered", "{}"))
        for index in range(agent.MAX_INVALID_TOOL_CALLS + 1)
    ]
    completions = attach_responses(monkeypatch, bad_responses)

    with pytest.raises(agent.AgentExecutionError, match="unregistered tool calls"):
        await agent.run_agent("invoke a tool")

    assert len(completions.requests) == agent.MAX_INVALID_TOOL_CALLS
    assert len(agent_harness.executions) == agent.MAX_INVALID_TOOL_CALLS
    assert agent_harness.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_exact_observed_groq_channel_artifact_is_canonicalized(agent_harness, monkeypatch):
    (agent_harness.workspace / "hello.txt").write_text("exact contents", encoding="utf-8")
    call = tool_call(
        "artifact-id", "read_file<|channel|>commentary",
        '{"filename":"hello.txt"}',
    )
    completions = attach_responses(monkeypatch, [response(call), response(content="verified")])

    assert await agent.run_agent("read hello.txt") == "verified"

    messages = completions.requests[1]["messages"]
    assert messages[-2]["tool_calls"][0]["function"]["name"] == "read_file"
    assert messages[-1] == {
        "role": "tool", "tool_call_id": "artifact-id", "content": "exact contents",
    }


def test_assistant_serializer_excludes_model_metadata_fields():
    call = tool_call("id", "read_file", '{"filename":"hello.txt"}')
    message = SimpleNamespace(
        role="assistant", content=None, tool_calls=[call], channel="commentary",
    )

    serialized = agent.serialize_assistant_tool_calls(message)

    assert serialized == {
        "role": "assistant",
        "tool_calls": [{
            "id": "id",
            "type": "function",
            "function": {"name": "read_file", "arguments": '{"filename":"hello.txt"}'},
        }],
    }


def test_large_tool_results_are_bounded_in_new_and_resumed_messages():
    oversized = "site content " * (MAX_TOOL_RESULT_CHARS // 4)

    serialized = agent.serialize_tool_result("call-id", oversized)
    resumed = limit_tool_result_messages([{
        "role": "tool",
        "tool_call_id": "old-call",
        "content": oversized,
    }])[0]

    for message in (serialized, resumed):
        assert len(message["content"]) < MAX_TOOL_RESULT_CHARS + 250
        assert "[Tool output truncated by Lacuna" in message["content"]
        assert message["content"].startswith("site content ")


@pytest.mark.asyncio
async def test_malformed_arguments_return_matching_tool_error_and_recover(agent_harness, monkeypatch):
    bad_call = tool_call("malformed-id", "read_file", "{not-json")
    completions = attach_responses(monkeypatch, [response(bad_call), response(content="recovered")])

    answer = await agent.run_agent("read a file")

    assert answer.startswith("Task not verified:")
    assert "InvalidArguments" in answer
    tool_message = completions.requests[1]["messages"][-1]
    assert tool_message["role"] == "tool"
    assert tool_message["tool_call_id"] == "malformed-id"
    assert "InvalidArguments" in tool_message["content"]


@pytest.mark.asyncio
async def test_failed_conversion_cannot_be_reported_as_success(agent_harness, monkeypatch):
    def fail_conversion(**_arguments):
        raise ValueError("invalid PNG")

    register_tool(Tool(
        name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        parameters={
            "type": "object",
            "properties": {"source": {"type": "string"}, "destination": {"type": "string"}},
            "required": ["source", "destination"],
            "additionalProperties": False,
        },
        source="invention",
        executor=fail_conversion,
    ))
    call = tool_call(
        "failed-conversion",
        "png_to_grayscale",
        '{"source":"source.png","destination":"gray.png"}',
    )
    attach_responses(
        monkeypatch, [response(call), response(content="Conversion successful.")]
    )

    answer = await agent.run_agent("Convert source.png to grayscale.")

    assert answer.startswith("Task not verified:")
    assert "invalid PNG" in answer
    assert "conversion successful" not in answer.lower()
    assert agent_harness.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_identical_failed_conversion_is_not_retried(agent_harness, monkeypatch):
    attempts = []

    def fail_conversion(**_arguments):
        attempts.append(True)
        raise ValueError("invalid PNG")

    register_tool(Tool(
        name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        parameters={
            "type": "object",
            "properties": {"source": {"type": "string"}, "destination": {"type": "string"}},
            "required": ["source", "destination"],
            "additionalProperties": False,
        },
        source="invention",
        executor=fail_conversion,
    ))
    arguments = '{"source":"source.png","destination":"gray.png"}'
    first = tool_call("conversion-1", "png_to_grayscale", arguments)
    retry = tool_call("conversion-2", "png_to_grayscale", arguments)
    attach_responses(
        monkeypatch,
        [response(first), response(retry), response(content="Conversion successful.")],
    )

    answer = await agent.run_agent("Convert source.png to grayscale.")

    assert len(attempts) == 1
    assert answer.startswith("Task not verified:")
    assert "RepeatedFailedToolCall" in answer
    assert agent_harness.statuses[-1] == "failed"
    assert len(agent_harness.executions) == 1
    assert agent_harness.executions[0][0].error_type == "RepeatedFailedToolCall"


@pytest.mark.asyncio
async def test_png_success_claim_requires_verified_execution_record(
    agent_harness, monkeypatch
):
    register_tool(Tool(
        name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        parameters={
            "type": "object",
            "properties": {"source": {"type": "string"}, "destination": {"type": "string"}},
            "required": ["source", "destination"],
            "additionalProperties": False,
        },
        source="invention",
        executor=lambda **_arguments: "Conversion successful.",
    ))
    call = tool_call(
        "unverified-conversion",
        "png_to_grayscale",
        '{"source":"source.png","destination":"gray.png"}',
    )
    attach_responses(
        monkeypatch, [response(call), response(content="Conversion successful.")]
    )

    answer = await agent.run_agent("Convert source.png to grayscale.")

    assert answer == "Task not verified: no verified PNG grayscale output was recorded"
    assert agent_harness.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_successful_file_write_does_not_support_test_validation_or_approval_claims(
    agent_harness, monkeypatch
):
    write = tool_call(
        "test-file",
        "write_file",
        '{"filename":"test_csv_profile.py","content":"def test_profile(): pass"}',
    )
    attach_responses(
        monkeypatch,
        [
            response(write),
            response(content=(
                "csv_profile was successfully generated, the sandbox tests passed, "
                "validation passed, and approval was granted."
            )),
        ],
    )
    monkeypatch.setattr(agent, "list_inventions", lambda: [])

    answer = await agent.run_agent(
        "Write test_csv_profile.py and report whether csv_profile tests passed."
    )

    assert (agent_harness.workspace / "test_csv_profile.py").is_file()
    assert answer.startswith("Task not verified:")
    assert "passed" not in answer.lower()
    assert agent_harness.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_invalid_invention_specification_stops_before_planning(
    agent_harness, monkeypatch
):
    invalid_specification = {
        "tool_name": "bad-name",
        "description": "Convert an image.",
        "purpose": "",
        "inputs": {"type": "object"},
        "outputs": {"type": "string", "description": "Result."},
        "functional_requirements": ["Convert the image."],
        "validation_requirements": ["Check output."],
        "error_handling_requirements": ["Reject invalid input."],
        "original_request_reference": "",
    }
    completions = attach_responses(
        monkeypatch,
        [response(content=json.dumps(invalid_specification))],
    )
    monkeypatch.setattr(
        agent, "analyze_capabilities",
        lambda _message: pytest.fail("Capability analysis must not run after invalid spec."),
    )
    monkeypatch.setattr(
        agent, "decompose_objective",
        lambda _message: pytest.fail("Planning must not run after invalid spec."),
    )

    with pytest.raises(agent.AgentExecutionError, match="invalid fields"):
        await agent.run_agent("I need a new tool called bad-name to convert images.")

    assert len(completions.requests) == 1
    assert agent_harness.statuses[-1] == "failed"


@pytest.mark.asyncio
async def test_groq_bad_request_marks_task_failed_and_preserves_checkpoint(agent_harness, monkeypatch):
    error = BadRequestError(
        "invalid request",
        response=httpx.Response(
            400, request=httpx.Request("POST", "https://api.groq.com")
        ),
        body={"error": {"message": "invalid tool name"}},
    )
    attach_responses(monkeypatch, [error])

    with pytest.raises(agent.AgentExecutionError, match="BadRequestError"):
        await agent.run_agent("trigger failure")

    assert agent_harness.statuses[-1] == "failed"
    assert agent_harness.checkpoints


@pytest.mark.asyncio
async def test_cli_continues_and_closes_mcp_after_api_exception(monkeypatch):
    from agent_harness import main

    cleaned_up = []
    multiline_task = (
        "Generate a new tool called echo_text.\n\n"
        "Input: text to echo\nOutput: the same text\n"
        "Do not activate it yet; submit it for approval."
    )
    user_inputs = iter([
        " \t ", "/multiline", "Generate a new tool called echo_text.", "",
        "Input: text to echo", "Output: the same text",
        "Do not activate it yet; submit it for approval.", "/send",
        "second task", "/quit",
    ])
    calls = []

    async def connect_mcp(stack):
        async def cleanup():
            cleaned_up.append(True)
        stack.push_async_callback(cleanup)
        return []

    async def fake_run_agent(prompt, **_kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            raise agent.AgentExecutionError("Groq request failed (BadRequestError)")
        return "second task completed"

    monkeypatch.setattr(main, "validate_config", lambda: None)
    monkeypatch.setattr(main, "initialize_database", lambda: None)
    monkeypatch.setattr(main, "_report_runtime_identity", lambda: None)
    monkeypatch.setattr(main, "register_local_tools", lambda: None)
    monkeypatch.setattr(main, "load_active_inventions", lambda: [])
    monkeypatch.setattr(main, "connect_mcp", connect_mcp)
    monkeypatch.setattr(main, "run_agent", fake_run_agent)
    monkeypatch.setattr(main, "inspect_registry", lambda: None)
    monkeypatch.setattr(main, "list_tools", lambda: [])
    monkeypatch.setattr("builtins.input", lambda _prompt="": next(user_inputs))

    await main.async_main()

    assert calls == [multiline_task, "second task"]
    assert cleaned_up == [True]


def _configure_cli(monkeypatch, tmp_path, user_inputs):
    from agent_harness import main

    async def connect_mcp(_stack):
        return []

    monkeypatch.setattr(main, "WORKSPACE", tmp_path)
    monkeypatch.setattr(main, "validate_config", lambda: None)
    monkeypatch.setattr(main, "initialize_database", lambda: None)
    monkeypatch.setattr(main, "_report_runtime_identity", lambda: None)
    monkeypatch.setattr(main, "register_local_tools", lambda: None)
    monkeypatch.setattr(main, "load_active_inventions", lambda: [])
    monkeypatch.setattr(main, "connect_mcp", connect_mcp)
    monkeypatch.setattr(main, "inspect_registry", lambda: None)
    monkeypatch.setattr(main, "list_tools", lambda: [])
    monkeypatch.setattr(
        "builtins.input", lambda _prompt="": next(user_inputs)
    )
    return main


@pytest.mark.asyncio
async def test_cli_empty_input_after_clarification_does_not_start_another_task(
    monkeypatch, tmp_path, capsys
):
    main = _configure_cli(
        monkeypatch, tmp_path, iter(["Generate an image tool.", "", "/quit"])
    )
    calls = []

    async def fake_run_agent(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return "I need more information about the image format."

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    await main.async_main()

    output = capsys.readouterr().out
    assert calls == [
        ("Generate an image tool.", {"invocation_source": "normal_input"})
    ]
    assert "assistant:  I need more information about the image format." in output
    assert "[cli-input] source=normal_input question=''" not in output


@pytest.mark.asyncio
async def test_explicit_response_after_clarification_starts_a_new_task(
    monkeypatch, tmp_path
):
    main = _configure_cli(
        monkeypatch,
        tmp_path,
        iter(["Generate an image tool.", "Use PNG input and output.", "/quit"]),
    )
    calls = []

    async def fake_run_agent(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return "Please specify the image format." if len(calls) == 1 else "Done."

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    await main.async_main()

    assert calls == [
        ("Generate an image tool.", {"invocation_source": "normal_input"}),
        ("Use PNG input and output.", {"invocation_source": "normal_input"}),
    ]
    assert all("task_id" not in kwargs for _prompt, kwargs in calls)


@pytest.mark.asyncio
async def test_resume_reuses_the_requested_task_id(monkeypatch, tmp_path):
    main = _configure_cli(
        monkeypatch, tmp_path, iter(["/resume existing-task", "/quit"])
    )
    calls = []
    monkeypatch.setattr(
        main, "get_task_for_resume", lambda _task_id: ("saved objective", None)
    )

    async def fake_run_agent(prompt, **kwargs):
        calls.append((prompt, kwargs))
        return "Resumed."

    monkeypatch.setattr(main, "run_agent", fake_run_agent)

    await main.async_main()

    assert calls == [
        (
            "saved objective",
            {
                "task_id": "existing-task",
                "resume": True,
                "invocation_source": "resume",
            },
        )
    ]


def test_cli_input_trace_redacts_secrets(capsys):
    from agent_harness import main

    main._trace_cli_input(
        "normal_input",
        "GROQ_API_KEY='private-value' Authorization: Bearer abc.def.ghi",
    )

    output = capsys.readouterr().out
    assert "private-value" not in output
    assert "abc.def.ghi" not in output
    assert "[cli-input] source=normal_input" in output
