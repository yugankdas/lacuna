"""Intent-aware orchestration over a shared request and capability analysis."""
from agent_harness.capabilities.matcher import analyze_capabilities
from agent_harness.experience.models import Experience
from agent_harness.experience.recorder import record_experience
from agent_harness.invention.pipeline import invent_tool
from agent_harness.planning.planner import decompose_objective
from agent_harness.runtime.understanding import (
    RequestIntent,
    StructuredRequest,
    understand_request,
)
from agent_harness.tools.registry import list_tools


def _experience_outcome(outcome: dict):
    if "invention" in outcome:
        invention = outcome["invention"]
        report = outcome.get("report")
        return {
            "status": invention.state,
            "invention_id": invention.invention_id,
            "validation": getattr(report, "overall_assessment", None),
        }
    return outcome


async def orchestrate_objective(
    objective: str,
    executor=None,
    *,
    structured_request: StructuredRequest | None = None,
    capability_analysis=None,
    plan=None,
    client=None,
    model: str = "",
) -> dict:
    request = structured_request or await understand_request(
        objective, client=client, model=model
    )
    plan = plan or decompose_objective(objective)
    capability_analysis = capability_analysis or analyze_capabilities(objective)
    gaps = capability_analysis.gaps

    if request.clarification_requirements:
        outcome = {
            "status": "needs_clarification",
            "missing": request.clarification_requirements,
        }
    elif request.intent == RequestIntent.DISCOVER:
        outcome = {
            "status": "completed",
            "tools": [
                {"name": tool.name, "description": tool.description, "enabled": tool.enabled}
                for tool in list_tools()
            ],
        }
    elif request.intent == RequestIntent.INVENT:
        if request.tool_specification is None:
            outcome = {
                "status": "needs_clarification",
                "missing": ["a complete tool specification"],
            }
        else:
            outcome = await invent_tool(
                request.tool_specification,
                client=client,
                model=model,
            )
    elif request.intent == RequestIntent.IMPROVE:
        outcome = {
            "status": "unsupported",
            "message": (
                "Tool improvement is not yet a safe versioned lifecycle operation. "
                "The existing capability was left unchanged."
            ),
        }
    elif executor is not None:
        outcome = await executor(plan, gaps)
    else:
        outcome = {"status": "ready", "plan_id": plan.plan_id}

    experience_id = None
    if request.intent != RequestIntent.EXECUTE or executor is not None:
        successful = isinstance(outcome, dict) and (
            outcome.get("status") == "completed"
            or getattr(outcome.get("report"), "overall_assessment", None) == "passed"
        )
        experience = record_experience(Experience(
            objective=objective,
            classification="successful" if successful else "unresolved",
            content={
                "plan": plan.plan_id,
                "intent": request.intent.value,
                "gaps": [gap.__dict__ for gap in gaps],
                "outcome": _experience_outcome(outcome)
                if isinstance(outcome, dict) else str(outcome),
            },
        ))
        experience_id = experience.experience_id

    return {
        "request": request,
        "plan": plan,
        "gaps": gaps,
        "capability_analysis": capability_analysis,
        "outcome": outcome,
        "experience_id": experience_id,
    }
