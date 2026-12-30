"""Create a minimal proposal only for a clear, worthwhile, uncovered operation."""
import re
import uuid

from agent_harness.planning.models import (
    CapabilityMapping,
    GapAssessment,
    GapCategory,
    InventionPlan,
    ObjectiveAnalysis,
    Subtask,
)

_REUSE_SIGNALS = {
    "automate", "automation", "reusable", "repeat", "repeated", "recurring",
    "workflow", "regularly", "batch",
}
_NAME_STOP_WORDS = {
    "a", "all", "an", "and", "as", "by", "each", "for", "from",
    "into", "of", "the", "then", "their", "to", "with",
}


def _normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _name_conflicts(name: str, known_names: set[str]) -> bool:
    normalized_name = _normalized_name(name)
    name_tokens = set(normalized_name.split("_"))
    for known in known_names:
        normalized_known = _normalized_name(known)
        known_tokens = set(normalized_known.split("_"))
        if (
            normalized_name == normalized_known
            or (name_tokens and known_tokens and name_tokens == known_tokens)
        ):
            return True
    return False


def _disambiguated_name(name: str, discriminator: str, reserved: set[str]) -> str:
    suffix = _normalized_name(discriminator) or "operation"
    suffix = suffix[:24]
    index = 1
    while True:
        ending = suffix if index == 1 else f"{suffix}_{index}"
        prefix = name[:47 - len(ending)].rstrip("_")
        candidate = f"{prefix}_{ending}" if prefix else ending
        if not _name_conflicts(candidate, reserved):
            return candidate
        index += 1


def _tool_name(
    requirement: str,
    known_names: set[str],
    preferred_name: str | None = None,
) -> str | None:
    if preferred_name:
        preferred = _normalized_name(preferred_name)
        if (
            preferred
            and len(preferred) <= 48
            and not re.fullmatch(r"(?:operation|step|task)_\d+", preferred)
            and not _name_conflicts(preferred, known_names)
        ):
            return preferred

    naming_requirement = re.split(
        r"\b(?:and|into|then|to|as)\b", requirement.lower(), maxsplit=1
    )[0]
    tokens = [
        token for token in re.findall(r"[a-z0-9]+", naming_requirement)
        if token not in _NAME_STOP_WORDS
    ]
    name = ""
    for token in tokens:
        candidate = f"{name}_{token}" if name else token
        if len(candidate) > 48:
            break
        name = candidate
    if not name or _name_conflicts(name, known_names):
        return None
    return name


def plan_invention(
    objective: str,
    analysis: ObjectiveAnalysis,
    subtasks: list[Subtask],
    mappings: list[CapabilityMapping],
    assessment: GapAssessment,
    *,
    known_names: set[str] | None = None,
) -> InventionPlan | None:
    if (
        assessment.category != GapCategory.GENUINELY_MISSING_TOOL
        or not assessment.invention_warranted
        or not assessment.requirements
    ):
        return None

    return _plan_requirement(
        objective,
        analysis,
        subtasks,
        mappings,
        assessment.requirements[0],
        known_names=known_names or set(),
    )


def _plan_requirement(
    objective: str,
    analysis: ObjectiveAnalysis,
    subtasks: list[Subtask],
    mappings: list[CapabilityMapping],
    requirement: str,
    *,
    known_names: set[str],
) -> InventionPlan | None:
    subtask = next(
        (item for item in subtasks if requirement in item.requirements),
        None,
    )
    name = _tool_name(
        requirement,
        known_names or set(),
        preferred_name=subtask.subtask_id if subtask else None,
    )
    if name is None:
        return None

    requirement_terms = set(re.findall(r"[a-z0-9]+", requirement.lower()))
    reuse_signal = bool(requirement_terms & _REUSE_SIGNALS) or bool(
        set(re.findall(r"[a-z0-9]+", objective.lower())) & _REUSE_SIGNALS
    )
    specific = len(requirement_terms) >= 2
    estimated_value = min(
        1.0,
        0.55 + (0.2 if specific else 0.0)
        + (0.15 if reuse_signal else 0.0)
        + (0.1 if analysis.confidence >= 0.7 else 0.0),
    )
    if estimated_value < 0.65:
        return None

    earlier_selected = []
    for subtask in subtasks:
        if requirement in subtask.requirements:
            break
        for mapping in mappings:
            if mapping.requirement in subtask.requirements and mapping.selected:
                earlier_selected.extend(
                    item["name"] for item in mapping.selected
                )
    return InventionPlan(
        tool_name=name,
        purpose=requirement,
        requirement=requirement,
        dependencies=list(dict.fromkeys(earlier_selected)),
        estimated_value=round(estimated_value, 3),
        rationale=(
            "The objective is clear, no enabled capability covers this specific "
            "operation, and the estimated reusable value exceeds the minimum "
            "invention threshold."
        ),
    )


def _batch_id(task_id: str, objective: str) -> str:
    return str(uuid.uuid5(
        uuid.NAMESPACE_URL,
        f"lacuna:v8:batch:{task_id}:{objective.strip()}",
    ))


def _subtask_ancestors(
    subtask_id: str,
    subtasks_by_id: dict[str, Subtask],
) -> set[str]:
    ancestors: set[str] = set()
    pending = list(subtasks_by_id[subtask_id].dependencies)
    while pending:
        dependency = pending.pop()
        if dependency in ancestors:
            continue
        if dependency not in subtasks_by_id:
            raise ValueError(f"Unknown subtask dependency: {dependency}")
        ancestors.add(dependency)
        pending.extend(subtasks_by_id[dependency].dependencies)
    return ancestors


def validate_invention_dependency_graph(
    proposals: list[InventionPlan],
) -> list[InventionPlan]:
    """Validate proposal references and return a stable dependency-first order."""
    by_id = {item.proposal_id: item for item in proposals}
    if len(by_id) != len(proposals) or any(not item.proposal_id for item in proposals):
        raise ValueError("Invention proposal IDs must be present and unique.")

    indegree = {proposal_id: 0 for proposal_id in by_id}
    dependents = {proposal_id: [] for proposal_id in by_id}
    for proposal in proposals:
        for dependency in proposal.dependency_refs:
            kind = dependency.get("kind")
            dependency_id = dependency.get("id")
            if kind == "proposal":
                if dependency_id not in by_id:
                    raise ValueError(
                        f"Unknown invention proposal dependency: {dependency_id}"
                    )
                indegree[proposal.proposal_id] += 1
                dependents[dependency_id].append(proposal.proposal_id)
            elif kind == "capability":
                if not dependency_id:
                    raise ValueError("Existing capability dependency IDs cannot be empty.")
            else:
                raise ValueError(f"Unknown invention dependency kind: {kind!r}")

    order_index = {item.proposal_id: index for index, item in enumerate(proposals)}
    ready = sorted(
        (proposal_id for proposal_id, degree in indegree.items() if degree == 0),
        key=order_index.__getitem__,
    )
    ordered = []
    while ready:
        proposal_id = ready.pop(0)
        ordered.append(by_id[proposal_id])
        for dependent in dependents[proposal_id]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
                ready.sort(key=order_index.__getitem__)
    if len(ordered) != len(proposals):
        raise ValueError("Circular invention proposal dependency detected.")
    return ordered


def plan_inventions(
    objective: str,
    task_id: str,
    analysis: ObjectiveAnalysis,
    subtasks: list[Subtask],
    mappings: list[CapabilityMapping],
    assessment: GapAssessment,
    *,
    known_names: set[str] | None = None,
) -> tuple[str | None, list[InventionPlan]]:
    """Plan every worthwhile missing operation as one stable, ordered batch."""
    if (
        assessment.category != GapCategory.GENUINELY_MISSING_TOOL
        or not assessment.invention_warranted
        or not assessment.requirements
    ):
        return None, []

    batch_id = _batch_id(task_id, objective)
    existing_names = known_names or set()
    proposal_names: set[str] = set()
    proposals = []
    for requirement in dict.fromkeys(assessment.requirements):
        candidate = _plan_requirement(
            objective,
            analysis,
            subtasks,
            mappings,
            requirement,
            known_names=existing_names,
        )
        if candidate is None:
            return batch_id, []
        subtask = next(
            (item for item in subtasks if requirement in item.requirements),
            None,
        )
        if _name_conflicts(candidate.tool_name, proposal_names):
            candidate.tool_name = _disambiguated_name(
                candidate.tool_name,
                subtask.subtask_id if subtask else "operation",
                existing_names | proposal_names,
            )
        proposal_id = str(uuid.uuid5(
            uuid.UUID(batch_id),
            f"proposal:{requirement.strip().lower()}",
        ))
        invention_id = str(uuid.uuid5(uuid.UUID(proposal_id), "invention"))
        candidate.proposal_id = proposal_id
        candidate.invention_id = invention_id
        candidate.subtask_id = subtask.subtask_id if subtask else None
        proposals.append(candidate)
        proposal_names.add(candidate.tool_name)

    proposal_by_requirement = {
        item.requirement: item for item in proposals
    }
    task_by_id = {item.subtask_id: item for item in subtasks}
    mappings_by_subtask: dict[str, list[CapabilityMapping]] = {}
    for mapping in mappings:
        if mapping.subtask_id is not None:
            mappings_by_subtask.setdefault(mapping.subtask_id, []).append(mapping)

    for proposal in proposals:
        if proposal.subtask_id is None:
            continue
        ancestor_ids = _subtask_ancestors(proposal.subtask_id, task_by_id)
        dependencies: list[dict[str, str]] = []
        for subtask in subtasks:
            if subtask.subtask_id not in ancestor_ids:
                continue
            for mapping in mappings_by_subtask.get(subtask.subtask_id, []):
                if mapping.requirement in proposal_by_requirement:
                    dependency_proposal = proposal_by_requirement[mapping.requirement]
                    if dependency_proposal.proposal_id != proposal.proposal_id:
                        dependencies.append({
                            "kind": "proposal",
                            "id": dependency_proposal.proposal_id,
                        })
                elif mapping.selected:
                    dependencies.extend({
                        "kind": "capability",
                        "id": selected["name"],
                    } for selected in mapping.selected)
        proposal.dependency_refs = list({
            (item["kind"], item["id"]): item for item in dependencies
        }.values())
        proposal.dependencies = [
            item["id"] for item in proposal.dependency_refs
            if item["kind"] == "capability"
        ]

    return batch_id, validate_invention_dependency_graph(proposals)
