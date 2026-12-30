"""Semantic requirement extraction and availability-aware capability matching."""
import re
from typing import Any

from agent_harness.capabilities.models import (
    CapabilityAnalysis,
    CapabilityCandidate,
    CapabilityGap,
    CapabilityState,
    RequirementMatch,
)
from agent_harness.experimentation.dependencies import (
    sandbox_dependencies_available,
)
from agent_harness.capabilities.registry import find_capabilities
from agent_harness.storage.repositories import list_inventions
from agent_harness.tools.registry import get_tool, list_tools

_WRITE_ACTIONS = {"create", "make", "write", "save", "store", "persist"}
_READ_ACTIONS = {"read", "open", "view", "display", "retrieve"}
_LIST_ACTIONS = {"list", "show", "inspect"}
_FILE_OBJECTS = {
    "file", "files", "document", "documents", "report", "reports", "text",
    "content", "contents",
}
_SPECIALIZED_ACTIONS = {
    "analyze", "calculate", "classify", "compare", "compress", "convert",
    "deduplicate", "decrypt", "deploy", "encrypt", "extract", "forecast",
    "fetch", "generate", "merge", "normalize", "parse", "query", "rank", "render",
    "schedule", "scrape", "search", "send", "summarize", "transcribe",
    "translate", "upload", "download",
}
OPERATION_ACTIONS = frozenset(_SPECIALIZED_ACTIONS | {
    "aggregate", "build", "calculate", "classify", "create", "delete",
    "discover", "distinguish", "filter", "find", "identify", "inspect", "list",
    "make", "move", "open", "profile", "read", "recommend", "save", "select",
    "show", "sort", "write",
})
_GENERIC_OBJECTS = {
    "execution", "file", "files", "general", "operation", "task", "test",
    "tests", "thing", "workspace",
}
_TEST_WORKFLOW_QUALIFIERS = {
    "automated", "functional", "independent", "integration", "regression",
    "unit",
}
_STOP_WORDS = {
    "a", "an", "and", "for", "from", "in", "into", "it", "my", "of", "on",
    "our", "the", "their", "these", "this", "those", "to", "with", "workspace",
    "your",
}
_ACTION_FORMS = {
    "create": {"create", "creates", "created", "creating"},
    "make": {"make", "makes", "made", "making"},
    "write": {"write", "writes", "wrote", "written", "writing"},
    "save": {"save", "saves", "saved", "saving"},
    "store": {"store", "stores", "stored", "storing"},
    "persist": {"persist", "persists", "persisted", "persisting"},
    "read": {"read", "reads", "reading"},
    "open": {"open", "opens", "opened", "opening"},
    "view": {"view", "views", "viewed", "viewing"},
    "display": {"display", "displays", "displayed", "displaying"},
    "retrieve": {"retrieve", "retrieves", "retrieved", "retrieving"},
    "list": {"list", "lists", "listed", "listing"},
    "show": {"show", "shows", "showed", "shown", "showing"},
    "inspect": {"inspect", "inspects", "inspected", "inspecting"},
}
_FILENAME = re.compile(r"\b[\w.-]+\.[a-zA-Z]{1,8}\b")
_WORD = re.compile(r"[a-z]+", re.IGNORECASE)
_ACTION_TOKEN = re.compile(r"(?<![\w./-])[a-z]+(?![\w./-])", re.IGNORECASE)
_MATCHABLE_INVENTION_STATES = {
    "approved",
    "awaiting_approval",
    "disabled",
    "proposed",
    "validating",
}


def normalize_action_token(token: str) -> str | None:
    """Return a known operation lemma for a common English verb inflection."""
    word = token.lower()
    if word in OPERATION_ACTIONS:
        return word

    candidates = []
    if word.endswith("ies") and len(word) > 4:
        candidates.append(word[:-3] + "y")
    if word.endswith("ied") and len(word) > 4:
        candidates.append(word[:-3] + "y")
    if word.endswith("ing") and len(word) > 5:
        stem = word[:-3]
        candidates.extend((stem, stem + "e"))
        if len(stem) > 2 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    if word.endswith("ed") and len(word) > 4:
        stem = word[:-2]
        candidates.extend((stem, stem + "e"))
        if len(stem) > 2 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    if word.endswith("es") and len(word) > 4:
        candidates.extend((word[:-2], word[:-1]))
    if word.endswith("s") and len(word) > 3:
        candidates.append(word[:-1])

    return next(
        (candidate for candidate in candidates if candidate in OPERATION_ACTIONS),
        None,
    )


def action_occurrences(text: str) -> list[tuple[int, int, str]]:
    """Return source offsets and normalized lemmas for recognized action verbs."""
    occurrences = []
    for match in _ACTION_TOKEN.finditer(text):
        lemma = normalize_action_token(match.group(0))
        if lemma is None:
            continue
        prefix = text[max(0, match.start() - 12):match.start()].lower()
        if re.search(r"\b(?:a|an|the|this|their|its)\s+$", prefix):
            continue
        if match.group(0).lower().endswith("ed") and re.search(
            r"\b(?:a|an|the|existing|their|its)\s+$", prefix
        ):
            continue
        occurrences.append((match.start(), match.end(), lemma))
    return occurrences


def _looks_like_package_requirement(dependency: str) -> bool:
    return any(operator in dependency for operator in ("===", "==", "~=", "!=", ">=", "<=", ">", "<"))


def _normalize(value: str) -> str:
    value = re.sub(r"([a-z])([A-Z])", r"\1 \2", value)
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def _has_action(text: str, actions: set[str]) -> bool:
    forms = set().union(*(_ACTION_FORMS.get(action, {action}) for action in actions))
    return any(re.search(rf"\b{re.escape(form)}\b", text) for form in forms)


def _has_file_object(text: str) -> bool:
    return any(re.search(rf"\b{re.escape(noun)}\b", text) for noun in _FILE_OBJECTS)


def _requirement_family(text: str) -> str | None:
    normalized = _normalize(text)
    has_filename = bool(_FILENAME.search(text))
    if _has_action(normalized, _WRITE_ACTIONS) and (_has_file_object(normalized) or has_filename):
        return "write_file"
    if _has_action(normalized, _READ_ACTIONS) and (_has_file_object(normalized) or has_filename):
        return "read_file"
    if _has_action(normalized, _LIST_ACTIONS) and re.search(
        r"\b(files?|workspace|directories|folders?)\b", normalized
    ):
        return "list_files"
    return None


def _generic_requirements(text: str) -> list[str]:
    requirements: list[str] = []
    normalized = _normalize(text)
    normalized = _WORD.sub(
        lambda match: normalize_action_token(match.group(0)) or match.group(0),
        normalized,
    )
    pattern = re.compile(
        r"\b(" + "|".join(sorted(_SPECIALIZED_ACTIONS, key=len, reverse=True))
        + r")\b(?:\s+(?:a|an|the|all|some))?\s+"
        r"([a-z][a-z0-9_-]*(?:\s+[a-z][a-z0-9_-]*){0,2})"
    )
    for action, object_phrase in pattern.findall(normalized):
        object_terms = object_phrase.split()
        while object_terms and object_terms[0] in _TEST_WORKFLOW_QUALIFIERS:
            object_terms.pop(0)
        if action == "generate" and object_terms and object_terms[0] in {
            "test", "tests",
        }:
            continue
        terms = [term for term in object_phrase.split() if term not in _STOP_WORDS]
        if not terms or all(term in _GENERIC_OBJECTS for term in terms):
            continue
        requirement = " ".join([action, *terms])
        if requirement not in requirements:
            requirements.append(requirement)
    return requirements


def extract_requirements(objective: str) -> list[str]:
    """Extract concrete operations; incidental nouns do not imply missing tools."""
    normalized = _normalize(objective)
    normalized = _WORD.sub(
        lambda match: normalize_action_token(match.group(0)) or match.group(0),
        normalized,
    )
    requirements: list[str] = []
    if _has_action(normalized, _WRITE_ACTIONS) and (
        _has_file_object(normalized) or _FILENAME.search(objective)
    ):
        requirements.append("write file")
    if _has_action(normalized, _READ_ACTIONS) and (
        _has_file_object(normalized) or _FILENAME.search(objective)
    ):
        requirements.append("read file")
    if _has_action(normalized, _LIST_ACTIONS) and re.search(
        r"\b(files?|workspace|directories|folders?)\b", normalized
    ):
        requirements.append("list files")

    for requirement in _generic_requirements(normalized):
        if requirement not in requirements:
            requirements.append(requirement)
    return requirements


def _collect_text(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(
            [*(str(key) for key in value), *(_collect_text(item) for item in value.values())]
        )
    if isinstance(value, (list, tuple, set)):
        return " ".join(_collect_text(item) for item in value)
    return "" if value is None else str(value)


def discover_candidates(
    available_permissions: set[str] | None = None,
) -> list[CapabilityCandidate]:
    """Return tool and capability candidates with their current availability."""
    permissions = available_permissions or set()
    candidates: list[CapabilityCandidate] = []
    for tool in list_tools():
        status, reason = _tool_status(tool, permissions)
        candidates.append(CapabilityCandidate(
            name=tool.name,
            source=f"tool:{tool.source}",
            status=status,
            score=0.0,
            reason=reason,
            metadata=_tool_metadata(tool),
        ))
    for capability in find_capabilities():
        status, reason = _capability_status(capability, permissions)
        candidates.append(CapabilityCandidate(
            name=capability.name,
            source=f"capability:{capability.capability_id}",
            status=status,
            score=0.0,
            reason=reason,
            metadata=_capability_metadata(capability),
        ))
    for invention in list_inventions():
        if invention["state"] not in _MATCHABLE_INVENTION_STATES:
            continue
        state = invention["state"]
        if state == "disabled":
            status = "disabled"
            reason = "The matching invention is registered but disabled."
        else:
            status = "not_active"
            reason = (
                "The matching invention exists but has not been explicitly "
                "activated."
            )
        specification = invention.get("specification") or {}
        candidates.append(CapabilityCandidate(
            name=invention["name"],
            source=f"invention:{invention['invention_id']}",
            status=status,
            score=0.0,
            reason=reason,
            metadata=" ".join((
                invention["name"],
                invention.get("rationale") or "",
                specification.get("purpose") or "",
                specification.get("description") or "",
                _collect_text(specification.get("functional_requirements", [])),
            )),
        ))
    return candidates


def _tool_metadata(tool) -> str:
    return " ".join((
        tool.name,
        tool.description,
        _collect_text(getattr(tool, "supported_operations", [])),
        _collect_text(tool.parameters),
        _collect_text(getattr(tool, "output_expectations", {})),
        _collect_text(getattr(tool, "tags", [])),
    ))


def _capability_metadata(capability) -> str:
    return " ".join((
        capability.name,
        capability.description,
        capability.category,
        _collect_text(capability.supported_operations),
        _collect_text(capability.input_requirements),
        _collect_text(capability.output_expectations),
        _collect_text(capability.performance_metrics),
    ))


def _candidate_family(metadata: str) -> str | None:
    normalized = _normalize(metadata)
    if "write file" in normalized or (
        _has_action(normalized, _WRITE_ACTIONS) and _has_file_object(normalized)
    ):
        return "write_file"
    if "read file" in normalized or (
        _has_action(normalized, _READ_ACTIONS) and _has_file_object(normalized)
    ):
        return "read_file"
    if "list files" in normalized or (
        _has_action(normalized, _LIST_ACTIONS)
        and re.search(r"\b(files?|workspace|directories|folders?)\b", normalized)
    ):
        return "list_files"
    return None


def _ordered_terms(text: str) -> list[str]:
    for filename in reversed(list(_FILENAME.finditer(text))):
        stem = _normalize(filename.group(0).rsplit(".", 1)[0])
        filename_terms = stem.split()
        if filename_terms and filename_terms[0] in {
            "example", "input", "output", "sample", "test",
        }:
            filename_terms.pop(0)
        text = (
            text[:filename.start()]
            + " ".join(filename_terms)
            + text[filename.end():]
        )

    def normalize_term(term: str) -> str:
        action = normalize_action_token(term)
        if action is not None:
            return action
        if term.endswith("ies") and len(term) > 4:
            return term[:-3] + "y"
        if term.endswith(("sses", "xes", "zes", "ches", "shes")):
            return term[:-2]
        if (
            term.endswith("s")
            and len(term) > 3
            and not term.endswith(("ss", "us", "is"))
        ):
            return term[:-1]
        return term

    return [
        normalize_term(term)
        for term in _normalize(text).split()
        if term not in _STOP_WORDS
    ]


def _significant_terms(text: str) -> set[str]:
    return {
        term for term in _ordered_terms(text)
        if (
            term not in _GENERIC_OBJECTS
            and term != "top"
            and not term.isdigit()
            and len(term) > 1
        )
    }


def _semantic_score(
    requirement: str,
    metadata: str,
    candidate_name: str,
) -> float:
    required_family = _requirement_family(requirement)
    candidate_family = _candidate_family(metadata)
    if required_family is not None and required_family == candidate_family:
        return 1.0
    if _normalize(requirement) == _normalize(metadata):
        return 1.0

    required_ordered = _ordered_terms(requirement)
    name_ordered = _ordered_terms(candidate_name)
    if name_ordered and required_ordered[:len(name_ordered)] == name_ordered:
        return 1.0

    required_terms = _significant_terms(requirement)
    candidate_terms = _significant_terms(metadata)
    if len(required_terms) < 2 or not required_terms:
        return 0.0
    coverage = len(required_terms & candidate_terms) / len(required_terms)
    return coverage if coverage >= 0.75 else 0.0


def _dependency_is_available(
    dependency: str,
    available_permissions: set[str],
    visited: set[str] | None = None,
) -> bool:
    seen = set() if visited is None else set(visited)
    if dependency in seen:
        return False
    seen.add(dependency)

    tool = get_tool(dependency)
    if tool is not None:
        tool_dependencies = getattr(tool, "dependencies", None) or []
        legacy_runtime_dependencies = [
            item for item in tool_dependencies
            if _looks_like_package_requirement(item)
        ]
        capability_dependencies = [
            item for item in tool_dependencies
            if item not in legacy_runtime_dependencies
        ]
        runtime_dependencies = (
            getattr(tool, "runtime_dependencies", None)
            or legacy_runtime_dependencies
        )
        return (
            tool.enabled
            and tool.execution_policy in {"auto", "approval"}
            and not (set(getattr(tool, "permissions", None) or []) - available_permissions)
            and sandbox_dependencies_available(runtime_dependencies)
            and all(
                _dependency_is_available(item, available_permissions, seen)
                for item in capability_dependencies
            )
        )
    capability = next(
        (
            candidate for candidate in find_capabilities()
            if candidate.capability_id == dependency or candidate.name == dependency
        ),
        None,
    )
    if capability is None or capability.state != CapabilityState.ACTIVE:
        return False
    if set(capability.permissions or []) - available_permissions:
        return False
    return all(
        _dependency_is_available(item, available_permissions, seen)
        for item in (capability.dependencies or [])
    )


def _tool_status(tool, available_permissions: set[str]) -> tuple[str, str]:
    if not tool.enabled:
        return "disabled", "The matching tool is registered but disabled."
    if tool.execution_policy == "disabled":
        return "insufficient_permission", "The tool execution policy denies execution."
    if tool.execution_policy not in {"auto", "approval"}:
        return "insufficient_permission", "The tool has an unsupported execution policy."

    declared_dependencies = getattr(tool, "dependencies", None) or []
    legacy_runtime_dependencies = [
        item for item in declared_dependencies
        if _looks_like_package_requirement(item)
    ]
    capability_dependencies = [
        item for item in declared_dependencies
        if item not in legacy_runtime_dependencies
    ]
    missing_dependencies = [
        dependency for dependency in capability_dependencies
        if not _dependency_is_available(dependency, available_permissions)
    ]
    if missing_dependencies:
        return "missing_dependency", f"Unavailable dependencies: {missing_dependencies!r}."
    runtime_dependencies = getattr(tool, "runtime_dependencies", None)
    if not runtime_dependencies and legacy_runtime_dependencies:
        runtime_dependencies = legacy_runtime_dependencies
    if not sandbox_dependencies_available(runtime_dependencies):
        dependency_label = runtime_dependencies or []
        return (
            "missing_dependency",
            f"Unavailable sandbox dependencies: {dependency_label!r}.",
        )
    if (
        "verification:png_grayscale" in (getattr(tool, "tags", None) or [])
        and not runtime_dependencies
    ):
        return (
            "missing_dependency",
            "The PNG grayscale tool is missing its pinned Pillow sandbox dependency.",
        )
    missing_permissions = set(getattr(tool, "permissions", None) or []) - available_permissions
    if missing_permissions:
        return "insufficient_permission", f"Unavailable permissions: {sorted(missing_permissions)!r}."
    if legacy_runtime_dependencies:
        return (
            "stale_metadata",
            "Supported sandbox packages are recorded in the legacy capability "
            "dependency field; the package is sandbox-provisioned, but the "
            "registry metadata should be normalized on reload.",
        )

    if tool.execution_policy == "approval":
        return "approval_required", "Execution is available after human approval."
    return "available", ""


def _capability_status(capability, available_permissions: set[str]) -> tuple[str, str]:
    state = capability.state.value if isinstance(capability.state, CapabilityState) else capability.state
    if state == CapabilityState.DISABLED.value:
        return "disabled", "The capability is registered but disabled."
    if state != CapabilityState.ACTIVE.value:
        return "not_active", f"The capability is not active (state: {state})."

    missing_dependencies = [
        dependency for dependency in capability.dependencies
        if not _dependency_is_available(dependency, available_permissions)
    ]
    if missing_dependencies:
        return "missing_dependency", f"Unavailable dependencies: {missing_dependencies!r}."
    missing_permissions = set(capability.permissions or []) - available_permissions
    if missing_permissions:
        return "insufficient_permission", f"Unavailable permissions: {sorted(missing_permissions)!r}."
    return "available", ""


def match_capabilities(
    requirements: list[str],
    available_permissions: set[str] | None = None,
) -> dict[str, RequirementMatch]:
    """Match requirements against tool/capability metadata and availability."""
    permissions = available_permissions or set()
    matches: dict[str, RequirementMatch] = {}
    discovered = discover_candidates(permissions)
    for requirement in requirements:
        candidates: list[CapabilityCandidate] = []
        for candidate in discovered:
            score = _semantic_score(
                requirement,
                candidate.metadata,
                candidate.name,
            )
            if not score:
                continue
            candidates.append(CapabilityCandidate(
                name=candidate.name,
                source=candidate.source,
                status=candidate.status,
                score=score,
                reason=candidate.reason,
                metadata=candidate.metadata,
            ))
        candidates.sort(
            key=lambda candidate: (
                candidate.available,
                candidate.score,
                candidate.name,
            ),
            reverse=True,
        )
        matches[requirement] = RequirementMatch(requirement, candidates)
    return matches


def analyze_capabilities(
    objective: str,
    available_permissions: set[str] | None = None,
    *,
    requirements: list[str] | None = None,
) -> CapabilityAnalysis:
    """Extract, discover, match and classify gaps as one shared analysis."""
    requirements = (
        extract_requirements(objective)
        if requirements is None
        else list(dict.fromkeys(requirements))
    )
    matches = match_capabilities(requirements, available_permissions)
    gaps: list[CapabilityGap] = []
    gap_types = {
        "missing": ("missing tool", "No semantically matching capability is registered."),
        "disabled": ("capability unavailable", "A matching capability exists but is disabled."),
        "not_active": ("capability unavailable", "A matching capability exists but is not active."),
        "insufficient_permission": (
            "insufficient permission",
            "A matching capability exists but its execution policy or permissions prevent use.",
        ),
        "missing_dependency": (
            "missing dependency",
            "A matching capability exists but one or more dependencies are unavailable.",
        ),
        "stale_metadata": (
            "stale metadata",
            "A matching tool uses legacy dependency metadata and should be reactivated.",
        ),
    }
    for requirement, match in matches.items():
        if match.selected is not None:
            continue
        gap_type, reason = gap_types[match.status]
        gaps.append(CapabilityGap(
            requirement=requirement,
            gap_type=gap_type,
            reason=reason,
            confidence=0.9 if match.status == "missing" else 1.0,
            existing_candidates=[candidate.name for candidate in match.candidates],
        ))
    return CapabilityAnalysis(requirements, matches, gaps)
