"""Conservative extraction of goals and constraints from natural-language objectives."""
import re

from agent_harness.capabilities.matcher import action_occurrences, extract_requirements
from agent_harness.planning.models import ObjectiveAnalysis

_CONSTRAINT = re.compile(
    r"\b(?:must|should|only|without|within|at most|no more than|never|"
    r"preserve|do not|don't|avoid|required to)\b[^.;\n]*",
    re.IGNORECASE,
)
_INPUT = re.compile(
    r"\b(?:from|against|using|given)\s+"
    r"([A-Z0-9][\w./ -]{0,80}?)(?=\s+(?:and then|then|to|into|that|which)\b|[,.;\n]|$)",
    re.IGNORECASE,
)
_LABELED_INPUT = re.compile(
    r"\binputs?\s*:\s*([^.;\n]{1,100})",
    re.IGNORECASE,
)
_OUTPUT = re.compile(
    r"\b(?:output|result|save|write|export|produce|generate|return|serialize)\b"
    r"(?:\s+(?:(?:should|must|will)\s+)?"
    r"(?:contain|include|list|provide|consist\s+of|be|contains?|includes?))?"
    r"(?:\s+(?:the|a|an))?\s+([^.;\n]{2,100})",
    re.IGNORECASE,
)
_OUTPUT_DECLARATION = re.compile(
    r"\b(?:the\s+)?(?:outputs?|results?)\s+"
    r"(?:(?:should|must|will)\s+)?"
    r"(?:contain|include|list|provide|consist\s+of|be)\b[^.;\n]*",
    re.IGNORECASE,
)
_DATASET_FILE = re.compile(
    r"(?<!\w)(?:workspace/)?[\w./-]+\."
    r"(?:csv|tsv|xlsx|xls|parquet|pdf|json|txt|log|docx|wav|mp3|ics|vcf|vcard)\b",
    re.IGNORECASE,
)
_READ_PATH = re.compile(
    r"""\b(?:read|open|view|display|retrieve)\s+(?:the\s+)?(?:
    (?P<quote>["'`])(?P<quoted_path>[^"'`]+)(?P=quote)
    |(?P<path>(?:[A-Za-z]:)?/?[\w.-]+(?:[/\\][\w.-]+)+))""",
    re.IGNORECASE | re.VERBOSE,
)
_OUTPUT_FILE = re.compile(
    r"\b(?:to|as)\s+((?:workspace/)?[\w./-]+\."
    r"(?:csv|tsv|xlsx|xls|parquet|md|txt|json|png|pdf|docx|ics))\b",
    re.IGNORECASE,
)
_CRITERION = re.compile(
    r"\b(?:ensure|verify|validate|preserve|reject|confirm|must|should|"
    r"success(?:ful)?(?:ly)?)\b[^.;\n]*",
    re.IGNORECASE,
)
_QUALITY_CRITERION = re.compile(
    r"\b(?:identify|detect|distinguish|classify|recommend)\b[^,.;\n]*",
    re.IGNORECASE,
)
_RANK_CRITERION = re.compile(
    r"\b(?:identify|select|find|rank)\s+(?:the\s+)?"
    r"(?:top\s+\w+|\w+\s+(?:highest|lowest)-paid)\b[^,.;\n]*",
    re.IGNORECASE,
)
_VAGUE_OBJECTIVES = {
    "do it", "handle it", "fix it", "make it better", "improve it",
    "process this", "do the thing", "take care of it",
}
_OBJECT_ACTIONS = {
    "analyze", "calculate", "classify", "compare", "compress", "convert",
    "create", "deduplicate", "delete", "download", "extract", "forecast",
    "generate", "list", "merge", "move", "normalize", "read", "render",
    "save", "search", "send", "summarize", "transcribe", "translate",
    "upload", "write",
}
_GENERIC_ACTIONS = {
    "analyze", "build", "create", "do", "fix", "generate", "handle",
    "help", "improve", "make", "process",
}
_FILE_REFERENT = re.compile(
    r"\b(?:file|files|document|documents|dataset|spreadsheet|log|logs)\b",
    re.IGNORECASE,
)


def _workspace_relative(path: str) -> str:
    normalized = path.replace("\\", "/")
    return (
        normalized[len("workspace/"):]
        if normalized.lower().startswith("workspace/")
        else normalized
    )


def _unique_matches(pattern: re.Pattern, text: str) -> list[str]:
    result = []
    for match in pattern.finditer(text):
        group = 1 if pattern in {_INPUT, _OUTPUT, _LABELED_INPUT} else 0
        value = " ".join(match.group(group).split())
        if value and value not in result:
            result.append(value)
    return result


def analyze_objective(objective: str) -> ObjectiveAnalysis:
    """Extract explicit intent while asking instead of guessing at vague requests."""
    normalized = re.sub(r"\s+", " ", objective).strip()
    lowered = normalized.lower().rstrip(".!?")
    requirements = extract_requirements(normalized)
    tokens = re.findall(r"[a-z0-9]+", lowered)
    clarification_questions: list[str] = []
    if not normalized or lowered in _VAGUE_OBJECTIVES:
        clarification_questions.append(
            "What specific outcome or artifact should I produce?"
        )
    elif len(tokens) <= 2 and not requirements and tokens and tokens[0] in _GENERIC_ACTIONS:
        clarification_questions.append(
            "What specific outcome or artifact should I produce?"
        )
    elif re.search(r"\b(?:it|this|that|something)\b", lowered) and not requirements:
        clarification_questions.append(
            "What does the reference refer to, and what should happen to it?"
        )

    constraint_source = _OUTPUT_DECLARATION.sub("", normalized)
    constraints = _unique_matches(_CONSTRAINT, constraint_source)
    labeled_fields = re.sub(
        r"\boutputs?\s*:\s*",
        "output ",
        normalized,
        flags=re.IGNORECASE,
    )
    output_file = _OUTPUT_FILE.search(normalized)
    output_path = (
        _workspace_relative(output_file.group(1)) if output_file else None
    )
    explicit_files = [
        _workspace_relative(match.group(0))
        for match in _DATASET_FILE.finditer(normalized)
    ]
    explicit_read_paths = [
        _workspace_relative(
            match.group("quoted_path") or match.group("path")
        )
        for match in _READ_PATH.finditer(normalized)
    ]
    inputs = list(dict.fromkeys(
        path
        for path in [*explicit_files, *explicit_read_paths]
        if path != output_path
    ))
    if not inputs:
        inputs = list(dict.fromkeys(
            _unique_matches(_INPUT, normalized)
            + _unique_matches(_LABELED_INPUT, normalized)
        ))
    if not inputs and re.search(
        r"\bCSV\s+(?:dataset|file|data)\b", normalized, re.IGNORECASE
    ):
        inputs = ["CSV dataset"]
    action_set = {
        action for _, _, action in action_occurrences(normalized)
    }
    is_file_listing = (
        "list" in action_set
        and re.search(r"\bfiles?\b", normalized, re.IGNORECASE) is not None
    )
    if (
        not inputs
        and not clarification_questions
        and not is_file_listing
        and "parse" in action_set
        and _FILE_REFERENT.search(normalized)
    ):
        clarification_questions.append(
            "Which workspace file should I use? Select a file or provide its workspace-relative path."
        )
    if output_path:
        outputs = [output_path]
    else:
        outputs = _unique_matches(_OUTPUT, labeled_fields)
        if not outputs:
            action_positions = action_occurrences(normalized)
            for index, (start, end, action) in enumerate(action_positions):
                if action not in {"generate", "produce", "return", "save", "write"}:
                    continue
                clause_end = (
                    action_positions[index + 1][0]
                    if index + 1 < len(action_positions)
                    else len(normalized)
                )
                value = re.split(
                    r"[.!?]", normalized[end:clause_end], maxsplit=1
                )[0].strip(" ,;")
                if value:
                    outputs.append(value)
                    break
    criteria = _unique_matches(_CRITERION, constraint_source)
    if re.search(r"\bdata\s+quality\b", normalized, re.IGNORECASE):
        criteria.extend(
            item for item in _unique_matches(_QUALITY_CRITERION, normalized)
            if item not in criteria
        )
    criteria.extend(
        item for item in _unique_matches(_RANK_CRITERION, normalized)
        if item not in criteria
    )

    if normalized and not clarification_questions:
        goals = [normalized.rstrip(".!?")]
        has_action = any(
            re.search(rf"\b{re.escape(action)}\b", lowered)
            for action in _OBJECT_ACTIONS
        )
        confidence = min(
            1.0,
            0.45 + (0.25 if has_action else 0.0)
            + (0.2 if requirements else 0.0)
            + (0.1 if constraints or criteria else 0.0),
        )
        confidence = round(confidence, 3)
    else:
        goals = []
        confidence = 0.25 if normalized else 0.0

    return ObjectiveAnalysis(
        objective=objective,
        goals=goals,
        constraints=constraints,
        inputs=inputs,
        outputs=outputs,
        success_criteria=criteria,
        clarification_questions=clarification_questions,
        confidence=confidence,
    )
