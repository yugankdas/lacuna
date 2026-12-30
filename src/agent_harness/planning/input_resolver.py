"""Resolve objective input references against the workspace without opening files."""
import os
import re
from pathlib import Path

from agent_harness.planning.models import ObjectiveAnalysis

_FORMAT = re.compile(
    r"\b(csv|tsv|xlsx|xls|parquet|pdf|json|txt|log|docx|wav|mp3|ics|vcf|vcard)\b",
    re.IGNORECASE,
)
_SUPPORTED_SUFFIXES = {
    ".csv", ".tsv", ".xlsx", ".xls", ".parquet", ".pdf", ".json", ".txt", ".log",
    ".docx", ".wav", ".mp3", ".ics", ".vcf", ".vcard",
}


def _inside_workspace(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def resolve_workspace_inputs(
    analysis: ObjectiveAnalysis,
    workspace: Path,
) -> ObjectiveAnalysis:
    """Record existing workspace resources without requiring them at plan time."""
    root = workspace.resolve()
    questions = list(analysis.clarification_questions)

    for reference in analysis.inputs:
        match = _FORMAT.search(reference)
        explicit = Path(reference)
        suffix = explicit.suffix.lower()
        is_explicit_path = (
            explicit.is_absolute()
            or "/" in reference
            or "\\" in reference
            or suffix in _SUPPORTED_SUFFIXES
        )
        if is_explicit_path:
            path = (
                Path(os.path.abspath(explicit))
                if explicit.is_absolute()
                else (root / reference).resolve()
            )
            if not _inside_workspace(path, root):
                analysis.input_candidates[reference] = []
                questions.append(
                    f"The path {reference!r} is outside the workspace. "
                    "Provide a workspace file path to continue."
                )
                continue
            resolved = path.resolve()
            if not _inside_workspace(resolved, root):
                analysis.input_candidates[reference] = []
                questions.append(
                    f"The path {reference!r} resolves outside the workspace. "
                    "Provide a workspace file path to continue."
                )
                continue
            candidates = [_relative(resolved, root)] if resolved.is_file() else []
            analysis.input_candidates[reference] = candidates
            if candidates:
                analysis.resolved_inputs[reference] = candidates[0]
            else:
                questions.append(
                    f"I couldn't find {reference!r} in the workspace. "
                    "Add the file or provide an existing workspace path to continue."
                )
            continue

        if match is None:
            continue
        file_format = match.group(1).lower()
        suffix = "." + file_format
        found = set()
        for candidate in root.rglob(f"*{suffix}"):
            resolved = candidate.resolve()
            if (
                _inside_workspace(resolved, root)
                and resolved.is_file()
                and not any(part.startswith(".") for part in candidate.relative_to(root).parts)
            ):
                found.add(_relative(resolved, root))
        candidates = sorted(found)
        analysis.input_candidates[reference] = candidates

    analysis.clarification_questions = list(dict.fromkeys(questions))
    return analysis
