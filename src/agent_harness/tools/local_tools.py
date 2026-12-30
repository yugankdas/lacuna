"""Built-in tools restricted to the Lacuna workspace."""
import codecs
import json
from pathlib import Path

from agent_harness.config import WORKSPACE
from agent_harness.experimentation.dependencies import PILLOW_DEPENDENCY
from agent_harness.experimentation.runner import execute_approved_tool
from agent_harness.memory.manager import save_memory
from agent_harness.tools.models import Tool
from agent_harness.tools.registry import get_tool, register_tool


_BINARY_EXTENSIONS = {
    ".bmp", ".class", ".dll", ".exe", ".gif", ".gz", ".ico", ".jpeg",
    ".jpg", ".mp3", ".mp4", ".pdf", ".png", ".so", ".tar", ".tif",
    ".tiff", ".webp", ".zip",
}
_PNG_INSPECTOR_SOURCE = '''from collections import Counter
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageCms

WORKSPACE_ROOT = Path("/work/data")

def run(*, source_path: str) -> dict:
    root = WORKSPACE_ROOT.resolve(strict=True)
    candidate = Path(source_path)
    if ".." in candidate.parts:
        raise ValueError("Path traversal is not permitted.")
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=True)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Image path must remain inside the workspace.") from exc
    if not resolved.is_file():
        raise ValueError("Image path must identify a regular file.")

    try:
        with Image.open(resolved) as image:
            if image.format != "PNG":
                raise ValueError("Source file is not a PNG image.")
            image.verify()
        with Image.open(resolved) as image:
            image.load()
            rgba = image.convert("RGBA")
            width, height = image.size
            coordinates = [
                (0, 0), (width // 4, height // 4), (width // 2, height // 2),
                (3 * width // 4, 3 * height // 4), (width - 1, height - 1),
            ]
            samples = [
                {"xy": [x, y], "rgba": list(rgba.getpixel((x, y)))}
                for x, y in coordinates
            ]
            alpha_counts = Counter(
                rgba.getchannel("A").get_flattened_data()
            )
            profile = image.info.get("icc_profile")
            profile_description = None
            if profile:
                try:
                    profile_description = ImageCms.getProfileDescription(
                        ImageCms.ImageCmsProfile(BytesIO(profile))
                    ).strip()
                except (OSError, ValueError):
                    profile_description = "unreadable ICC profile"
            transparency = image.info.get("transparency")
            if isinstance(transparency, bytes):
                transparency = {
                    "type": "bytes",
                    "length": len(transparency),
                    "sample": list(transparency[:16]),
                }
            elif isinstance(transparency, tuple):
                transparency = list(transparency)
            palette_entries = (
                len(image.getpalette() or []) // 3 if image.mode == "P" else 0
            )
            return {
                "format": image.format,
                "dimensions": [width, height],
                "mode": image.mode,
                "info_keys": sorted(image.info),
                "gamma": image.info.get("gamma"),
                "icc_profile_bytes": len(profile) if profile else 0,
                "icc_profile_description": profile_description,
                "palette_entries": palette_entries,
                "transparency": transparency,
                "samples": samples,
                "alpha_counts": {
                    str(value): count for value, count in sorted(alpha_counts.items())
                },
            }
    except ValueError:
        raise
    except (OSError, SyntaxError) as exc:
        raise ValueError("Source file is not a valid PNG image.") from exc
'''
_PNG_INSPECTOR_INPUTS = {
    "type": "object",
    "properties": {
        "source_path": {
            "type": "string",
            "format": "path",
            "x-lacuna-path-access": "read",
            "description": "PNG file to inspect inside the workspace.",
        },
    },
    "required": ["source_path"],
    "additionalProperties": False,
}
_PNG_INSPECTOR_OUTPUTS = {
    "type": "object",
    "description": "PNG format, dimensions, metadata, sample pixels, and alpha counts.",
    "additionalProperties": True,
}


def _workspace_path(filename: str) -> Path:
    if not filename or not filename.strip():
        raise ValueError("Filename cannot be empty.")
    root = WORKSPACE.resolve()
    candidate = (root / filename).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("Path must stay inside the workspace directory.") from exc
    return candidate


def _is_binary_file(path: Path) -> bool:
    if path.suffix.lower() in _BINARY_EXTENSIONS:
        return True
    with path.open("rb") as stream:
        prefix = stream.read(4096)
    if b"\x00" in prefix:
        return True
    try:
        codecs.getincrementaldecoder("utf-8")("strict").decode(prefix, final=False)
    except UnicodeDecodeError:
        return True
    return False


def binary_read_error(filename: str) -> str | None:
    path = _workspace_path(filename)
    if path.is_file() and _is_binary_file(path):
        instruction = (
            "Use inspect_png for PNG image inspection."
            if path.suffix.lower() == ".png"
            else "Use an appropriate binary-file inspection tool."
        )
        return f"Binary files cannot be read as UTF-8 text. {instruction}"
    return None


def list_files() -> str:
    WORKSPACE.mkdir(parents=True, exist_ok=True)
    files = []
    for path in sorted(WORKSPACE.iterdir(), key=lambda item: item.name):
        if path.is_symlink() or not path.is_file():
            continue
        files.append({
            "name": path.name,
            "extension": path.suffix.lower(),
            "size_bytes": path.stat(follow_symlinks=False).st_size,
        })
    return json.dumps({"files": files}, ensure_ascii=False)

def read_file(filename: str) -> str:
    path = _workspace_path(filename)
    if not path.is_file():
        raise FileNotFoundError(
            f"No file named {filename!r} exists in the workspace."
        )
    message = binary_read_error(filename)
    if message:
        raise ValueError(message)
    return path.read_text(encoding="utf-8")


def inspect_png(source_path: str) -> str:
    return execute_approved_tool(
        _PNG_INSPECTOR_SOURCE,
        {"source_path": source_path},
        _PNG_INSPECTOR_INPUTS,
        _PNG_INSPECTOR_OUTPUTS,
        WORKSPACE,
        dependencies=[PILLOW_DEPENDENCY],
    )


def write_file(filename: str, content: str) -> str:
    path = _workspace_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"wrote {len(content)} characters to {filename}"

def register_local_tools() -> None:
    definitions = [
        Tool(
            name="list_files",
            description=(
                "List workspace files with their names, extensions, and sizes in bytes."
            ),
            parameters={"type": "object", "properties": {}, "additionalProperties": False},
            source="local", executor=list_files,
        ),
        Tool(
            name="read_file",
            description=(
                "Read UTF-8 text files only. Do not use for images or binary files; "
                "use inspect_png for PNG image inspection."
            ),
            parameters={"type": "object", "properties": {
                "filename": {"type": "string"}},
                "required": ["filename"], "additionalProperties": False},
            source="local", executor=read_file,
        ),
        Tool(
            name="inspect_png",
            description=(
                "Inspect a PNG in the workspace using Pillow in an isolated sandbox. "
                "Returns format, dimensions, mode, metadata, representative RGBA "
                "pixels, and alpha counts. Use instead of read_file for PNG files."
            ),
            parameters=_PNG_INSPECTOR_INPUTS,
            source="local",
            executor=inspect_png,
            dependencies=[],
            runtime_dependencies=[PILLOW_DEPENDENCY],
        ),
        Tool(
            name="write_file",
            description="Write content to a file in the workspace directory.",
            parameters={"type": "object", "properties": {
                "filename": {"type": "string"}, "content": {"type": "string"}},
                "required": ["filename", "content"], "additionalProperties": False},
            source="local", executor=write_file,
        ),
        Tool(
            name="save_memory",
            description="Save an important fact to persistent memory.",
            parameters={"type": "object", "properties": {
                "fact": {"type": "string", "description": "The fact to remember."}},
                "required": ["fact"], "additionalProperties": False},
            source="local", executor=save_memory,
        ),
    ]
    for tool in definitions:
        if get_tool(tool.name) is None:
            register_tool(tool)
