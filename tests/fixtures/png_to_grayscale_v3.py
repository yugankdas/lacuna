from pathlib import Path

from PIL import Image


WORKSPACE_ROOT = Path("/work/data")


def _require_within_workspace(path: Path, root: Path) -> Path:
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise ValueError("Paths must remain inside the sandbox workspace.") from exc
    return path


def _source_path(value: str, root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("source_path must be a non-empty path string.")
    candidate = Path(value)
    if ".." in candidate.parts:
        raise ValueError("Path traversal is not permitted.")
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError("Source file does not exist.") from exc
    _require_within_workspace(resolved, root)
    if not resolved.is_file():
        raise ValueError("Source path must identify an existing regular file.")
    return resolved


def _destination_path(value: str, root: Path) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("destination_path must be a non-empty path string.")
    candidate = Path(value)
    if ".." in candidate.parts:
        raise ValueError("Path traversal is not permitted.")
    if not candidate.is_absolute():
        candidate = root / candidate
    if not candidate.name:
        raise ValueError("Destination must identify a file.")

    try:
        parent = candidate.parent.resolve(strict=True)
    except FileNotFoundError as exc:
        raise ValueError("Destination directory does not exist.") from exc
    _require_within_workspace(parent, root)
    if not parent.is_dir():
        raise ValueError("Destination parent must be an existing directory.")

    destination = parent / candidate.name
    if destination.exists() or destination.is_symlink():
        raise ValueError("Destination already exists; choose a new output path.")
    return destination


def _gray_pixels(image: Image.Image, has_alpha: bool) -> tuple[bytes, bytes | None]:
    rgba = image.convert("RGBA")
    pixels = rgba.tobytes()
    gray = bytes(
        (299 * pixels[offset] + 587 * pixels[offset + 1] + 114 * pixels[offset + 2] + 500)
        // 1000
        for offset in range(0, len(pixels), 4)
    )
    alpha = bytes(pixels[3::4]) if has_alpha else None
    return gray, alpha


def run(*, source_path: str, destination_path: str) -> dict[str, str]:
    root = WORKSPACE_ROOT.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Sandbox workspace is not a directory.")
    source = _source_path(source_path, root)
    destination = _destination_path(destination_path, root)
    if source == destination:
        raise ValueError("Source and destination paths must be different.")

    try:
        with Image.open(source) as image:
            if image.format != "PNG":
                raise ValueError("Source file is not a PNG image.")
            image.verify()
        with Image.open(source) as image:
            if image.mode not in {"RGB", "RGBA", "L", "LA", "P"}:
                raise ValueError(f"Unsupported PNG mode: {image.mode}.")
            image.load()
            dimensions = image.size
            has_alpha = "A" in image.getbands() or "transparency" in image.info
            if image.mode == "LA" or (image.mode == "L" and not has_alpha):
                grayscale = image.copy()
            else:
                gray_bytes, alpha_bytes = _gray_pixels(image, has_alpha)
                gray = Image.frombytes("L", dimensions, gray_bytes)
                if has_alpha:
                    alpha_image = Image.frombytes("L", dimensions, alpha_bytes)
                    grayscale = Image.merge("LA", (gray, alpha_image))
                else:
                    grayscale = gray
    except ValueError:
        raise
    except (OSError, SyntaxError) as exc:
        raise ValueError("Source file is not a valid PNG image.") from exc

    grayscale.save(destination, format="PNG")
    with Image.open(destination) as output:
        if output.format != "PNG":
            raise ValueError("Generated output is not a valid PNG image.")
        output.load()
        if output.size != dimensions or output.mode not in {"L", "LA"}:
            raise ValueError("Generated PNG failed grayscale or dimension validation.")

    return {"output_path": str(destination)}
