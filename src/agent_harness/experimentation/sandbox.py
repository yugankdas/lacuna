"""Fail-closed Docker/Podman execution for generated code."""
from dataclasses import dataclass
from enum import Enum
import json
import os
import shutil
import stat
import subprocess
import threading
import tempfile
import time
import struct
import zlib
from pathlib import Path

from jsonschema import ValidationError, validate as validate_json

from agent_harness.experimentation.dependencies import (
    PILLOW_DEPENDENCY,
    PILLOW_SANDBOX_IMAGE,
    sandbox_dependencies_available,
)
from agent_harness.invention.specification import path_access_for_schema


_STANDARD_SANDBOX_IMAGE = "python:3.12-slim"

class SandboxStatus(str, Enum):
    PASSED = "passed"
    FUNCTIONAL_FAILURE = "functional_failure"
    GENERATED_TEST_FAILURE = "generated_test_failure"
    TIMED_OUT = "timed_out"
    FAILED = "failed"
    BLOCKED = "blocked"
    UNSUPPORTED = "unsupported"


@dataclass
class SandboxResult:
    status: SandboxStatus
    stdout: str = ""
    stderr: str = ""
    detail: str = ""
    exit_code: int | None = None
    duration_ms: float = 0.0
    failure_kind: str | None = None


def available_container_runtime() -> str | None:
    for runtime in ("docker", "podman"):
        resolved = shutil.which(runtime)
        if resolved:
            return resolved
    return None


def _test_runner(include_generated_tests: bool = True) -> str:
    generated_test_run = (
        'run_tests("/work/generated_tests.py", "GENERATED_TESTS", 21)'
        if include_generated_tests else ""
    )
    return f"""import runpy
import sys
import traceback

sys.path.insert(0, "/work")

def run_tests(path, label, exit_code):
    try:
        namespace = runpy.run_path(path)
        tests = [
            value for name, value in namespace.items()
            if name.startswith("test_") and callable(value)
        ]
        if not tests:
            raise AssertionError(f"{{label}} did not define any test functions")
        for test in tests:
            test()
        print(f"{{label}}_PASSED={{len(tests)}}")
    except BaseException:
        traceback.print_exc()
        print(f"{{label}}_FAILED")
        raise SystemExit(exit_code)

run_tests("/work/validation_tests.py", "TRUSTED_TESTS", 20)
{generated_test_run}
"""


def _read_bounded(stream, output: bytearray, limit: int, overflow: list[bool]) -> None:
    while True:
        chunk = stream.read(8192)
        if not chunk:
            return
        remaining = limit - len(output)
        if remaining > 0:
            output.extend(chunk[:remaining])
        if len(chunk) > remaining:
            overflow[0] = True


def _run_container(command: list[str], timeout_seconds: float) -> tuple[int | None, str, str, bool]:
    output_limit = 512 * 1024
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={"PATH": os.defpath},
    )
    stdout = bytearray()
    stderr = bytearray()
    stdout_overflow = [False]
    stderr_overflow = [False]
    readers = [
        threading.Thread(
            target=_read_bounded,
            args=(process.stdout, stdout, output_limit, stdout_overflow),
            daemon=True,
        ),
        threading.Thread(
            target=_read_bounded,
            args=(process.stderr, stderr, output_limit, stderr_overflow),
            daemon=True,
        ),
    ]
    for reader in readers:
        reader.start()
    try:
        return_code = process.wait(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        for reader in readers:
            reader.join(timeout=1)
        return None, stdout.decode(errors="replace"), stderr.decode(errors="replace"), True
    for reader in readers:
        reader.join()
    out = stdout.decode(errors="replace")
    err = stderr.decode(errors="replace")
    if stdout_overflow[0]:
        out += "\n[truncated: stdout exceeded 512 KiB]"
    if stderr_overflow[0]:
        err += "\n[truncated: stderr exceeded 512 KiB]"
    return return_code, out, err, False


def _container_command(
    runtime: str, mount: Path, entry_point: str, timeout_seconds: float,
    memory_mb: int, cpu_limit: float, image: str = _STANDARD_SANDBOX_IMAGE,
    working_directory: str = "/work",
) -> list[str]:
    return [
        runtime, "run", "--rm",
        "--network", "none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--pids-limit=64",
        "--cpus", str(cpu_limit),
        "--memory", f"{memory_mb}m",
        "--stop-timeout", "1",
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m",
        "--user", "65534:65534",
        "-v", f"{mount}:/work:rw",
        "-w", working_directory,
        image,
        "python", "-I", f"/work/{entry_point}",
    ]


def _sandbox_image(runtime: str, dependencies: list[str] | None) -> str:
    if not dependencies:
        return _STANDARD_SANDBOX_IMAGE
    if not sandbox_dependencies_available(dependencies):
        raise ValueError(
            "Sandbox dependencies are restricted to the pinned PNG dependency: "
            f"{PILLOW_DEPENDENCY}."
        )

    dockerfile = (
        "FROM python:3.12-slim\n"
        "RUN python -m pip install --no-cache-dir --disable-pip-version-check "
        f"{PILLOW_DEPENDENCY}\n"
    )
    try:
        result = subprocess.run(
            [
                runtime, "build", "--network=default",
                "--tag", PILLOW_SANDBOX_IMAGE, "-",
            ],
            input=dockerfile,
            capture_output=True,
            text=True,
            timeout=300,
            env={"PATH": os.defpath},
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise TimeoutError("Timed out provisioning the pinned Pillow sandbox image.") from exc
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()[-2000:]
        raise RuntimeError(
            "Could not provision the pinned Pillow sandbox image"
            + (f": {detail}" if detail else ".")
        )
    return PILLOW_SANDBOX_IMAGE


def run_in_sandbox(
    source: str,
    test_source: str,
    timeout_seconds: float = 10,
    *,
    trusted_test_source: str | None = None,
    dependencies: list[str] | None = None,
    workspace_files: dict[str, bytes] | None = None,
    additional_sources: dict[str, str] | None = None,
    run_generated_tests: bool = True,
    memory_mb: int = 128,
    cpu_limit: float = 1.0,
) -> SandboxResult:
    """Run generated code only in a resource-limited, networkless container."""
    runtime = available_container_runtime()
    if runtime is None:
        return SandboxResult(
            SandboxStatus.UNSUPPORTED,
            detail="No Docker or Podman runtime is available; execution is fail-closed.",
            failure_kind="sandbox_unavailable",
        )
    if timeout_seconds <= 0 or memory_mb <= 0 or cpu_limit <= 0:
        return SandboxResult(
            SandboxStatus.BLOCKED,
            detail="Sandbox timeout, memory and CPU limits must be positive.",
            failure_kind="invalid_resource_limits",
        )
    if workspace_files is not None:
        if not isinstance(workspace_files, dict):
            return SandboxResult(
                SandboxStatus.BLOCKED,
                detail="Sandbox workspace files must be a mapping of relative paths to bytes.",
                failure_kind="invalid_workspace_files",
            )
        for name, content in workspace_files.items():
            relative = Path(name) if isinstance(name, str) else None
            if (
                relative is None
                or not name
                or relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or not isinstance(content, bytes)
            ):
                return SandboxResult(
                    SandboxStatus.BLOCKED,
                    detail="Sandbox workspace files require safe relative paths and byte content.",
                    failure_kind="invalid_workspace_files",
                )
    if additional_sources is not None:
        if not isinstance(additional_sources, dict):
            return SandboxResult(
                SandboxStatus.BLOCKED,
                detail="Additional sandbox sources must map relative paths to source text.",
                failure_kind="invalid_additional_sources",
            )
        reserved_names = {
            "tool.py", "generated_tests.py", "validation_tests.py", "run_tests.py",
        }
        for name, source_text in additional_sources.items():
            relative = Path(name) if isinstance(name, str) else None
            if (
                relative is None
                or not name
                or relative.is_absolute()
                or ".." in relative.parts
                or not relative.parts
                or relative.suffix != ".py"
                or relative.name in reserved_names
                or not isinstance(source_text, str)
            ):
                return SandboxResult(
                    SandboxStatus.BLOCKED,
                    detail="Additional sandbox sources require safe relative Python paths and source text.",
                    failure_kind="invalid_additional_sources",
                )
    if not isinstance(run_generated_tests, bool):
        return SandboxResult(
            SandboxStatus.BLOCKED,
            detail="The generated-test execution policy must be boolean.",
            failure_kind="invalid_test_policy",
        )
    try:
        image = _sandbox_image(runtime, dependencies)
    except ValueError as exc:
        return SandboxResult(
            SandboxStatus.BLOCKED,
            detail=str(exc),
            failure_kind="unsupported_dependency",
        )
    except (OSError, RuntimeError, TimeoutError) as exc:
        return SandboxResult(
            SandboxStatus.FAILED,
            detail=f"Sandbox dependency provisioning failed: {type(exc).__name__}: {exc}",
            failure_kind="dependency_provisioning",
        )

    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lacuna-invention-") as directory:
        path = Path(directory)
        path.chmod(0o777)
        data_dir = path / "data"
        data_dir.mkdir(mode=0o777)
        data_dir.chmod(0o777)
        for name, content in (workspace_files or {}).items():
            destination = data_dir / name
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o777)
            destination.write_bytes(content)
            destination.chmod(0o444)
        for name, source_text in (additional_sources or {}).items():
            destination = path / name
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o755)
            destination.write_text(source_text, encoding="utf-8")
            destination.chmod(0o444)
        (path / "tool.py").write_text(source, encoding="utf-8")
        if run_generated_tests:
            (path / "generated_tests.py").write_text(test_source, encoding="utf-8")
        (path / "validation_tests.py").write_text(
            trusted_test_source or "def test_validation_contract():\n    assert True\n",
            encoding="utf-8",
        )
        (path / "run_tests.py").write_text(
            _test_runner(run_generated_tests), encoding="utf-8"
        )
        try:
            return_code, stdout, stderr, timed_out = _run_container(
                _container_command(
                    runtime, path, "run_tests.py", timeout_seconds, memory_mb, cpu_limit,
                    image, working_directory="/work/data",
                ),
                timeout_seconds,
            )
        except OSError as exc:
            return SandboxResult(
                SandboxStatus.FAILED,
                stderr=str(exc),
                detail="Could not start the container runtime.",
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                failure_kind="sandbox_launch",
            )
        if timed_out:
            return SandboxResult(
                SandboxStatus.TIMED_OUT,
                stdout=stdout,
                stderr=stderr,
                detail=f"Sandbox exceeded {timeout_seconds} seconds.",
                duration_ms=round((time.perf_counter() - start) * 1000, 2),
                failure_kind="timeout",
            )

    status_by_code = {
        0: SandboxStatus.PASSED,
        20: SandboxStatus.FUNCTIONAL_FAILURE,
        21: SandboxStatus.GENERATED_TEST_FAILURE,
    }
    status = status_by_code.get(return_code, SandboxStatus.FAILED)
    return SandboxResult(
        status=status,
        stdout=stdout,
        stderr=stderr,
        detail="" if status == SandboxStatus.PASSED else "Sandbox test execution failed.",
        exit_code=return_code,
        duration_ms=round((time.perf_counter() - start) * 1000, 2),
        failure_kind=None if status == SandboxStatus.PASSED else status.value,
    )


def _workspace_path(workspace: Path, value: str, *, must_exist: bool) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("File path arguments must be non-empty strings.")
    root = workspace.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("The generated-tool workspace must be a directory.")
    candidate = Path(value)
    if ".." in candidate.parts:
        raise ValueError("Generated tools may not use path traversal.")
    if not candidate.is_absolute():
        candidate = root / candidate
    resolved = candidate.resolve(strict=must_exist)
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError("Generated tools may only access files inside the workspace.") from exc
    return resolved


def _tool_wrapper() -> str:
    return """import json
import sys

sys.path.insert(0, "/work")

from tool import run

with open("/work/invocation.json", encoding="utf-8") as invocation:
    arguments = json.load(invocation)
result = run(**arguments)
print("LACUNA_RESULT:" + json.dumps(result, ensure_ascii=False, allow_nan=False))
"""


def _commit_file(source: Path, destination: Path) -> None:
    import os
    import tempfile

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=destination.parent, prefix=".lacuna-", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)
        with source.open("rb") as input_file:
            shutil.copyfileobj(input_file, temporary)
    try:
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _verified_staged_output(staged: Path, data_root: Path) -> Path:
    root = data_root.resolve()
    current = staged
    while current != data_root.parent:
        if current.is_symlink():
            raise RuntimeError("Generated output paths may not contain symbolic links.")
        if current == data_root:
            break
        current = current.parent
    try:
        resolved = staged.resolve(strict=True)
        resolved.relative_to(root)
    except (OSError, ValueError) as exc:
        raise RuntimeError("Generated output escaped the staged workspace.") from exc
    if not stat.S_ISREG(resolved.lstat().st_mode):
        raise RuntimeError("Generated tool outputs must be regular files.")
    return resolved


def _decode_supported_png(
    path: Path,
) -> tuple[int, int, int, list[bytes], bytes | None, bytes | None]:
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"{path.name} is not a PNG image.")
    offset = 8
    header = None
    compressed = bytearray()
    saw_end = False
    palette = None
    transparency = None
    while offset + 12 <= len(data):
        length = struct.unpack(">I", data[offset:offset + 4])[0]
        kind = data[offset + 4:offset + 8]
        end = offset + length + 12
        if end > len(data):
            raise ValueError("PNG contains a truncated chunk.")
        payload = data[offset + 8:offset + 8 + length]
        crc = struct.unpack(">I", data[offset + 8 + length:end])[0]
        if crc != zlib.crc32(kind + payload) & 0xFFFFFFFF:
            raise ValueError("PNG contains an invalid chunk checksum.")
        if kind == b"IHDR":
            if header is not None or offset != 8 or length != 13:
                raise ValueError("PNG has an invalid image header.")
            header = struct.unpack(">IIBBBBB", payload)
        elif kind == b"IDAT":
            compressed.extend(payload)
        elif kind == b"PLTE":
            if palette is not None or not payload or len(payload) % 3 or len(payload) > 768:
                raise ValueError("PNG contains an invalid palette.")
            palette = payload
        elif kind == b"tRNS":
            if transparency is not None:
                raise ValueError("PNG contains duplicate transparency metadata.")
            transparency = payload
        elif kind == b"IEND":
            if length != 0:
                raise ValueError("PNG has an invalid end chunk.")
            saw_end = True
            offset = end
            break
        offset = end
    if header is None or not saw_end or offset != len(data):
        raise ValueError("PNG is incomplete or contains trailing data.")
    width, height, depth, color_type, compression, filtering, interlace = header
    channels_by_type = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}
    if (
        width <= 0 or height <= 0 or depth != 8
        or color_type not in channels_by_type
        or compression != 0 or filtering != 0 or interlace != 0
    ):
        raise ValueError(
            "PNG verification supports non-interlaced 8-bit grayscale, RGB, "
            "RGBA and palette images."
        )
    if color_type == 3 and palette is None:
        raise ValueError("Palette PNG is missing its color table.")
    if palette is not None and color_type not in {2, 3, 6}:
        raise ValueError("PNG palette metadata is not valid for this color type.")
    if transparency is not None:
        valid_transparency = (
            (color_type == 0 and len(transparency) == 2)
            or (color_type == 2 and len(transparency) == 6)
            or (
                color_type == 3
                and palette is not None
                and 0 < len(transparency) <= len(palette) // 3
            )
        )
        if not valid_transparency:
            raise ValueError("PNG contains invalid transparency metadata.")
    bytes_per_pixel = channels_by_type[color_type]
    row_length = width * bytes_per_pixel
    try:
        raw = zlib.decompress(compressed)
    except zlib.error as exc:
        raise ValueError(f"PNG image data could not be decoded: {exc}") from exc
    if len(raw) != height * (row_length + 1):
        raise ValueError("PNG image data has an invalid decoded size.")

    rows: list[bytes] = []
    previous = bytes(row_length)
    for row_index in range(height):
        start = row_index * (row_length + 1)
        filter_type = raw[start]
        encoded = raw[start + 1:start + 1 + row_length]
        decoded = bytearray(row_length)
        for index, value in enumerate(encoded):
            left = decoded[index - bytes_per_pixel] if index >= bytes_per_pixel else 0
            above = previous[index]
            upper_left = (
                previous[index - bytes_per_pixel]
                if index >= bytes_per_pixel else 0
            )
            if filter_type == 0:
                predictor = 0
            elif filter_type == 1:
                predictor = left
            elif filter_type == 2:
                predictor = above
            elif filter_type == 3:
                predictor = (left + above) // 2
            elif filter_type == 4:
                estimate = left + above - upper_left
                distances = (
                    abs(estimate - left),
                    abs(estimate - above),
                    abs(estimate - upper_left),
                )
                predictor = (left, above, upper_left)[distances.index(min(distances))]
            else:
                raise ValueError("PNG row uses an unsupported filter.")
            decoded[index] = (value + predictor) & 0xFF
        rows.append(bytes(decoded))
        previous = decoded
    return width, height, color_type, rows, palette, transparency


def _verify_png_grayscale(source: Path, destination: Path) -> None:
    (
        source_width,
        source_height,
        source_type,
        source_rows,
        source_palette,
        source_transparency,
    ) = _decode_supported_png(source)
    output_width, output_height, output_type, output_rows, _, _ = (
        _decode_supported_png(destination)
    )
    if (source_width, source_height) != (output_width, output_height):
        raise ValueError("Grayscale output dimensions do not match the source.")
    if output_type not in {0, 4}:
        raise ValueError("Output image is not encoded as grayscale PNG.")
    source_has_alpha = source_type in {4, 6} or source_transparency is not None
    if source_has_alpha and output_type != 4:
        raise ValueError("Grayscale conversion did not preserve source transparency.")

    source_channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[source_type]
    output_channels = 1 if output_type == 0 else 2
    for source_row, output_row in zip(source_rows, output_rows):
        for pixel in range(source_width):
            source_start = pixel * source_channels
            output_start = pixel * output_channels
            expected_alpha = 255
            if source_type == 0:
                gray = source_row[source_start]
                if source_transparency is not None:
                    transparent_gray = struct.unpack(">H", source_transparency)[0]
                    expected_alpha = 0 if gray == transparent_gray else 255
            elif source_type == 2:
                red, green, blue = source_row[source_start:source_start + 3]
                gray = (299 * red + 587 * green + 114 * blue + 500) // 1000
                if source_transparency is not None:
                    transparent_rgb = struct.unpack(">HHH", source_transparency)
                    expected_alpha = (
                        0 if (red, green, blue) == transparent_rgb else 255
                    )
            elif source_type == 3:
                palette_index = source_row[source_start]
                if source_palette is None or palette_index >= len(source_palette) // 3:
                    raise ValueError("Palette PNG references a missing color.")
                palette_start = palette_index * 3
                red, green, blue = source_palette[palette_start:palette_start + 3]
                gray = (299 * red + 587 * green + 114 * blue + 500) // 1000
                if source_transparency is not None and palette_index < len(source_transparency):
                    expected_alpha = source_transparency[palette_index]
            elif source_type == 4:
                gray = source_row[source_start]
                expected_alpha = source_row[source_start + 1]
            else:
                red, green, blue, expected_alpha = source_row[
                    source_start:source_start + 4
                ]
                gray = (299 * red + 587 * green + 114 * blue + 500) // 1000
            if output_row[output_start] != gray:
                raise ValueError("Output pixels do not match the grayscale transform.")
            if output_type == 4:
                if output_row[output_start + 1] != expected_alpha:
                    raise ValueError("Grayscale conversion changed pixel transparency.")


def run_generated_tool(
    source: str,
    arguments: dict,
    input_schema: dict,
    output_schema: dict,
    workspace: str | Path,
    *,
    timeout_seconds: float = 10,
    memory_mb: int = 128,
    cpu_limit: float = 1.0,
    verification_profile: str | None = None,
    dependencies: list[str] | None = None,
) -> str:
    """Execute an approved tool in isolation; commit only declared output files."""
    try:
        validate_json(instance=arguments, schema=input_schema)
    except ValidationError as exc:
        raise ValueError(f"Generated-tool arguments are invalid: {exc.message}") from exc
    if verification_profile not in {None, "png_grayscale"}:
        raise ValueError(f"Unsupported verification profile: {verification_profile}")
    path_access = path_access_for_schema(input_schema)
    read_paths = [
        name for name, access in path_access.items() if access == "read"
    ]
    write_paths = [
        name for name, access in path_access.items() if access == "write"
    ]
    if verification_profile == "png_grayscale" and (
        len(read_paths) != 1 or len(write_paths) != 1
    ):
        raise ValueError(
            "PNG grayscale verification requires one declared source and destination path."
        )
    workspace_path = Path(workspace).resolve(strict=True)
    if not workspace_path.is_dir():
        raise ValueError("The generated-tool workspace must be a directory.")
    resolved_paths = {
        field: _workspace_path(
            workspace_path,
            arguments[field],
            must_exist=(access == "read"),
        )
        for field, access in path_access.items()
        if field in arguments
    }
    for read_field in read_paths:
        read_path = resolved_paths.get(read_field)
        if read_path is None:
            continue
        for write_field in write_paths:
            write_path = resolved_paths.get(write_field)
            if write_path is None:
                continue
            same_path = read_path == write_path
            if not same_path and read_path.exists() and write_path.exists():
                same_path = os.path.samefile(read_path, write_path)
            if same_path:
                raise ValueError(
                    "Generated-tool read and write paths must be distinct."
                )
    runtime = available_container_runtime()
    if runtime is None:
        raise RuntimeError("No Docker or Podman runtime is available; tool execution is blocked.")
    image = _sandbox_image(runtime, dependencies)
    staged_outputs: list[tuple[Path, Path]] = []
    staged_paths: dict[str, Path] = {}
    with tempfile.TemporaryDirectory(prefix="lacuna-tool-") as directory:
        mount = Path(directory)
        mount.chmod(0o777)
        data_dir = mount / "data"
        data_dir.mkdir(mode=0o777)
        data_dir.chmod(0o777)
        staged_arguments = dict(arguments)
        for field, access in path_access.items():
            if field not in staged_arguments:
                continue
            actual_path = resolved_paths[field]
            relative = actual_path.relative_to(workspace_path)
            staged_path = data_dir / relative
            staged_paths[field] = staged_path
            staged_path.parent.mkdir(parents=True, exist_ok=True, mode=0o777)
            for parent in (staged_path.parent, *staged_path.parent.parents):
                if parent == data_dir.parent:
                    break
                parent.chmod(0o777)
            if access == "read":
                if not actual_path.is_file():
                    raise ValueError(f"Input file does not exist: {relative}")
                shutil.copyfile(actual_path, staged_path)
                staged_path.chmod(0o444)
            else:
                if actual_path.exists() and not actual_path.is_file():
                    raise ValueError(f"Output destination is not a regular file: {relative}")
                staged_outputs.append((staged_path, actual_path))
            staged_arguments[field] = relative.as_posix()

        (mount / "tool.py").write_text(source, encoding="utf-8")
        (mount / "invocation.json").write_text(
            json.dumps(staged_arguments, ensure_ascii=False), encoding="utf-8"
        )
        (mount / "run_tool.py").write_text(_tool_wrapper(), encoding="utf-8")
        command = _container_command(
            runtime, mount, "run_tool.py", timeout_seconds, memory_mb, cpu_limit,
            image, working_directory="/work/data",
        )
        return_code, stdout, stderr, timed_out = _run_container(command, timeout_seconds)
        if timed_out:
            raise TimeoutError(f"Generated tool exceeded {timeout_seconds} seconds.")
        if return_code != 0:
            detail = stderr.strip() or stdout.strip() or f"container exit code {return_code}"
            raise RuntimeError(f"Generated tool failed in the sandbox: {detail}")
        marker = "LACUNA_RESULT:"
        if marker not in stdout:
            raise RuntimeError("Generated tool did not return a structured result.")
        try:
            output = json.loads(stdout.rsplit(marker, 1)[1].strip().splitlines()[0])
            validate_json(instance=output, schema=output_schema)
        except (json.JSONDecodeError, IndexError, ValidationError) as exc:
            raise RuntimeError(f"Generated tool returned invalid output: {exc}") from exc

        if verification_profile == "png_grayscale":
            staged_source = staged_paths.get(read_paths[0])
            staged_destination = staged_paths.get(write_paths[0])
            if staged_source is None or staged_destination is None:
                raise ValueError("PNG grayscale verification paths were not supplied.")
            staged_destination = _verified_staged_output(staged_destination, data_dir)
            _verify_png_grayscale(staged_source, staged_destination)

        for staged, destination in staged_outputs:
            verified = _verified_staged_output(staged, data_dir)
            _commit_file(verified, destination)
        if verification_profile == "png_grayscale":
            read_name = read_paths[0]
            write_name = write_paths[0]
            actual_source = _workspace_path(
                workspace_path, arguments[read_name], must_exist=True
            )
            actual_destination = _workspace_path(
                workspace_path, arguments[write_name], must_exist=True
            )
            _verify_png_grayscale(actual_source, actual_destination)
        return output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
