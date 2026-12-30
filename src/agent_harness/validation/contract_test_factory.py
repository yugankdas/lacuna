"""Build deterministic, host-owned contract tests for generated tools."""
import ast
import json
import re
from typing import Any

from agent_harness.invention.specification import (
    ToolSpecification,
    path_access_for_schema,
)


def _path_fields(specification: ToolSpecification) -> tuple[str | None, str | None]:
    access = path_access_for_schema(specification.inputs)
    read_fields = [name for name, mode in access.items() if mode == "read"]
    write_fields = [name for name, mode in access.items() if mode == "write"]
    return (
        read_fields[0] if len(read_fields) == 1 else None,
        write_fields[0] if len(write_fields) == 1 else None,
    )


def _png_grayscale_profile(specification: ToolSpecification) -> bool:
    text = " ".join(
        [specification.tool_name, specification.purpose, *specification.functional_requirements]
    ).lower()
    return bool(
        re.search(r"\bpng\b", text)
        and re.search(r"\bgr[ae]y(?:scale)?\b", text)
        and all(_path_fields(specification))
    )


def _png_test_source(read_field: str, write_field: str) -> str:
    return f'''import tempfile
from pathlib import Path

from PIL import Image

from tool import run

WORKSPACE = Path("/work/data")

def _write_fixture(path, mode):
    if mode == "RGB":
        image = Image.new("RGB", (3, 2))
        image.putdata([
            (200, 100, 50), (255, 0, 0), (0, 255, 0),
            (0, 0, 255), (20, 40, 60), (240, 180, 90),
        ])
    elif mode == "RGBA":
        image = Image.new("RGBA", (3, 2))
        image.putdata([
            (200, 100, 50, 0), (255, 0, 0, 1), (0, 255, 0, 64),
            (0, 0, 255, 128), (20, 40, 60, 200), (240, 180, 90, 255),
        ])
    elif mode == "L":
        image = Image.new("L", (3, 2))
        image.putdata([0, 1, 32, 127, 200, 255])
    elif mode == "LA":
        image = Image.new("LA", (3, 2))
        image.putdata([
            (0, 0), (1, 1), (32, 64),
            (127, 128), (200, 200), (255, 255),
        ])
    elif mode == "P":
        colors = [
            (200, 100, 50), (255, 0, 0), (0, 255, 0),
            (0, 0, 255), (20, 40, 60), (240, 180, 90),
        ]
        palette = [component for color in colors for component in color]
        image = Image.new("P", (3, 2))
        image.putpalette(palette + [0] * (768 - len(palette)))
        image.putdata([0, 1, 2, 3, 4, 5])
        image.save(path, format="PNG", transparency=bytes([0, 1, 64, 128, 200, 255]))
        return
    elif mode == "1":
        image = Image.new("1", (3, 2))
        image.putdata([0, 1, 0, 1, 0, 1])
    else:
        raise AssertionError(f"Unknown test mode: {{mode}}")
    image.save(path, format="PNG")

def _expect_error(**arguments):
    try:
        run(**arguments)
    except (OSError, ValueError):
        return
    raise AssertionError("invalid PNG data or path must be rejected")

def _assert_conversion(mode, expected_mode):
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        destination = Path(directory) / "destination.png"
        _write_fixture(source, mode)
        source_bytes = source.read_bytes()
        with Image.open(source) as image:
            image.load()
            rgba = image.convert("RGBA")
            source_alpha = rgba.getchannel("A").tobytes()
            red = rgba.getchannel("R").tobytes()
            green = rgba.getchannel("G").tobytes()
            blue = rgba.getchannel("B").tobytes()
            expected_gray = bytes(
                (299 * r + 587 * g + 114 * b + 500) // 1000
                for r, g, b in zip(red, green, blue)
            )
        result = run({read_field}=str(source), {write_field}=str(destination))
        assert result == {{"output_path": str(destination)}}, "wrong output confirmation"
        with Image.open(destination) as output:
            assert output.format == "PNG", "output format is not PNG"
            output.verify()
        with Image.open(destination) as output:
            output.load()
            assert output.size == (3, 2), "output dimensions changed"
            assert output.mode == expected_mode, "output has the wrong grayscale mode"
            assert output.getchannel("L").tobytes() == expected_gray, "gray pixels changed"
            if expected_mode == "LA":
                assert output.getchannel("A").tobytes() == source_alpha, "alpha changed"
        assert source.read_bytes() == source_bytes, "source file was modified"

def test_rgb_png_becomes_grayscale():
    _assert_conversion("RGB", "L")

def test_half_rounding_uses_round_half_up():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        destination = Path(directory) / "destination.png"
        Image.new("RGB", (1, 1), (255, 233, 206)).save(source, format="PNG")
        run({read_field}=str(source), {write_field}=str(destination))
        with Image.open(destination) as output:
            output.load()
            assert output.mode == "L"
            assert output.getpixel((0, 0)) == 237, "half values must round up"

def test_rgba_png_preserves_alpha_exactly():
    _assert_conversion("RGBA", "LA")

def test_grayscale_png_remains_grayscale():
    _assert_conversion("L", "L")

def test_grayscale_alpha_png_preserves_alpha_exactly():
    _assert_conversion("LA", "LA")

def test_palette_png_transparency_is_preserved():
    _assert_conversion("P", "LA")

def test_missing_source_is_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        missing = Path(directory) / "missing.png"
        destination = Path(directory) / "destination.png"
        _expect_error(**{{{read_field!r}: str(missing), {write_field!r}: str(destination)}})
        assert not destination.exists(), "failed conversion must not create output"

def test_corrupt_png_is_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "corrupt.png"
        destination = Path(directory) / "destination.png"
        source.write_bytes(b"not a PNG")
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: str(destination)}})
        assert not destination.exists(), "failed conversion must not create output"

def test_unsupported_png_mode_is_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "unsupported.png"
        destination = Path(directory) / "destination.png"
        _write_fixture(source, "1")
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: str(destination)}})
        assert not destination.exists(), "unsupported mode must not create output"

def test_source_file_cannot_be_overwritten():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        _write_fixture(source, "RGB")
        source_bytes = source.read_bytes()
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: str(source)}})
        assert source.read_bytes() == source_bytes, "source file was overwritten"

def test_traversal_and_out_of_workspace_paths_are_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        destination = Path(directory) / "destination.png"
        _write_fixture(source, "RGB")
        _expect_error(**{{{read_field!r}: "../tool.py", {write_field!r}: str(destination)}})
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: "../outside.png"}})
        _expect_error(**{{{read_field!r}: "/work/tool.py", {write_field!r}: str(destination)}})

def test_symlink_escape_is_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        destination = Path(directory) / "destination.png"
        escaped = Path(directory) / "escaped.png"
        _write_fixture(source, "RGB")
        escaped.symlink_to("/work/tool.py")
        _expect_error(**{{{read_field!r}: str(escaped), {write_field!r}: str(destination)}})
        escaped.unlink()
        escaped.symlink_to("/work/tool.py")
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: str(escaped)}})

def test_invalid_destination_is_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        _write_fixture(source, "RGB")
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: directory}})
        missing_parent = Path(directory) / "missing" / "destination.png"
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: str(missing_parent)}})

def test_existing_destination_is_not_overwritten():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "source.png"
        destination = Path(directory) / "destination.png"
        _write_fixture(source, "RGB")
        destination.write_bytes(b"keep existing output")
        before = destination.read_bytes()
        _expect_error(**{{{read_field!r}: str(source), {write_field!r}: str(destination)}})
        assert destination.read_bytes() == before, "existing output was overwritten"
'''


def _csv_profile(specification: ToolSpecification) -> bool:
    access = path_access_for_schema(specification.inputs)
    read_fields = [name for name, mode in access.items() if mode == "read"]
    write_fields = [name for name, mode in access.items() if mode == "write"]
    output_properties = specification.outputs.get("properties", {})
    required_outputs = {
        "row_count",
        "column_count",
        "column_names",
        "data_types",
        "missing_counts",
        "missing_percentages",
        "duplicate_row_count",
        "numeric_descriptive_statistics",
    }
    return (
        specification.tool_name == "csv_profile"
        and len(read_fields) == 1
        and not write_fields
        and required_outputs.issubset(output_properties)
    )


def _vcard_normalizer_profile(specification: ToolSpecification) -> bool:
    inputs = specification.inputs.get("properties", {})
    outputs = specification.outputs
    return (
        specification.tool_name == "normalize_vcard_contact_data"
        and specification.verification_profile == "vcard_normalizer"
        and set(inputs) == {"vcard_text"}
        and inputs["vcard_text"].get("type") == "string"
        and outputs.get("type") == "array"
    )


_VCARD_NORMALIZER_TEST_SOURCE = r'''import json
import tool
from tool import run

MAX_INPUT_BYTES = 1_048_576
MAX_CARDS = 100_000
VALID = """BEGIN:VCARD
VERSION:3.0
FN:Alex Chen
EMAIL: Alex.Chen@EXAMPLE.com
TEL:+1 (555) 010-2000
END:VCARD
BEGIN:VCARD
VERSION:3.0
FN:Priya Singh
EMAIL:priya@example.com
TEL:12+34
END:VCARD
"""

def _error(source):
    try:
        run(vcard_text=source)
    except ValueError as exc:
        try:
            result = json.loads(str(exc))
        except json.JSONDecodeError as parse_error:
            raise AssertionError("errors must be structured JSON") from parse_error
        assert isinstance(result, dict)
        assert isinstance(result.get("error"), str) and result["error"]
        assert isinstance(result.get("message"), str) and result["message"]
        return result
    raise AssertionError("invalid input must be rejected")

def test_valid_vcard_3_records_are_canonical_and_ordered():
    assert run(vcard_text=VALID) == [
        {
            "full_name": "Alex Chen",
            "email": "alex.chen@example.com",
            "phone": "+15550102000",
        },
        {
            "full_name": "Priya Singh",
            "email": "priya@example.com",
            "phone": "1234",
        },
    ]

def test_empty_input_is_empty_list():
    assert run(vcard_text="") == []

def test_incomplete_card_is_rejected_even_with_a_complete_card():
    source = VALID + """BEGIN:VCARD
VERSION:3.0
FN:Incomplete
END:VCARD
"""
    result = _error(source)
    assert result["error"] in {"incomplete_card", "malformed_vcard"}

def test_wrong_or_missing_version_is_rejected():
    wrong_version = VALID.replace("VERSION:3.0", "VERSION:2.1", 1)
    missing_version = VALID.replace("VERSION:3.0\n", "", 1)
    _error(wrong_version)
    _error(missing_version)

def test_malformed_boundaries_are_rejected():
    _error("outside a vCard")
    _error(VALID.replace("END:VCARD", "", 1))
    _error(VALID.replace("BEGIN:VCARD\n", "BEGIN:VCARD\nBEGIN:VCARD\n", 1))

def test_required_fields_must_not_be_empty():
    _error(VALID.replace("FN:Alex Chen", "FN:", 1))

def test_phone_normalization_uses_ascii_digits_only():
    source = """BEGIN:VCARD
VERSION:3.0
FN:Numeric Contact
EMAIL:numeric@example.com
TEL:+12\u06634
END:VCARD
"""
    assert run(vcard_text=source) == [
        {
            "full_name": "Numeric Contact",
            "email": "numeric@example.com",
            "phone": "+124",
        }
    ]

def test_invalid_utf8_text_is_rejected_as_structured_error():
    _error("\ud800")

def test_oversized_input_is_rejected_before_parsing():
    source = "é" * (MAX_INPUT_BYTES // 2 + 1)
    result = _error(source)
    assert result["limit_bytes"] == MAX_INPUT_BYTES
    assert result["actual_bytes"] == MAX_INPUT_BYTES + 2

def test_card_count_limit_is_enforced():
    source = VALID
    original = tool.MAX_CARDS
    tool.MAX_CARDS = 1
    try:
        result = _error(source)
        assert result["limit_cards"] == 1
        assert result["actual_cards"] == 2
    finally:
        tool.MAX_CARDS = original

def test_non_string_input_is_rejected_as_structured_error():
    try:
        run(vcard_text=None)
    except ValueError as exc:
        result = json.loads(str(exc))
        assert isinstance(result["error"], str) and result["error"]
        assert isinstance(result["message"], str) and result["message"]
    else:
        raise AssertionError("non-string input must be rejected")
'''


_CSV_PROFILE_TEST_SOURCE = r'''import math
import tempfile
from pathlib import Path

from tool import run

WORKSPACE = Path("/work/data")

def _write_csv(directory, filename, content):
    path = Path(directory) / filename
    path.write_text(content, encoding="utf-8", newline="")
    return path

def _profile(path):
    return run(csv_path=str(path))

def _assert_error(path, message):
    result = _profile(path)
    assert isinstance(result, dict), "errors must be returned as an object"
    assert set(result) == {"error"}, "errors must not contain partial profile data"
    assert isinstance(result["error"], str) and result["error"]
    assert message in result["error"], "error message did not identify the failure"

def test_numeric_string_missing_and_duplicate_expectations():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = _write_csv(
            directory,
            "profile.csv",
            "item,quantity,price\n"
            "alpha,1,1.0\n"
            "beta,2,2.0\n"
            ",3,3.0\n"
            "beta,2,2.0\n",
        )
        result = _profile(source)
        assert result["row_count"] == 4
        assert result["column_count"] == 3
        assert result["column_names"] == ["item", "quantity", "price"]
        assert result["data_types"] == {
            "item": "string",
            "quantity": "integer",
            "price": "float",
        }
        assert result["missing_counts"] == {"item": 1, "quantity": 0, "price": 0}
        assert result["missing_percentages"] == {
            "item": 25.0, "quantity": 0.0, "price": 0.0,
        }
        assert result["duplicate_row_count"] == 1
        stats = result["numeric_descriptive_statistics"]
        assert set(stats) == {"quantity", "price"}
        expected = {
            "count": 4,
            "mean": 2.0,
            "std": 0.816496580927726,
            "min": 1.0,
            "max": 3.0,
            "percentile_25": 1.75,
            "percentile_50": 2.0,
            "percentile_75": 2.25,
        }
        for column in ("quantity", "price"):
            assert set(stats[column]) == set(expected)
            for name, value in expected.items():
                actual = stats[column][name]
                if name == "std":
                    assert math.isclose(actual, value, rel_tol=1e-12, abs_tol=1e-12)
                else:
                    assert actual == value

def test_empty_file_has_zero_counts_and_empty_metadata():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = _write_csv(directory, "empty.csv", "")
        assert _profile(source) == {
            "row_count": 0,
            "column_count": 0,
            "column_names": [],
            "data_types": {},
            "missing_counts": {},
            "missing_percentages": {},
            "duplicate_row_count": 0,
            "numeric_descriptive_statistics": {},
        }

def test_header_only_file_has_columns_and_no_rows():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = _write_csv(directory, "header.csv", "label,value\n")
        assert _profile(source) == {
            "row_count": 0,
            "column_count": 2,
            "column_names": ["label", "value"],
            "data_types": {"label": "string", "value": "string"},
            "missing_counts": {"label": 0, "value": 0},
            "missing_percentages": {"label": 0.0, "value": 0.0},
            "duplicate_row_count": 0,
            "numeric_descriptive_statistics": {},
        }

def test_malformed_csv_is_rejected_without_partial_profile():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = _write_csv(directory, "malformed.csv", "name,age\nAlice,30\nBob\n")
        _assert_error(source, "Row 3 has 1 columns; expected 2.")

def test_missing_file_is_rejected():
    with tempfile.TemporaryDirectory(dir=WORKSPACE) as directory:
        source = Path(directory) / "missing.csv"
        _assert_error(source, "does not exist")

def test_path_traversal_outside_workspace_is_rejected():
    _assert_error(Path("/work/data/../tool.py"), "outside sandbox")
'''


def make_csv_tests_sandbox_compatible(source: str) -> str:
    """Make the persisted csv_profile tests self-contained and correct their duplicate fixture."""
    replacements = {
        'assert result["missing_percentages"]["age"] == pytest.approx(25.0)': (
            'assert math.isclose(result["missing_percentages"]["age"], 25.0, '
            'rel_tol=1e-12, abs_tol=1e-12)'
        ),
        'assert age_stats["mean"] == pytest.approx((30 + 25 + 30) / 3)': (
            'assert math.isclose(age_stats["mean"], (30 + 25 + 30) / 3, '
            'rel_tol=1e-12, abs_tol=1e-12)'
        ),
    }
    converted = source
    if "pytest" in converted:
        if converted.count("import pytest") != 1:
            raise ValueError("Unsupported pytest usage in persisted csv_profile tests.")
        converted = converted.replace("import pytest", "import math", 1)
        for original, replacement in replacements.items():
            if converted.count(original) != 1:
                raise ValueError(
                    "Persisted csv_profile tests changed; refusing an unsafe conversion."
                )
            converted = converted.replace(original, replacement, 1)

    fixture_replacements = {
        '        "4,Alice,30,70000,TRUE\\n"  # duplicate of row 1': (
            '        "1,Alice,30,70000,TRUE\\n"  # duplicate of row 1'
        ),
        'assert age_stats["count"] == 4': 'assert age_stats["count"] == 3',
        'assert math.isclose(age_stats["mean"], (30 + 25 + 30 + 30) / 4, '
        'rel_tol=1e-12, abs_tol=1e-12)': (
            'assert math.isclose(age_stats["mean"], (30 + 25 + 30) / 3, '
            'rel_tol=1e-12, abs_tol=1e-12)'
        ),
    }
    if "def test_basic_profile():" in converted:
        for original, replacement in fixture_replacements.items():
            if original in converted:
                if converted.count(original) != 1:
                    raise ValueError(
                        "Persisted CSV fixture is ambiguous; refusing conversion."
                    )
                converted = converted.replace(original, replacement, 1)
            elif replacement not in converted:
                raise ValueError(
                    "Persisted CSV duplicate fixture changed; refusing conversion."
                )
    if "pytest" in converted:
        raise ValueError("Persisted csv_profile tests still require pytest.")
    ast.parse(converted)
    return converted


def case_file_runner_source(
    path_fields: list[str],
    input_fields: list[str],
) -> str:
    """Generate the shared sandbox-local fixture runner used by host test oracles."""
    explicit_inputs = ", ".join(
        f"{field}=inputs[{field!r}]" for field in input_fields
    )
    return f'''PATH_FIELDS = {json.dumps(path_fields)}
INPUT_FIELDS = {json.dumps(input_fields)}

def _invoke_run(inputs):
    if all(field in inputs for field in INPUT_FIELDS):
        return run({explicit_inputs})
    return run(**inputs)

def _run_case(case):
    inputs = dict(case.get("inputs", {{}}))
    files = case.get("files", {{}})
    if not files:
        return _invoke_run(inputs)
    with tempfile.TemporaryDirectory(dir="/work/data") as directory:
        root = Path(directory)
        for relative_path, content in files.items():
            fixture_path = Path(relative_path)
            if (
                fixture_path.is_absolute()
                or not fixture_path.parts
                or ".." in fixture_path.parts
                or "\\\\" in relative_path
                or "\\x00" in relative_path
            ):
                raise AssertionError("unsafe test fixture path")
            fixture = root / fixture_path
            fixture.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(content, dict):
                if (
                    set(content) != {{"encoding", "content"}}
                    or content["encoding"] != "base64"
                ):
                    raise AssertionError("unsupported binary fixture encoding")
                fixture.write_bytes(base64.b64decode(content["content"], validate=True))
            else:
                fixture.write_text(content, encoding="utf-8")
        for field in PATH_FIELDS:
            relative_path = inputs.get(field)
            if isinstance(relative_path, str) and relative_path in files:
                inputs[field] = (
                    root / relative_path
                ).relative_to(Path.cwd()).as_posix()
        return _invoke_run(inputs)
'''


def _generic_contract_tests(specification: ToolSpecification) -> str:
    required = json.dumps(specification.inputs.get("required", []))
    cases = json.dumps(json.dumps(specification.test_cases, ensure_ascii=False))
    case_runner = case_file_runner_source(
        list(path_access_for_schema(specification.inputs)),
        list(specification.inputs.get("properties", {})),
    )
    return f'''import base64
import json
import tempfile
from pathlib import Path

from tool import run

INPUTS = {required}
CASES = json.loads({cases})
OUTPUT_SCHEMA = json.loads({json.dumps(json.dumps(specification.outputs))})

{case_runner}

def _matches_type(value, expected):
    if isinstance(expected, list):
        return any(_matches_type(value, item) for item in expected)
    return {{
        "object": lambda item: isinstance(item, dict),
        "array": lambda item: isinstance(item, list),
        "string": lambda item: isinstance(item, str),
        "integer": lambda item: isinstance(item, int) and not isinstance(item, bool),
        "number": lambda item: isinstance(item, (int, float)) and not isinstance(item, bool),
        "boolean": lambda item: isinstance(item, bool),
        "null": lambda item: item is None,
    }}.get(expected, lambda item: True)(value)

def _validate_output(value, schema):
    assert _matches_type(value, schema.get("type")), "output type violates schema"
    if "enum" in schema:
        assert value in schema["enum"], "output is outside the schema enum"
    if schema.get("type") == "object":
        for name in schema.get("required", []):
            assert name in value, f"missing output property: {{name}}"
        for name, child_schema in schema.get("properties", {{}}).items():
            if name in value:
                _validate_output(value[name], child_schema)
    if schema.get("type") == "array":
        for item in value:
            _validate_output(item, schema.get("items", {{}}))

def test_required_inputs_are_enforced():
    if not INPUTS:
        return
    try:
        result = run()
    except (TypeError, ValueError):
        return
    assert isinstance(result, str) and any(
        word in result.lower() for word in ("error", "missing", "required")
    ), "missing required input must produce an explicit error"

def test_specified_cases():
    assert CASES, "no independent functional test cases were specified"
    for case in CASES:
        inputs = case.get("inputs", {{}})
        expected_error = case.get("expected_error")
        if expected_error:
            try:
                _run_case(case)
            except (TypeError, ValueError, OSError, RuntimeError) as exc:
                assert expected_error.lower() in str(exc).lower()
            else:
                raise AssertionError("expected an error")
            continue
        result = _run_case(case)
        _validate_output(result, OUTPUT_SCHEMA)
        if "expected_output" in case:
            assert result == case["expected_output"]
'''


def generate_validation_tests(specification: ToolSpecification) -> str | None:
    """Return deterministic host-owned tests, or None without a trusted test oracle."""
    if _vcard_normalizer_profile(specification):
        return _VCARD_NORMALIZER_TEST_SOURCE
    if _csv_profile(specification):
        read_field = next(
            name for name, mode in path_access_for_schema(specification.inputs).items()
            if mode == "read"
        )
        return _CSV_PROFILE_TEST_SOURCE.replace("csv_path", read_field)
    read_field, write_field = _path_fields(specification)
    if _png_grayscale_profile(specification) and read_field and write_field:
        return _png_test_source(read_field, write_field)
    if specification.test_cases:
        return _generic_contract_tests(specification)
    return None

