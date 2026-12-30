import ast
import base64
import hashlib
import importlib.util
import json
import os
import shutil
import struct
import sys
import zlib
from pathlib import Path
from types import ModuleType

import pytest
from agent_harness.planning.planner import decompose_objective
from agent_harness.planning.service import PlanningService
from agent_harness.capabilities.gap_detector import detect_gaps
from agent_harness.invention.tool_generator import (
    static_security_check, validate_generated_artifacts, ToolGenerationError,
)
from agent_harness.invention.specification import (
    ToolSpecification,
    path_access_for_schema,
)
from agent_harness.invention.oracle_generator import generate_trusted_oracle
from agent_harness.experimentation.sandbox import run_in_sandbox, SandboxStatus
from agent_harness.experimentation.sandbox import (
    _verify_png_grayscale,
    run_generated_tool,
)
from agent_harness.validation.validator import validate_invention
from agent_harness.validation.contract_test_factory import generate_validation_tests
from agent_harness.approval.manager import submit_for_approval, approve
from agent_harness.evolution.lifecycle import transition
from agent_harness.evolution.improvement import is_improvement
from agent_harness.experience.analysis import classify_outcome
from agent_harness.experimentation.test_generator import generate_test
from agent_harness.tools import local_tools


def test_plan_dependencies_resolve():
    plan = decompose_objective("Read a file")
    assert len(plan.ready_steps()) == 1
    service = PlanningService()
    first = plan.steps[0]
    service.mark_running(plan, first.step_id)
    service.mark_completed(plan, first.step_id)
    assert len(plan.ready_steps()) == 1


def test_gap_detection_is_explicit():
    gaps = detect_gaps("Analyze a quantum simulation")
    assert gaps
    assert gaps[0].gap_type == "missing tool"


def test_invention_security_check_rejects_import_os():
    assert "forbidden import: os" in static_security_check(
        "import os\ndef run(value):\n    return value\n"
    )


def test_invention_security_check_allows_pathlib_and_pillow_without_allowing_os():
    source = (
        "from pathlib import Path\n"
        "from PIL import Image\n"
        "def run(path):\n"
        "    resolved = Path(path).resolve()\n"
        "    with Image.open(resolved) as image:\n"
        "        image.verify()\n"
        "    return resolved.is_file()\n"
    )
    assert static_security_check(source) == []
    assert "forbidden import: subprocess" in static_security_check(
        "import subprocess\ndef run():\n    return None\n"
    )
    assert "forbidden introspection attribute: __dict__" in static_security_check(
        "def run():\n    return object.__dict__\n"
    )


def test_png_validation_tests_cover_image_and_path_requirements():
    specification = ToolSpecification(
        tool_name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        purpose="Convert PNG images to grayscale.",
        inputs={
            "type": "object",
            "description": "PNG paths.",
            "properties": {
                "source": {
                    "type": "string", "format": "path",
                    "x-lacuna-path-access": "read", "description": "Source PNG.",
                },
                "destination": {
                    "type": "string", "format": "path",
                    "x-lacuna-path-access": "write", "description": "Output PNG.",
                },
            },
            "required": ["source", "destination"],
            "additionalProperties": False,
        },
        outputs={
            "type": "object",
            "description": "Conversion result.",
            "properties": {
                "output_path": {"type": "string", "description": "Output path."},
            },
            "required": ["output_path"],
            "additionalProperties": False,
        },
        functional_requirements=["Convert PNG to grayscale."],
        validation_requirements=["Verify valid grayscale PNG output."],
        error_handling_requirements=["Reject invalid paths and PNG data."],
        original_request_reference="Test PNG validation coverage.",
        verification_profile="png_grayscale",
    )
    test_source = generate_validation_tests(specification)
    test_tree = ast.parse(test_source)
    test_names = {
        node.name for node in test_tree.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_")
    }
    assert test_names == {
        "test_rgb_png_becomes_grayscale",
        "test_rgba_png_preserves_alpha_exactly",
        "test_grayscale_png_remains_grayscale",
        "test_grayscale_alpha_png_preserves_alpha_exactly",
        "test_palette_png_transparency_is_preserved",
        "test_missing_source_is_rejected",
        "test_corrupt_png_is_rejected",
        "test_unsupported_png_mode_is_rejected",
        "test_source_file_cannot_be_overwritten",
        "test_traversal_and_out_of_workspace_paths_are_rejected",
        "test_symlink_escape_is_rejected",
        "test_invalid_destination_is_rejected",
        "test_half_rounding_uses_round_half_up",
        "test_existing_destination_is_not_overwritten",
    }
    assert 'output.format == "PNG"' in test_source
    assert 'output.mode == expected_mode' in test_source
    assert 'output.size == (3, 2)' in test_source
    assert 'output.getchannel("A").tobytes()' in test_source
    assert "299 * r + 587 * g + 114 * b + 500" in test_source


def test_generic_contract_oracle_loads_json_schema_as_python_data():
    schema = {
        "type": "object",
        "description": "Closed result.",
        "properties": {
            "items": {
                "type": "array",
                "description": "Returned values.",
                "items": {"type": "string", "description": "One returned value."},
            },
        },
        "required": ["items"],
        "additionalProperties": False,
    }
    specification = ToolSpecification(
        tool_name="test_closed_schema",
        description="Return a closed result.",
        purpose="Exercise generated schema validation.",
        inputs={
            "type": "object",
            "description": "No inputs.",
            "properties": {
                "optional": {
                    "type": "string",
                    "description": "An optional value.",
                },
            },
            "required": [],
            "additionalProperties": False,
        },
        outputs=schema,
        functional_requirements=["Return an object with an items array."],
        validation_requirements=["Reject outputs that violate the schema."],
        error_handling_requirements=["Raise a clear error for invalid output."],
        original_request_reference="Test generated oracle schema serialization.",
        test_cases=[{"inputs": {}, "expected_output": {"items": ["ok"]}}],
    )

    source = generate_validation_tests(specification)
    tree = ast.parse(source)
    assignment = next(
        node for node in tree.body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "OUTPUT_SCHEMA"
            for target in node.targets
        )
    )
    namespace = {"json": json}
    exec(
        compile(
            ast.Module(body=[assignment], type_ignores=[]),
            "<generated-schema-assignment>",
            "exec",
        ),
        namespace,
    )
    assert namespace["OUTPUT_SCHEMA"] == schema


def test_generic_contract_oracle_creates_read_path_fixtures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    specification = ToolSpecification(
        tool_name="read_fixture",
        description="Read the contents of a text file.",
        purpose="Return the input text.",
        inputs={
            "type": "object",
            "description": "Path to a text file.",
            "properties": {
                "source_path": {
                    "type": "string",
                    "description": "Input file path.",
                    "format": "path",
                    "x-lacuna-path-access": "read",
                },
            },
            "required": ["source_path"],
            "additionalProperties": False,
        },
        outputs={
            "type": "object",
            "description": "The input file contents encoded as base64.",
            "properties": {
                "content_base64": {
                    "type": "string",
                    "description": "Base64-encoded file contents.",
                },
            },
            "required": ["content_base64"],
            "additionalProperties": False,
        },
        functional_requirements=["Return the input file contents."],
        validation_requirements=["Read only a provided file."],
        error_handling_requirements=["Reject missing input paths."],
        original_request_reference="Test sandbox read-path fixtures.",
        test_cases=[
            {
                "category": "normal",
                "inputs": {"source_path": "normal.txt"},
                "files": {"normal.txt": "normal data"},
                "expected_output": {"content_base64": "bm9ybWFsIGRhdGE="},
            },
            {
                "category": "boundary",
                "inputs": {"source_path": "empty.txt"},
                "files": {"empty.txt": ""},
                "expected_output": {"content_base64": ""},
            },
            {
                "category": "malformed",
                "inputs": {},
                "expected_error": "source_path",
            },
            {
                "category": "adversarial",
                "inputs": {"source_path": "nested/extreme.txt"},
                "files": {
                    "nested/extreme.txt": {
                        "encoding": "base64",
                        "content": "AP8=",
                    },
                },
                "expected_output": {"content_base64": "AP8="},
            },
        ],
    )
    fake_tool = ModuleType("tool")
    fake_tool.run = lambda source_path: {
        "content_base64": base64.b64encode(
            Path(source_path).read_bytes()
        ).decode("ascii")
    }
    monkeypatch.setitem(sys.modules, "tool", fake_tool)

    source = generate_validation_tests(specification).replace(
        'dir="/work/data"', f"dir={str(tmp_path)!r}"
    )
    namespace = {}
    exec(compile(source, "<trusted-contract-tests>", "exec"), namespace)
    namespace["test_required_inputs_are_enforced"]()
    namespace["test_specified_cases"]()


def test_batch_trusted_oracle_creates_read_path_fixtures(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    specification = ToolSpecification(
        tool_name="read_fixture",
        description="Read the contents of a file.",
        purpose="Return the input file contents as base64.",
        inputs={
            "type": "object",
            "description": "Path to a file.",
            "properties": {
                "ics_path": {
                    "type": "string",
                    "description": "Input file path.",
                    "format": "path",
                    "x-lacuna-path-access": "read",
                },
            },
            "required": ["ics_path"],
            "additionalProperties": False,
        },
        outputs={"type": "string", "description": "Encoded file contents."},
        functional_requirements=["Return the input file contents."],
        validation_requirements=["Read only a provided file."],
        error_handling_requirements=["Reject missing input paths."],
        original_request_reference="Test batch trusted-oracle fixtures.",
        test_cases=[
            {
                "category": "normal",
                "inputs": {"ics_path": "normal.ics"},
                "files": {"normal.ics": "normal"},
                "expected_output": "bm9ybWFs",
            },
            {
                "category": "boundary",
                "inputs": {"ics_path": "empty.ics"},
                "files": {"empty.ics": ""},
                "expected_output": "",
            },
            {
                "category": "malformed",
                "inputs": {},
                "expected_error": "ics_path",
            },
            {
                "category": "adversarial",
                "inputs": {"ics_path": "nested/binary.ics"},
                "files": {
                    "nested/binary.ics": {
                        "encoding": "base64",
                        "content": "AP8=",
                    },
                },
                "expected_output": "AP8=",
            },
        ],
    )
    fake_tool = ModuleType("tool")
    fake_tool.run = lambda ics_path: base64.b64encode(
        Path(ics_path).read_bytes()
    ).decode("ascii")
    monkeypatch.setitem(sys.modules, "tool", fake_tool)

    source, provenance = generate_trusted_oracle(specification)
    source = source.replace(
        'dir="/work/data"', f"dir={str(tmp_path)!r}"
    )
    namespace = {}
    exec(compile(source, "<batch-trusted-oracle>", "exec"), namespace)
    for test_name in (
        "test_normal_1",
        "test_boundary_2",
        "test_malformed_3",
        "test_adversarial_4",
    ):
        namespace[test_name]()
    assert provenance["case_count"] == 4
    assert "_run_case(case)" in source


def test_vcard_normalizer_profile_contains_independent_edge_case_oracles():
    specification = ToolSpecification(
        tool_name="normalize_vcard_contact_data",
        description="Normalize vCard 3.0 data.",
        purpose="Return canonical contact records.",
        inputs={
            "type": "object",
            "description": "vCard input.",
            "properties": {
                "vcard_text": {
                    "type": "string",
                    "description": "vCard text.",
                },
            },
            "required": ["vcard_text"],
            "additionalProperties": False,
        },
        outputs={
            "type": "array",
            "description": "Canonical contacts.",
            "items": {
                "type": "object",
                "description": "A contact.",
                "properties": {
                    "full_name": {"type": "string", "description": "Name."},
                    "email": {"type": "string", "description": "Email."},
                    "phone": {"type": "string", "description": "Phone."},
                },
                "required": ["full_name", "email", "phone"],
                "additionalProperties": False,
            },
        },
        functional_requirements=["Parse bounded vCard 3.0 records."],
        validation_requirements=["Reject malformed and oversized input."],
        error_handling_requirements=["Raise structured ValueError errors."],
        original_request_reference="Test the vCard trusted test profile.",
        verification_profile="vcard_normalizer",
    )

    source = generate_validation_tests(specification)
    ast.parse(source)
    for required_case in (
        "test_incomplete_card_is_rejected_even_with_a_complete_card",
        "test_wrong_or_missing_version_is_rejected",
        "test_required_fields_must_not_be_empty",
        "test_phone_normalization_uses_ascii_digits_only",
        "test_invalid_utf8_text_is_rejected_as_structured_error",
        "test_oversized_input_is_rejected_before_parsing",
        "test_card_count_limit_is_enforced",
        "test_non_string_input_is_rejected_as_structured_error",
    ):
        assert f"def {required_case}()" in source


def test_png_fixture_passes_host_owned_functional_tests(tmp_path, monkeypatch):
    fixture_path = Path(__file__).parent / "fixtures" / "png_to_grayscale_v3.py"
    v2_path = Path(__file__).parent / "fixtures" / "png_to_grayscale.py"
    assert hashlib.sha256(v2_path.read_bytes()).hexdigest() == (
        "8026dead008bd0169be7b1ef8d4e62068448518ed23d50736cd5ba03aac773d5"
    )
    source = fixture_path.read_text(encoding="utf-8")
    assert static_security_check(source) == []
    module_spec = importlib.util.spec_from_file_location("png_fixture", fixture_path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setitem(sys.modules, "tool", ModuleType("tool"))
    sys.modules["tool"].run = module.run

    specification = ToolSpecification(
        tool_name="png_to_grayscale",
        description="Convert PNG images to grayscale.",
        purpose="Convert PNG images to grayscale.",
        inputs={
            "type": "object",
            "description": "PNG paths.",
            "properties": {
                "source_path": {
                    "type": "string", "format": "path",
                    "x-lacuna-path-access": "read", "description": "Source PNG.",
                },
                "destination_path": {
                    "type": "string", "format": "path",
                    "x-lacuna-path-access": "write", "description": "Output PNG.",
                },
            },
            "required": ["source_path", "destination_path"],
            "additionalProperties": False,
        },
        outputs={
            "type": "object",
            "description": "Conversion result.",
            "properties": {
                "output_path": {"type": "string", "description": "Output path."},
            },
            "required": ["output_path"],
            "additionalProperties": False,
        },
        functional_requirements=["Convert PNG to grayscale."],
        validation_requirements=["Verify valid grayscale PNG output."],
        error_handling_requirements=["Reject invalid paths and PNG data."],
        original_request_reference="Test PNG implementation.",
        verification_profile="png_grayscale",
    )
    test_source = generate_validation_tests(specification).replace(
        'Path("/work/data")', f"Path({str(tmp_path)!r})"
    ).replace(
        '"/work/tool.py"', repr(str(fixture_path))
    )
    validate_generated_artifacts(
        source,
        test_source,
        specification,
    )
    namespace = {"__name__": "generated_png_tests"}
    exec(compile(test_source, "<generated-png-tests>", "exec"), namespace)
    tests = [
        value for name, value in namespace.items()
        if name.startswith("test_") and callable(value)
    ]
    assert len(tests) == 14
    for test in tests:
        test()


def test_png_v3_matches_every_pixel_in_the_real_workspace_image(tmp_path, monkeypatch):
    from PIL import Image

    image_path = (
        Path(__file__).resolve().parents[1]
        / "workspace"
        / "Gemini_Generated_Image_jzp4a5jzp4a5jzp4.png"
    )
    if not image_path.is_file():
        pytest.skip("The reported real workspace PNG is not present.")
    fixture_path = Path(__file__).parent / "fixtures" / "png_to_grayscale_v3.py"
    module_spec = importlib.util.spec_from_file_location("png_fixture_real", fixture_path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    monkeypatch.setattr(module, "WORKSPACE_ROOT", tmp_path)

    source = tmp_path / image_path.name
    shutil.copyfile(image_path, source)
    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
    destination = tmp_path / "verified-grayscale.png"
    result = module.run(
        source_path=str(source),
        destination_path=str(destination),
    )

    with Image.open(source) as image:
        image.load()
        rgba = image.convert("RGBA")
        red = rgba.getchannel("R").tobytes()
        green = rgba.getchannel("G").tobytes()
        blue = rgba.getchannel("B").tobytes()
        expected_gray = bytes(
            (299 * r + 587 * g + 114 * b + 500) // 1000
            for r, g, b in zip(red, green, blue)
        )
        expected_alpha = rgba.getchannel("A").tobytes()
        dimensions = image.size

    with Image.open(destination) as output:
        assert output.format == "PNG"
        output.load()
        assert output.size == dimensions
        assert output.mode == "LA"
        assert output.getchannel("L").tobytes() == expected_gray
        assert output.getchannel("A").tobytes() == expected_alpha
    with Image.open(destination) as verified:
        verified.verify()

    assert result == {"output_path": str(destination)}
    assert hashlib.sha256(source.read_bytes()).hexdigest() == source_hash


def test_experimentation_test_generator_uses_specified_keyword_inputs():
    source = generate_test("echo", {"text": "hello"})
    assert "from tool import run" in source
    assert "run(text=" in source
    assert "hello" in source
    with pytest.raises(ValueError, match="Sample input"):
        generate_test("echo", {})
    with pytest.raises(ValueError, match="valid Python"):
        generate_test("echo", {"not-valid": "hello"})


def test_pillow_is_explicitly_provisioned_for_png_sandboxes(monkeypatch):
    from agent_harness.experimentation import sandbox
    from agent_harness.experimentation.dependencies import (
        PILLOW_DEPENDENCY,
        PILLOW_SANDBOX_IMAGE,
    )

    calls = []

    def fake_build(command, **kwargs):
        calls.append((command, kwargs))
        return type("BuildResult", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(sandbox.subprocess, "run", fake_build)
    image = sandbox._sandbox_image("/fake/docker", [PILLOW_DEPENDENCY])

    assert image == PILLOW_SANDBOX_IMAGE
    command, options = calls[0]
    assert command[:4] == ["/fake/docker", "build", "--network=default", "--tag"]
    assert options["input"].count(PILLOW_DEPENDENCY) == 1
    assert options["timeout"] == 300

    container_command = sandbox._container_command(
        "/fake/docker", Path("/tmp/work"), "run_tests.py", 10, 128, 1.0, image
    )
    assert "--network" in container_command
    assert container_command[container_command.index("--network") + 1] == "none"
    assert image in container_command
    with pytest.raises(ValueError, match="restricted"):
        sandbox._sandbox_image("/fake/docker", ["requests"])


def test_sandbox_stages_and_runs_generated_and_trusted_tests_with_pillow(monkeypatch):
    from agent_harness.experimentation import sandbox
    from agent_harness.experimentation.dependencies import PILLOW_DEPENDENCY

    monkeypatch.setattr(sandbox, "available_container_runtime", lambda: "/fake/docker")
    monkeypatch.setattr(
        sandbox, "_sandbox_image",
        lambda runtime, dependencies: (
            "pillow-test-image"
            if runtime == "/fake/docker" and dependencies == [PILLOW_DEPENDENCY]
            else pytest.fail("unexpected sandbox dependency configuration")
        ),
    )
    executions = []

    def fake_container(command, _timeout):
        mount = Path(command[command.index("-v") + 1].split(":/work:rw", 1)[0])
        assert (mount / "tool.py").read_text(encoding="utf-8") == "def run(): return 1"
        assert (mount / "generated_tests.py").is_file()
        assert (mount / "validation_tests.py").is_file()
        assert (mount / "data").is_dir()
        assert "pillow-test-image" in command
        executions.append(True)
        return (
            0,
            "TRUSTED_TESTS_PASSED=1\nGENERATED_TESTS_PASSED=1",
            "",
            False,
        )

    monkeypatch.setattr(sandbox, "_run_container", fake_container)
    result = sandbox.run_in_sandbox(
        "def run(): return 1",
        "def test_generated(): assert True",
        trusted_test_source="def test_trusted(): assert True",
        dependencies=[PILLOW_DEPENDENCY],
        workspace_files={"real/source.bin": b"staged fixture"},
    )

    assert result.status == SandboxStatus.PASSED
    assert executions == [True]


def test_sandbox_workspace_files_are_contained_and_read_only(monkeypatch):
    from agent_harness.experimentation import sandbox

    monkeypatch.setattr(sandbox, "available_container_runtime", lambda: "/fake/docker")
    monkeypatch.setattr(sandbox, "_sandbox_image", lambda *_args: "test-image")

    def fake_container(command, _timeout):
        mount = Path(command[command.index("-v") + 1].split(":/work:rw", 1)[0])
        staged = mount / "data" / "real" / "source.bin"
        assert staged.read_bytes() == b"fixture"
        assert staged.stat().st_mode & 0o222 == 0
        return 0, "TRUSTED_TESTS_PASSED=1\nGENERATED_TESTS_PASSED=1", "", False

    monkeypatch.setattr(sandbox, "_run_container", fake_container)
    result = sandbox.run_in_sandbox(
        "def run(): return 1",
        "def test_generated(): assert True",
        workspace_files={"real/source.bin": b"fixture"},
    )
    assert result.status == SandboxStatus.PASSED

    escaped = sandbox.run_in_sandbox(
        "def run(): return 1",
        "def test_generated(): assert True",
        workspace_files={"../outside.bin": b"fixture"},
    )
    assert escaped.status == SandboxStatus.BLOCKED
    assert escaped.failure_kind == "invalid_workspace_files"


def test_png_inspector_uses_pillow_in_the_isolated_sandbox(monkeypatch, tmp_path):
    from agent_harness.experimentation.dependencies import PILLOW_DEPENDENCY

    monkeypatch.setattr(local_tools, "WORKSPACE", tmp_path)
    calls = []

    def fake_execute(source, arguments, input_schema, output_schema, workspace, **kwargs):
        calls.append((source, arguments, input_schema, output_schema, workspace, kwargs))
        return '{"format":"PNG"}'

    monkeypatch.setattr(local_tools, "execute_approved_tool", fake_execute)
    result = local_tools.inspect_png("sample.png")

    assert result == '{"format":"PNG"}'
    source, arguments, inputs, outputs, workspace, kwargs = calls[0]
    assert "from PIL import Image" in source
    assert arguments == {"source_path": "sample.png"}
    assert inputs["properties"]["source_path"]["x-lacuna-path-access"] == "read"
    assert outputs["type"] == "object"
    assert workspace == tmp_path
    assert kwargs["dependencies"] == [PILLOW_DEPENDENCY]


def test_generated_implementation_cannot_be_a_constant_placeholder():
    spec = ToolSpecification(
        tool_name="test_tool",
        description="Return a value.",
        purpose="Return a value.",
        inputs={
            "type": "object",
            "description": "Value input.",
            "properties": {
                "value": {"type": "string", "description": "Value to return."},
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        outputs={"type": "string", "description": "Returned value."},
        functional_requirements=["Return the provided value."],
        validation_requirements=["The result equals the provided value."],
        error_handling_requirements=["Reject invalid values."],
        original_request_reference="Create a test tool.",
    )
    try:
        validate_generated_artifacts(
            "def run(value):\n    return 'placeholder'\n",
            "def test_run():\n    assert True\n",
            spec,
        )
    except ToolGenerationError:
        pass
    else:
        raise AssertionError("A constant-return placeholder must fail validation.")


def test_generated_tests_must_use_the_sandbox_supported_runner():
    spec = ToolSpecification(
        tool_name="test_tool",
        description="Return a value.",
        purpose="Return a value.",
        inputs={
            "type": "object",
            "description": "Value input.",
            "properties": {
                "value": {"type": "string", "description": "Value to return."},
            },
            "required": ["value"],
            "additionalProperties": False,
        },
        outputs={"type": "string", "description": "Returned value."},
        functional_requirements=["Return the provided value."],
        validation_requirements=["The result equals the provided value."],
        error_handling_requirements=["Reject invalid values."],
        original_request_reference="Create a test tool.",
    )
    with pytest.raises(ToolGenerationError, match="must not import pytest"):
        validate_generated_artifacts(
            "def run(value):\n    return value.upper()\n",
            (
                "import pytest\nfrom tool import run\n"
                "def test_run():\n"
                "    assert run(value='hello') == 'HELLO'\n"
            ),
            spec,
        )


def test_sandbox_fails_closed_without_runtime(monkeypatch):
    monkeypatch.setattr(
        "agent_harness.experimentation.sandbox.available_container_runtime",
        lambda: None,
    )
    result = run_in_sandbox("def run(): return 1", "def test_run(): assert True")
    assert result.status == SandboxStatus.UNSUPPORTED


def test_sandbox_rejects_symlink_outputs(tmp_path):
    from agent_harness.experimentation.sandbox import _verified_staged_output

    data = tmp_path / "data"
    data.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("not copied", encoding="utf-8")
    (data / "output.txt").symlink_to(outside)

    try:
        _verified_staged_output(data / "output.txt", data)
    except RuntimeError as exc:
        assert "symbolic links" in str(exc)
    else:
        raise AssertionError("A generated symlink output must be rejected.")


def test_sandbox_path_resolution_rejects_traversal_and_symlink_escape(tmp_path):
    from agent_harness.experimentation.sandbox import _workspace_path

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    outside = tmp_path / "secret.txt"
    outside.write_text("outside", encoding="utf-8")
    (workspace / "escape.txt").symlink_to(outside)
    (workspace / "write_escape.txt").symlink_to(outside)

    for path, must_exist in (("../secret.txt", False), ("escape.txt", True)):
        try:
            _workspace_path(workspace, path, must_exist=must_exist)
        except ValueError:
            continue
        raise AssertionError("Traversal and symlink escapes must be rejected.")

    try:
        _workspace_path(workspace, "write_escape.txt", must_exist=False)
    except ValueError:
        pass
    else:
        raise AssertionError("A write symlink escaping the workspace must be rejected.")


def test_runtime_accepts_only_declared_csv_error_objects(monkeypatch, tmp_path):
    from agent_harness.experimentation import sandbox
    from agent_harness.invention.specification import closed_error_response_schema

    output_schema = closed_error_response_schema({
        "type": "object",
        "description": "CSV profile.",
        "properties": {
        "row_count": {"type": "integer", "description": "Rows."},
        },
        "required": ["row_count"],
        "additionalProperties": False,
    })
    input_schema = {
        "type": "object",
        "description": "No arguments.",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
    monkeypatch.setattr(sandbox, "available_container_runtime", lambda: "/fake/docker")
    monkeypatch.setattr(sandbox, "_sandbox_image", lambda *_args: "test-image")
    payload = {"error": "CSV file does not exist."}
    monkeypatch.setattr(
        sandbox,
        "_run_container",
        lambda *_args: (0, "LACUNA_RESULT:" + json.dumps(payload), "", False),
    )

    result = run_generated_tool(
        "def run(): return {'error': 'CSV file does not exist.'}",
        {},
        input_schema,
        output_schema,
        tmp_path,
    )
    assert json.loads(result) == payload

    payload["debug"] = "arbitrary properties are not accepted"
    with pytest.raises(RuntimeError, match="invalid output"):
        run_generated_tool(
        "def run(): return {'error': 'CSV file does not exist.'}",
        {},
        input_schema,
        output_schema,
        tmp_path,
        )


def test_sandbox_path_permissions_are_separate_and_required_before_execution(
    tmp_path,
):
    from agent_harness.experimentation.sandbox import _workspace_path

    input_schema = {
        "type": "object",
        "description": "Path arguments.",
        "properties": {
            "source_path": {
                "type": "string", "format": "path",
                "x-lacuna-path-access": "read", "description": "Source file.",
            },
            "destination_path": {
                "type": "string", "format": "path",
                "x-lacuna-path-access": "write", "description": "Destination file.",
            },
        },
        "required": ["source_path", "destination_path"],
        "additionalProperties": False,
    }
    assert path_access_for_schema(input_schema) == {
        "source_path": "read",
        "destination_path": "write",
    }

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.png"
    source.write_bytes(b"source")
    destination = workspace / "destination.png"
    assert _workspace_path(workspace, str(source), must_exist=True) == source
    assert _workspace_path(workspace, str(destination), must_exist=False) == destination
    with pytest.raises(ValueError, match="inside the workspace"):
        _workspace_path(workspace, str(tmp_path / "outside.png"), must_exist=False)

    for field in ("source_path", "destination_path"):
        malformed = json.loads(json.dumps(input_schema))
        malformed["properties"][field].pop("x-lacuna-path-access")
        with pytest.raises(ValueError, match="requires x-lacuna-path-access"):
            run_generated_tool(
                "def run(**kwargs): return None",
                {"source_path": str(source), "destination_path": str(destination)},
                malformed,
                {"type": "null", "description": "No output."},
                workspace,
            )


def test_sandbox_rejects_read_write_path_collisions(tmp_path):
    from agent_harness.experimentation.sandbox import run_generated_tool

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.txt"
    source.write_text("preserve this input", encoding="utf-8")
    hard_link = workspace / "source-alias.txt"
    os.link(source, hard_link)
    input_schema = {
        "type": "object",
        "description": "Read and write paths.",
        "properties": {
            "source_path": {
                "type": "string",
                "format": "path",
                "x-lacuna-path-access": "read",
                "description": "Input file.",
            },
            "destination_path": {
                "type": "string",
                "format": "path",
                "x-lacuna-path-access": "write",
                "description": "Output file.",
            },
        },
        "required": ["source_path", "destination_path"],
        "additionalProperties": False,
    }

    for destination in (str(source), str(hard_link)):
        with pytest.raises(ValueError, match="paths must be distinct"):
            run_generated_tool(
                "def run(source_path, destination_path): return None",
                {
                    "source_path": "source.txt",
                    "destination_path": destination,
                },
                input_schema,
                {"type": "null", "description": "No output."},
                workspace,
            )

    assert source.read_text(encoding="utf-8") == "preserve this input"


def test_generated_tool_receives_relative_staged_file_path(tmp_path, monkeypatch):
    from agent_harness.experimentation import sandbox

    workspace = tmp_path / "workspace"
    log_path = workspace / "logs" / "server.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("[INFO] Started\n", encoding="utf-8")
    original = log_path.read_bytes()
    input_schema = {
        "type": "object",
        "description": "Workspace log path.",
        "properties": {
            "log_path": {
                "type": "string",
                "description": "Relative path to the log file.",
                "format": "path",
                "x-lacuna-path-access": "read",
            },
        },
        "required": ["log_path"],
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "description": "Log counts.",
        "properties": {
            "count": {"type": "integer", "description": "Entry count."},
        },
        "required": ["count"],
        "additionalProperties": False,
    }
    monkeypatch.setattr(sandbox, "available_container_runtime", lambda: "/fake/docker")
    monkeypatch.setattr(sandbox, "_sandbox_image", lambda *_args: "test-image")

    def fake_container(command, _timeout):
        mount = Path(
            command[command.index("-v") + 1].split(":/work:rw", 1)[0]
        )
        invocation = json.loads(
            (mount / "invocation.json").read_text(encoding="utf-8")
        )
        assert command[command.index("-w") + 1] == "/work/data"
        assert invocation["log_path"] == "logs/server.log"
        staged = mount / "data" / invocation["log_path"]
        assert staged.read_text(encoding="utf-8") == "[INFO] Started\n"
        assert staged.stat().st_mode & 0o222 == 0
        return 0, 'LACUNA_RESULT:{"count":1}', "", False

    monkeypatch.setattr(sandbox, "_run_container", fake_container)
    result = run_generated_tool(
        "def run(*, log_path): return {'count': 1}",
        {"log_path": "logs/server.log"},
        input_schema,
        output_schema,
        workspace,
    )

    assert json.loads(result) == {"count": 1}
    assert log_path.read_bytes() == original


def _write_png(path, color_type, pixel):
    def chunk(kind, payload):
        return (
            struct.pack(">I", len(payload)) + kind + payload
            + struct.pack(">I", zlib.crc32(kind + payload) & 0xFFFFFFFF)
        )

    header = struct.pack(">IIBBBBB", 1, 1, 8, color_type, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(b"\x00" + pixel))
        + chunk(b"IEND", b"")
    )


def _write_palette_png(path, rgb, alpha):
    from PIL import Image

    image = Image.new("P", (1, 1))
    palette = list(rgb) + [0] * (768 - len(rgb))
    image.putpalette(palette)
    image.putdata([0])
    image.save(path, format="PNG", transparency=bytes([alpha]))


def test_png_grayscale_verifier_decodes_and_compares_pixels(tmp_path):
    source = tmp_path / "source.png"
    output = tmp_path / "output.png"
    _write_png(source, 2, bytes((200, 100, 50)))
    _write_png(output, 0, bytes((124,)))

    _verify_png_grayscale(source, output)

    _write_png(output, 0, bytes((123,)))
    try:
        _verify_png_grayscale(source, output)
    except ValueError as exc:
        assert "pixels" in str(exc)
    else:
        raise AssertionError("Incorrect grayscale output must fail verification.")


def test_png_verifier_preserves_rgba_and_palette_alpha(tmp_path):
    rgba_source = tmp_path / "rgba.png"
    rgba_output = tmp_path / "rgba-gray.png"
    _write_png(rgba_source, 6, bytes((200, 100, 50, 37)))
    _write_png(rgba_output, 4, bytes((124, 37)))
    _verify_png_grayscale(rgba_source, rgba_output)
    _write_png(rgba_output, 4, bytes((124, 36)))
    with pytest.raises(ValueError, match="transparency"):
        _verify_png_grayscale(rgba_source, rgba_output)

    palette_source = tmp_path / "palette.png"
    palette_output = tmp_path / "palette-gray.png"
    _write_palette_png(palette_source, (200, 100, 50), 73)
    _write_png(palette_output, 4, bytes((124, 73)))
    _verify_png_grayscale(palette_source, palette_output)
    _write_png(palette_output, 4, bytes((124, 72)))
    with pytest.raises(ValueError, match="transparency"):
        _verify_png_grayscale(palette_source, palette_output)


def test_generated_png_tool_commits_only_verified_output(tmp_path, monkeypatch):
    from agent_harness.experimentation import sandbox

    workspace = tmp_path / "workspace"
    workspace.mkdir()
    source = workspace / "source.png"
    output = workspace / "gray.png"
    _write_png(source, 2, bytes((200, 100, 50)))
    input_schema = {
        "type": "object",
        "description": "PNG paths.",
        "properties": {
            "source": {
                "type": "string", "format": "path",
                "x-lacuna-path-access": "read",
                "description": "Source PNG.",
            },
            "destination": {
                "type": "string", "format": "path",
                "x-lacuna-path-access": "write",
                "description": "Destination PNG.",
            },
        },
        "required": ["source", "destination"],
        "additionalProperties": False,
    }

    monkeypatch.setattr(sandbox, "available_container_runtime", lambda: "/fake/docker")
    monkeypatch.setattr(
        sandbox, "_sandbox_image", lambda _runtime, _dependencies: "test-image"
    )

    def fake_container(command, _timeout):
        mount = command[command.index("-v") + 1].split(":/work:rw", 1)[0]
        mount_path = Path(mount)
        invocation = json.loads((mount_path / "invocation.json").read_text())
        staged_source = mount_path / "data" / invocation["source"]
        assert staged_source.is_file()
        assert staged_source.stat().st_mode & 0o222 == 0
        staged_output = mount_path / "data" / invocation["destination"]
        _write_png(staged_output, 0, bytes((124,)))
        return 0, 'LACUNA_RESULT:"Conversion successful."', "", False

    monkeypatch.setattr(sandbox, "_run_container", fake_container)
    result = run_generated_tool(
        "def run(source, destination):\n    return 'untrusted output'\n",
        {"source": "source.png", "destination": "gray.png"},
        input_schema,
        {"type": "string", "description": "Conversion confirmation."},
        workspace,
        verification_profile="png_grayscale",
    )

    assert result == "Conversion successful."
    assert output.is_file()
    _verify_png_grayscale(source, output)


def test_validation_requires_container_pass():
    report = validate_invention(
        "inv-1", 1, "def run(): pass",
        {"passed": False}, [],
    )
    assert report.overall_assessment == "failed"


def test_human_approval_is_explicit(monkeypatch, tmp_path):
    from agent_harness.invention.models import Invention
    from agent_harness.storage import database
    from agent_harness.storage.repositories import (
        insert_invention, insert_validation_report,
    )

    monkeypatch.setattr(database, "DATABASE_FILE", tmp_path / "approval.db")
    database.initialize_database()
    invention = Invention(
        kind="tool", name="approval_test", rationale="test",
        specification={}, implementation="def run(): return 'ok'",
        state="awaiting_approval", invention_id="inv-approval",
    )
    insert_invention(invention)
    report = validate_invention(
        invention.invention_id, invention.version, invention.implementation,
        {"passed": True}, [],
    )
    insert_validation_report(report)
    submit_for_approval("inv-approval", 1)
    record = approve("inv-approval", "Validated")
    assert record.decision.value == "approved"


def test_evolution_transitions_and_comparison():
    assert transition("active", "disabled") == "disabled"
    assert is_improvement(
        {"success_rate": 0.9, "duration_ms": 20},
        {"success_rate": 0.8, "duration_ms": 10},
    )


def test_experience_classification():
    assert classify_outcome(True) == "successful"
    assert classify_outcome(True, recovered=True) == "recovered"
