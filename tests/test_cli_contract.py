import pytest

from agent_harness.main import _parse_invention_reference


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("web-test-invention", ("web-test-invention", None)),
        ("d76813f0-943f-4b8b-801e-f4900e62c247 2", (
            "d76813f0-943f-4b8b-801e-f4900e62c247",
            2,
        )),
    ],
)
def test_parse_invention_reference_accepts_valid_ids_and_versions(value, expected):
    assert _parse_invention_reference(value) == expected


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ("tool-id/approve", "Usage:"),
        ("tool-id /reject other-id", "Usage:"),
        ("tool-id 1x", "positive integer"),
        ("tool-id 0", "positive integer"),
    ],
)
def test_parse_invention_reference_rejects_malformed_or_concatenated_commands(
    value, message
):
    with pytest.raises(ValueError, match=message):
        _parse_invention_reference(value)
