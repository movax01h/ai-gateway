import pytest

from duo_workflow_service.tracking.source_type import trackable_source_type


@pytest.mark.parametrize(
    ("source_type", "expected"),
    [
        ("flow_trigger", "flow_trigger"),
        ("a" * 64, "a" * 64),
        (None, None),
        ("", None),
        ("FLOW_TRIGGER", None),
        ("flow trigger by jane@example.com", None),
        ("a" * 65, None),
        ("flow_trigger\n", None),
    ],
    ids=[
        "valid",
        "max_length",
        "none",
        "empty",
        "uppercase",
        "free_text",
        "too_long",
        "trailing_newline",
    ],
)
def test_trackable_source_type(source_type, expected):
    assert trackable_source_type(source_type) == expected
