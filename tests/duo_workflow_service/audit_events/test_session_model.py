from types import SimpleNamespace

import pytest

from duo_workflow_service.audit_events.session_model import resolved_session_model
from lib.context import current_model_metadata_context


@pytest.fixture(autouse=True)
def reset_model_metadata():
    token = current_model_metadata_context.set(None)
    yield
    current_model_metadata_context.reset(token)


def _metadata(identifier=None, name=None, model=None, definition_name=None):
    return SimpleNamespace(
        identifier=identifier,
        name=name,
        api_key="secret",
        llm_definition=SimpleNamespace(
            name=definition_name, params=SimpleNamespace(model=model)
        ),
    )


@pytest.mark.parametrize(
    "metadata,expected",
    [
        (None, (None, None)),
        (
            _metadata(identifier="custom/id", name="gl-name", model="claude-x"),
            ("claude-x", "custom/id"),
        ),
        (_metadata(name="gl-name", model="claude-x"), ("claude-x", "gl-name")),
        (
            _metadata(name="gl-name", definition_name="Claude X"),
            ("Claude X", "gl-name"),
        ),
        (SimpleNamespace(), (None, None)),
        (SimpleNamespace(llm_definition=SimpleNamespace(params=None)), (None, None)),
    ],
)
def test_resolved_session_model(metadata, expected):
    current_model_metadata_context.set(metadata)

    assert resolved_session_model() == expected
