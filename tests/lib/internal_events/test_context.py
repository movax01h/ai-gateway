from contextvars import Context, ContextVar

import pytest

from lib.internal_events.context import (
    EventContext,
    current_event_context,
    merge_event_context_extra,
)


def test_event_context_default_values():
    context = EventContext()
    assert context.environment == "development"
    assert context.source == "ai-gateway-python"
    assert context.realm is None
    assert context.instance_id is None
    assert context.host_name is None
    assert context.instance_version is None
    assert context.global_user_id is None
    assert context.namespace_id is None
    assert context.project_id is None
    assert context.ultimate_parent_namespace_id is None


def test_event_context_custom_values():
    context = EventContext(
        environment="production",
        source="gitlab",
        realm="user",
        instance_id="123",
        host_name="example.com",
        instance_version="14.0.0",
        global_user_id="globalUser123",
        user_id="user123",
        namespace_id=1,
        project_id=2,
        ultimate_parent_namespace_id=3,
    )
    assert context.environment == "production"
    assert context.source == "gitlab"
    assert context.realm == "user"
    assert context.instance_id == "123"
    assert context.host_name == "example.com"
    assert context.instance_version == "14.0.0"
    assert context.global_user_id == "globalUser123"
    assert context.user_id == "user123"
    assert context.namespace_id == 1
    assert context.project_id == 2
    assert context.ultimate_parent_namespace_id == 3


def test_current_event_context_default():
    current_event_context.set(EventContext())
    assert isinstance(current_event_context, ContextVar)
    assert isinstance(current_event_context.get(), EventContext)
    assert current_event_context.get().environment == "development"


def test_current_event_context_set_and_reset():
    original_context = current_event_context.get()

    new_context = EventContext(environment="staging")
    token = current_event_context.set(new_context)

    assert current_event_context.get().environment == "staging"

    current_event_context.reset(token)
    assert current_event_context.get() == original_context


def test_event_context_model_validation():
    with pytest.raises(ValueError):
        EventContext(environment=123)


def test_event_context_optional_fields():
    context = EventContext(environment="test")
    assert context.environment == "test"
    assert context.source == "ai-gateway-python"


def test_event_context_keeps_billing_subject():
    context = EventContext(
        billing_subject_id="87", billing_subject_global_user_id="global-87"
    )

    assert context.billing_subject_id == "87"
    assert context.billing_subject_global_user_id == "global-87"


def test_event_context_billing_subject_defaults_to_none():
    context = EventContext()

    assert context.billing_subject_id is None
    assert context.billing_subject_global_user_id is None


def test_merge_event_context_extra_merges_without_clobbering():
    token = current_event_context.set(EventContext(extra={"existing": "value"}))
    try:
        merge_event_context_extra(
            flow_name="developer", item_version="2.0.0-interactive"
        )

        extra = current_event_context.get().extra
        assert extra["existing"] == "value"
        assert extra["flow_name"] == "developer"
        assert extra["item_version"] == "2.0.0-interactive"
    finally:
        current_event_context.reset(token)


def test_merge_event_context_extra_overwrites_existing_key():
    token = current_event_context.set(EventContext(extra={"item_version": "1.0.0"}))
    try:
        merge_event_context_extra(item_version="2.0.0-interactive")

        assert current_event_context.get().extra["item_version"] == "2.0.0-interactive"
    finally:
        current_event_context.reset(token)


def test_merge_event_context_extra_never_mutates_shared_default():
    """When no interceptor/middleware has called current_event_context.set()

    (tests, scripts), merge_event_context_extra must not mutate the
    ContextVar's shared default EventContext in place - that would leak
    extras across unrelated requests/tests that also never called .set().

    Each side runs in its own empty ``contextvars.Context`` so neither this
    test nor any earlier one that called ``.set()`` in the pytest process's
    top-level context can hide a real leak.
    """
    Context().run(merge_event_context_extra, item_version="2.0.0-interactive")

    untouched_extra = Context().run(lambda: current_event_context.get().extra)

    assert untouched_extra == {}
