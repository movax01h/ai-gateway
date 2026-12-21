import asyncio
import contextvars
import re
from datetime import datetime, timezone
from unittest import mock

import anthropic
import httpx
import httpx2
import litellm
import openai
import pytest
from gitlab_cloud_connector import GitLabUnitPrimitive
from langchain_core.messages import AIMessage
from langchain_core.messages.ai import InputTokenDetails, UsageMetadata
from structlog.testing import capture_logs

from ai_gateway.instrumentators.model_requests import (
    INFERENCE_CACHE_CREATION_TOKENS,
    INFERENCE_CACHE_READ_TOKENS,
    INFERENCE_INPUT_TOKENS,
    INFERENCE_OUTPUT_TOKENS,
    INFERENCE_PROMPT_INPUT_TOKENS,
    INFERENCE_TOTAL_TOKENS,
    ModelRequestInstrumentator,
)
from ai_gateway.vendor.langchain_litellm.litellm import _create_usage_metadata
from lib.context import (
    get_llm_operations,
    init_llm_operations,
    init_token_usage,
    llm_operations,
    token_usage,
)
from lib.internal_events.client import InternalEventsClient
from lib.internal_events.context import InternalEventAdditionalProperties

DEFAULT_ARGS = {
    "model_engine": "test_engine",
    "model_name": "test_model",
    "error": "no",
    "error_type": "none",
    "streaming": "no",
    "feature_category": "unknown",
    "unit_primitive": "unknown",
    "lsp_version": "unknown",
    "gitlab_version": "unknown",
    "client_type": "unknown",
    "gitlab_realm": "unknown",
    "is_gitlab_team_member": "unknown",
    "finish_reason": "unknown",
}
PROMPT_ARGS = {
    "model_engine": "test_engine",
    "model_name": "test_model",
    "unit_primitive": "unknown",
    "feature_category": "unknown",
    "gitlab_realm": "unknown",
    "prompt_name": "unknown",
}


@pytest.fixture(name="unit_primitive")
def unit_primitive_fixture() -> GitLabUnitPrimitive | None:
    return None


@pytest.fixture(name="container")
def container_fixture(
    unit_primitive: GitLabUnitPrimitive | None,
    internal_event_client: InternalEventsClient,
) -> ModelRequestInstrumentator.WatchContainer:
    return ModelRequestInstrumentator.WatchContainer(
        model_provider="test_provider",
        labels={"model_engine": "test_engine", "model_name": "test_model"},
        streaming=False,
        limits=None,
        unit_primitive=unit_primitive,
        internal_event_client=internal_event_client,
    )


def test_get_llm_operations():
    operations = [
        {
            "token_count": 12,
            "model_id": "test",
            "model_engine": "test_provider",
            "model_provider": "test_provider",
            "prompt_tokens": 2,
            "completion_tokens": 10,
        },
    ]
    llm_operations.set(operations)
    assert get_llm_operations() == operations
    assert (
        llm_operations.get() is None
    )  # Ensure the operations are reset after being retrieved


class TestWatchContainer:
    @mock.patch("prometheus_client.Counter.labels")
    def test_register_llm_operation_is_for_billing_only(
        self, mock_counters, container, internal_event_client
    ):
        init_token_usage()
        init_llm_operations()

        container.register_llm_operation(
            "test_model",
            {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            {"agent_name": "my_agent", "operation_type": "compaction_auto"},
        )

        assert llm_operations.get() == [
            {
                "token_count": 0,
                "model_id": "test_model",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "agent_name": "my_agent",
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "compaction_auto",
                "completed_at": mock.ANY,
            }
        ]
        # No accumulator update, no counters, no internal event
        assert token_usage.get() == {}
        assert mock_counters.mock_calls == []
        internal_event_client.track_event.assert_not_called()

    @pytest.mark.parametrize(
        "method", ["register_token_usage", "register_llm_operation"]
    )
    def test_completed_at_is_recorded_per_call(self, container, method):
        init_token_usage()
        init_llm_operations()
        usage = {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}

        before = datetime.now(timezone.utc).replace(microsecond=0)
        with mock.patch("prometheus_client.Counter.labels"):
            getattr(container, method)("test_model", usage)
            getattr(container, method)("test_model", usage)
        after = datetime.now(timezone.utc)

        operations = llm_operations.get()
        assert operations is not None and len(operations) == 2

        completed = []
        for operation in operations:
            raw = operation["completed_at"]
            # UTC ISO 8601 with millisecond precision
            assert re.fullmatch(
                r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}\+00:00", raw
            )
            parsed = datetime.fromisoformat(raw)
            assert before <= parsed <= after
            completed.append(parsed)

        assert completed[0] <= completed[1]

    @mock.patch("prometheus_client.Counter.labels")
    def test_register_token_usage(self, mock_counters, container):
        init_token_usage()
        init_llm_operations()

        container.register_token_usage(
            "test_model", {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25}
        )

        assert mock_counters.mock_calls == [
            mock.call(**DEFAULT_ARGS),
            mock.call().inc(10),
            mock.call(**DEFAULT_ARGS),
            mock.call().inc(15),
            mock.call(**DEFAULT_ARGS),
            mock.call().inc(25),
            mock.call(**PROMPT_ARGS),
            mock.call().inc(10),
            mock.call(**PROMPT_ARGS),
            mock.call().inc(0),
            mock.call(**PROMPT_ARGS),
            mock.call().inc(0),
        ]
        assert token_usage.get() == {
            "test_model": {"input_tokens": 10, "output_tokens": 15}
        }

        container.register_token_usage(
            "test_model", {"input_tokens": 5, "output_tokens": 10, "total_tokens": 15}
        )

        # It accumulates across multiple calls
        assert token_usage.get() == {
            "test_model": {"input_tokens": 15, "output_tokens": 25}
        }

        container.register_token_usage(
            "mymodel", {"input_tokens": 1, "output_tokens": 2, "total_tokens": 3}
        )

        # It tracks multiple models
        assert token_usage.get() == {
            "test_model": {"input_tokens": 15, "output_tokens": 25},
            "mymodel": {"input_tokens": 1, "output_tokens": 2},
        }

        # It keeps track of all individual operations
        assert llm_operations.get() == [
            {
                "token_count": 25,
                "model_id": "test_model",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 10,
                "completion_tokens": 15,
                "agent_name": None,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "standard",
                "completed_at": mock.ANY,
            },
            {
                "token_count": 15,
                "model_id": "test_model",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 5,
                "completion_tokens": 10,
                "agent_name": None,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "standard",
                "completed_at": mock.ANY,
            },
            {
                "token_count": 3,
                "model_id": "mymodel",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "agent_name": None,
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "standard",
                "completed_at": mock.ANY,
            },
        ]

    @pytest.mark.parametrize(
        ("counter", "has_prompt_name"),
        [
            (INFERENCE_INPUT_TOKENS, False),
            (INFERENCE_OUTPUT_TOKENS, False),
            (INFERENCE_TOTAL_TOKENS, False),
            (INFERENCE_PROMPT_INPUT_TOKENS, True),
            (INFERENCE_CACHE_READ_TOKENS, True),
            (INFERENCE_CACHE_CREATION_TOKENS, True),
        ],
    )
    def test_prompt_name_label_only_on_prompt_counters(self, counter, has_prompt_name):
        assert ("prompt_name" in counter._labelnames) is has_prompt_name

    @pytest.mark.parametrize(
        "counter",
        [
            INFERENCE_PROMPT_INPUT_TOKENS,
            INFERENCE_CACHE_READ_TOKENS,
            INFERENCE_CACHE_CREATION_TOKENS,
        ],
    )
    def test_prompt_counters_use_the_small_label_set(self, counter):
        assert set(counter._labelnames) == set(PROMPT_ARGS)

    def test_register_token_usage_cache_tokens_by_prompt(self, internal_event_client):
        container = ModelRequestInstrumentator.WatchContainer(
            model_provider="test_provider",
            labels={"model_engine": "test_engine", "model_name": "test_model"},
            streaming=False,
            limits=None,
            internal_event_client=internal_event_client,
            prompt_name="my_prompt",
        )
        init_token_usage()
        init_llm_operations()
        labels = {**PROMPT_ARGS, "prompt_name": "my_prompt"}

        def value(counter):
            return counter.labels(**labels)._value.get()

        read_before = value(INFERENCE_CACHE_READ_TOKENS)
        creation_before = value(INFERENCE_CACHE_CREATION_TOKENS)
        prompt_input_before = value(INFERENCE_PROMPT_INPUT_TOKENS)

        container.register_token_usage(
            "test_model",
            UsageMetadata(
                input_tokens=10,
                output_tokens=2,
                total_tokens=12,
                input_token_details=InputTokenDetails(cache_read=7, cache_creation=3),
            ),
        )

        assert value(INFERENCE_CACHE_READ_TOKENS) - read_before == 7
        assert value(INFERENCE_CACHE_CREATION_TOKENS) - creation_before == 3
        assert value(INFERENCE_PROMPT_INPUT_TOKENS) - prompt_input_before == 10

    @pytest.mark.parametrize(
        ("litellm_usage", "expected_read", "expected_creation"),
        [
            pytest.param(
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "cache_read_input_tokens": 7,
                    "cache_creation_input_tokens": 3,
                },
                7,
                3,
                id="anthropic_top_level",
            ),
            pytest.param(
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {"cached_tokens": 7},
                },
                7,
                0,
                id="openai_prompt_tokens_details",
            ),
            pytest.param(
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 2,
                    "prompt_tokens_details": {
                        "cached_tokens": 7,
                        "cache_write_tokens": 3,
                    },
                },
                7,
                3,
                id="streamed_dict_after_model_dump",
            ),
        ],
    )
    def test_register_token_usage_cache_tokens_from_litellm_usage(
        self, internal_event_client, litellm_usage, expected_read, expected_creation
    ):
        container = ModelRequestInstrumentator.WatchContainer(
            model_provider="test_provider",
            labels={"model_engine": "test_engine", "model_name": "test_model"},
            streaming=False,
            limits=None,
            internal_event_client=internal_event_client,
            prompt_name="litellm_usage_prompt",
        )
        init_token_usage()
        init_llm_operations()
        labels = {**PROMPT_ARGS, "prompt_name": "litellm_usage_prompt"}

        def value(counter):
            return counter.labels(**labels)._value.get()

        read_before = value(INFERENCE_CACHE_READ_TOKENS)
        creation_before = value(INFERENCE_CACHE_CREATION_TOKENS)

        container.register_token_usage(
            "test_model", _create_usage_metadata(litellm_usage)
        )

        assert value(INFERENCE_CACHE_READ_TOKENS) - read_before == expected_read
        assert (
            value(INFERENCE_CACHE_CREATION_TOKENS) - creation_before
            == expected_creation
        )

    @pytest.mark.parametrize(
        "unit_primitive",
        [GitLabUnitPrimitive.DUO_CHAT],
    )
    @pytest.mark.parametrize(
        ("internal_event_extra", "expected_operation_type", "expected_extra_kwargs"),
        [
            ({"extra_key": "val"}, "standard", {"extra_key": "val"}),
            (
                {"extra_key": "val", "operation_type": "compaction_auto"},
                "compaction_auto",
                {"extra_key": "val", "operation_type": "compaction_auto"},
            ),
        ],
        ids=["default_standard", "compaction_auto_in_dict"],
    )
    def test_register_token_usage_track_usage(
        self,
        container,
        unit_primitive,
        internal_event_client,
        internal_event_extra,
        expected_operation_type,
        expected_extra_kwargs,
    ):

        init_llm_operations()

        with capture_logs() as cap_logs:
            container.register_token_usage(
                "test_model",
                UsageMetadata(
                    input_tokens=1,
                    output_tokens=2,
                    total_tokens=3,
                    input_token_details=InputTokenDetails(
                        cache_read=4,
                        cache_creation=5,
                        ephemeral_5m_input_tokens=6,
                        ephemeral_1h_input_tokens=7,
                    ),
                ),
                internal_event_extra,
            )

        assert cap_logs[0] == {
            **container.labels,
            "prompt_name": "unknown",
            "event": "LLM call finished with token usage",
            "log_level": "info",
            "model_provider": container.model_provider,
            "input_tokens": 1,
            "output_tokens": 2,
            "total_tokens": 3,
            "cache_read": 4,
            "cache_creation": 5,
            "ephemeral_5m_input_tokens": 6,
            "ephemeral_1h_input_tokens": 7,
        }

        assert llm_operations.get() == [
            {
                "token_count": 3,
                "model_id": "test_model",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 1,
                "completion_tokens": 2,
                "agent_name": None,
                "cache_read_tokens": 4,
                "cache_write_tokens": 5,
                "operation_type": expected_operation_type,
                "completed_at": mock.ANY,
            }
        ]

        internal_event_client.track_event.assert_called_once_with(
            f"token_usage_{unit_primitive}",
            category="ai_gateway.instrumentators.model_requests",
            input_tokens=1,
            output_tokens=2,
            total_tokens=3,
            ai_context=None,
            **container.labels,
            model_provider=container.model_provider,
            additional_properties=InternalEventAdditionalProperties(
                label="cache_details",
                model_vendor=container.model_vendor,
                property=None,
                value=None,
                cache_read=4,
                cache_creation=5,
                ephemeral_5m_input_tokens=6,
                ephemeral_1h_input_tokens=7,
                **expected_extra_kwargs,
            ),
        )

    def test_register_token_usage_tracks_billable_characters(
        self, internal_event_client
    ):
        container = ModelRequestInstrumentator.WatchContainer(
            model_provider="test_provider",
            labels={"model_engine": "test_engine", "model_name": "test_model"},
            streaming=False,
            limits=None,
            unit_primitive=GitLabUnitPrimitive.GENERATE_EMBEDDINGS_CODEBASE,
            internal_event_client=internal_event_client,
        )
        init_llm_operations()

        with capture_logs() as cap_logs:
            container.register_token_usage(
                "test_model",
                UsageMetadata(
                    input_tokens=1,
                    output_tokens=0,
                    total_tokens=1,
                    input_token_details={"billable_characters": 24},
                ),
            )

        assert cap_logs[0]["event"] == "LLM call finished with token usage"
        assert cap_logs[0]["billable_characters"] == 24

        additional_properties = internal_event_client.track_event.call_args.kwargs[
            "additional_properties"
        ]
        assert additional_properties.extra["billable_characters"] == 24

    @pytest.mark.parametrize(
        ("internal_event_extra", "expected_log_fields"),
        [
            ({"agent_name": "prescan_codebase"}, {"agent_name": "prescan_codebase"}),
            ({"agent_name": None}, {}),
            (None, {}),
        ],
        ids=["agent_name", "empty_agent_name", "no_extra"],
    )
    def test_register_token_usage_logs_agent_name(
        self, container, internal_event_extra, expected_log_fields
    ):
        init_llm_operations()

        with capture_logs() as cap_logs:
            container.register_token_usage(
                "test_model",
                UsageMetadata(input_tokens=1, output_tokens=2, total_tokens=3),
                internal_event_extra,
            )

        assert cap_logs[0] == {
            **container.labels,
            "event": "LLM call finished with token usage",
            "log_level": "info",
            "model_provider": container.model_provider,
            "prompt_name": "unknown",
            "input_tokens": 1,
            "output_tokens": 2,
            "total_tokens": 3,
            "cache_read": 0,
            "cache_creation": 0,
            "ephemeral_5m_input_tokens": 0,
            "ephemeral_1h_input_tokens": 0,
            **expected_log_fields,
        }

    @pytest.mark.parametrize(
        ("model_vendor", "expected_vendor"),
        [("fireworks_ai", "fireworks_ai"), ("", "test_provider")],
    )
    @mock.patch("prometheus_client.Counter.labels")
    def test_register_token_usage_records_model_vendor(
        self, _mock_counters, model_vendor, expected_vendor
    ):
        container = ModelRequestInstrumentator.WatchContainer(
            model_provider="test_provider",
            model_vendor=model_vendor,
            labels={"model_engine": "test_engine", "model_name": "test_model"},
            streaming=False,
            limits=None,
        )
        init_token_usage()
        init_llm_operations()

        container.register_token_usage(
            "test_model", {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25}
        )

        [operation] = llm_operations.get()
        assert operation["model_vendor"] == expected_vendor

    def test_register_token_usage_without_init(self, container):
        container.register_token_usage(
            "test_model", {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25}
        )

        assert token_usage.get() is None
        assert llm_operations.get() is None

    def test_register_token_usage_in_different_contexts(self, container):
        def run():
            # Init counters
            init_token_usage()
            init_llm_operations()

            # Register a single call
            container.register_token_usage(
                "test_model",
                {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25},
            )

            # Assert that only a single call (ours) is registered
            assert token_usage.get() == {
                "test_model": {"input_tokens": 10, "output_tokens": 15}
            }
            assert llm_operations.get() == [
                {
                    "token_count": 25,
                    "model_id": "test_model",
                    "model_engine": "test_provider",
                    "model_provider": "test_provider",
                    "model_vendor": "test_provider",
                    "prompt_tokens": 10,
                    "completion_tokens": 15,
                    "agent_name": None,
                    "cache_read_tokens": 0,
                    "cache_write_tokens": 0,
                    "operation_type": "standard",
                    "completed_at": mock.ANY,
                }
            ]

            # Intentionally not calling `.set(None)` in the end to test that the value doesn't leak

        contextvars.copy_context().run(run)
        contextvars.copy_context().run(run)

    @mock.patch("prometheus_client.Counter.labels")
    def test_register_token_usage_with_agent_name(self, _mock_counters, container):
        init_token_usage()
        init_llm_operations()

        container.register_token_usage(
            "test_model",
            {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25},
            {"agent_name": "planning_agent"},
        )

        assert llm_operations.get() == [
            {
                "token_count": 25,
                "model_id": "test_model",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 10,
                "completion_tokens": 15,
                "agent_name": "planning_agent",
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "standard",
                "completed_at": mock.ANY,
            }
        ]

    @mock.patch("prometheus_client.Counter.labels")
    def test_register_token_usage_with_compaction_billing_fields(
        self, _mock_counters, container
    ):
        init_token_usage()
        init_llm_operations()

        container.register_token_usage(
            "test_model",
            {"input_tokens": 10, "output_tokens": 15, "total_tokens": 25},
            {
                "agent_name": "compactor",
                "is_compaction_call": True,
                "operation_type": "compaction_auto",
            },
        )

        assert llm_operations.get() == [
            {
                "token_count": 25,
                "model_id": "test_model",
                "model_engine": "test_provider",
                "model_provider": "test_provider",
                "model_vendor": "test_provider",
                "prompt_tokens": 10,
                "completion_tokens": 15,
                "agent_name": "compactor",
                "cache_read_tokens": 0,
                "cache_write_tokens": 0,
                "operation_type": "compaction_auto",
                "completed_at": mock.ANY,
            }
        ]

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    @pytest.mark.parametrize("unit_primitive", [GitLabUnitPrimitive.DUO_CHAT])
    @pytest.mark.parametrize(
        "response_metadata_list,expected_stop_reason",
        [
            ([], "unknown"),  # Default value when `register_message` is never called
            (
                [{}],
                "unknown",
            ),  # Default value when `register_message` is called without model metadata
            ([{"finish_reason": "length"}], "length"),
            ([{"stop_reason": "tool_calls"}], "tool_calls"),
            ([{"finish_reason": "unexpected"}], "other"),
            # Check that the finish reason is retained through multiple `register_message` calls, even if the message
            # with `finish_reason` is not necessarily the last one (which can happen in real world usage)
            ([{}, {"finish_reason": "length"}, {}], "length"),
        ],
    )
    def test_finish(
        self,
        time_counter,
        mock_histograms,
        mock_counters,
        mock_gauges,
        unit_primitive,
        response_metadata_list,
        expected_stop_reason,
        container,
    ):
        time_counter.side_effect = [1, 2]

        container.start()
        mock_gauges.reset_mock()  # So we only have the calls from `stop` below

        for response_metadata in response_metadata_list:
            container.register_message(
                AIMessage(content="", response_metadata=response_metadata)
            )

        with capture_logs() as cap_logs:
            container.finish()

        assert len(cap_logs) == 1
        assert cap_logs[0]["event"] == "Request to LLM complete"
        assert cap_logs[0]["duration_s"] == 1
        assert cap_logs[0]["model_engine"] == "test_engine"
        assert cap_logs[0]["model_name"] == "test_model"
        assert cap_logs[0]["unit_primitive"] == unit_primitive

        assert mock_gauges.mock_calls == [
            mock.call(model_engine="test_engine", model_name="test_model"),
            mock.call().dec(),
        ]

        expected_call = mock.call(
            **{
                **DEFAULT_ARGS,
                "unit_primitive": unit_primitive,
                "finish_reason": expected_stop_reason,
            }
        )

        assert mock_counters.mock_calls == [expected_call, mock.call().inc()]
        assert mock_histograms.mock_calls == [expected_call, mock.call().observe(1)]

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_finish_sets_duration_s(
        self, time_counter, _mock_histograms, _mock_counters, _mock_gauges, container
    ):
        time_counter.side_effect = [10, 15]

        container.start()
        assert container.duration_s is None

        container.finish()
        assert container.duration_s == 5

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_finish_is_idempotent(
        self, time_counter, mock_histograms, mock_counters, mock_gauges, container
    ):
        # Only two `perf_counter` values are available: one for `start()` and one for
        # the first `finish()`. Recomputing the duration would raise `StopIteration`.
        time_counter.side_effect = [10, 15]

        container.start()
        mock_gauges.reset_mock()  # So we only have the calls from `finish` below

        container.finish()
        container.finish()

        assert container.duration_s == 5
        # The gauge decrement, counter increment and histogram observation must each
        # happen exactly once, so a cancelled stream is not counted twice.
        assert mock_gauges.mock_calls.count(mock.call().dec()) == 1
        assert mock_counters.mock_calls.count(mock.call().inc()) == 1
        assert mock_histograms.mock_calls.count(mock.call().observe(5)) == 1

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_finish_logs_time_to_first_chunk(
        self, time_counter, _mock_histograms, mock_counters, _mock_gauges, container
    ):
        # Only the first chunk reads the clock: the second `register_chunk()` would raise `StopIteration` otherwise.
        time_counter.side_effect = [10, 12, 15]

        container.start()
        container.register_chunk()
        container.register_chunk()

        with capture_logs() as cap_logs:
            container.finish()

        assert cap_logs[0]["time_to_first_chunk_s"] == 2
        assert cap_logs[0]["duration_s"] == 5
        assert cap_logs[0]["streaming"] == "yes"
        mock_counters.assert_called_with(**{**DEFAULT_ARGS, "streaming": "yes"})

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_finish_without_chunks_logs_no_time_to_first_chunk(
        self, time_counter, _mock_histograms, _mock_counters, _mock_gauges, container
    ):
        time_counter.side_effect = [10, 15]

        container.start()

        with capture_logs() as cap_logs:
            container.finish()

        assert "time_to_first_chunk_s" not in cap_logs[0]
        assert cap_logs[0]["streaming"] == "no"


class TestModelRequestInstrumentator:
    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_watch_sync(
        self, time_counter, mock_histograms, mock_counters, mock_gauges
    ):
        time_counter.side_effect = [1, 2]

        instrumentator = ModelRequestInstrumentator(
            model_engine="test_engine",
            model_name="test_model",
            limits=None,
        )
        with instrumentator.watch():
            assert mock_gauges.mock_calls == [
                mock.call(model_engine="test_engine", model_name="test_model"),
                mock.call().inc(),
            ]

            mock_gauges.reset_mock()

        assert mock_counters.mock_calls == [
            mock.call(**DEFAULT_ARGS),
            mock.call().inc(),
        ]
        assert mock_histograms.mock_calls == [
            mock.call(**DEFAULT_ARGS),
            mock.call().observe(1),
        ]

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_watch_sync_with_error(
        self, time_counter, mock_histograms, mock_counters, mock_gauges
    ):
        time_counter.side_effect = [1, 2]

        instrumentator = ModelRequestInstrumentator(
            model_engine="test_engine",
            model_name="test_model",
            limits=None,
        )

        with pytest.raises(ValueError):
            with instrumentator.watch():
                assert mock_gauges.mock_calls == [
                    mock.call(model_engine="test_engine", model_name="test_model"),
                    mock.call().inc(),
                ]

                mock_gauges.reset_mock()

                raise ValueError("broken")

        assert mock_gauges.mock_calls == [
            mock.call(model_engine="test_engine", model_name="test_model"),
            mock.call().dec(),
        ]
        assert mock_counters.mock_calls == [
            mock.call(**{**DEFAULT_ARGS, "error": "yes", "error_type": "other"}),
            mock.call().inc(),
        ]
        assert mock_histograms.mock_calls == [
            mock.call(**{**DEFAULT_ARGS, "error": "yes", "error_type": "other"}),
            mock.call().observe(1),
        ]

    @mock.patch("prometheus_client.Gauge.labels")
    def test_watch_with_limits(self, mock_gauges):
        instrumentator = ModelRequestInstrumentator(
            model_engine="test_engine",
            model_name="test_model",
            limits={
                "input_tokens": 5,
                "output_tokens": 10,
                "concurrency": 15,
                "total_tokens": 4096,
            },
        )

        with instrumentator.watch():
            mock_gauges.assert_has_calls(
                [
                    mock.call(model_engine="test_engine", model_name="test_model"),
                    mock.call().set(15),
                    mock.call(model_engine="test_engine", model_name="test_model"),
                    mock.call().set(5),
                    mock.call(model_engine="test_engine", model_name="test_model"),
                    mock.call().set(10),
                    mock.call(model_engine="test_engine", model_name="test_model"),
                    mock.call().set(4096),
                ]
            )

    @mock.patch("prometheus_client.Gauge.labels")
    def test_watch_with_partial_limits(self, mock_gauges):
        instrumentator = ModelRequestInstrumentator(
            model_engine="test_engine",
            model_name="test_model",
            limits={"concurrency": 15},
        )

        with instrumentator.watch():
            mock_gauges.assert_has_calls(
                [
                    mock.call(model_engine="test_engine", model_name="test_model"),
                    mock.call().set(15),
                ]
            )

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_watch_async(
        self, time_counter, mock_histograms, mock_counters, mock_gauges
    ):
        time_counter.side_effect = [1, 2]
        instrumentator = ModelRequestInstrumentator(
            model_engine="test_engine",
            model_name="test_model",
            limits=None,
        )

        with instrumentator.watch(stream=True) as watcher:
            assert mock_gauges.mock_calls == [
                mock.call(model_engine="test_engine", model_name="test_model"),
                mock.call().inc(),
            ]

            mock_gauges.reset_mock()

            watcher.finish()

            assert mock_gauges.mock_calls == [
                mock.call(model_engine="test_engine", model_name="test_model"),
                mock.call().dec(),
            ]
            assert mock_counters.mock_calls == [
                mock.call(**{**DEFAULT_ARGS, "streaming": "yes"}),
                mock.call().inc(),
            ]
            assert mock_histograms.mock_calls == [
                mock.call(**{**DEFAULT_ARGS, "streaming": "yes"}),
                mock.call().observe(1),
            ]

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_watch_finishes_on_base_exception(
        self,
        time_counter,
        mock_histograms,
        _mock_counters,
        _mock_gauges,
        instrumentator,
    ):
        """A cancelled request is still recorded, but is not reported as an error."""
        time_counter.side_effect = [1, 2]

        with pytest.raises(asyncio.CancelledError):
            with instrumentator.watch() as watcher:
                raise asyncio.CancelledError()

        assert watcher.error is False
        assert watcher.duration_s == 1
        assert mock_histograms.mock_calls == [
            mock.call(**DEFAULT_ARGS),
            mock.call().observe(1),
        ]

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    @mock.patch("time.perf_counter")
    def test_watch_streaming_finishes_on_base_exception(
        self,
        time_counter,
        mock_histograms,
        _mock_counters,
        _mock_gauges,
        instrumentator,
    ):
        """A cancelled streaming request is recorded, as no stream callback will run."""
        time_counter.side_effect = [1, 2]

        with pytest.raises(asyncio.CancelledError):
            with instrumentator.watch(stream=True) as watcher:
                raise asyncio.CancelledError()

        assert watcher.duration_s == 1
        assert mock_histograms.mock_calls == [
            mock.call(**{**DEFAULT_ARGS, "streaming": "yes"}),
            mock.call().observe(1),
        ]

    @mock.patch("prometheus_client.Gauge.labels")
    @mock.patch("prometheus_client.Counter.labels")
    @mock.patch("prometheus_client.Histogram.labels")
    def test_watch_streaming_success_defers_finish(
        self, mock_histograms, mock_counters, _mock_gauges, instrumentator
    ):
        """A successful streaming request is only recorded once its stream callback runs."""
        with instrumentator.watch(stream=True) as watcher:
            pass

        assert watcher.duration_s is None
        assert mock_histograms.mock_calls == []
        assert mock_counters.mock_calls == []


@pytest.fixture(name="instrumentator")
def instrumentator_fixture():

    return ModelRequestInstrumentator(
        model_engine="test_engine",
        model_name="test_model",
        limits=None,
    )


class TestDetailLabels:
    @pytest.mark.parametrize(
        "unit_primitive,expected_unit_primitive,expected_feature_category",
        [
            (GitLabUnitPrimitive.SUMMARIZE_COMMENTS, "summarize_comments", "unknown"),
            (None, "unknown", "unknown"),
        ],
    )
    def test_detail_labels(
        self,
        instrumentator,
        unit_primitive,
        expected_unit_primitive,
        expected_feature_category,
    ):
        with instrumentator.watch(unit_primitive=unit_primitive) as watcher:
            labels = watcher._detail_labels()
            assert labels["unit_primitive"] == expected_unit_primitive
            assert labels["feature_category"] == expected_feature_category

    def test_detail_labels_without_unit_primitive(self, instrumentator):
        with instrumentator.watch(unit_primitive=None) as watcher:
            labels = watcher._detail_labels()
            assert labels["unit_primitive"] == "unknown"


_TIMEOUT_REQUEST = httpx.Request("POST", "https://x")
_ANTHROPIC_TIMEOUT_REQUEST = httpx2.Request("POST", "https://x")


def _wrapped_read_timeout() -> anthropic.APIConnectionError:
    try:
        try:
            raise httpx2.ReadTimeout("", request=_ANTHROPIC_TIMEOUT_REQUEST)
        except httpx2.ReadTimeout as cause:
            raise anthropic.APIConnectionError(
                message="Connection error.", request=_ANTHROPIC_TIMEOUT_REQUEST
            ) from cause
    except anthropic.APIConnectionError as exc:
        return exc


class TestRegisterError:
    def test_register_error_no_exception(self, container):
        container.register_error(None)
        assert container.error is True
        assert container.error_type == "other"

    def test_register_error_prompt_too_long_lowercase(self, container):
        class CustomError(Exception):
            pass

        exception = CustomError("prompt is too long: 189294 tokens > 180000 maximum")
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "prompt_too_long"

    def test_register_error_prompt_too_long_capitalized(self, container):
        class CustomError(Exception):
            pass

        exception = CustomError("Prompt is too long")
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "prompt_too_long"

    def test_register_error_status_code_400(self, container):
        class BadRequestError(Exception):
            def __init__(self):
                self.status_code = 400

        exception = BadRequestError()
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "http_400"

    def test_register_error_status_code_403(self, container):
        class PermissionError(Exception):
            def __init__(self):
                self.status_code = 403

        exception = PermissionError()
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "permission_error"

    def test_register_error_code_attribute_403(self, container):
        """Test that code attribute is checked (used by LiteLLM)"""

        class LiteLLMError(Exception):
            def __init__(self):
                self.code = 403

        exception = LiteLLMError()
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "permission_error"

    def test_register_error_status_code_unknown(self, container):
        class UnknownError(Exception):
            def __init__(self):
                self.status_code = 418  # I'm a teapot

        exception = UnknownError()
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "other"

    def test_register_error_no_status_code(self, container):
        class GenericError(Exception):
            pass

        exception = GenericError("Some error")
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "other"

    def test_register_error_prompt_too_long_takes_precedence(self, container):
        """Test that prompt_too_long check takes precedence over status_code."""

        class BadRequestError(Exception):
            def __init__(self):
                self.status_code = 400

        exception = BadRequestError()
        exception.args = ("prompt is too long: 189294 tokens > 180000 maximum",)
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "prompt_too_long"

    def test_register_error_overloaded_message(self, container):
        """Test that 'Overloaded' in message is caught."""

        class LiteLLMError(Exception):
            pass

        exception = LiteLLMError("Overloaded")
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "overloaded"

    def test_register_error_status_code_503(self, container):
        class ServiceUnavailableError(Exception):
            def __init__(self):
                self.status_code = 503

        exception = ServiceUnavailableError()
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "service_unavailable"

    def test_register_error_overloaded_message_takes_precedence(self, container):
        """Test that overloaded message check takes precedence over status_code."""

        class LiteLLMError(Exception):
            def __init__(self):
                self.status_code = 400

        exception = LiteLLMError()
        exception.args = ("Overloaded",)
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "overloaded"

    @pytest.mark.parametrize(
        "exception",
        [
            httpx.ReadError("Connection reset by peer"),
            httpx.ConnectError("Connection refused"),
            httpx.RemoteProtocolError(
                "peer closed connection without sending complete message body"
            ),
            httpx2.ReadError("Connection reset by peer"),
            httpx2.ConnectError("Connection refused"),
            httpx2.RemoteProtocolError(
                "peer closed connection without sending complete message body"
            ),
        ],
    )
    def test_register_error_httpx_connection_errors(self, container, exception):
        """Test that httpx connection errors are classified as connection_error."""
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == "connection_error"

    @pytest.mark.parametrize(
        ("exception", "expected_error_type"),
        [
            # status_code=408, which would otherwise fall through to "other"
            (
                litellm.Timeout(message="...", model="m", llm_provider="vertex_ai"),
                "timeout",
            ),
            (anthropic.APITimeoutError(request=_ANTHROPIC_TIMEOUT_REQUEST), "timeout"),
            (openai.APITimeoutError(request=_TIMEOUT_REQUEST), "timeout"),
            (httpx.ReadTimeout("", request=_TIMEOUT_REQUEST), "timeout"),
            (_wrapped_read_timeout(), "timeout"),
            # A dropped connection is not a timeout.
            (httpx.ReadError("", request=_TIMEOUT_REQUEST), "connection_error"),
        ],
        ids=[
            "litellm_timeout",
            "anthropic_api_timeout",
            "openai_api_timeout",
            "httpx_read_timeout",
            "wrapped_read_timeout",
            "httpx_read_error",
        ],
    )
    def test_register_error_timeout(self, container, exception, expected_error_type):
        container.register_error(exception)
        assert container.error is True
        assert container.error_type == expected_error_type
