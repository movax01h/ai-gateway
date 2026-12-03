# pylint: disable=too-many-public-methods
import time
import unittest
from typing import Any, cast
from unittest.mock import MagicMock, patch

from prometheus_client import CollectorRegistry

from ai_gateway.code_suggestions import LanguageServerVersion
from duo_workflow_service.audit_events.collector import MAX_BUFFER_BYTES
from duo_workflow_service.tracking.duo_workflow_metrics import (
    AUDIT_EVENTS_PAYLOAD_BYTES_BUCKETS,
    DuoWorkflowMetrics,
    SessionTypeEnum,
)


class TestDuoWorkflowMetrics(unittest.TestCase):
    def setUp(self):
        self.mock_registry = MagicMock()
        self.metrics = DuoWorkflowMetrics(registry=self.mock_registry)

        self._setup_metric_mocks()

    def _setup_metric_mocks(self):
        """Set up properly typed mocks for all histograms."""
        for metric_name in [
            "workflow_duration",
            "tool_call_duration",
            "compute_duration",
            "gitlab_response_duration",
            "network_latency",
            "checkpoint_counter",
            "agent_platform_session_start_counter",
            "agent_platform_session_success_counter",
            "agent_platform_session_failure_counter",
            "agent_platform_session_abort_counter",
            "agent_platform_tool_failure_counter",
            "agent_platform_image_fallback_counter",
            "agent_platform_receive_start_counter",
            "agent_platform_response_schema_output_counter",
            "agent_platform_flow_route_decision_counter",
            "chat_tool_call_budget_exhausted_counter",
            "compaction_execution_counter",
            "compaction_llm_duration",
            "audit_events_captured_counter",
            "audit_events_sent_counter",
            "audit_events_dropped_counter",
            "audit_events_truncated_counter",
            "audit_events_batch_size",
            "audit_events_payload_bytes",
            "audit_events_auto_flush_skipped_counter",
            "tool_governance_counter",
        ]:
            mock_histogram = MagicMock()
            setattr(self.metrics, metric_name, mock_histogram)
            mock_histogram.labels = cast(Any, MagicMock())

    def test_timer_callback_with_zero(self):
        mock_callback = MagicMock()
        timer = self.metrics._timer(mock_callback)
        timer.start_time = None
        timer.__exit__(None, None, None)
        mock_callback.assert_called_once_with(0.0)

    def test_timer_without_start(self):
        mock_callback = MagicMock()
        timer = self.metrics._timer(mock_callback)
        timer.start_time = None
        timer.__exit__(None, None, None)
        mock_callback.assert_called_once_with(0.0)

    def test_timer_measures_duration(self):
        mock_callback = MagicMock()
        timer = self.metrics._timer(mock_callback)

        with timer:
            time.sleep(0.01)

        self.assertEqual(mock_callback.call_count, 1)
        args, _ = mock_callback.call_args
        self.assertGreater(args[0], 0)

    def test_time_tool_call(self):
        observe_mock = MagicMock()
        labels_result_mock = MagicMock()
        labels_result_mock.observe = observe_mock

        cast(
            MagicMock, self.metrics.tool_call_duration.labels
        ).return_value = labels_result_mock

        with self.metrics.time_tool_call(tool_name="test_tool", flow_type="test_flow"):
            pass

        cast(MagicMock, self.metrics.tool_call_duration.labels).assert_called_once_with(
            tool_name="test_tool",
            flow_type="test_flow",
            lsp_version="unknown",
            gitlab_version="unknown",
            client_type="unknown",
            gitlab_realm="unknown",
            is_gitlab_team_member="unknown",
        )
        observe_mock.assert_called_once()

    def test_time_compute(self):
        observe_mock = MagicMock()
        labels_result_mock = MagicMock()
        labels_result_mock.observe = observe_mock

        cast(
            MagicMock, self.metrics.compute_duration.labels
        ).return_value = labels_result_mock

        with self.metrics.time_compute(operation_type="test_operation"):
            pass

        cast(MagicMock, self.metrics.compute_duration.labels).assert_called_once_with(
            operation_type="test_operation"
        )
        observe_mock.assert_called_once()

    def test_time_gitlab_response(self):
        observe_mock = MagicMock()
        labels_result_mock = MagicMock()
        labels_result_mock.observe = observe_mock

        cast(
            MagicMock, self.metrics.gitlab_response_duration.labels
        ).return_value = labels_result_mock

        with self.metrics.time_gitlab_response(endpoint="test_endpoint", method="GET"):
            pass

        cast(
            MagicMock, self.metrics.gitlab_response_duration.labels
        ).assert_called_once_with(endpoint="test_endpoint", method="GET")
        observe_mock.assert_called_once()

    def test_time_network_latency(self):
        observe_mock = MagicMock()
        labels_result_mock = MagicMock()
        labels_result_mock.observe = observe_mock

        cast(
            MagicMock, self.metrics.network_latency.labels
        ).return_value = labels_result_mock

        with self.metrics.time_network_latency(source="service", destination="gitlab"):
            pass

        cast(MagicMock, self.metrics.network_latency.labels).assert_called_once_with(
            source="service", destination="gitlab"
        )
        observe_mock.assert_called_once()

    def test_time_workflow(self):
        observe_mock = MagicMock()
        labels_result_mock = MagicMock()
        labels_result_mock.observe = observe_mock

        cast(
            MagicMock, self.metrics.workflow_duration.labels
        ).return_value = labels_result_mock

        with self.metrics.time_workflow(workflow_type="test_workflow"):
            pass

        cast(MagicMock, self.metrics.workflow_duration.labels).assert_called_once_with(
            workflow_type="test_workflow"
        )
        observe_mock.assert_called_once()

    def _assert_counter_called(
        self,
        counter_name: str,
        method_name: str,
        expected_labels: dict,
        *args,
        **kwargs,
    ):
        """Asserts counter is called with labels."""
        counter = getattr(self.metrics, counter_name)
        method = getattr(self.metrics, method_name)

        labels_result_mock = MagicMock()
        cast(MagicMock, counter.labels).return_value = labels_result_mock

        method(*args, **kwargs)

        cast(MagicMock, counter.labels).assert_called_once_with(**expected_labels)

    def test_checkpoint_counter(self):
        self._assert_counter_called(
            "checkpoint_counter",
            "count_checkpoints",
            {
                "endpoint": "test_endpoint",
                "status_code": "test_status",
                "method": "POST",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            endpoint="test_endpoint",
            status_code="test_status",
            method="POST",
        )

    def test_agent_platform_session_start_counter(self):
        self._assert_counter_called(
            "agent_platform_session_start_counter",
            "count_agent_platform_session_start",
            {
                "flow_type": "test_flow_type",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
        )

    def test_agent_platform_session_success_counter(self):
        self._assert_counter_called(
            "agent_platform_session_success_counter",
            "count_agent_platform_session_success",
            {
                "flow_type": "test_flow_type",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
        )

    @patch("duo_workflow_service.tracking.duo_workflow_metrics.session_type_context")
    def test_agent_platform_session_failure_counter(self, mock_session_context):
        mock_session_context.get.return_value = SessionTypeEnum.START.value
        self._assert_counter_called(
            "agent_platform_session_failure_counter",
            "count_agent_platform_session_failure",
            {
                "flow_type": "test_flow_type",
                "failure_reason": "model_error",
                "session_type": "start",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
            failure_reason="model_error",
        )

    @patch("duo_workflow_service.tracking.duo_workflow_metrics.session_type_context")
    def test_agent_platform_session_abort_counter(self, mock_session_context):
        mock_session_context.get.return_value = SessionTypeEnum.START.value
        self._assert_counter_called(
            "agent_platform_session_abort_counter",
            "count_agent_platform_session_abort",
            {
                "flow_type": "test_flow_type",
                "session_type": "start",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
        )

    def test_agent_platform_tool_failure_counter(self):
        self._assert_counter_called(
            "agent_platform_tool_failure_counter",
            "count_agent_platform_tool_failure",
            {
                "flow_type": "test_flow_type",
                "tool_name": "test_tool",
                "failure_reason": "test_error",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
            tool_name="test_tool",
            failure_reason="test_error",
        )

    def test_agent_platform_image_fallback_counter(self):
        """The model name is passed through, like ``model_name`` in the model-request metrics."""
        self._assert_counter_called(
            "agent_platform_image_fallback_counter",
            "count_image_fallback",
            {
                "flow_type": "software_development",
                "kind": "unclassified",
                "model_name": "m" * 80,
                "model_vendor": "custom_openai",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="software_development",
            kind="unclassified",
            model_name="m" * 80,
            model_vendor="custom_openai",
        )

    @patch("lib.context.request_metadata.language_server_version")
    def test_agent_platform_tool_failure_counter_with_lsp_version(
        self, mock_language_server_version
    ):
        mock_language_server_version.get.return_value = (
            LanguageServerVersion.from_string("8.22.0")
        )
        self._assert_counter_called(
            "agent_platform_tool_failure_counter",
            "count_agent_platform_tool_failure",
            {
                "flow_type": "test_flow_type",
                "tool_name": "test_tool",
                "failure_reason": "test_error",
                "lsp_version": "8.22.0",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
            tool_name="test_tool",
            failure_reason="test_error",
        )

    @patch("lib.context.request_metadata.gitlab_version")
    def test_agent_platform_tool_failure_counter_with_gitlab_version(
        self, mock_gitlab_version
    ):
        mock_gitlab_version.get.return_value = "18.3.0"

        self._assert_counter_called(
            "agent_platform_tool_failure_counter",
            "count_agent_platform_tool_failure",
            {
                "flow_type": "test_flow_type",
                "tool_name": "test_tool",
                "failure_reason": "test_error",
                "lsp_version": "unknown",
                "gitlab_version": "18.3.0",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
            tool_name="test_tool",
            failure_reason="test_error",
        )

    @patch("lib.context.request_metadata.client_type")
    def test_agent_platform_tool_failure_counter_with_client_type(
        self, mock_client_type
    ):
        mock_client_type.get.return_value = "node-grpc"
        self._assert_counter_called(
            "agent_platform_tool_failure_counter",
            "count_agent_platform_tool_failure",
            {
                "flow_type": "test_flow_type",
                "tool_name": "test_tool",
                "failure_reason": "test_error",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "node-grpc",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
            tool_name="test_tool",
            failure_reason="test_error",
        )

    @patch("lib.context.request_metadata.gitlab_realm")
    def test_agent_platform_tool_failure_counter_with_gitlab_realm(
        self, mock_gitlab_realm
    ):
        mock_gitlab_realm.get.return_value = "saas"

        self._assert_counter_called(
            "agent_platform_tool_failure_counter",
            "count_agent_platform_tool_failure",
            {
                "flow_type": "test_flow_type",
                "tool_name": "test_tool",
                "failure_reason": "test_error",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "saas",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
            tool_name="test_tool",
            failure_reason="test_error",
        )

    def test_agent_platform_receive_start_counter(self):
        self._assert_counter_called(
            "agent_platform_receive_start_counter",
            "count_agent_platform_receive_start_counter",
            {
                "flow_type": "test_flow_type",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="test_flow_type",
        )

    def test_flow_route_decision_counter(self):
        self._assert_counter_called(
            "agent_platform_flow_route_decision_counter",
            "count_flow_route_decision",
            {
                "flow_type": "fix_pipeline",
                "component_name": "decide_approach",
                "route_value": "create_fix",
                "is_default_route": "false",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="fix_pipeline",
            component_name="decide_approach",
            route_value="create_fix",
        )

    def test_chat_tool_call_budget_exhausted_counter(self):
        self._assert_counter_called(
            "chat_tool_call_budget_exhausted_counter",
            "count_chat_tool_call_budget_exhausted",
            {
                "flow_type": "chat",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="chat",
        )

    def test_count_response_schema_output(self):
        self._assert_counter_called(
            "agent_platform_response_schema_output_counter",
            "count_response_schema_output",
            {
                "flow_type": "fix_pipeline",
                "component_name": "fix_pipeline_decide_approach",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="fix_pipeline",
            component_name="fix_pipeline_decide_approach",
        )

    def test_count_compaction_execution(self):
        self._assert_counter_called(
            "compaction_execution_counter",
            "count_compaction_execution",
            {
                "flow_type": "developer",
                "agent_name": "planner",
                "status": "success",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="developer",
            agent_name="planner",
            status="success",
        )

    def test_time_compaction_llm(self):
        observe_mock = MagicMock()
        labels_result_mock = MagicMock()
        labels_result_mock.observe = observe_mock

        cast(
            MagicMock, self.metrics.compaction_llm_duration.labels
        ).return_value = labels_result_mock

        with self.metrics.time_compaction_llm(
            flow_type="developer", agent_name="planner"
        ):
            pass

        cast(
            MagicMock, self.metrics.compaction_llm_duration.labels
        ).assert_called_once_with(
            flow_type="developer",
            agent_name="planner",
            lsp_version="unknown",
            gitlab_version="unknown",
            client_type="unknown",
            gitlab_realm="unknown",
            is_gitlab_team_member="unknown",
        )
        observe_mock.assert_called_once()
        args, _ = observe_mock.call_args
        self.assertGreaterEqual(args[0], 0)

    def test_count_tool_governance_event(self):
        self._assert_counter_called(
            "tool_governance_counter",
            "count_tool_governance_event",
            {
                "flow_type": "chat",
                "event": "block_denied_duo_workflow_tool",
                "outcome": "none",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
            flow_type="chat",
            event="block_denied_duo_workflow_tool",
            outcome="none",
        )

    def test_count_tool_governance_event_against_a_real_registry(self):
        """Exercises prometheus_client itself, not a mock.

        The counter is incremented inside a best-effort `try`, so a label mismatch would be
        swallowed and the metric would simply never appear. Only a real registry catches that.
        """
        registry = CollectorRegistry()
        metrics = DuoWorkflowMetrics(registry=registry)

        metrics.count_tool_governance_event(
            flow_type="chat", event="block_denied_duo_workflow_tool"
        )

        value = registry.get_sample_value(
            "duo_workflow_tool_governance_total",
            {
                "flow_type": "chat",
                "event": "block_denied_duo_workflow_tool",
                "outcome": "none",
                "lsp_version": "unknown",
                "gitlab_version": "unknown",
                "client_type": "unknown",
                "gitlab_realm": "unknown",
                "is_gitlab_team_member": "unknown",
            },
        )
        self.assertEqual(value, 1.0)

    def test_observe_tool_approval_classifier_against_a_real_registry(self):
        """Exercises prometheus_client itself, not a mock.

        The histogram is observed inside a best-effort `try`, so a label mismatch would be
        swallowed and the metric would simply never appear. Only a real registry catches that.
        """
        registry = CollectorRegistry()
        metrics = DuoWorkflowMetrics(registry=registry)

        metrics.observe_tool_approval_classifier(
            flow_type="developer", backend="llm", outcome="deny", seconds=1.5
        )

        labels = {
            "flow_type": "developer",
            "backend": "llm",
            "outcome": "deny",
            "lsp_version": "unknown",
            "gitlab_version": "unknown",
            "client_type": "unknown",
            "gitlab_realm": "unknown",
            "is_gitlab_team_member": "unknown",
        }
        self.assertEqual(
            registry.get_sample_value(
                "duo_workflow_tool_approval_classifier_seconds_count", labels
            ),
            1.0,
        )
        self.assertEqual(
            registry.get_sample_value(
                "duo_workflow_tool_approval_classifier_seconds_sum", labels
            ),
            1.5,
        )

    def test_count_audit_events_captured(self):
        self._assert_counter_called(
            "audit_events_captured_counter",
            "count_audit_events_captured",
            {"event_type": "ai_tool_invoked"},
            event_type="ai_tool_invoked",
        )

    def test_count_audit_events_sent_per_event(self):
        for result, amount in [
            ("success", 5),
            ("http_error", 3),
            ("exception", 2),
        ]:
            with self.subTest(result=result):
                labels_mock = cast(
                    MagicMock, self.metrics.audit_events_sent_counter.labels
                )
                labels_mock.reset_mock()
                labels_result_mock = MagicMock()
                labels_mock.return_value = labels_result_mock

                self.metrics.count_audit_events_sent(result=result, amount=amount)

                labels_mock.assert_called_once_with(result=result)
                labels_result_mock.inc.assert_called_once_with(amount)

    def test_count_audit_events_dropped_per_event(self):
        # Batch-level reasons leave event_type/field at their defaults; event_too_large
        # carries the identified event's type and oversized field.
        for reason, kwargs, expected_labels, amount in [
            ("retries_exhausted", {}, {"event_type": "unknown", "field": "none"}, 4),
            ("version_unsupported", {}, {"event_type": "unknown", "field": "none"}, 7),
            ("http_error", {}, {"event_type": "unknown", "field": "none"}, 2),
            (
                "event_too_large",
                {"event_type": "ai_llm_input_sent", "field": "prompt_content"},
                {"event_type": "ai_llm_input_sent", "field": "prompt_content"},
                1,
            ),
        ]:
            with self.subTest(reason=reason):
                labels_mock = cast(
                    MagicMock, self.metrics.audit_events_dropped_counter.labels
                )
                labels_mock.reset_mock()
                labels_result_mock = MagicMock()
                labels_mock.return_value = labels_result_mock

                self.metrics.count_audit_events_dropped(
                    reason=reason, amount=amount, **kwargs
                )

                labels_mock.assert_called_once_with(reason=reason, **expected_labels)
                labels_result_mock.inc.assert_called_once_with(amount)

    def test_count_audit_events_auto_flush_skipped(self):
        inc_mock = MagicMock()
        cast(
            MagicMock, self.metrics.audit_events_auto_flush_skipped_counter
        ).inc = inc_mock

        self.metrics.count_audit_events_auto_flush_skipped()

        inc_mock.assert_called_once_with()

    def test_observe_audit_events_batch_size(self):
        observe_mock = MagicMock()
        cast(MagicMock, self.metrics.audit_events_batch_size).observe = observe_mock

        self.metrics.observe_audit_events_batch_size(42)

        observe_mock.assert_called_once_with(42)

    def test_observe_audit_events_payload_bytes(self):
        observe_mock = MagicMock()
        cast(MagicMock, self.metrics.audit_events_payload_bytes).observe = observe_mock

        self.metrics.observe_audit_events_payload_bytes(1024)

        observe_mock.assert_called_once_with(1024)

    def test_count_audit_events_truncated(self):
        labels_mock = cast(
            MagicMock, self.metrics.audit_events_truncated_counter.labels
        )

        self.metrics.count_audit_events_truncated(
            event_type="ai_llm_input_sent", field="prompt_content"
        )

        labels_mock.assert_called_once_with(
            event_type="ai_llm_input_sent", field="prompt_content"
        )
        labels_mock.return_value.inc.assert_called_once_with()

    def test_payload_bytes_buckets_reach_the_batch_cap(self):
        # The top bucket can fill; the next doubling would duplicate +Inf.
        top = AUDIT_EVENTS_PAYLOAD_BYTES_BUCKETS[-1]
        assert top < MAX_BUFFER_BYTES < 2 * AUDIT_EVENTS_PAYLOAD_BYTES_BUCKETS[-2]

    def test_count_oversized_outgoing_action(self):
        self.metrics.duo_workflow_oversized_outgoing_action_total = MagicMock()

        self.metrics.count_oversized_outgoing_action(action_class="runCommand")

        self.metrics.duo_workflow_oversized_outgoing_action_total.labels.assert_called_once_with(
            action_class="runCommand"
        )
        self.metrics.duo_workflow_oversized_outgoing_action_total.labels.return_value.inc.assert_called_once()


if __name__ == "__main__":
    unittest.main()
