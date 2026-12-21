# pylint: disable=file-naming-for-tests
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool

from ai_gateway.models.v2.web_search_support import WEB_SEARCH_MAX_PER_REQUEST
from duo_workflow_service.agent_platform.v1.components.agent.ui_log import (
    UILogEventsAgent,
    UILogWriterAgentTools,
    agent_tools_ui_log_writer_class,
    log_server_tool_turn,
)
from duo_workflow_service.entities import MessageTypeEnum, ToolInfo, ToolStatus
from duo_workflow_service.entities.server_tool_blocks import (
    BLOCKED_WEBSITE_MESSAGE,
    SEARCH_LIMIT_REACHED_CARD_TEXT,
)
from duo_workflow_service.tools.duo_base_tool import DuoBaseTool


class TestUILogWriterAgentTools:
    @pytest.fixture(name="mock_callback")
    def mock_callback_fixture(self):
        """Fixture for a mock callback."""
        return Mock()

    @pytest.fixture(name="ui_log_writer")
    def ui_log_writer_fixture(self, mock_callback):
        """Fixture for a UILogWriterAgentTools instance."""
        return UILogWriterAgentTools(mock_callback)

    @pytest.fixture(name="mock_tool")
    def mock_tool_fixture(self):
        """Fixture for a mock BaseTool instance."""
        mock = Mock(spec=BaseTool)
        mock.name = "test_tool"
        return mock

    def test_events_type_property(self, ui_log_writer):
        """Test that events_type returns the correct type."""
        assert ui_log_writer.events_type == UILogEventsAgent

    def test_log_success(self, ui_log_writer, mock_tool, mock_callback):
        """Test the success method with a simple tool."""
        tool_call_args = {"param1": "value1", "param2": "value2"}

        ui_log_writer.success(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
        )

        args = mock_callback.call_args[0][0]
        assert args.event == UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS
        assert "Using test_tool: param1=value1, param2=value2" in args.record["content"]
        assert args.record["message_sub_type"] == mock_tool.name
        assert args.record["message_type"] == MessageTypeEnum.TOOL
        assert args.record["status"] == ToolStatus.SUCCESS
        assert args.record["tool_info"] == ToolInfo(
            name=mock_tool.name, args=tool_call_args
        )

    def test_log_success_with_tool_response(
        self, ui_log_writer, mock_tool, mock_callback
    ):
        """Test the success method includes tool_response in ToolInfo."""
        tool_call_args = {"param1": "value1"}
        tool_response = "Tool execution result"

        ui_log_writer.success(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
            tool_response=tool_response,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["tool_info"] == ToolInfo(
            name=mock_tool.name, args=tool_call_args, tool_response=tool_response
        )

    def test_log_success_adds_display_sources(self, ui_log_writer, mock_callback):
        links = [{"title": "GitLab Docs", "url": "https://docs.gitlab.com/"}]
        tool = Mock(spec=DuoBaseTool)
        tool.name = "web_search"
        tool.display_sources.return_value = links

        ui_log_writer.success(
            tool=tool,
            tool_call_args={"query": "gitlab"},
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
            message="Searched the web for: gitlab",
            tool_response="search output",
        )

        args = mock_callback.call_args[0][0]
        assert args.record["tool_info"]["sources"] == links
        tool.display_sources.assert_called_once_with("search output")

    def test_log_success_omits_empty_display_sources(
        self, ui_log_writer, mock_callback
    ):
        tool = Mock(spec=DuoBaseTool)
        tool.name = "web_search"
        tool.display_sources.return_value = []

        ui_log_writer.success(
            tool=tool,
            tool_call_args={"query": "gitlab"},
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
            message="Searched the web for: gitlab",
            tool_response="search output",
        )

        args = mock_callback.call_args[0][0]
        assert "sources" not in args.record["tool_info"]

    def test_log_success_with_message(self, ui_log_writer, mock_tool, mock_callback):
        """Test the success method with a custom message."""
        custom_message = "Custom success message"
        tool_call_args = {"param1": "value1", "param2": "value2"}

        ui_log_writer.success(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
            message=custom_message,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["content"] == custom_message

    def test_log_error(self, ui_log_writer, mock_tool, mock_callback):
        """Test the error method."""
        tool_call_args = {"param1": "value1", "param2": "value2"}

        ui_log_writer.error(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
        )

        args = mock_callback.call_args[0][0]
        assert args.event == UILogEventsAgent.ON_TOOL_EXECUTION_FAILED
        assert "An error occurred when executing the tool:" in args.record["content"]
        assert args.record["message_sub_type"] == mock_tool.name
        assert args.record["message_type"] == MessageTypeEnum.TOOL
        assert args.record["status"] == ToolStatus.FAILURE

    def test_log_error_with_message(self, ui_log_writer, mock_tool, mock_callback):
        """Test the error method with a custom message."""
        custom_message = "Custom error message"
        tool_call_args = {"param1": "value1", "param2": "value2"}

        ui_log_writer.error(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            message=custom_message,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["content"] == custom_message

    @pytest.mark.parametrize(
        "method_name,event",
        [
            ("success", UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS),
            ("error", UILogEventsAgent.ON_TOOL_EXECUTION_FAILED),
        ],
    )
    def test_log_message_id_uses_supplied_value(
        self, ui_log_writer, mock_tool, mock_callback, method_name, event
    ):
        getattr(ui_log_writer, method_name)(
            tool=mock_tool,
            tool_call_args={"param1": "value1"},
            event=event,
            message_id="toolu_01ABC",
        )

        args = mock_callback.call_args[0][0]
        assert args.record["message_id"] == "toolu_01ABC"

    @pytest.mark.parametrize(
        "method_name,event",
        [
            ("success", UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS),
            ("error", UILogEventsAgent.ON_TOOL_EXECUTION_FAILED),
        ],
    )
    def test_log_message_id_defaults_to_uuid_when_absent(
        self, ui_log_writer, mock_tool, mock_callback, method_name, event
    ):
        getattr(ui_log_writer, method_name)(
            tool=mock_tool,
            tool_call_args={"param1": "value1"},
            event=event,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["message_id"].startswith("tool-")

    def test_log_success_component_name_from_constructor(
        self, mock_callback, mock_tool
    ):
        """Test that component_name set at construction is embedded in success log entries."""
        writer = UILogWriterAgentTools(mock_callback, component_name="developer")
        tool_call_args = {"param": "value"}

        writer.success(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
            subsession_id="2",
        )

        args = mock_callback.call_args[0][0]
        assert args.record["component_name"] == "developer"
        assert args.record["subsession_id"] == "2"

    def test_log_success_component_name_defaults_to_none(
        self, ui_log_writer, mock_tool, mock_callback
    ):
        """Test that component_name defaults to None when not provided at construction."""
        tool_call_args = {"param": "value"}

        ui_log_writer.success(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["component_name"] is None
        assert args.record["subsession_id"] is None

    def test_log_error_component_name_from_constructor(self, mock_callback, mock_tool):
        """Test that component_name set at construction is embedded in error log entries."""
        writer = UILogWriterAgentTools(mock_callback, component_name="researcher")
        tool_call_args = {"param": "value"}

        writer.error(
            tool=mock_tool,
            tool_call_args=tool_call_args,
            event=UILogEventsAgent.ON_TOOL_EXECUTION_FAILED,
            subsession_id="1",
        )

        args = mock_callback.call_args[0][0]
        assert args.record["component_name"] == "researcher"
        assert args.record["subsession_id"] == "1"

    def test_log_reasoning(self, mock_callback):
        """Test the warning method emits an AGENT reasoning entry."""
        writer = UILogWriterAgentTools(mock_callback, component_name="developer")
        reasoning_text = (
            "Now let me look at the existing schema to understand the structure:"
        )

        writer.warning(
            reasoning_text,
            event=UILogEventsAgent.ON_AGENT_REASONING,
            subsession_id="42",
        )

        args = mock_callback.call_args[0][0]
        assert args.event == UILogEventsAgent.ON_AGENT_REASONING
        assert args.record["content"] == reasoning_text
        assert args.record["message_type"] == MessageTypeEnum.AGENT
        assert args.record["status"] == ToolStatus.SUCCESS
        assert args.record["tool_info"] is None
        assert args.record["message_sub_type"] == "reasoning"
        assert args.record["component_name"] == "developer"
        assert args.record["subsession_id"] == "42"

    def test_log_reasoning_without_component_name(self, mock_callback):
        """Test that reasoning log works without component_name."""
        writer = UILogWriterAgentTools(mock_callback)
        writer.warning(
            "Some reasoning",
            event=UILogEventsAgent.ON_AGENT_REASONING,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["component_name"] is None
        assert args.record["subsession_id"] is None

    def test_log_reasoning_message_id_uses_supplied_value(self, mock_callback):
        """Test that the reasoning entry reuses the originating AIMessage id.

        This lets the client correlate/replace the streamed reasoning entry (keyed by the same id) instead of creating a
        duplicate entry.
        """
        writer = UILogWriterAgentTools(mock_callback)
        writer.warning(
            "Some reasoning",
            event=UILogEventsAgent.ON_AGENT_REASONING,
            message_id="lc_run--019f65e8-b75a-7141-ae41-de3b46fae734",
        )

        args = mock_callback.call_args[0][0]
        assert (
            args.record["message_id"] == "lc_run--019f65e8-b75a-7141-ae41-de3b46fae734"
        )

    def test_log_reasoning_message_id_defaults_to_uuid_when_absent(self, mock_callback):
        """Test that a random id is generated when no message_id is supplied."""
        writer = UILogWriterAgentTools(mock_callback)
        writer.warning(
            "Some reasoning",
            event=UILogEventsAgent.ON_AGENT_REASONING,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["message_id"].startswith("agent-")

    def test_agent_tools_ui_log_writer_class_factory(self, mock_callback, mock_tool):
        """Test that agent_tools_ui_log_writer_class returns a factory that creates UILogWriterAgentTools."""
        factory_fn = agent_tools_ui_log_writer_class(component_name="my_agent")
        writer = factory_fn(mock_callback)

        assert isinstance(writer, UILogWriterAgentTools)

        writer.success(
            tool=mock_tool,
            tool_call_args={},
            event=UILogEventsAgent.ON_TOOL_EXECUTION_SUCCESS,
        )

        args = mock_callback.call_args[0][0]
        assert args.record["component_name"] == "my_agent"


class TestLogServerToolTurn:
    @pytest.mark.parametrize(
        ("denied_domains", "expected_response", "expected_texts"),
        [
            pytest.param(
                ["example.com"],
                BLOCKED_WEBSITE_MESSAGE,
                [
                    (
                        "GitLab Duo couldn't open pages on docs.example.com. "
                        "Your organization's settings block it for web search.",
                        "msg_1:blocked",
                    )
                ],
                id="on_denylist",
            ),
            pytest.param([], "url_not_allowed", [], id="not_on_denylist"),
        ],
    )
    def test_blocked_fetch_card_names_the_block(
        self, deny_web_search, denied_domains, expected_response, expected_texts
    ):
        deny_web_search(denied_domains)
        ui_history = Mock()
        message = AIMessage(
            id="msg_1",
            content=[
                {
                    "type": "server_tool_use",
                    "id": "srvtu_1",
                    "name": "web_fetch",
                    "input": {"url": "https://docs.example.com/page"},
                },
                {
                    "type": "web_fetch_tool_result",
                    "tool_use_id": "srvtu_1",
                    "content": {
                        "type": "web_fetch_tool_result_error",
                        "error_code": "url_not_allowed",
                    },
                },
            ],
        )

        log_text = Mock()

        assert log_server_tool_turn(
            ui_history,
            message,
            log_text=log_text,
            component_name=None,
        )

        card = ui_history.add.call_args.args[0]
        assert card["status"] == ToolStatus.FAILURE
        assert card["tool_info"]["tool_response"] == expected_response
        assert [call.args for call in log_text.call_args_list] == expected_texts

    def test_search_past_the_limit_gets_the_skipped_card(self):
        call = {"type": "web_search_call", "action": {"type": "search", "query": "q"}}
        content = [
            *(
                {**call, "id": f"ws_{index}", "status": "completed"}
                for index in range(WEB_SEARCH_MAX_PER_REQUEST)
            ),
            {**call, "id": "ws_over", "status": "searching"},
        ]
        ui_history = Mock()
        message = AIMessage(id="msg_1", content=content)

        assert log_server_tool_turn(
            ui_history, message, log_text=Mock(), component_name=None
        )

        card = ui_history.add.call_args.args[0]
        assert card["status"] == ToolStatus.FAILURE
        assert card["tool_info"]["tool_response"] == SEARCH_LIMIT_REACHED_CARD_TEXT

    def test_search_beside_a_client_tool_gets_a_cancelled_card(self):
        """Anthropic does not run such a search, so the message holds no result: the card is cancelled."""
        ui_history = Mock()
        log_text = Mock()
        message = AIMessage(
            id="msg_1",
            content=[
                {"type": "text", "text": "Checking."},
                {
                    "type": "server_tool_use",
                    "id": "srvtu_1",
                    "name": "web_search",
                    "input": {"query": "gitlab duo"},
                },
                {"type": "tool_use", "id": "toolu_1", "name": "get_issue", "input": {}},
            ],
        )

        assert log_server_tool_turn(
            ui_history, message, log_text=log_text, component_name="agent"
        )

        (call,) = ui_history.add.call_args_list
        assert call.args[0]["message_id"] == "srvtu_1"
        assert call.args[0]["status"] == ToolStatus.CANCELLED
        assert [call.args for call in log_text.call_args_list] == [
            ("Checking.", "msg_1")
        ]
