import ast
from pathlib import Path
from typing import Dict, List, Optional
from unittest.mock import AsyncMock, Mock, patch

import pytest
import yaml
from langchain.tools import BaseTool
from langchain_core.messages import ToolCall
from langchain_core.tools import ToolException
from pydantic import BaseModel, Field, model_validator
from structlog.testing import capture_logs

from duo_workflow_service.entities.state import ApprovalSource
from duo_workflow_service.policies.tool_call_policy import ALLOW, ASK
from duo_workflow_service.tools import (
    MalformedToolCallError,
    Toolset,
    ToolType,
    UnknownToolError,
)
from duo_workflow_service.tools.bl_prioritize_and_cap import BlPrioritizeAndCap
from duo_workflow_service.tools.filesystem import WriteFile, WriteFileInput
from duo_workflow_service.tools.job import GetLogsFromJob
from duo_workflow_service.tools.merge_request import CreateMergeRequest
from duo_workflow_service.tools.merge_request_notes import CreateMergeRequestNote
from duo_workflow_service.tools.pipeline import GetPipelineFailingJobs
from duo_workflow_service.tools.repository_files import GetRepositoryFile
from duo_workflow_service.tools.search import BlobSearch
from duo_workflow_service.tools.toolset import (
    WORKFLOW_PROJECT_ID_OPTION,
    OnApprovalNeeded,
    _field_expects_sequence,
)
from lib.context.approval_sources import (
    approval_sources,
    get_approval_source,
    init_approval_sources,
)


class MockBaseTool(BaseTool):
    name: str = "mock_tool"
    description: str = "A mock tool for testing"

    def _run(self, *args, **kwargs):
        return "Mock tool ran"


class MockPydanticTool(BaseModel):
    tool_title: str = "mock_pydantic_tool"


class MockToolWithParams(BaseTool):
    name: str = "mock_tool_with_params"
    description: str = "A mock tool with parameters for testing"

    class InputSchema(BaseModel):
        param1: str = Field(..., description="First parameter")
        param2: int = Field(..., description="Second parameter")

    def _run(self, param1: str, param2: int, **kwargs):
        return f"Mock tool ran with {param1} and {param2}"


class MockPydanticToolWithParams(BaseModel):
    name: str = Field(..., description="Name parameter")
    age: int = Field(..., description="Age parameter")


@pytest.fixture(name="mock_all_tools")
def mock_all_tools_fixture() -> dict[str, ToolType]:
    """Create a dictionary of mock tools for testing."""
    return {
        "mock_tool": MockBaseTool(),
        "mock_tool_pre_approved": MockBaseTool(name="mock_tool_pre_approved"),
        "mock_pydantic_tool": MockPydanticTool,
        "mock_tool_with_params": MockToolWithParams(),
        "mock_pydantic_tool_with_params": MockPydanticToolWithParams,
    }


@pytest.fixture(name="mock_pre_approved")
def mock_pre_approved_fixture() -> list[str]:
    """Create a list of pre-approved tool names for testing."""
    return ["mock_tool_pre_approved"]


@pytest.fixture(name="toolset")
def toolset_fixture(mock_all_tools, mock_pre_approved) -> Toolset:
    """Create a ToolSet instance for testing."""
    return Toolset(
        pre_approved=mock_pre_approved, all_tools=mock_all_tools, tool_options={}
    )


class TestToolset:
    def test_initialization(self, mock_all_tools, mock_pre_approved):
        """Test that ToolSet initializes correctly."""
        toolset = Toolset(
            pre_approved=mock_pre_approved, all_tools=mock_all_tools, tool_options={}
        )

        assert toolset._all_tools == mock_all_tools
        assert toolset._pre_approved == mock_pre_approved
        assert toolset._tool_options == {}
        assert len(toolset.bindable) == 5
        assert len(toolset._executable_tools) == 3  # Only BaseTool instances
        assert set(toolset._executable_tools.keys()) == {
            "mock_tool",
            "mock_tool_pre_approved",
            "mock_tool_with_params",
        }

    def test_denied_tools_default_empty(self, toolset):
        """Toolsets expose an empty denied set by default."""
        assert toolset.denied_tools == set()

    def test_denied_tools_exposed(self, mock_all_tools, mock_pre_approved):
        """Toolsets expose the governance-denied tool names they were built with."""
        toolset = Toolset(
            pre_approved=mock_pre_approved,
            all_tools=mock_all_tools,
            denied_tools={"denied_tool"},
        )

        assert toolset.denied_tools == {"denied_tool"}

    def test_on_approval_needed_defaults_to_halt(self, toolset):
        """A toolset built without an answer halts, as a session that cannot ask did before."""
        assert toolset.on_approval_needed is OnApprovalNeeded.HALT

    @pytest.mark.parametrize("answer", list(OnApprovalNeeded))
    def test_on_approval_needed_exposed(
        self, mock_all_tools, mock_pre_approved, answer
    ):
        """Toolsets expose the answer for a call that needs approval they were built with."""
        toolset = Toolset(
            pre_approved=mock_pre_approved,
            all_tools=mock_all_tools,
            on_approval_needed=answer,
        )

        assert toolset.on_approval_needed is answer

    def test_tool_options_validation_valid_key(self):
        """Test that valid tool option keys are accepted."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        # 'internal' is a valid parameter on CreateMergeRequestNoteInput
        toolset = Toolset(
            pre_approved=set(),
            all_tools=all_tools,
            tool_options={"create_merge_request_note": {"internal": True}},
        )
        assert toolset._tool_options == {
            "create_merge_request_note": {"internal": True}
        }

    def test_tool_options_validation_invalid_key(self):
        """Test that invalid tool option keys raise ValueError."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        with pytest.raises(ValueError, match="Invalid tool option 'not_a_real_param'"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={"create_merge_request_note": {"not_a_real_param": True}},
            )

    @pytest.mark.parametrize(
        "value",
        [
            "context:project",
            "context:project_id ",
            "context:goal",
            "context:Project_ID",
            "context:a.b",
            "context:project-id",
        ],
    )
    def test_tool_options_validation_rejects_an_unknown_context_value(self, value):
        tool = GetRepositoryFile(metadata={"gitlab_host": "gitlab.com"})
        with pytest.raises(ValueError, match="The only supported context value is"):
            Toolset(
                pre_approved=set(),
                all_tools={tool.name: tool},
                tool_options={tool.name: {"project_id": value}},
            )

    def test_tool_options_validation_accepts_the_workflow_project_id(self):
        tool = GetRepositoryFile(metadata={"gitlab_host": "gitlab.com"})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"project_id": "context:project_id"}},
        )
        assert toolset._tool_options[tool.name] == {"project_id": "context:project_id"}

    @pytest.mark.parametrize(
        "value", ["context: see the scan notes", "context:", "Scan context:project_id"]
    )
    def test_tool_options_keep_other_context_text_literal(self, value):
        tool = CreateMergeRequestNote(metadata={"gitlab_host": "gitlab.com"})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"body": value}},
            project={"id": 6},
        )

        assert toolset.resolve_tool_args(tool.name, {"body": "model text"}) == {
            "body": value
        }

    def test_tool_options_validation_skips_missing_tools(self):
        """Test that tool_options for tools not in the toolset are silently skipped."""
        toolset = Toolset(
            pre_approved=set(),
            all_tools={},
            tool_options={"nonexistent_tool": {"some_option": True}},
        )
        assert toolset._tool_options == {"nonexistent_tool": {"some_option": True}}

    def test_tool_options_validation_rejects_nested_dict(self):
        """Test that nested dict values in tool_options raise ValueError."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        with pytest.raises(ValueError, match="nested structures"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={
                    "create_merge_request_note": {
                        "body": {"nested": {"deeply": "value"}}
                    }
                },
            )

    def test_tool_options_validation_rejects_nested_list(self):
        """Test that nested list values in tool_options raise ValueError."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        with pytest.raises(ValueError, match="nested structures"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={
                    "create_merge_request_note": {"body": [["nested", "list"]]}
                },
            )

    def test_write_file_accepts_allowed_directories_option(self):
        """create_file_with_contents accepts allowed_directories as a valid option.

        This mirrors the flow YAML
        ``- create_file_with_contents: {allowed_directories: [...]}`` after the
        graph builder splits it into tool_options. The field is on WriteFileInput
        (so the toolset accepts it) but marked SkipJsonSchema, so it never ships in
        the model-facing tool definition.
        """
        tool = WriteFile(description="Write file content")
        all_tools = {"create_file_with_contents": tool}
        options = {
            "create_file_with_contents": {"allowed_directories": ["src", "docs"]}
        }

        toolset = Toolset(pre_approved=set(), all_tools=all_tools, tool_options=options)

        assert toolset._tool_options == options

    def test_allowed_directories_absent_from_model_facing_schema(self):
        """The allowlist is a flow-only control: present as a field but hidden from the tool definition the model
        actually receives (via convert_to_openai_tool), so the model cannot see or set it."""
        from langchain_core.utils.function_calling import convert_to_openai_tool

        tool = WriteFile(description="Write file content")
        assert "allowed_directories" in WriteFileInput.model_fields
        model_facing = convert_to_openai_tool(tool)["function"]["parameters"][
            "properties"
        ]
        assert "allowed_directories" not in model_facing
        assert set(model_facing) == {"file_path", "contents"}

    def test_write_file_rejects_non_list_allowed_directories(self):
        """A bare string is rejected at toolset build time, not iterated character by character at runtime."""
        tool = WriteFile(description="Write file content")
        all_tools = {"create_file_with_contents": tool}
        with pytest.raises(ValueError, match="expects a list, but got a string"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={
                    "create_file_with_contents": {"allowed_directories": "src"}
                },
            )

    def test_tool_option_with_wrong_type_is_rejected_at_build(self):
        """An int for an Optional[str] field fails once at Toolset build, naming the tool, option and type."""
        tool = GetRepositoryFile(metadata={"gitlab_host": "gitlab.com"})
        with pytest.raises(ValueError) as exc_info:
            Toolset(
                pre_approved=set(),
                all_tools={tool.name: tool},
                tool_options={tool.name: {"ref": 123}},
            )

        message = str(exc_info.value)
        assert f"Tool option 'ref' for tool '{tool.name}'" in message
        assert "typing.Optional[str]" in message
        assert "123" in message
        assert "Input should be a valid string" in message

    def test_tool_option_with_compatible_value_builds(self):
        tool = CreateMergeRequestNote(metadata={"gitlab_host": "gitlab.com"})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"body": "a note"}},
        )
        assert toolset._tool_options[tool.name] == {"body": "a note"}

    def test_tool_option_runs_the_schema_field_validators(self):
        """A JSON-list string for assignee_ids is parsed by the schema's field validator, so it builds."""
        tool = CreateMergeRequest(metadata={"gitlab_host": "gitlab.com"})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"assignee_ids": "[1, 2]"}},
        )
        assert toolset._tool_options[tool.name] == {"assignee_ids": "[1, 2]"}

    def test_tool_option_enforces_the_schema_field_limits(self):
        """Page has ge=1 on the schema, so 0 fails once at build, not on every tool call."""
        tool = BlobSearch(metadata={"gitlab_host": "gitlab.com"})
        with pytest.raises(ValueError, match="Tool option 'page'") as exc_info:
            Toolset(
                pre_approved=set(),
                all_tools={tool.name: tool},
                tool_options={tool.name: {"page": 0}},
            )
        assert "greater than or equal to 1" in str(exc_info.value)

    def test_tool_option_workflow_project_id_skips_the_type_check(self):
        """The reference is a string that only becomes the project id at run time, so an int field accepts it."""
        tool = CreateMergeRequestNote(metadata={"gitlab_host": "gitlab.com"})
        assert "merge_request_iid" in tool.get_input_schema().model_fields
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"merge_request_iid": WORKFLOW_PROJECT_ID_OPTION}},
        )
        assert toolset._tool_options[tool.name] == {
            "merge_request_iid": WORKFLOW_PROJECT_ID_OPTION
        }

    def test_tool_option_is_validated_alone_through_the_input_schema(self):
        """BlPrioritizeAndCapInput requires `units`, which the flow leaves to the model, and its before-validator
        decodes a JSON string, so a valid option passes at load."""
        tool = BlPrioritizeAndCap(metadata={})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"max_units_tiers": '{"low": 1}'}},
        )
        assert toolset._tool_options[tool.name] == {"max_units_tiers": '{"low": 1}'}

    @pytest.mark.parametrize(
        ("option", "value", "message"),
        [
            ("max_units_tiers", "nope", "dictionary"),
            ("max_units", -1, "greater than or equal to 0"),
        ],
    )
    def test_tool_option_invalid_for_the_input_schema_is_rejected(
        self, option, value, message
    ):
        tool = BlPrioritizeAndCap(metadata={})
        with pytest.raises(ValueError, match=f"Tool option '{option}'") as exc_info:
            Toolset(
                pre_approved=set(),
                all_tools={tool.name: tool},
                tool_options={tool.name: {option: value}},
            )
        assert message in str(exc_info.value)

    def test_tool_option_ignores_cross_field_validator_errors(self):
        """A model validator that fails because the flow set only one of two fields is not an error on the option."""

        class CrossFieldInput(BaseModel):
            low: Optional[int] = None
            high: Optional[int] = None

            @model_validator(mode="after")
            def _both_or_neither(self):
                if (self.low is None) != (self.high is None):
                    raise ValueError("low and high go together")
                return self

        class CrossFieldTool(BaseTool):
            name: str = "cross_field_tool"
            description: str = "A tool whose schema validates fields together"
            args_schema: type[BaseModel] = CrossFieldInput

            def _run(self, **kwargs):
                return "ran"

        tool = CrossFieldTool()
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"low": 1}},
        )
        assert toolset._tool_options[tool.name] == {"low": 1}

    def test_scalar_tool_option_coercible_value_stays_accepted(self):
        """A value pydantic's lax mode coerces (a string for an Optional[int] field) still builds, matching the
        args_schema validation the tool gets when it runs."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}

        toolset = Toolset(
            pre_approved=set(),
            all_tools=all_tools,
            tool_options={"create_merge_request_note": {"merge_request_iid": "123"}},
        )

        assert toolset._tool_options == {
            "create_merge_request_note": {"merge_request_iid": "123"}
        }

    @pytest.mark.parametrize(
        "annotation,expected",
        [
            (List[str], True),
            (Optional[List[str]], True),
            (list[str] | None, True),
            (Optional[list], True),
            (list, True),
            (tuple[int, ...] | None, True),
            (set[str], True),
            (str, False),
            (Optional[str], False),
            (int, False),
            (Optional[int], False),
            (Dict[str, str], False),
            (None, False),
        ],
    )
    def test_field_expects_sequence(self, annotation, expected):
        """Covers typing.Union, the X | None (types.UnionType) form, and bare builtin collections."""
        assert _field_expects_sequence(annotation) is expected

    def test_write_file_rejects_unknown_option_key(self):
        """A typo'd option on create_file_with_contents is rejected, not ignored."""
        tool = WriteFile(description="Write file content")
        all_tools = {"create_file_with_contents": tool}
        with pytest.raises(ValueError, match="Invalid tool option 'allowed_dirs'"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={"create_file_with_contents": {"allowed_dirs": ["src"]}},
            )

    def test_tool_options_validation_rejects_list_with_dicts(self):
        """Test that list values containing dicts in tool_options raise ValueError."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        with pytest.raises(ValueError, match="nested structures"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={
                    "create_merge_request_note": {"body": [{"key": "value"}]}
                },
            )

    def test_tool_options_validation_allows_flat_values(self):
        """Test that primitive, flat list, and flat dict values are accepted."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        # All of these should be accepted: bool, str are primitives (flat)
        toolset = Toolset(
            pre_approved=set(),
            all_tools=all_tools,
            tool_options={"create_merge_request_note": {"internal": True}},
        )
        assert toolset._tool_options == {
            "create_merge_request_note": {"internal": True}
        }

    def test_tool_options_validation_rejects_dict_with_nested_list(self):
        """Test that dict values containing lists in tool_options raise ValueError."""
        tool = CreateMergeRequestNote(
            metadata={
                "gitlab_client": None,
                "gitlab_host": "gitlab.com",
                "project": None,
            }
        )
        all_tools = {"create_merge_request_note": tool}
        with pytest.raises(ValueError, match="nested structures"):
            Toolset(
                pre_approved=set(),
                all_tools=all_tools,
                tool_options={
                    "create_merge_request_note": {"body": {"key": ["nested", "list"]}}
                },
            )

    def test_mapping_interface(self, toolset):
        """Test that ToolSet implements the Mapping interface correctly."""
        # Test __getitem__
        assert isinstance(toolset["mock_tool"], MockBaseTool)
        assert toolset["mock_tool"].name == "mock_tool"

        # Test __iter__
        assert set(toolset) == {
            "mock_tool",
            "mock_tool_pre_approved",
            "mock_tool_with_params",
        }

        # Test __len__
        assert len(toolset) == 3

        # Test with dict methods
        assert "mock_tool" in toolset
        assert "nonexistent_tool" not in toolset

        # Test KeyError when accessing nonexistent tool
        with pytest.raises(KeyError):
            toolset["nonexistent_tool"]  # pylint: disable=pointless-statement

    def test_approved_method(self, toolset):
        """Test that the approved method works correctly."""
        # Test approved tools
        assert toolset.approved("mock_tool_pre_approved") is True

        # Test non-approved tools
        assert toolset.approved("mock_tool") is False

        # Test UnknownToolError for nonexistent tool
        with pytest.raises(UnknownToolError):
            toolset.approved("nonexistent_tool")

    @pytest.mark.asyncio
    async def test_resolve_approval_source_unknown_tool_raises(self, toolset):
        """resolve_approval_source raises UnknownToolError for nonexistent tools."""
        with pytest.raises(UnknownToolError):
            await toolset.resolve_approval_source("nonexistent_tool")

    @pytest.mark.asyncio
    async def test_resolve_approval_source_pre_approved_skips_policy(
        self, mock_all_tools, mock_pre_approved
    ):
        """Pre-approved tools report PREAPPROVED_CONFIG and never consult the policy."""
        policy = Mock()
        policy.approval_required = AsyncMock(return_value=True)
        toolset = Toolset(
            pre_approved=mock_pre_approved,
            all_tools=mock_all_tools,
            approval_policy=policy,
        )

        assert (
            await toolset.resolve_approval_source("mock_tool_pre_approved")
            == ApprovalSource.PREAPPROVED_CONFIG
        )
        policy.approval_required.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("pre_approved", "promoted", "expected_source"),
        [
            ({"mock_tool"}, {"mock_tool"}, ApprovalSource.AUTO_MODE),
            # Pre-approved another way too: the registry leaves it out of `promoted`.
            ({"mock_tool"}, set(), ApprovalSource.PREAPPROVED_CONFIG),
        ],
    )
    async def test_resolve_approval_source_reports_auto_mode_for_promoted_only(
        self, mock_all_tools, pre_approved, promoted, expected_source
    ):
        policy = Mock()
        policy.approval_required = AsyncMock(return_value=True)
        toolset = Toolset(
            pre_approved=pre_approved,
            promoted=promoted,
            all_tools=mock_all_tools,
            approval_policy=policy,
        )

        assert await toolset.resolve_approval_source("mock_tool") == expected_source

    @pytest.mark.asyncio
    async def test_resolve_approval_source_without_policy(self, toolset):
        """Non-pre-approved tools require approval (None) when no policy is set."""
        assert await toolset.resolve_approval_source("mock_tool") is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "policy_requires_approval,expected_source",
        [
            (True, None),
            (False, ApprovalSource.SESSION_APPROVAL),
        ],
        ids=["policy_requires_approval", "policy_session_approves"],
    )
    async def test_resolve_approval_source_delegates_to_policy(
        self,
        mock_all_tools,
        mock_pre_approved,
        policy_requires_approval,
        expected_source,
    ):
        """Non-pre-approved tools delegate to the policy; a policy skip is SESSION_APPROVAL."""
        policy = Mock()
        policy.approval_required = AsyncMock(return_value=policy_requires_approval)
        toolset = Toolset(
            pre_approved=mock_pre_approved,
            all_tools=mock_all_tools,
            approval_policy=policy,
        )
        tool_args = {"param": "value"}

        assert (
            await toolset.resolve_approval_source("mock_tool", tool_args)
            == expected_source
        )
        policy.approval_required.assert_awaited_once_with("mock_tool", tool_args)

    def test_validate_tool_call_base_tool(self, toolset):
        """Test that validate_tool_call works correctly with BaseTool instances."""
        # Valid tool call
        tool_call = ToolCall(id="123", name="mock_tool", args={})
        validated_call = toolset.validate_tool_call(tool_call)
        assert validated_call == tool_call

        # Valid tool call with parameters
        tool_call_with_params = ToolCall(
            id="456",
            name="mock_tool_with_params",
            args={"param1": "test", "param2": 42},
        )
        validated_call = toolset.validate_tool_call(tool_call_with_params)
        assert validated_call == tool_call_with_params

    def test_validate_tool_call_pydantic_model(self, toolset):
        """Test that validate_tool_call works correctly with Pydantic models."""
        # Valid tool call with Pydantic model
        tool_call = ToolCall(
            id="789",
            name="mock_pydantic_tool_with_params",
            args={"name": "John", "age": 30},
        )
        validated_call = toolset.validate_tool_call(tool_call)
        assert validated_call == tool_call

    def test_validate_tool_call_unknown_tool(self, toolset):
        """Test that validate_tool_call raises MalformedToolCallError for unknown tools."""
        tool_call = ToolCall(id="131415", name="unknown_tool", args={})

        with pytest.raises(MalformedToolCallError) as exc_info:
            toolset.validate_tool_call(tool_call)

        assert "not found" in str(exc_info.value)
        assert exc_info.value.tool_call == tool_call

    def test_validate_tool_call_invalid_args_base_tool(self, toolset):
        """Test that validate_tool_call raises MalformedToolCallError for invalid args with BaseTool."""
        # Missing required parameter
        tool_call = ToolCall(
            id="161718",
            name="mock_tool_with_params",
            args={"param1": "test"},  # Missing param2
        )

        with pytest.raises(MalformedToolCallError) as exc_info:
            toolset.validate_tool_call(tool_call)

        assert "Invalid arguments" in str(exc_info.value)
        assert exc_info.value.tool_call == tool_call

        # Wrong type for parameter
        tool_call = ToolCall(
            id="192021",
            name="mock_tool_with_params",
            args={"param1": "test", "param2": "not_an_integer"},
        )

        with pytest.raises(MalformedToolCallError) as exc_info:
            toolset.validate_tool_call(tool_call)

        assert "Invalid arguments" in str(exc_info.value)
        assert exc_info.value.tool_call == tool_call

    def test_validate_tool_call_invalid_args_pydantic_model(self, toolset):
        """Test that validate_tool_call raises MalformedToolCallError for invalid args with Pydantic model."""
        # Missing required parameter
        tool_call = ToolCall(
            id="222324",
            name="mock_pydantic_tool_with_params",
            args={"name": "John"},  # Missing age
        )

        with pytest.raises(MalformedToolCallError) as exc_info:
            toolset.validate_tool_call(tool_call)

        assert "Invalid arguments" in str(exc_info.value)
        assert exc_info.value.tool_call == tool_call

        # Wrong type for parameter
        tool_call = ToolCall(
            id="252627",
            name="mock_pydantic_tool_with_params",
            args={"name": "John", "age": "thirty"},  # Age should be an integer
        )

        with pytest.raises(MalformedToolCallError) as exc_info:
            toolset.validate_tool_call(tool_call)

        assert "Invalid arguments" in str(exc_info.value)
        assert exc_info.value.tool_call == tool_call


_RUN = {"run_command"}


class TestReplaySkipSource:
    @pytest.mark.parametrize(
        "tool_call,skip_sources",
        [
            ({"name": "run_command"}, {"call-1": "auto_mode"}),
            ({"id": "call-1", "name": "run_command"}, None),
            ({"id": "call-1", "name": "run_command"}, ["auto_mode"]),
            ({"id": "call-1", "name": "run_command"}, {}),
        ],
    )
    def test_returns_none_without_a_call_id_or_a_persisted_source(
        self, tool_call, skip_sources
    ):
        toolset = Toolset(pre_approved=set(), all_tools={}, promotable=_RUN)

        assert toolset.replay_skip_source(tool_call, skip_sources) is None

    @pytest.mark.parametrize(
        ("source", "toolset", "also", "expected"),
        [
            ("auto_mode", {"promotable": _RUN}, (), "auto_mode"),
            ("auto_mode", {}, (), None),
            ("preapproved_config", {"pre_approved": _RUN}, (), "preapproved_config"),
            # Forged: a person's decision relabelled as the admin's configuration.
            ("preapproved_config", {}, (), None),
            ("preapproved_config", {"pre_approved": _RUN, "promoted": _RUN}, (), None),
            # The chat state's or the component's own list.
            ("preapproved_config", {}, _RUN, "preapproved_config"),
            ("session_approval", {}, (), "session_approval"),
            ("session_approval", {"pre_approved": _RUN}, (), None),
            # Promoted on an "approve and enter auto mode" resume.
            (
                "session_approval",
                {"pre_approved": _RUN, "promoted": _RUN},
                (),
                "session_approval",
            ),
            # DWS records a tool on the chat or component list as preapproved_config.
            ("auto_mode", {"promotable": _RUN}, _RUN, None),
            ("session_approval", {}, _RUN, None),
        ],
    )
    def test_keeps_only_a_source_this_request_backs(
        self, source, toolset, also, expected
    ):
        toolset = Toolset(all_tools={}, **{"pre_approved": set(), **toolset})
        init_approval_sources()
        try:
            with capture_logs() as logs:
                result = toolset.replay_skip_source(
                    {"id": "call-1", "name": "run_command"}, {"call-1": source}, also
                )

            assert result == expected
            assert get_approval_source("call-1") == expected
            dropped = [e for e in logs if e["event"].startswith("Dropped a replayed")]
            assert [e["claimed_approval_source"] for e in dropped] == (
                [] if expected else [source]
            )
        finally:
            approval_sources.set(None)

    @pytest.mark.parametrize("source", ["user_explicit", ["auto_mode"]])
    def test_drops_a_source_outside_the_allowlist_and_logs_it_as_invalid(self, source):
        toolset = Toolset(pre_approved=set(), all_tools={}, promotable=_RUN)
        init_approval_sources()
        try:
            with capture_logs() as logs:
                result = toolset.replay_skip_source(
                    {"id": "call-1", "name": "run_command"}, {"call-1": source}
                )

            assert result is None
            assert get_approval_source("call-1") is None
            dropped = [e for e in logs if e["event"].startswith("Dropped a replayed")]
            assert [e["claimed_approval_source"] for e in dropped] == ["invalid"]
        finally:
            approval_sources.set(None)


def _pinned_toolset(project=None, options=None) -> Toolset:
    tool = GetRepositoryFile(metadata={"gitlab_host": "gitlab.com"})
    return Toolset(
        pre_approved=set(),
        all_tools={tool.name: tool},
        tool_options={tool.name: options or {"project_id": WORKFLOW_PROJECT_ID_OPTION}},
        project=project,
    )


class TestResolveToolArgs:
    def test_a_pin_replaces_the_model_value_with_the_workflow_project(self):
        toolset = _pinned_toolset(project={"id": 6})

        resolved = toolset.resolve_tool_args(
            "get_repository_file", {"project_id": "999", "ref": "main"}
        )

        assert resolved == {"project_id": "6", "ref": "main"}

    def test_a_pin_fills_a_missing_model_value(self):
        toolset = _pinned_toolset(project={"id": 6})

        assert toolset.resolve_tool_args("get_repository_file", {}) == {
            "project_id": "6"
        }

    def test_the_input_is_not_mutated(self):
        toolset = _pinned_toolset(project={"id": 6})
        args = {"project_id": "999"}

        toolset.resolve_tool_args("get_repository_file", args)

        assert args == {"project_id": "999"}

    def test_a_plain_option_overrides_the_model_value(self):
        tool = CreateMergeRequestNote(metadata={})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"internal": True}},
        )

        assert toolset.resolve_tool_args(tool.name, {"internal": False}) == {
            "internal": True
        }

    def test_a_tool_without_options_gets_a_copy_of_its_args(self):
        toolset = _pinned_toolset(project={"id": 6})
        args = {"project_id": "999"}

        resolved = toolset.resolve_tool_args("other_tool", args)

        assert resolved == args
        assert resolved is not args

    @pytest.mark.parametrize("project", [None, {}, {"id": None}])
    def test_a_pin_without_a_workflow_project_is_refused_and_logged(self, project):
        toolset = _pinned_toolset(project=project)

        with (
            capture_logs() as logs,
            pytest.raises(ToolException, match="is limited to the workflow's project"),
        ):
            toolset.resolve_tool_args("get_repository_file", {"project_id": "999"})

        assert {
            "log_level": "warning",
            "tool_name": "get_repository_file",
            "control_name": WORKFLOW_PROJECT_ID_OPTION,
            "reason": "no_workflow_project",
        }.items() <= logs[-1].items()

    def test_an_overridden_model_value_is_logged(self):
        toolset = _pinned_toolset(project={"id": 6})

        with capture_logs() as logs:
            toolset.resolve_tool_args("get_repository_file", {"project_id": "999"})

        assert {
            "log_level": "info",
            "tool_name": "get_repository_file",
            "control_name": WORKFLOW_PROJECT_ID_OPTION,
            "reason": "model_value_overridden",
            "option": "project_id",
            "model_value": "999",
            "pinned_value": "6",
        }.items() <= logs[-1].items()

    @pytest.mark.parametrize("model_args", [{}, {"project_id": "6"}, {"project_id": 6}])
    def test_a_matching_or_missing_model_value_is_not_logged(self, model_args):
        toolset = _pinned_toolset(project={"id": 6})

        with capture_logs() as logs:
            toolset.resolve_tool_args("get_repository_file", model_args)

        assert logs == []

    @pytest.mark.asyncio
    @pytest.mark.parametrize("project", [None, {}, {"id": None}])
    async def test_the_policy_verdict_allows_a_pin_without_a_workflow_project(
        self, project
    ):
        """The check before the tool runs refuses the call, so the verdict allows it without logging."""
        toolset = _pinned_toolset(project=project)

        with capture_logs() as logs:
            verdict = await toolset.tool_call_policy_verdict(
                "get_repository_file", {"project_id": "999"}
            )

        assert verdict == ALLOW
        assert logs == []

    @pytest.mark.asyncio
    async def test_the_verdict_and_the_run_log_a_no_project_refusal_once(self):
        toolset = _pinned_toolset(project=None)
        args = {"project_id": "999"}

        with capture_logs() as logs:
            await toolset.tool_call_policy_verdict("get_repository_file", args)
            with pytest.raises(ToolException):
                toolset.resolve_tool_args("get_repository_file", args)

        assert [e["reason"] for e in logs if "reason" in e] == ["no_workflow_project"]

    @pytest.mark.asyncio
    async def test_the_verdict_and_the_run_log_an_override_once(self):
        toolset = _pinned_toolset(project={"id": 6})
        args = {"project_id": "999"}

        with capture_logs() as logs:
            await toolset.tool_call_policy_verdict("get_repository_file", args)
            toolset.resolve_tool_args("get_repository_file", args)

        assert [e["reason"] for e in logs if "reason" in e] == [
            "model_value_overridden"
        ]

    @pytest.mark.asyncio
    async def test_the_policy_verdict_for_an_overridden_project_logs_nothing(self):
        toolset = _pinned_toolset(project={"id": 6})
        tool = toolset["get_repository_file"]

        with (
            capture_logs() as logs,
            patch.object(
                type(tool), "tool_call_policy_verdict", AsyncMock(return_value=ASK)
            ) as tool_verdict,
        ):
            result = await toolset.tool_call_policy_verdict(
                "get_repository_file", {"project_id": "999"}, "call-1"
            )

        assert result is ASK
        assert logs == []
        tool_verdict.assert_awaited_once_with({"project_id": "6"}, "call-1")

    def test_resolving_without_logging_still_refuses_without_a_project(self):
        toolset = _pinned_toolset(project=None)

        with capture_logs() as logs:
            with pytest.raises(ToolException):
                toolset.resolve_tool_args(
                    "get_repository_file", {"project_id": "999"}, log_event=False
                )

        assert logs == []

    def test_resolving_without_logging_still_resolves_with_a_project(self):
        toolset = _pinned_toolset(project={"id": 6})

        with capture_logs() as logs:
            resolved = toolset.resolve_tool_args(
                "get_repository_file", {"project_id": "999"}, log_event=False
            )

        assert resolved == {"project_id": "6"}
        assert logs == []

    @pytest.mark.asyncio
    async def test_the_policy_verdict_is_the_tools_for_a_plain_option_without_a_project(
        self,
    ):
        tool = CreateMergeRequestNote(metadata={})
        toolset = Toolset(
            pre_approved=set(),
            all_tools={tool.name: tool},
            tool_options={tool.name: {"internal": True}},
        )

        with patch.object(
            type(tool), "tool_call_policy_verdict", AsyncMock(return_value=ASK)
        ) as tool_verdict:
            result = await toolset.tool_call_policy_verdict(
                tool.name, {"internal": False}, "call-1"
            )

        assert result is ASK
        tool_verdict.assert_awaited_once_with({"internal": True}, "call-1")

    @pytest.mark.asyncio
    async def test_the_policy_verdict_allows_a_tool_without_a_policy(self):
        tool = MockBaseTool()
        toolset = Toolset(pre_approved=set(), all_tools={tool.name: tool})

        assert await toolset.tool_call_policy_verdict(tool.name, {}) == ALLOW

    def test_tools_do_not_carry_the_options(self):
        toolset = _pinned_toolset(project={"id": 6})

        assert not hasattr(toolset["get_repository_file"], "_tool_options")


# Code that runs a tool it builds itself, never one from a flow Toolset, so it
# never carries flow tool options: RunToolNode, the run_tests tool and the
# work item note posted by the workplan tracks tool.
_TOOL_CALLERS_WITHOUT_A_TOOLSET = {
    "duo_workflow_service/agents/run_tool_node.py",
    "duo_workflow_service/tools/testing.py",
    "ai/features/plan/workplan/components/workplan_tracks.py",
}

# Any `.ainvoke(`, `.arun(` or `._arun(` call is taken as a tool run, except on
# these receivers, which run a prompt, a model or a graph.
_TOOL_RUN_METHODS = {"ainvoke", "arun", "_arun"}
_NON_TOOL_RECEIVERS = {
    "prompt",
    "self.prompt",
    "super()",
    "self._compiled_graph",
    "unit",
}


def _calls(node: ast.AST, methods: set[str]) -> list[ast.Call]:
    return [
        call
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr in methods
    ]


def _unpinned_tool_runs(source: str) -> list[int]:
    """Return the lines of tool runs that do not resolve their args first.

    The function that runs the tool must call ``resolve_tool_args`` before the
    run, or each ``self.<function>(`` call in its class must come after one.
    """
    tree = ast.parse(source)
    parents = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    functions = (ast.FunctionDef, ast.AsyncFunctionDef)

    def enclosing(node: ast.AST, kinds: tuple) -> Optional[ast.AST]:
        while node in parents:
            node = parents[node]
            if isinstance(node, kinds):
                return node
        return None

    def resolves_before(scope: Optional[ast.AST], line: int) -> bool:
        return scope is not None and any(
            call.lineno < line for call in _calls(scope, {"resolve_tool_args"})
        )

    unpinned = []
    for call in _calls(tree, _TOOL_RUN_METHODS):
        receiver = ast.unparse(call.func.value)  # type: ignore[attr-defined]
        if receiver in _NON_TOOL_RECEIVERS:
            continue
        function = enclosing(call, functions)
        if function is None:
            unpinned.append(call.lineno)
            continue
        if resolves_before(function, call.lineno):
            continue
        scope = enclosing(function, (ast.ClassDef,)) or tree
        delegations = [
            delegation
            for delegation in _calls(scope, {function.name})  # type: ignore[attr-defined]
            if ast.unparse(delegation.func.value) == "self"  # type: ignore[attr-defined]
        ]
        if not delegations or not all(
            resolves_before(enclosing(d, functions), d.lineno) for d in delegations
        ):
            unpinned.append(call.lineno)
    return unpinned


@pytest.mark.parametrize(
    "source",
    [
        "async def f(self, name, x):\n    return await self._toolset[name].ainvoke(x)\n",
        "def f(toolset, x):\n    return toolset[x].arun(x)\n",
        "async def f(tools, x):\n    await tools[0].ainvoke(x)\n",
        "async def f(t, x):\n    await t.ainvoke(x)\n",
        "async def f(self, x):\n    await self._my_executor.ainvoke(x)\n",
        "async def f(self, t, x):\n"
        "    await t.ainvoke(x)\n"
        "    self._toolset.resolve_tool_args(t.name, x)\n",
        "def g(self, t, x):\n"
        "    self._toolset.resolve_tool_args(t.name, x)\n"
        "async def f(self, t, x):\n"
        "    await t.ainvoke(x)\n",
    ],
    ids=[
        "toolset-index",
        "arun",
        "list-index",
        "alias",
        "executor",
        "after",
        "elsewhere",
    ],
)
def test_the_tool_caller_guard_flags_an_unpinned_run(source):
    assert _unpinned_tool_runs(source)


@pytest.mark.parametrize(
    "source",
    [
        "async def f(self, t, x):\n"
        "    x = self._toolset.resolve_tool_args(t.name, x)\n"
        "    await t.ainvoke(x)\n",
        "class N:\n"
        "    async def run(self, t, x):\n"
        "        x = self._toolset.resolve_tool_args(t.name, x)\n"
        "        await self._execute(t, x)\n"
        "    async def _execute(self, t, x):\n"
        "        await t.ainvoke(x)\n",
        "async def f(self, x):\n    await self.prompt.ainvoke(x)\n",
    ],
    ids=["before", "by-its-only-caller", "prompt"],
)
def test_the_tool_caller_guard_accepts_a_pinned_or_non_tool_run(source):
    assert not _unpinned_tool_runs(source)


def test_every_tool_caller_applies_flow_tool_options():
    root = Path(__file__).parents[3]
    sources = {
        str(path.relative_to(root)): path.read_text()
        for top in ("duo_workflow_service", "ai")
        for path in (root / top).rglob("*.py")
        if "tests" not in path.relative_to(root).parts
    }
    runs = {
        path: _unpinned_tool_runs(source)
        for path, source in sources.items()
        if _calls(ast.parse(source), _TOOL_RUN_METHODS)
    }

    assert len(runs) > len(_TOOL_CALLERS_WITHOUT_A_TOOLSET), "expected tool callers"
    missing = {
        path: lines
        for path, lines in runs.items()
        if lines and path not in _TOOL_CALLERS_WITHOUT_A_TOOLSET
    }
    assert not missing, f"tool runs that skip Toolset.resolve_tool_args: {missing}"


def test_fix_pipeline_tool_options_still_reach_the_tools():
    config = yaml.safe_load(
        (
            Path(__file__).parents[3]
            / "ai/features/pipeline/fix_pipeline/config/1.0.4.yml"
        ).read_text()
    )
    tool_options = {
        name: options
        for component in config["components"]
        for entry in component.get("toolset", [])
        if isinstance(entry, dict)
        for name, options in entry.items()
    }
    tools = [GetPipelineFailingJobs(metadata={}), GetLogsFromJob(metadata={})]
    toolset = Toolset(
        pre_approved=set(),
        all_tools={tool.name: tool for tool in tools},
        tool_options={tool.name: tool_options[tool.name] for tool in tools},
    )

    assert toolset.resolve_tool_args(
        "get_pipeline_failing_jobs", {"exclude_allow_failure": False}
    ) == {"exclude_allow_failure": True}
    assert toolset.resolve_tool_args(
        "get_job_logs", {"job_id": 1, "byte_offset": 10, "byte_limit": 20}
    ) == {"job_id": 1, "byte_offset": None, "byte_limit": None}
