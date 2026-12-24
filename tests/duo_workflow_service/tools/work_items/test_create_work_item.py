# pylint: disable=file-naming-for-tests
import json
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.tools import ToolException

from duo_workflow_service.tools.work_item import CreateWorkItem, CreateWorkItemInput
from duo_workflow_service.tools.work_items.base_tool import (
    ResolvedParent,
    WorkItemBaseTool,
    WorkItemValidationError,
)


@pytest.fixture(name="gitlab_client_mock")
def gitlab_client_mock_fixture():
    mock = Mock()
    mock.graphql = AsyncMock()
    return mock


@pytest.fixture(name="metadata")
def metadata_fixture(gitlab_client_mock):
    return {
        "gitlab_client": gitlab_client_mock,
        "gitlab_host": "gitlab.com",
    }


@pytest.fixture(name="created_work_item_data_fixture")
def created_work_item_data_fixture_func():
    """Fixture for created work item data."""
    return {
        "id": "gid://gitlab/WorkItem/123",
        "iid": "42",
        "title": "New Work Item",
        "description": "This is a newly created work item",
        "state": "opened",
        "createdAt": "2025-04-29T11:35:36.000+02:00",
        "author": {"username": "test_user", "name": "Test User"},
    }


@pytest.fixture(name="work_item_type_data_fixture")
def work_item_type_data_fixture_func():
    """Fixture for work item type data."""
    return {
        "namespace": {
            "workItemTypes": {
                "nodes": [
                    {
                        "id": "gid://gitlab/WorkItems::Type/1",
                        "name": "Issue",
                    },
                    {
                        "id": "gid://gitlab/WorkItems::Type/2",
                        "name": "Epic",
                    },
                    {
                        "id": "gid://gitlab/WorkItems::Type/3",
                        "name": "Task",
                    },
                ]
            }
        }
    }


@pytest.mark.asyncio
async def test_create_work_item_with_group_id(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    response = await tool._arun(
        group_id="namespace/group",
        title="New Work Item",
        type_name="Issue",
        description="This is a description",
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert response_json["work_item"] == created_work_item_data_fixture
    assert "message" in response_json
    assert "created successfully" in response_json["message"]

    # Verify graphql was called with correct parameters
    assert gitlab_client_mock.graphql.call_count == 2
    # First call to get work item types
    first_call_args = gitlab_client_mock.graphql.call_args_list[0][0]
    assert "workItemTypes" in first_call_args[0]
    # Second call to create work item
    second_call_args = gitlab_client_mock.graphql.call_args_list[1][0]
    assert "workItemCreate" in second_call_args[0]
    assert second_call_args[1]["input"]["title"] == "New Work Item"
    assert second_call_args[1]["input"]["namespacePath"] == "namespace/group"


@pytest.mark.asyncio
async def test_create_work_item_with_all_supported_widgets(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)
    tool._validate_parent_url = AsyncMock(
        return_value=ResolvedParent(type="group", full_path="namespace/group")
    )

    response = await tool._arun(
        group_id="namespace/group",
        title="Full Widget Test",
        type_name="Issue",
        description="Testing all supported widgets",
        assignee_ids=[123, 456],
        label_ids=["789", "101"],
        confidential=True,
        start_date="2025-07-01",
        due_date="2025-07-10",
        is_fixed=True,
        health_status="onTrack",
        weight=5,
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert "message" in response_json
    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]

    assert gql_input["confidential"] is True
    assert gql_input["assigneesWidget"]["assigneeIds"] == [
        "gid://gitlab/User/123",
        "gid://gitlab/User/456",
    ]
    assert gql_input["labelsWidget"]["labelIds"] == [
        "gid://gitlab/Label/789",
        "gid://gitlab/Label/101",
    ]
    assert gql_input["startAndDueDateWidget"] == {
        "startDate": "2025-07-01",
        "dueDate": "2025-07-10",
        "isFixed": True,
    }
    assert gql_input["healthStatusWidget"]["healthStatus"] == "onTrack"
    assert gql_input["weightWidget"] == {"weight": 5}


@pytest.mark.asyncio
async def test_create_work_item_with_weight_zero_is_literal(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    """Weight=0 should be sent as a literal 0, not null."""
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    await tool._arun(
        group_id="namespace/group",
        title="Zero Weight",
        type_name="Issue",
        weight=0,
    )

    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
    assert gql_input["weightWidget"] == {"weight": 0}


@pytest.mark.asyncio
async def test_create_work_item_with_clear_weight_sends_null(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    """clear_weight=True should send null to clear the weight on creation."""
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    await tool._arun(
        group_id="namespace/group",
        title="No Weight",
        type_name="Issue",
        clear_weight=True,
    )

    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
    assert gql_input["weightWidget"] == {"weight": None}


@pytest.mark.asyncio
async def test_create_work_item_with_group_url(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]
    tool = CreateWorkItem(description="create work item", metadata=metadata)

    resolved_parent = ResolvedParent(type="group", full_path="namespace/group")
    tool._validate_parent_url = AsyncMock(return_value=resolved_parent)

    response = await tool._arun(
        url="https://gitlab.com/groups/namespace/group",
        title="New Work Item",
        type_name="Epic",
        health_status="onTrack",
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert response_json["work_item"] == created_work_item_data_fixture
    assert "message" in response_json

    second_call_args = gitlab_client_mock.graphql.call_args_list[1][0]
    assert "healthStatusWidget" in second_call_args[1]["input"]
    assert (
        second_call_args[1]["input"]["healthStatusWidget"]["healthStatus"] == "onTrack"
    )


@pytest.mark.asyncio
async def test_create_work_item_with_project_id(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    response = await tool._arun(
        project_id="namespace/project",
        title="New Task",
        type_name="Task",
        description="Project-level work item",
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert response_json["work_item"] == created_work_item_data_fixture
    assert "message" in response_json

    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
    assert gql_input["title"] == "New Task"
    assert gql_input["namespacePath"] == "namespace/project"


@pytest.mark.asyncio
async def test_create_work_item_with_project_url(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)
    tool._validate_parent_url = AsyncMock(
        return_value=ResolvedParent(type="project", full_path="namespace/project")
    )

    response = await tool._arun(
        url="https://gitlab.com/namespace/project",
        title="Work Item via URL",
        type_name="Task",
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert response_json["work_item"] == created_work_item_data_fixture
    assert "message" in response_json

    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
    assert gql_input["namespacePath"] == "namespace/project"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload,validation_error",
    [
        pytest.param(
            {"workItem": None, "errors": ["Title cannot be blank"]},
            True,
            id="errors",
        ),
        # GitLab sent no errors, so a second run can succeed. The workplan
        # outcome note then keeps its "run again" advice.
        pytest.param({"workItem": None, "errors": []}, False, id="null work item"),
        pytest.param({}, False, id="empty payload"),
    ],
)
async def test_create_work_item_with_error_response(
    gitlab_client_mock,
    metadata,
    work_item_type_data_fixture,
    payload,
    validation_error,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": payload},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    resolved_parent = ResolvedParent(type="group", full_path="namespace/group")
    tool._validate_parent_url = AsyncMock(return_value=resolved_parent)

    with pytest.raises(ToolException) as exc_info:
        await tool._arun(
            group_id="namespace/group",
            title="New Work Item",
            type_name="Issue",
        )

    assert f"Work item errors: {payload.get('errors', [])}" in str(exc_info.value)
    assert isinstance(exc_info.value, WorkItemValidationError) is validation_error


@pytest.mark.asyncio
async def test_create_work_item_invalid_type(
    gitlab_client_mock, metadata, work_item_type_data_fixture
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [work_item_type_data_fixture]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    resolved_parent = ResolvedParent(type="group", full_path="namespace/group")
    tool._validate_parent_url = AsyncMock(return_value=resolved_parent)

    with pytest.raises(ToolException) as exc_info:
        await tool._arun(
            group_id="namespace/group",
            title="New Work Item",
            type_name="invalid_type",  # Type that doesn't exist
        )

    error_msg = str(exc_info.value)
    assert "Work item type 'invalid_type' not found" in error_msg
    assert all(t in error_msg for t in ["Issue", "Epic", "Task"])


@pytest.mark.asyncio
async def test_create_work_item_type_resolution_graphql_errors(
    gitlab_client_mock, metadata
):
    """GraphQL errors while fetching work item types are surfaced as a ToolException."""
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        {"errors": [{"message": "Something went wrong"}]}
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    resolved_parent = ResolvedParent(type="group", full_path="namespace/group")
    tool._validate_parent_url = AsyncMock(return_value=resolved_parent)

    with pytest.raises(ToolException) as exc_info:
        await tool._arun(
            group_id="namespace/group",
            title="Need a hand",
            type_name="Request For Help",
        )

    assert "GraphQL errors" in str(exc_info.value)
    assert "Something went wrong" in str(exc_info.value)


@pytest.mark.asyncio
async def test_create_work_item_with_custom_work_item_type(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
):
    """Custom work item types (CWITs) resolvable in the namespace can be created."""
    cwit_type_data = {
        "namespace": {
            "workItemTypes": {
                "nodes": [
                    {"id": "gid://gitlab/WorkItems::Type/1", "name": "Issue"},
                    {
                        "id": "gid://gitlab/WorkItems::Type/42",
                        "name": "Request For Help",
                    },
                ]
            }
        }
    }
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        cwit_type_data,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    resolved_parent = ResolvedParent(type="group", full_path="namespace/group")
    tool._validate_parent_url = AsyncMock(return_value=resolved_parent)

    response = await tool._arun(
        group_id="namespace/group",
        title="Need a hand",
        type_name="Request For Help",
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert "created successfully" in response_json["message"]

    second_call_args = gitlab_client_mock.graphql.call_args_list[1][0]
    assert "workItemCreate" in second_call_args[0]
    assert (
        second_call_args[1]["input"]["workItemTypeId"]
        == "gid://gitlab/WorkItems::Type/42"
    )


@pytest.mark.asyncio
async def test_create_epic_in_project_error(
    gitlab_client_mock, metadata, work_item_type_data_fixture
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [work_item_type_data_fixture]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    resolved_parent = ResolvedParent(type="project", full_path="namespace/project")
    tool._validate_parent_url = AsyncMock(return_value=resolved_parent)

    with pytest.raises(ToolException) as exc_info:
        await tool._arun(
            project_id="namespace/project",
            title="New Epic",
            type_name="Epic",  # Epics can only be created in groups
        )

    assert (
        "Work item type 'Epic' cannot be created in a project – only in groups."
        in str(exc_info.value)
    )


@pytest.mark.asyncio
async def test_create_work_item_with_hierarchy_widget(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    response = await tool._arun(
        group_id="namespace/group",
        title="Child Work Item",
        type_name="Issue",
        hierarchy_widget={"parent_id": "gid://gitlab/WorkItem/456"},
    )

    response_json = json.loads(response)
    assert "work_item" in response_json
    assert response_json["work_item"] == created_work_item_data_fixture
    assert "message" in response_json


@pytest.mark.parametrize(
    "input_data,expected_message",
    [
        (
            CreateWorkItemInput(
                group_id="namespace/group", title="Test Item", type_name="Issue"
            ),
            "Create work item 'Test Item' in group namespace/group",
        ),
        (
            CreateWorkItemInput(
                project_id="namespace/project", title="Test Item", type_name="Task"
            ),
            "Create work item 'Test Item' in project namespace/project",
        ),
    ],
)
def test_create_work_item_format_display_message(input_data, expected_message):
    tool = CreateWorkItem(description="create work item")
    message = tool.format_display_message(input_data)
    assert message == expected_message


@pytest.mark.asyncio
@patch(
    "duo_workflow_service.tools.work_items.base_tool.supports_agent_plan_widget",
    return_value=True,
)
@patch(
    "duo_workflow_service.tools.work_items.version_compatibility.supports_agent_plan_widget",
    return_value=True,
)
async def test_create_work_item_with_agent_plan(
    _mock_vc,
    _mock_bt,
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    agent_plan_content = "## Why\n\nReason\n\n## What\n\nSolution\n\n## How\n\nApproach"
    response = await tool._arun(
        group_id="namespace/group",
        title="Planned Work Item",
        type_name="Issue",
        agent_plan=agent_plan_content,
    )

    response_json = json.loads(response)
    assert "work_item" in response_json

    mutation_query = gitlab_client_mock.graphql.call_args_list[1][0][0]
    assert "WorkItemWidgetAgentPlan" in mutation_query
    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
    assert gql_input["agentPlanWidget"] == {"content": agent_plan_content}


@pytest.mark.asyncio
@patch(
    "duo_workflow_service.tools.work_items.base_tool.supports_agent_plan_widget",
    return_value=False,
)
@patch(
    "duo_workflow_service.tools.work_items.version_compatibility.supports_agent_plan_widget",
    return_value=False,
)
async def test_create_work_item_with_agent_plan_unsupported_version(
    _mock_vc,
    _mock_bt,
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    """AgentPlanWidget input and fragment must be omitted on GitLab < 19.0."""
    gitlab_client_mock.graphql = AsyncMock()
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)

    agent_plan_content = "## Why\n\nReason\n\n## What\n\nSolution\n\n## How\n\nApproach"
    response = await tool._arun(
        group_id="namespace/group",
        title="Planned Work Item",
        type_name="Issue",
        agent_plan=agent_plan_content,
    )

    response_json = json.loads(response)
    assert "work_item" in response_json

    mutation_query = gitlab_client_mock.graphql.call_args_list[1][0][0]
    assert "WorkItemWidgetAgentPlan" not in mutation_query
    gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
    assert "agentPlanWidget" not in gql_input


class TestBuildWorkItemInputFields:
    """Test the _build_work_item_input_fields static method integration with hierarchy widget."""

    @patch(
        "duo_workflow_service.tools.work_items.base_tool.supports_agent_plan_widget",
        return_value=True,
    )
    def test_build_work_item_input_fields_with_agent_plan(self, _mock_supports):
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
            "agent_plan": "## Why\n\nReason\n\n## What\n\nSolution\n\n## How\n\nApproach",
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["title"] == "Test Work Item"
        assert "agentPlanWidget" in input_data
        assert input_data["agentPlanWidget"]["content"] == kwargs["agent_plan"]
        assert not warnings

    @patch(
        "duo_workflow_service.tools.work_items.base_tool.supports_agent_plan_widget",
        return_value=False,
    )
    def test_build_work_item_input_fields_with_agent_plan_unsupported_version(
        self, _mock_supports
    ):
        """AgentPlanWidget must be omitted when GitLab version < 19.0."""
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
            "agent_plan": "## Why\n\nReason\n\n## What\n\nSolution\n\n## How\n\nApproach",
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["title"] == "Test Work Item"
        assert "agentPlanWidget" not in input_data
        assert not warnings

    def test_build_work_item_input_fields_without_agent_plan(self):
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert "agentPlanWidget" not in input_data
        assert not warnings

    @patch(
        "duo_workflow_service.tools.work_items.base_tool.supports_agent_plan_widget",
        return_value=True,
    )
    @patch(
        "duo_workflow_service.tools.work_items.base_tool.supports_agent_plan_readiness",
        return_value=True,
    )
    def test_build_work_item_input_fields_create_sends_no_readiness_fields(
        self, _mock_readiness, _mock_widget
    ):
        """The widget builder is shared with update: a create carrying only a
        plan must send content alone, never readiness keys it was not given."""
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
            "agent_plan": "## Why\n\nReason\n\n## What\n\nSolution\n\n## How\n\nApproach",
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["agentPlanWidget"] == {"content": kwargs["agent_plan"]}
        assert not warnings

    def test_build_work_item_input_fields_with_hierarchy_widget(self):
        """Test that _build_work_item_input_fields includes hierarchy widget."""
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
            "hierarchy_widget": {"parent_id": "gid://gitlab/WorkItem/123"},
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["title"] == "Test Work Item"
        assert "hierarchyWidget" in input_data
        assert input_data["hierarchyWidget"]["parentId"] == "gid://gitlab/WorkItem/123"
        assert not warnings

    def test_build_work_item_input_fields_with_invalid_hierarchy_widget(self):
        """Test that _build_work_item_input_fields handles invalid hierarchy widget."""
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
            "hierarchy_widget": {"parent_id": "invalid_format"},
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["title"] == "Test Work Item"
        assert "hierarchyWidget" not in input_data
        assert (
            "Invalid parent_id format: invalid_format. Expected GitLab GID." in warnings
        )

    def test_build_work_item_input_fields_without_hierarchy_widget(self):
        """Test that _build_work_item_input_fields works without hierarchy widget."""
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["title"] == "Test Work Item"
        assert "hierarchyWidget" not in input_data
        assert not warnings

    def test_build_work_item_input_fields_with_multiple_widgets(self):
        """Test that hierarchy widget works alongside other widgets."""
        kwargs = {
            "title": "Test Work Item",
            "type_name": "Issue",
            "assignee_ids": [123],
            "label_ids": ["456"],
            "hierarchy_widget": {"parent_id": "gid://gitlab/WorkItem/789"},
        }

        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(kwargs)

        assert input_data["title"] == "Test Work Item"
        assert "assigneesWidget" in input_data
        assert "labelsWidget" in input_data
        assert "hierarchyWidget" in input_data
        assert input_data["hierarchyWidget"]["parentId"] == "gid://gitlab/WorkItem/789"
        assert not warnings


class TestWorkItemInputValidation:
    """Test Pydantic input validation for hierarchy_widget."""

    def test_create_work_item_input_with_valid_hierarchy_widget(self):
        """Test CreateWorkItemInput validation with valid hierarchy_widget."""
        input_data = CreateWorkItemInput(
            title="Test Item",
            type_name="Issue",
            group_id="test/group",
            hierarchy_widget={"parent_id": "gid://gitlab/WorkItem/123"},
        )

        assert input_data.hierarchy_widget == {"parent_id": "gid://gitlab/WorkItem/123"}
        assert input_data.title == "Test Item"
        assert input_data.type_name == "Issue"

    def test_create_work_item_input_without_hierarchy_widget(self):
        """Test CreateWorkItemInput validation without hierarchy_widget."""
        input_data = CreateWorkItemInput(
            title="Test Item", type_name="Issue", group_id="test/group"
        )

        assert input_data.hierarchy_widget is None
        assert input_data.title == "Test Item"

    def test_hierarchy_widget_with_wrong_key_type_validation(self):
        """Test that Pydantic validates the hierarchy_widget structure."""
        # This should work - correct key
        input_data = CreateWorkItemInput(
            title="Test Item",
            type_name="Issue",
            group_id="test/group",
            hierarchy_widget={"parent_id": "gid://gitlab/WorkItem/123"},
        )
        assert input_data.hierarchy_widget == {"parent_id": "gid://gitlab/WorkItem/123"}

    def test_hierarchy_widget_type_validation(self):
        """Test that hierarchy_widget must be a dict with specific structure."""
        # Test with valid structure
        input_data = CreateWorkItemInput(
            title="Test Item",
            type_name="Issue",
            group_id="test/group",
            hierarchy_widget={"parent_id": "some_value"},
        )
        assert input_data.hierarchy_widget == {"parent_id": "some_value"}


class TestLinkedItemsWidget:
    """linked_items_widget maps to workItemCreate's linkedItemsWidget input."""

    def test_builds_blocked_by_links(self):
        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(
            {
                "title": "Tail",
                "type_name": "Task",
                "linked_items_widget": {
                    "link_type": "BLOCKED_BY",
                    "work_items_ids": [
                        "gid://gitlab/WorkItem/1",
                        "gid://gitlab/WorkItem/2",
                    ],
                },
            }
        )

        assert input_data["linkedItemsWidget"] == {
            "linkType": "BLOCKED_BY",
            "workItemsIds": ["gid://gitlab/WorkItem/1", "gid://gitlab/WorkItem/2"],
        }
        assert not warnings

    @pytest.mark.parametrize(
        "widget,warning",
        [
            (
                {"link_type": "BLOCKED_BY", "work_items_ids": ["123"]},
                "Invalid work_items_ids",
            ),
            (
                {
                    "link_type": "BLOCKED_BY",
                    "work_items_ids": ["gid://gitlab/WorkItem/1\n"],
                },
                "Invalid work_items_ids",
            ),
            (
                {
                    "link_type": "DUPLICATES",
                    "work_items_ids": ["gid://gitlab/WorkItem/1"],
                },
                "Invalid link_type",
            ),
            (
                {"link_type": "BLOCKED_BY", "work_items_ids": []},
                "must contain 'work_items_ids'",
            ),
            (
                {
                    "link_type": "BLOCKED_BY",
                    "work_items_ids": [f"gid://gitlab/WorkItem/{i}" for i in range(11)],
                },
                "at most 10",
            ),
            ("BLOCKED_BY", "must be a dictionary"),
        ],
    )
    def test_invalid_widget_adds_no_link(self, widget, warning):
        input_data, warnings = WorkItemBaseTool._build_work_item_input_fields(
            {"title": "Tail", "type_name": "Task", "linked_items_widget": widget}
        )

        assert "linkedItemsWidget" not in input_data
        assert any(warning in w for w in warnings), warnings

    def test_create_work_item_input_does_not_expose_the_widget(self):
        # Only workplan_publish_tracks writes links, through _create_work_item.
        assert "linked_items_widget" not in CreateWorkItemInput.model_fields

    @pytest.mark.asyncio
    async def test_create_sends_the_widget(
        self,
        gitlab_client_mock,
        metadata,
        created_work_item_data_fixture,
        work_item_type_data_fixture,
    ):
        gitlab_client_mock.graphql.side_effect = [
            work_item_type_data_fixture,
            {
                "workItemCreate": {
                    "workItem": created_work_item_data_fixture,
                    "errors": [],
                }
            },
        ]

        tool = CreateWorkItem(description="create work item", metadata=metadata)
        await tool._create_work_item(
            ResolvedParent(type="project", full_path="namespace/project"),
            "Task",
            {
                "title": "Tail",
                "type_name": "Task",
                "linked_items_widget": {
                    "link_type": "BLOCKED_BY",
                    "work_items_ids": ["gid://gitlab/WorkItem/7"],
                },
            },
        )

        gql_input = gitlab_client_mock.graphql.call_args_list[1][0][1]["input"]
        assert gql_input["linkedItemsWidget"] == {
            "linkType": "BLOCKED_BY",
            "workItemsIds": ["gid://gitlab/WorkItem/7"],
        }


@pytest.mark.asyncio
async def test_create_work_item_message_gives_the_url(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    """A bare ``#42`` links to the project the user is viewing, not the one the work item was created in (#2044)."""
    created = {
        **created_work_item_data_fixture,
        "webUrl": "https://gitlab.com/other-group/other-project/-/work_items/42",
    }
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)
    response = await tool._arun(
        project_id="other-group/other-project", title="New Work Item", type_name="Issue"
    )

    message = json.loads(response)["message"]
    assert "https://gitlab.com/other-group/other-project/-/work_items/42" in message
    mutation = gitlab_client_mock.graphql.call_args_list[1][0][0]
    assert "webUrl" in mutation
    # The ai_workflows token can't read WorkItem.reference, and asking for it nulls the whole work item.
    assert "reference" not in mutation


@pytest.mark.asyncio
async def test_create_work_item_message_without_a_url_stays_as_it_was(
    gitlab_client_mock,
    metadata,
    created_work_item_data_fixture,
    work_item_type_data_fixture,
):
    gitlab_client_mock.graphql.side_effect = [
        work_item_type_data_fixture,
        {"workItemCreate": {"workItem": created_work_item_data_fixture, "errors": []}},
    ]

    tool = CreateWorkItem(description="create work item", metadata=metadata)
    response = await tool._arun(
        project_id="namespace/project", title="New Work Item", type_name="Issue"
    )

    assert (
        json.loads(response)["message"]
        == "Work item 'New Work Item' created successfully."
    )
