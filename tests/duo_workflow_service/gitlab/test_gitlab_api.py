from unittest.mock import AsyncMock

import pytest

from duo_workflow_service.errors.typing import InvalidWorkflowIdException
from duo_workflow_service.gitlab.gitlab_api import (
    extract_default_branch_from_project_repository,
    extract_id_from_global_id,
    fetch_workflow_and_container_data,
)
from duo_workflow_service.gitlab.schema import PromptInjectionProtectionLevel


@pytest.fixture(name="workflow_and_project_data")
def workflow_and_project_data_fixture():
    return {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/789",
                    "project": {
                        "id": "gid://gitlab/Project/789",
                        "name": "no-languages-project",
                        "description": "Project without languages field",
                        "httpUrlToRepo": "http://example.com/no-lang-project.git",
                        "webUrl": "http://example.com/no-lang-project",
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }


def test_extract_id_from_global_id():
    # Test with GraphQL format project ID
    assert extract_id_from_global_id("gid://gitlab/Project/123") == 123

    # Test with numeric string project ID
    assert extract_id_from_global_id("456") == 456

    # Test with string and hash
    assert extract_id_from_global_id("#123") == 123

    # Test with missing project ID
    assert extract_id_from_global_id(None) == 0

    # Test with empty string project ID
    assert extract_id_from_global_id("") == 0

    # Test with non-numeric project ID that can't be converted
    with pytest.raises(ValueError):
        extract_id_from_global_id("not-a-number")


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_success():
    gitlab_client = AsyncMock()
    # Mock GraphQL response
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [
                            {"name": "Python", "share": 75.5},
                            {"name": "JavaScript", "share": 24.5},
                        ],
                        "statisticsDetailsPaths": {
                            "repository": "https://example.com/test-project/-/tree/main",
                        },
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": ["read_repository", "write_repository"],
                    "preApprovedAgentPrivilegesNames": ["read_repository"],
                    "mcpEnabled": True,
                    "incrementalCheckpointsEnabled": True,
                    "allowAgentToRequestUser": True,
                    "latestCheckpoint": {"checkpoint": "{}"},
                }
            ]
        }
    }

    workflow_id = "111"
    project, namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    # Verify GraphQL call
    gitlab_client.graphql.assert_called_once()
    call_args = gitlab_client.graphql.call_args[0]
    assert isinstance(call_args[0], str)
    assert call_args[1] == {
        "workflowId": f"gid://gitlab/Ai::DuoWorkflows::Workflow/{workflow_id}"
    }

    # Verify project data
    assert project["id"] == 123
    assert project["description"] == "Test Project"
    assert project["name"] == "test-project"
    assert project["http_url_to_repo"] == "http://example.com/test-project.git"
    assert project["web_url"] == "http://example.com/test-project"
    assert project["languages"] == [
        {"name": "Python", "share": 75.5},
        {"name": "JavaScript", "share": 24.5},
    ]
    assert project["default_branch"] == "main"
    assert namespace is None

    # Verify workflow config
    assert workflow_config["workflow_id"] == workflow_id
    assert workflow_config["agent_privileges_names"] == [
        "read_repository",
        "write_repository",
    ]
    assert workflow_config["pre_approved_agent_privileges_names"] == ["read_repository"]
    assert workflow_config["workflow_status"] == "created"
    assert workflow_config["mcp_enabled"] is True
    assert workflow_config["incremental_checkpoints_enabled"] is True
    assert workflow_config["allow_agent_to_request_user"] is True
    assert workflow_config["latest_checkpoint"] == {"checkpoint": "{}"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("user", "expected"),
    [
        ({"username": "jane.doe", "human": True}, "jane.doe"),
        ({"username": "duo-developer", "human": False}, None),
        # GitLab before the ai_workflows scope on `human` returns null for it.
        ({"username": "jane.doe", "human": None}, None),
        (None, None),
    ],
)
async def test_fetch_workflow_and_container_data_session_owner(user, expected):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                    },
                    "user": user,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "111"
    )

    assert workflow_config["session_owner_username"] == expected


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_no_workflow():
    gitlab_client = AsyncMock()

    # Mock empty response
    gitlab_client.graphql.return_value = {"duoWorkflowWorkflows": {"nodes": []}}

    workflow_id = "abc-123"
    with pytest.raises(
        InvalidWorkflowIdException,
        match=f"No workflow found for workflow ID: {workflow_id}",
    ):
        await fetch_workflow_and_container_data(gitlab_client, workflow_id)

    # Verify GraphQL call
    gitlab_client.graphql.assert_called_once()


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_graphql_workflow_not_found_error():
    """Test that GraphQL 'Workflow not found' error is converted to InvalidWorkflowIdError."""
    gitlab_client = AsyncMock()

    gitlab_client.graphql.side_effect = Exception(
        "GraphQL errors: [{'message': 'Workflow not found'}]"
    )

    workflow_id = "invalid-id"
    with pytest.raises(
        InvalidWorkflowIdException,
        match="Workflow not found",
    ):
        await fetch_workflow_and_container_data(gitlab_client, workflow_id)

    gitlab_client.graphql.assert_called_once()


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_graphql_other_error():
    """Test that other GraphQL errors are not converted to InvalidWorkflowIdError."""
    gitlab_client = AsyncMock()

    gitlab_client.graphql.side_effect = Exception(
        "GraphQL errors: [{'message': 'Something else'}]"
    )

    workflow_id = "valid-id"
    with pytest.raises(Exception, match="GraphQL errors"):
        await fetch_workflow_and_container_data(gitlab_client, workflow_id)

    gitlab_client.graphql.assert_called_once()


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_with_empty_languages():
    gitlab_client = AsyncMock()
    # Mock GraphQL response with empty languages
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/456",
                    "project": {
                        "id": "gid://gitlab/Project/456",
                        "name": "empty-languages-project",
                        "description": "Project with no languages",
                        "httpUrlToRepo": "http://example.com/empty-project.git",
                        "webUrl": "http://example.com/empty-project",
                        "languages": [],
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    workflow_id = "456"
    project, namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    # Verify project data with empty languages
    assert project["id"] == 456
    assert project["languages"] == []
    assert namespace is None
    # incrementalCheckpointsEnabled is absent from the response (as with GitLab
    # < 19.2 query variants); it must default to False.
    assert workflow_config["incremental_checkpoints_enabled"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "source_type,expected",
    [
        ("MERGE_REQUEST_CODE_CONFLICT", "merge_request_code_conflict"),
        (None, None),
    ],
)
async def test_fetch_workflow_and_container_data_source_type(source_type, expected):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "webUrl": "http://example.com/test-project",
                    },
                    "sourceType": source_type,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["source_type"] == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "kwargs,expected_variables",
    [
        ({}, {}),
        ({"with_tool_access_policies": True}, {"withToolAccessPolicies": True}),
        (
            {"with_tool_access_policies": True, "tool_access_policies_project_id": 7},
            {"withToolAccessPolicies": True, "projectId": "gid://gitlab/Project/7"},
        ),
        ({"tool_access_policies_project_id": 7}, {}),
    ],
    ids=["not_requested", "requested", "requested_for_a_project", "project_only"],
)
async def test_fetch_workflow_and_container_data_tool_access_policies(
    kwargs, expected_variables
):
    policies = {"allow": ["read_file"], "ask": [], "deny": ["run_command"]}
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "webUrl": "http://example.com/test-project",
                    },
                    "toolAccessPolicies": policies,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123", **kwargs
    )

    assert gitlab_client.graphql.call_args[0][1] == {
        "workflowId": "gid://gitlab/Ai::DuoWorkflows::Workflow/123",
        **expected_variables,
    }
    assert workflow_config["tool_access_policies"] == policies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "typed,expected",
    [
        (
            {
                "allow": ["read_file"],
                "ask": ["get_issue"],
                "deny": ["run_command"],
                "ceiling": True,
                "promote": ["edit_file"],
                "firstPartyTools": [{"name": "mcp__duo__review", "permission": "ASK"}],
            },
            {
                "allow": ["read_file"],
                "ask": ["get_issue"],
                "deny": ["run_command"],
                "ceiling": True,
                "promote": ["edit_file"],
                "first_party_tools": {"mcp__duo__review": "ask"},
            },
        ),
        (
            {
                "allow": [],
                "ask": [],
                "deny": [],
                "ceiling": None,
                "promote": None,
                "firstPartyTools": None,
            },
            {"allow": [], "ask": [], "deny": []},
        ),
        (None, None),
        (
            {"allow": [], "ask": [], "deny": [], "firstPartyTools": []},
            {"allow": [], "ask": [], "deny": [], "first_party_tools": {}},
        ),
        (
            {"allow": [], "ask": [], "deny": [], "firstPartyTools": [{"name": "x"}]},
            {"allow": [], "ask": [], "deny": [], "first_party_tools": [{"name": "x"}]},
        ),
        (
            {"allow": [], "ask": [], "deny": [], "firstPartyTools": "x"},
            {"allow": [], "ask": [], "deny": [], "first_party_tools": "x"},
        ),
        (
            {"allow": [], "ask": [], "deny": [], "firstPartyTools": ["x"]},
            {"allow": [], "ask": [], "deny": [], "first_party_tools": ["x"]},
        ),
        (
            {
                "allow": [],
                "ask": [],
                "deny": [],
                "firstPartyTools": [{"name": "x", "permission": None}],
            },
            {
                "allow": [],
                "ask": [],
                "deny": [],
                "first_party_tools": [{"name": "x", "permission": None}],
            },
        ),
    ],
    ids=[
        "full",
        "nulls_left_out",
        "null_policy",
        "empty_first_party_tools",
        "first_party_tool_without_permission",
        "first_party_tools_not_a_list",
        "first_party_tool_not_an_object",
        "first_party_tool_with_null_permission",
    ],
)
async def test_fetch_workflow_and_container_data_typed_tool_access_policy(
    typed, expected
):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "webUrl": "http://example.com/test-project",
                    },
                    "toolAccessPolicy": typed,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123", with_tool_access_policies=True
    )

    assert workflow_config["tool_access_policies"] == expected


@pytest.mark.asyncio
async def test_fetch_workflow_and_project_data_with_missing_languages(
    workflow_and_project_data,
):
    gitlab_client = AsyncMock()
    # Mock GraphQL response without languages field
    gitlab_client.graphql.return_value = workflow_and_project_data


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_with_missing_languages():
    gitlab_client = AsyncMock()
    # Mock GraphQL response without languages field
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/789",
                    "project": {
                        "id": "gid://gitlab/Project/789",
                        "name": "no-languages-project",
                        "description": "Project without languages field",
                        "httpUrlToRepo": "http://example.com/no-lang-project.git",
                        "webUrl": "http://example.com/no-lang-project",
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    workflow_id = "789"
    project, _namespace, _workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    # Verify project data with missing languages defaults to empty list
    assert project["id"] == 789
    assert project["languages"] == []


@pytest.mark.asyncio
async def test_fetch_workflow_and_project_data_with_missing_repository(
    workflow_and_project_data,
):
    gitlab_client = AsyncMock()
    # Mock GraphQL response without repository field
    gitlab_client.graphql.return_value = workflow_and_project_data

    workflow_id = "1"
    project, namespace, _workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    assert project["id"] == 789
    assert project["default_branch"] is None
    assert namespace is None


@pytest.mark.asyncio
async def test_fetch_namespace_level_workflow():
    gitlab_client = AsyncMock()
    # Mock GraphQL response
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": None,
                    "project": None,
                    "namespaceId": "gid://gitlab/Type::Namespace/123",
                    "namespace": {
                        "id": "gid://gitlab/Group/123",
                        "name": "test-group",
                        "description": "Test Group",
                        "webUrl": "http://example.com/test-group",
                    },
                    "agentPrivilegesNames": ["read_repository", "write_repository"],
                    "preApprovedAgentPrivilegesNames": ["read_repository"],
                    "mcpEnabled": True,
                    "allowAgentToRequestUser": True,
                    "latestCheckpoint": {"checkpoint": "{}"},
                }
            ]
        }
    }

    workflow_id = "111"
    project, namespace, _workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    # Verify GraphQL call
    gitlab_client.graphql.assert_called_once()
    call_args = gitlab_client.graphql.call_args[0]
    assert isinstance(call_args[0], str)
    assert call_args[1] == {
        "workflowId": f"gid://gitlab/Ai::DuoWorkflows::Workflow/{workflow_id}"
    }

    # Verify project data
    assert namespace["id"] == 123
    assert namespace["description"] == "Test Group"
    assert namespace["name"] == "test-group"
    assert namespace["web_url"] == "http://example.com/test-group"
    assert project is None


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_with_exclusion_rules():
    """Test that exclusion rules are included when available in the response."""
    gitlab_client = AsyncMock()

    # Mock GraphQL response with exclusion rules
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                        "duoContextExclusionSettings": {
                            "exclusionRules": ["*.secret", ".env"]
                        },
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    workflow_id = "123"
    project, _namespace, _workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    # Verify that exclusion rules are included
    assert project["exclusion_rules"] is not None
    assert len(project["exclusion_rules"]) == 2
    assert project["exclusion_rules"][0] == "*.secret"
    assert project["exclusion_rules"][1] == ".env"


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_without_exclusion_rules():
    """Test that exclusion rules default to empty list when not present."""
    gitlab_client = AsyncMock()

    # Mock GraphQL response without exclusion rules
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    workflow_id = "123"
    project, _namespace, _workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, workflow_id
    )

    # Verify that exclusion rules default to empty list
    assert project["exclusion_rules"] == []


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_with_flow_enablement():
    """Test that duoWorkflowStatusCheck values are read into the workflow config."""
    gitlab_client = AsyncMock()

    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                        "duoWorkflowStatusCheck": {
                            "foundationalFlowsEnabled": False,
                            "enabledFoundationalFlows": ["code_review/v1"],
                        },
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _project, _namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["features"]["foundational_flows"] == {
        "enabled": False,
        "enabled_flows": ["code_review/v1"],
    }


@pytest.mark.asyncio
async def test_fetch_workflow_and_container_data_without_flow_enablement():
    """Test that flow enablement defaults to True when duoWorkflowStatusCheck is absent."""
    gitlab_client = AsyncMock()

    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _project, _namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["features"]["foundational_flows"] == {
        "enabled": True,
        "enabled_flows": None,
    }


@pytest.mark.asyncio
async def test_fetch_workflow_with_prompt_injection_protection_level_from_namespace():
    """Test that prompt injection protection level is parsed from workflow namespace.aiSettings."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                    },
                    "namespaceId": "gid://gitlab/Group/123",
                    "namespace": {
                        "id": "gid://gitlab/Group/123",
                        "name": "test-group",
                        "description": "Test Group",
                        "webUrl": "http://example.com/test-group",
                        "aiSettings": {"promptInjectionProtectionLevel": "INTERRUPT"},
                    },
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _project, _namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert (
        workflow_config["prompt_injection_protection_level"]
        == PromptInjectionProtectionLevel.INTERRUPT
    )


@pytest.mark.asyncio
async def test_fetch_workflow_with_prompt_injection_protection_level_from_project_namespace():
    """Test fallback: when workflow has no namespace, aiSettings is read from project.namespace."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                        "namespace": {
                            "aiSettings": {
                                "promptInjectionProtectionLevel": "NO_CHECKS"
                            }
                        },
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _project, _namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert (
        workflow_config["prompt_injection_protection_level"]
        == PromptInjectionProtectionLevel.NO_CHECKS
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_namespace, expected_level",
    [
        pytest.param(
            {
                "id": "gid://gitlab/Group/123",
                "name": "test-group",
                "description": "Test Group",
                "webUrl": "http://example.com/test-group",
                "aiSettings": {"promptInjectionProtectionLevel": "INTERRUPT"},
            },
            PromptInjectionProtectionLevel.INTERRUPT,
            id="null_project_namespace_falls_back_to_workflow_namespace",
        ),
        pytest.param(
            None,
            PromptInjectionProtectionLevel.LOG_ONLY,
            id="null_project_namespace_and_null_workflow_namespace_defaults_to_log_only",
        ),
    ],
)
async def test_fetch_workflow_prompt_injection_with_null_project_namespace(
    workflow_namespace, expected_level
):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                        "namespace": None,  # when GraphQL returns null for parent namespace
                    },
                    "namespaceId": (
                        "gid://gitlab/Group/123" if workflow_namespace else None
                    ),
                    "namespace": workflow_namespace,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["prompt_injection_protection_level"] == expected_level


@pytest.mark.asyncio
async def test_fetch_workflow_protection_level_defaults_to_log_only():
    """Test that protection level defaults to LOG_ONLY when not specified."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _project, _namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert (
        workflow_config["prompt_injection_protection_level"]
        == PromptInjectionProtectionLevel.LOG_ONLY
    )


@pytest.mark.asyncio
async def test_fetch_workflow_18_2_query_uses_first_checkpoint():
    """Test that GitLab 18.2 query uses firstCheckpoint and sets first_checkpoint in config."""
    gitlab_client = AsyncMock()
    # Mock GraphQL response for GitLab 18.2 (uses firstCheckpoint)
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                    },
                    "agentPrivilegesNames": ["read_repository"],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "firstCheckpoint": {"checkpoint": "{}"},
                }
            ]
        }
    }

    project, namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    # Verify that first_checkpoint is set from the 18.2 query response
    assert workflow_config["first_checkpoint"] == {"checkpoint": "{}"}
    # Verify that latest_checkpoint is None (not in 18.2 response)
    assert workflow_config["latest_checkpoint"] is None
    assert project["id"] == 123
    assert namespace is None


@pytest.mark.asyncio
async def test_fetch_workflow_18_3_plus_query_uses_latest_checkpoint():
    """Test that GitLab 18.3+ query uses latestCheckpoint and sets latest_checkpoint in config."""
    gitlab_client = AsyncMock()
    # Mock GraphQL response for GitLab 18.3+ (uses latestCheckpoint)
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                        "duoContextExclusionSettings": {"exclusionRules": []},
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": ["read_repository"],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": {
                        "threadTs": "latest-id",
                        "parentTs": None,
                        "metadata": {},
                        "checkpoint": "{}",
                    },
                }
            ]
        }
    }

    project, namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    # Verify that latest_checkpoint is set from the 18.3+ query response
    assert workflow_config["latest_checkpoint"] == {
        "threadTs": "latest-id",
        "parentTs": None,
        "metadata": {},
        "checkpoint": "{}",
    }
    # Verify that first_checkpoint is None (not in 18.3+ response)
    assert workflow_config["first_checkpoint"] is None
    assert project["id"] == 123
    assert namespace is None


@pytest.mark.asyncio
async def test_fetch_workflow_19_0_plus_query_uses_compressed_latest_checkpoint():
    """Test that GitLab 19.0+ query response includes compressedCheckpoint in latestCheckpoint."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test-project.git",
                        "webUrl": "http://example.com/test-project",
                        "languages": [{"name": "Python", "share": 100.0}],
                        "duoContextExclusionSettings": {"exclusionRules": []},
                    },
                    "namespaceId": None,
                    "namespace": None,
                    "agentPrivilegesNames": ["read_repository"],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": {
                        "threadTs": "latest-id",
                        "parentTs": None,
                        "metadata": "{}",
                        "compressedCheckpoint": "compressed-data",
                    },
                }
            ]
        }
    }

    project, namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    # Verify that latest_checkpoint contains compressedCheckpoint instead of checkpoint
    assert workflow_config["latest_checkpoint"] == {
        "threadTs": "latest-id",
        "parentTs": None,
        "metadata": "{}",
        "compressedCheckpoint": "compressed-data",
    }
    assert "checkpoint" not in workflow_config["latest_checkpoint"]
    assert workflow_config["first_checkpoint"] is None
    assert project["id"] == 123
    assert namespace is None


@pytest.mark.asyncio
async def test_protection_level_defaults_to_log_only_when_ai_settings_missing():
    """GitLab < 18.8: namespace exists but aiSettings missing, defaults to LOG_ONLY."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": None,
                    "project": None,
                    "namespaceId": "gid://gitlab/Group/123",
                    "namespace": {
                        "id": "gid://gitlab/Group/123",
                        "name": "test-group",
                        "description": "Test Group",
                        "webUrl": "http://example.com/test-group",
                        # No aiSettings field - simulates GitLab < 18.8
                    },
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _project, _namespace, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert (
        workflow_config["prompt_injection_protection_level"]
        == PromptInjectionProtectionLevel.LOG_ONLY
    )


@pytest.mark.parametrize(
    "repository_str, expected",
    [
        ("https://example.com/project/-/tree/main", "main"),
        ("https://example.com/project/-/tree/develop", "develop"),
        ("https://example.com/project/-/tree/feature/my-branch", "feature/my-branch"),
        # No default branch in the path
        ("https://example.com/project", None),
        ("https://example.com/project/-/tree/", None),
        # Empty / missing
        ("", None),
        (None, None),
    ],
)
def test_extract_default_branch_from_project_repository(repository_str, expected):
    workflow = {}
    if repository_str is not None:
        workflow = {
            "project": {"statisticsDetailsPaths": {"repository": repository_str}}
        }

    assert extract_default_branch_from_project_repository(workflow) == expected


def _root_namespace(web_search_enabled):
    settings = (
        {} if web_search_enabled is None else {"webSearchEnabled": web_search_enabled}
    )
    return {"rootNamespace": {"aiSettings": settings}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "project_namespace, workflow_namespace, expected",
    [
        pytest.param(_root_namespace(True), None, True, id="group_allows"),
        pytest.param(_root_namespace(False), None, False, id="group_forbids"),
        pytest.param(
            None, _root_namespace(False), False, id="falls_back_to_workflow_namespace"
        ),
        pytest.param(_root_namespace(None), None, False, id="field_missing"),
        pytest.param(None, None, False, id="no_container"),
    ],
)
async def test_fetch_workflow_web_search_allowed_for_group(
    project_namespace, workflow_namespace, expected
):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                        "namespace": project_namespace,
                    },
                    "namespaceId": None,
                    "namespace": workflow_namespace,
                    "webSearchEnabled": True,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["web_search_allowed_for_group"] is expected
    assert workflow_config["web_search_enabled"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "web_search_allowed, group_value, expected",
    [
        pytest.param(True, False, True, id="resolved_allows_over_group"),
        pytest.param(False, True, False, id="resolved_forbids_over_group"),
        pytest.param(None, True, True, id="null_falls_back_to_group_allows"),
        pytest.param(None, False, False, id="null_falls_back_to_group_forbids"),
        pytest.param(None, None, False, id="null_and_no_group_value"),
    ],
)
async def test_fetch_workflow_web_search_allowed_resolved_by_gitlab(
    web_search_allowed, group_value, expected
):
    """GitLab >= 19.6 returns webSearchAllowed; older versions strip it to null and DWS reads the group setting."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                        "namespace": _root_namespace(group_value),
                    },
                    "namespaceId": None,
                    "webSearchEnabled": True,
                    "webSearchAllowed": web_search_allowed,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["web_search_allowed_for_group"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_fields, expected",
    [
        pytest.param({"fileAttachmentsAllowed": True}, True, id="allowed"),
        pytest.param({"fileAttachmentsAllowed": False}, False, id="not_allowed"),
        pytest.param({"fileAttachmentsAllowed": None}, False, id="null_from_schema"),
        pytest.param({}, False, id="field_missing"),
    ],
)
async def test_fetch_workflow_file_attachments_allowed(workflow_fields, expected):
    """Fails closed: GitLab before 19.6 strips the field, and no admin there could have allowed attachments."""
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                    },
                    "namespaceId": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "mcpEnabled": False,
                    "allowAgentToRequestUser": False,
                    "latestCheckpoint": None,
                    **workflow_fields,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["file_attachments_allowed"] is expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "workflow_fields, expected",
    [
        pytest.param(
            {"webSearchDeniedDomains": ["evil.com"]}, ["evil.com"], id="denylist"
        ),
        pytest.param({"webSearchDeniedDomains": None}, [], id="null_from_schema"),
        # GitLab < 19.7 strips the field, so search stays unrestricted as before.
        pytest.param({}, [], id="field_missing"),
    ],
)
async def test_fetch_workflow_web_search_denied_domains(workflow_fields, expected):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/123",
                    "project": {
                        "id": "gid://gitlab/Project/123",
                        "name": "test-project",
                        "description": "Test Project",
                        "httpUrlToRepo": "http://example.com/test.git",
                        "webUrl": "http://example.com/test",
                    },
                    "namespaceId": None,
                    "agentPrivilegesNames": [],
                    "preApprovedAgentPrivilegesNames": [],
                    "latestCheckpoint": None,
                    **workflow_fields,
                }
            ]
        }
    }

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "123"
    )

    assert workflow_config["web_search_denied_domains"] == expected


def _workflow_response(project=None, namespace=None):
    return {
        "duoWorkflowWorkflows": {
            "nodes": [
                {
                    "statusName": "created",
                    "projectId": "gid://gitlab/Project/1" if project else None,
                    "project": project,
                    "namespaceId": "gid://gitlab/Namespace/2" if namespace else None,
                    "namespace": namespace,
                }
            ]
        }
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("project", "namespace", "expected_root"),
    [
        # Project, with and without a root, and a nested root.
        (
            {"webUrl": "https://host/git/acme/app", "fullPath": "acme/app"},
            None,
            "/git",
        ),
        (
            {"webUrl": "https://host/a/b/acme/app/", "fullPath": "acme/app"},
            None,
            "/a/b",
        ),
        ({"webUrl": "https://gitlab.com/acme/app", "fullPath": "acme/app"}, None, ""),
        # A project whose group is named like the root is not mistaken for one.
        ({"webUrl": "https://host/git/git/app", "fullPath": "git/app"}, None, "/git"),
        ({"webUrl": "https://host/git/app", "fullPath": "git/app"}, None, ""),
        # Group namespace: `<root>/groups/<fullPath>`.
        (
            None,
            {"webUrl": "https://host/git/groups/acme/sub", "fullPath": "acme/sub"},
            "/git",
        ),
        (
            None,
            {"webUrl": "https://host/groups/acme/sub", "fullPath": "acme/sub"},
            "",
        ),
        # User namespace: `<root>/<fullPath>`.
        (None, {"webUrl": "https://host/git/jane", "fullPath": "jane"}, "/git"),
        (None, {"webUrl": "https://host/jane", "fullPath": "jane"}, ""),
        # Suffix mismatch and missing fullPath: never guess.
        ({"webUrl": "https://host/git/acme/other", "fullPath": "acme/app"}, None, ""),
        (None, {"webUrl": "https://host/git/other", "fullPath": "jane"}, ""),
        ({"webUrl": "https://host/git/acme/app"}, None, ""),
    ],
)
async def test_fetch_workflow_and_container_data_relative_url_root(
    project, namespace, expected_root
):
    gitlab_client = AsyncMock()
    gitlab_client.graphql.return_value = _workflow_response(project, namespace)

    _, _, workflow_config = await fetch_workflow_and_container_data(
        gitlab_client, "111"
    )

    assert workflow_config["gitlab_relative_url_root"] == expected_root
