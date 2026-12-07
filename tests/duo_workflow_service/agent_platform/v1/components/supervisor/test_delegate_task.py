"""What the ``delegate_task`` tool tells the LLM about itself."""

import pytest
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from duo_workflow_service.agent_platform.v1.components.supervisor.delegate_task import (
    DelegateTask,
    build_delegate_task_model,
)


@pytest.fixture(name="tool_schema")
def tool_schema_fixture():
    """The tool exactly as it is handed to the model."""
    return convert_to_openai_tool(
        build_delegate_task_model(
            [{"name": "developer", "description": "Writes code."}]
        )
    )["function"]


class TestToolDescription:
    def test_the_delegation_constraints_reach_the_llm(self, tool_schema):
        """The rules are only enforced by the model obeying them, so a tool description
        that never arrives silently drops them: the tool still works, and nothing fails.

        Asserted on the converted schema rather than on ``tool_description``, because
        that is the payload the provider is sent.
        """
        description = tool_schema["description"]

        assert "once per turn" in description
        assert "only** tool call in the turn" in description

    def test_the_description_is_declared_rather_than_taken_from_the_docstring(
        self, tool_schema
    ):
        """The docstring addresses the reader of the file; only ``tool_description`` is spent as prompt tokens and read
        as an instruction."""
        assert tool_schema["description"] == DelegateTask.tool_description
        assert tool_schema["description"] != DelegateTask.__doc__


class TestSubagentNames:
    @pytest.mark.parametrize(
        ("model", "expected"),
        [
            pytest.param(
                build_delegate_task_model(
                    [
                        {"name": "developer", "description": "Writes code."},
                        {"name": "tester", "description": "Runs tests."},
                    ]
                ),
                ["developer", "tester"],
                id="built_model",
            ),
            pytest.param(DelegateTask, [], id="base_class"),
        ],
    )
    def test_lists_the_names_subagent_name_accepts(self, model, expected):
        assert model.subagent_names() == expected


class TestPrompt:
    @pytest.mark.parametrize("prompt", ["", " \n\t"], ids=["empty", "whitespace"])
    def test_a_blank_prompt_is_rejected(self, prompt):
        """A subagent that is given no instructions has nothing to act on."""
        with pytest.raises(ValidationError, match="prompt must not be blank"):
            DelegateTask(subagent_name="developer", prompt=prompt)
