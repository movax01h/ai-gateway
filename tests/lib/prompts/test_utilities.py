"""Tests for lib/prompts/utilities module."""

import contextvars

import pytest
from jinja2 import DictLoader
from jinja2.sandbox import SandboxedEnvironment
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from lib.prompts.utilities import (
    ResolvedPromptTemplate,
    merge_leading_system_messages,
    prompt_template_to_messages,
    render_security_block,
)
from lib.session_owner import set_session_owner_username
from lib.session_owner.prompt import render_session_owner_block


class TestMergeLeadingSystemMessages:
    @pytest.mark.parametrize(
        ("messages", "expected"),
        [
            (
                [SystemMessage("a"), SystemMessage("b"), HumanMessage("hi")],
                [SystemMessage("a\n\nb"), HumanMessage("hi")],
            ),
            (
                [SystemMessage("a"), HumanMessage("hi")],
                [SystemMessage("a"), HumanMessage("hi")],
            ),
            # Only the leading run merges: history keeps its own messages.
            (
                [SystemMessage("a"), HumanMessage("hi"), SystemMessage("later")],
                [SystemMessage("a"), HumanMessage("hi"), SystemMessage("later")],
            ),
            ([HumanMessage("hi")], [HumanMessage("hi")]),
        ],
    )
    def test_merges_only_the_leading_run(self, messages, expected):
        result = merge_leading_system_messages(ChatPromptValue(messages=messages))

        assert result.to_messages() == expected

    def test_keeps_security_block_of_extends_template(self):
        """Merging rendered messages keeps the block that Jinja drops when appended to an ``{% extends %}`` source."""
        env = SandboxedEnvironment(
            loader=DictLoader({"base.jinja": "BASE {% block body %}{% endblock %}"})
        )
        child = "{% extends 'base.jinja' %}{% block body %}child{% endblock %}"
        security = render_security_block()

        assert security not in env.from_string(child + security).render()

        rendered = ChatPromptValue(
            messages=[
                SystemMessage(env.from_string(child).render()),
                SystemMessage(security),
            ]
        )
        merged = merge_leading_system_messages(rendered).to_messages()

        assert merged == [SystemMessage("BASE child\n\n" + security)]


class TestPromptTemplateToMessages:
    """Tests for prompt_template_to_messages function."""

    def test_basic_message_conversion(self):
        """Test conversion of basic role -> content mapping."""
        tpl = {
            "system": "You are a helpful assistant",
            "user": "Hello!",
        }

        result = prompt_template_to_messages(tpl)

        assert len(result) == 4
        assert result[0] == ("system", "You are a helpful assistant")
        assert result[1] == ("system", render_security_block())
        assert result[2] == ("user", "Hello!")
        assert isinstance(result[3], MessagesPlaceholder)
        assert result[3].variable_name == "history"
        assert result[3].optional is True

    def test_placeholder_conversion(self):
        """Test that 'placeholder' role creates a MessagesPlaceholder."""
        tpl = {
            "system": "You are a helpful assistant",
            "placeholder": "history",
            "user": "Hello!",
        }

        result = prompt_template_to_messages(tpl)

        assert len(result) == 4
        assert result[0] == ("system", "You are a helpful assistant")
        assert result[1] == ("system", render_security_block())
        assert isinstance(result[2], MessagesPlaceholder)
        assert result[2].variable_name == "history"
        assert result[3] == ("user", "Hello!")

    def test_empty_template(self):
        """Test handling of empty template."""
        tpl: dict[str, str] = {}

        result = prompt_template_to_messages(tpl)

        assert len(result) == 1
        assert isinstance(result[0], MessagesPlaceholder)
        assert result[0].variable_name == "history"
        assert result[0].optional is True

    def test_jinja_template_content(self):
        """Test that jinja template content is preserved."""
        tpl = {
            "system": "You are {{ role }}",
            "user": "{% if condition %}Hello{% else %}Goodbye{% endif %}",
        }

        result = prompt_template_to_messages(tpl)

        assert result[0] == ("system", "You are {{ role }}")
        assert result[1] == ("system", render_security_block())
        assert result[2] == (
            "user",
            "{% if condition %}Hello{% else %}Goodbye{% endif %}",
        )

    def test_different_roles(self):
        """Test various role types."""
        tpl = {
            "system": "System message",
            "assistant": "Assistant message",
            "human": "Human message",
            "user": "User message",
        }

        result = prompt_template_to_messages(tpl)

        assert len(result) == 6
        assert result[0] == ("system", "System message")
        assert result[1] == ("system", render_security_block())
        assert result[2] == ("assistant", "Assistant message")
        assert result[3] == ("human", "Human message")
        assert result[4] == ("user", "User message")
        assert isinstance(result[5], MessagesPlaceholder)
        assert result[5].variable_name == "history"
        assert result[5].optional is True

    def test_tool_output_security_added_once_after_first_system_message(self):
        """The security block is added once, as its own message right behind the first system message.

        It is the same in every session, so the prefix up to and including it can be read from the prompt cache. Session
        specific system content comes after it.
        """
        tpl = {
            "system_static": "Static system content",
            "system_dynamic": "Dynamic system content",
            "user": "Hello!",
        }

        result = prompt_template_to_messages(tpl)

        assert len(result) == 5
        assert result[0] == ("system_static", "Static system content")
        assert result[1] == ("system", render_security_block())
        assert result[2] == ("system_dynamic", "Dynamic system content")
        assert result[3] == ("user", "Hello!")
        assert isinstance(result[4], MessagesPlaceholder)
        assert result[4].variable_name == "history"
        assert result[4].optional is True

    @pytest.mark.parametrize("username", [None, "jane.doe", "john.roe"])
    def test_prefix_through_security_block_is_identical_across_sessions(self, username):
        """The messages up to and including the policy do not depend on the session or its owner."""
        tpl = {"system": ["Static part", "Dynamic part"], "user": "Hello!"}

        def run():
            if username:
                set_session_owner_username(username)
            return prompt_template_to_messages(tpl)

        result = contextvars.copy_context().run(run)

        assert result[:2] == [
            ("system", "Static part"),
            ("system", render_security_block()),
        ]

    def test_no_security_injection_when_disabled(self):
        tpl = {
            "system": "System content",
            "user": "Hello!",
        }

        result = prompt_template_to_messages(tpl, tool_output_security=False)

        assert result[0] == ("system", "System content")
        assert result[1] == ("user", "Hello!")

    def test_no_security_injection_without_system_role(self):
        """Test that security include is not added when there's no system role."""
        tpl = {
            "user": "Hello!",
            "assistant": "Hi there!",
        }

        result = prompt_template_to_messages(tpl)

        assert len(result) == 3
        assert result[0] == ("user", "Hello!")
        assert result[1] == ("assistant", "Hi there!")
        assert isinstance(result[2], MessagesPlaceholder)
        assert result[2].variable_name == "history"
        assert result[2].optional is True


class TestSessionOwnerBlock:
    @pytest.fixture(name="isolated_context")
    def isolated_context_fixture(self):
        return contextvars.copy_context()

    def test_security_block_is_static_and_names_no_session_owner(
        self, isolated_context
    ):
        def run():
            set_session_owner_username("jane.doe")
            return render_security_block()

        block = isolated_context.run(run)

        assert block == render_security_block()
        assert block.startswith("<tool_output_policy>")
        assert block.endswith("</tool_output_policy>")
        assert "session_owner" not in block
        assert "jane.doe" not in block

    def test_session_owner_block_has_fixed_tag_names(self, isolated_context):
        def run():
            set_session_owner_username("jane.doe")
            return render_session_owner_block()

        block = isolated_context.run(run)

        assert block.startswith("<session_owner>\n")
        assert block.endswith("\n</session_owner>")
        assert "This session belongs to the GitLab user @jane.doe." in block

    def test_is_absent_without_a_session_owner(self, isolated_context):
        assert isolated_context.run(render_session_owner_block) == ""

    def test_reaches_a_prompt_once_as_its_own_message_after_the_system_messages(
        self, isolated_context
    ):
        def run():
            set_session_owner_username("jane.doe")
            template = {"system": ["Static part", "Dynamic part"], "user": "Hi"}
            return prompt_template_to_messages(template)

        result = isolated_context.run(run)
        carrying = [
            i for i, message in enumerate(result) if "@jane.doe" in str(message)
        ]

        # After the policy (1) and the rest of the system messages (2), before the user message.
        assert carrying == [3]
        assert result[3][0] == "system"
        assert result[4] == ("user", "Hi")


class TestSecurityBlockIndex:
    @pytest.mark.parametrize(
        ("roles", "expected"),
        [
            ({"system": "a", "user": "b"}, 1),
            ({"system": ["a", "b"], "user": "c"}, 1),
            ({"user": "b"}, None),
        ],
    )
    def test_points_at_the_static_policy_message(self, roles, expected):
        resolved = ResolvedPromptTemplate(prefix=prompt_template_to_messages(roles))

        assert resolved.security_block_index == expected

    def test_is_none_when_security_is_off(self):
        prefix = prompt_template_to_messages(
            {"system": "a", "user": "b"}, tool_output_security=False
        )

        assert ResolvedPromptTemplate(prefix=prefix).security_block_index is None


class TestPromptTemplateToMessagesListSupport:
    """Tests for list[str] values in prompt_template_to_messages."""

    def test_list_system_expands_to_multiple_messages(self):
        """A list value for 'system' produces one message per element."""
        tpl = {"system": ["Static part", "Dynamic part"], "user": "Hello"}

        result = prompt_template_to_messages(tpl)

        assert result[0] == ("system", "Static part")
        assert result[1] == ("system", render_security_block())
        assert result[2] == ("system", "Dynamic part")
        assert result[3] == ("user", "Hello")

    def test_single_element_list_behaves_like_string(self):
        """A single-element list produces the same output as a plain string."""
        tpl_list = {"system": ["Only one"], "user": "Hi"}
        tpl_str = {"system": "Only one", "user": "Hi"}

        result_list = prompt_template_to_messages(tpl_list)
        result_str = prompt_template_to_messages(tpl_str)

        assert result_list == result_str

    def test_list_for_non_system_role_expands_correctly(self):
        """A list value for a non-system role expands without security injection."""
        tpl = {"user": ["Turn 1", "Turn 2"]}

        result = prompt_template_to_messages(tpl)

        assert result[0] == ("user", "Turn 1")
        assert result[1] == ("user", "Turn 2")

    def test_total_message_count_with_list_system(self):
        """Correct total number of messages when system is a two-element list."""
        tpl = {
            "system": ["Part 1", "Part 2"],
            "placeholder": "history",
            "user": "Hello",
        }

        result = prompt_template_to_messages(tpl)

        assert len(result) == 5
        assert isinstance(result[3], MessagesPlaceholder)


class TestAutoAddHistoryPlaceholder:
    """Tests for the auto-add history placeholder behavior.

    Without this behavior, templates missing ``placeholder: history`` silently
    drop conversation history, causing infinite agent loops.
    """

    def test_auto_adds_optional_history_placeholder_when_missing(self):
        tpl = {"system": "You are helpful", "user": "Hello!"}

        result = prompt_template_to_messages(tpl)

        assert isinstance(result[-1], MessagesPlaceholder)
        assert result[-1].variable_name == "history"
        assert result[-1].optional is True

    def test_does_not_duplicate_existing_history_placeholder(self):
        tpl = {
            "system": "You are helpful",
            "placeholder": "history",
            "user": "Hello!",
        }

        result = prompt_template_to_messages(tpl)

        history_placeholders = [
            m
            for m in result
            if isinstance(m, MessagesPlaceholder) and m.variable_name == "history"
        ]
        assert len(history_placeholders) == 1

    def test_history_injected_at_runtime_when_auto_added(self):
        """End-to-end: history must actually appear in rendered messages."""
        tpl = {"system": "You are helpful", "user": "Fix bug X"}
        messages = prompt_template_to_messages(tpl)
        ct = ChatPromptTemplate.from_messages(messages, template_format="jinja2")

        history = [
            AIMessage(
                content="I'll read the file",
                tool_calls=[{"name": "read_file", "args": {"path": "f"}, "id": "1"}],
            ),
            ToolMessage(content="file contents", tool_call_id="1"),
        ]
        rendered = ct.invoke({"history": history})

        msg_types = [type(m).__name__ for m in rendered.messages]
        assert msg_types == [
            "SystemMessage",
            "SystemMessage",
            "HumanMessage",
            "AIMessage",
            "ToolMessage",
        ]

    def test_history_empty_on_first_turn_when_auto_added(self):
        """Optional placeholder renders as zero messages when history is empty."""
        tpl = {"system": "You are helpful", "user": "Fix bug X"}
        messages = prompt_template_to_messages(tpl)
        ct = ChatPromptTemplate.from_messages(messages, template_format="jinja2")

        rendered = ct.invoke({"history": []})

        msg_types = [type(m).__name__ for m in rendered.messages]
        assert msg_types == ["SystemMessage", "SystemMessage", "HumanMessage"]

    def test_history_omitted_on_first_turn_when_auto_added(self):
        """Optional placeholder renders as zero messages when history is not provided."""
        tpl = {"system": "You are helpful", "user": "Fix bug X"}
        messages = prompt_template_to_messages(tpl)
        ct = ChatPromptTemplate.from_messages(messages, template_format="jinja2")

        # No history key at all — optional=True means this should not raise
        rendered = ct.invoke({})

        msg_types = [type(m).__name__ for m in rendered.messages]
        assert msg_types == ["SystemMessage", "SystemMessage", "HumanMessage"]
