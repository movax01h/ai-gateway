# pylint: disable=too-many-lines
import json
from functools import partial
from pathlib import Path
from typing import Any, Sequence, Type, cast
from unittest.mock import Mock, patch

import httpx
import pytest
import yaml
from langchain.tools import BaseTool
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.prompts.chat import MessageLikeRepresentation
from langchain_core.runnables import (
    Runnable,
    RunnableBinding,
    RunnableLambda,
    RunnableParallel,
    RunnableSequence,
)
from pydantic import BaseModel, HttpUrl, SecretStr
from pyfakefs.fake_filesystem import FakeFilesystem

from ai_gateway.chat.agents import ReActPromptTemplate
from ai_gateway.config import ConfigModelLimits, get_config
from ai_gateway.integrations.amazon_q.chat import ChatAmazonQ
from ai_gateway.integrations.amazon_q.client import AmazonQClientFactory
from ai_gateway.model_metadata import ModelMetadata, create_model_metadata
from ai_gateway.model_selection import LLMDefinition, ModelSelectionConfig
from ai_gateway.model_selection.model_selection_config import ChatLiteLLMDefinition
from ai_gateway.model_selection.models import ChatLiteLLMParams
from ai_gateway.models.litellm import KindLiteLlmModel
from ai_gateway.models.v2 import chat_litellm
from ai_gateway.models.v2.completion_litellm import CompletionLiteLLM
from ai_gateway.models.v2.embedding_litellm import EmbeddingLiteLLM
from ai_gateway.models.v2.openai_decisions import OpenAIDecisionsModel
from ai_gateway.prompts import (
    InMemoryPromptRegistry,
    LocalPromptRegistry,
    Prompt,
    feature_roots,
)
from ai_gateway.prompts.base import TemplateNotFoundError
from ai_gateway.prompts.config import ModelClassProvider
from ai_gateway.prompts.config.base import PromptConfig
from ai_gateway.prompts.config.template import Template
from ai_gateway.prompts.registry import (
    LEGACY_MODEL_MAPPING,
    feature_setting_for_prompt_id,
)
from ai_gateway.prompts.typing import Model, TypeModelFactory, TypePromptTemplateFactory
from ai_gateway.vendor.langchain_litellm.litellm import ChatLiteLLM
from tests.prompts.prompt_dirs import (
    FEATURE_SETTINGS_THAT_RAILS_SENDS,
    REPO_ROOT,
    feature_prompt_dirs,
    prompt_dir,
    prompt_ids_by_dir,
    version_files,
)

_SECURITY_BLOCK = "<test security block>test</test security block>"


@pytest.fixture(autouse=True)
def mock_render_security_block():
    with patch(
        "lib.prompts.utilities.render_security_block", return_value=_SECURITY_BLOCK
    ):
        yield


class MockPromptTemplateClass(Runnable):
    def __init__(self, model_provider: ModelClassProvider, config: PromptConfig):
        pass

    def invoke(self, *_args, **_kwargs):
        pass


# Clear the cache before and after each test
@pytest.fixture(autouse=True)
def clear_prompt_cache():
    """Clear cache before and after each test to ensure test isolation."""
    cache_clear = getattr(
        LocalPromptRegistry._load_prompt_definition, "cache_clear", None
    )

    if cache_clear is not None:
        cache_clear()

    yield

    if cache_clear is not None:
        cache_clear()


# editorconfig-checker-disable
@pytest.fixture(name="mock_fs")
def mock_fs_fixture(fs: FakeFilesystem):
    ai_gateway_dir = Path(__file__).parent.parent.parent / "ai_gateway"
    model_selection_dir = ai_gateway_dir / "model_selection"
    prompts_definitions_dir = ai_gateway_dir / "prompts" / "definitions"

    fs.create_file(
        model_selection_dir / "models.yml",
        contents="""---
models:
  - name: Test
    gitlab_identifier: test
    max_context_tokens: 200000
    model_class_provider: litellm
    params:
        model: claude-3-5-sonnet-20241022
  - name: Haiku
    gitlab_identifier: haiku
    max_context_tokens: 200000
    model_class_provider: anthropic
    params:
        model: claude-3-haiku-20240307
  - name: Codestral
    gitlab_identifier: codestral
    max_context_tokens: 200000
    model_class_provider: litellm
    params:
        model: codestral
  - name: Completion Test
    gitlab_identifier: completion_test
    max_context_tokens: 200000
    model_class_provider: litellm_completion
    family:
        - completion_fim
    params:
        model: completion_test
        completion_type: fim
        fim_format: "<fim_prefix>{prefix}<fim_suffix>{suffix}<fim_middle>"
  - name: Custom
    gitlab_identifier: custom
    max_context_tokens: 200000
    model_class_provider: litellm
    family:
        - custom
    params:
        model: custom
  - name: General
    gitlab_identifier: general
    max_context_tokens: 200000
    model_class_provider: litellm
    family:
        - claude_3
    params:
        model: general
  - name: Amazon Q
    gitlab_identifier: amazon_q
    max_context_tokens: 200000
    model_class_provider: amazon_q
    family:
        - amazon_q
    params:
        model: amazon_q
  - name: Multi family
    gitlab_identifier: multi_family
    max_context_tokens: 200000
    model_class_provider: litellm
    family:
        - non_existing
        - custom
    params:
        model: custom
  - name: Claude Sonnet 4.5
    gitlab_identifier: claude_sonnet_4_5
    max_context_tokens: 200000
    model_class_provider: litellm
    family:
        - claude_4_5
        - claude_3
    params:
        model: claude-sonnet-4-5-20250929
  - name: Claude Sonnet 4.5 Vertex
    gitlab_identifier: claude_sonnet_4_5_vertex
    max_context_tokens: 200000
    model_class_provider: litellm
    family:
        - claude_vertex_4_5
        - vertex
    params:
        model: claude-sonnet-4-5@20250929
        custom_llm_provider: vertex_ai
  - name: Embedding Test
    gitlab_identifier: embedding_test
    max_context_tokens: 200000
    model_class_provider: litellm_embedding
    family:
        - embedding
    params:
        model: embedding_test
        custom_llm_provider: vertex_ai
  - name: OpenAI Test
    gitlab_identifier: openai_test
    max_context_tokens: 200000
    model_class_provider: openai
    params:
        model: openai_test
        max_tokens: 128000
""",
    )
    fs.create_file(
        model_selection_dir / "model_restrictions.yml",
        contents="restricted_models: []\n",
    )
    fs.create_file(
        model_selection_dir / "unit_primitives.yml",
        contents="""---
configurable_unit_primitives:
  - feature_setting: "test"
    unit_primitives:
      - "duo_chat"
    default_models:
      - "test"
    selectable_models:
      - "test"
  - feature_setting: "duo_chat"
    unit_primitives:
      - "duo_chat"
    default_models:
      - "haiku"
    selectable_models:
      - "haiku"
  - feature_setting: "empty_prompt"
    unit_primitives:
      - "duo_chat"
    default_models:
      - "test"
    selectable_models:
      - "test"
  - feature_setting: "no_up"
    unit_primitives:
      - "duo_chat"
    default_models:
      - "test"
    selectable_models:
      - "test"
  - feature_setting: "duo_agent_platform"
    unit_primitives:
      - "duo_agent_platform"
    default_models:
      - "test"
    selectable_models:
      - "test"
""",
    )
    fs.create_file(
        prompts_definitions_dir / "test" / "base" / "0.0.1.yml",
        contents="""
---
name: Test prompt 0.0.1
model:
  params:
    top_p: 0.1
    top_k: 50
    max_tokens: 256
    max_retries: 3
unit_primitive: explain_code
prompt_template:
  system: Template1
""",
    )
    fs.create_file(
        prompts_definitions_dir
        / "code_suggestions"
        / "completions"
        / "completion_fim"
        / "1.0.0.yml",
        contents="""
---
name: Completion prompt
model:
  params:
    temperature: 0.32
    max_tokens: 64
unit_primitive: complete_code
prompt_template:
  user: "{{prefix}}"
params:
  timeout: 60
  stop:
    - "[PREFIX]"
    - "[MIDDLE]"
    - "[SUFFIX]"
    - "</s>[SUFFIX]"
""",
    )
    fs.create_file(
        prompts_definitions_dir / "test" / "base" / "1.0.0.yml",
        contents="""
---
name: Test prompt 1.0.0
model:
  params:
    top_p: 0.1
    top_k: 50
    max_tokens: 256
    max_retries: 3
unit_primitive: explain_code
prompt_template:
  system: Template1
""",
    )
    fs.create_file(
        prompts_definitions_dir / "test" / "base" / "1.0.1.yml",
        contents="""
---
name: Test prompt 1.0.1
model:
  params:
    top_p: 0.1
    top_k: 50
    max_tokens: 256
    max_retries: 3
unit_primitive: explain_code
prompt_template:
  system: Template1
""",
    )
    fs.create_file(
        prompts_definitions_dir / "test" / "base" / "1.0.2-dev.yml",
        contents="""
---
name: Test prompt 1.0.2-dev
model:
  params:
    top_p: 0.1
    top_k: 50
    max_tokens: 256
    max_retries: 3
unit_primitive: explain_code
prompt_template:
  system: Template1
""",
    )
    fs.create_file(
        prompts_definitions_dir / "chat" / "react" / "base" / "1.0.0.yml",
        contents="""
---
name: Chat react prompt
model:
  params:
    temperature: 0.1
    top_p: 0.8
    top_k: 40
    max_tokens: 256
    max_retries: 2
unit_primitive: duo_chat
prompt_template:
  system: Template1
  user: Template2
params:
  timeout: 60
  stop:
    - Foo
    - Bar
""",
    )
    fs.create_file(
        prompts_definitions_dir / "chat" / "react" / "amazon_q" / "1.0.0.yml",
        contents="""
---
name: Amazon Q React prompt
unit_primitive: amazon_q_integration
prompt_template:
  system: Template1
  user: Template2
params:
  timeout: 60
  stop:
    - Foo
    - Bar
""",
    )
    fs.create_file(
        prompts_definitions_dir / "chat" / "react" / "custom" / "1.0.0.yml",
        contents="""
---
name: Chat react custom prompt
model:
  params:
    temperature: 0.1
    top_p: 0.8
    top_k: 40
    max_tokens: 256
    max_retries: 2
unit_primitive: duo_chat
prompt_template:
  system: Template1
  user: Template2
params:
  vertex_location: us-east1
  timeout: 60
  stop:
    - Foo
    - Bar
""",
    )
    fs.create_file(
        prompts_definitions_dir / "chat" / "react" / "claude_3" / "1.0.0.yml",
        contents="""
---
name: Chat react claude_3 prompt
model:
  params:
    temperature: 0.1
    top_p: 0.8
    top_k: 40
    max_tokens: 256
    max_retries: 2
unit_primitive: duo_chat
prompt_template:
  system: Template1
  user: Template2
params:
  timeout: 60
  stop:
    - Foo
    - Bar
""",
    )
    fs.create_file(
        prompts_definitions_dir / "chat" / "react" / "claude_4_5" / "1.0.0.yml",
        contents="""
---
name: Chat react claude_4_5 prompt
model:
  params:
    temperature: 0.2
    top_p: 0.9
    top_k: 50
    max_tokens: 512
    max_retries: 0
unit_primitive: duo_chat
prompt_template:
  system: Claude 4.5 Template
  user: Template2
params:
  timeout: 60
  stop:
    - Foo
    - Bar
""",
    )
    fs.create_file(
        prompts_definitions_dir / "chat" / "react" / "claude_vertex_4_5" / "1.0.0.yml",
        contents="""
---
name: Chat react claude_vertex_4_5 prompt
model:
  params:
    temperature: 0.2
    top_p: 0.9
    top_k: 50
    max_tokens: 512
    max_retries: 0
unit_primitive: duo_chat
prompt_template:
  system: Claude Vertex 4.5 Template
  user: Template2
params:
  vertex_location: global
  timeout: 60
  stop:
    - Foo
    - Bar
""",
    )
    fs.create_file(
        prompts_definitions_dir / "decision_test" / "base" / "1.0.0.yml",
        contents="""
---
name: Decision test
unit_primitive: duo_agent_platform
operation_type: decision
prompt_template:
  user: "{{request}}"
""",
    )
    # embeddings_code lives under ai/features/, so fake it at the moved root.
    fs.create_file(
        ai_gateway_dir.parent
        / "ai"
        / "features"
        / "semantic_search"
        / "embeddings_code"
        / "prompts"
        / "base"
        / "1.0.0.yml",
        contents="""
---
name: Code Embeddings
unit_primitive: generate_embeddings_codebase
prompt_template:
  user: "{{contents}}"
""",
    )

    # Start from an empty feature-root registry so discovery only sees the fake
    # tree, regardless of what earlier tests in the same worker registered.
    with (
        patch(
            "ai_gateway.prompts.registry.LEGACY_MODEL_MAPPING",
            {"test": {"0.0.1": "haiku"}},
        ),
        patch.dict(feature_roots._FEATURE_PROMPT_ROOTS, clear=True),
    ):
        yield


# editorconfig-checker-enable


@pytest.fixture(name="model_factories")
def model_factories_fixture():
    return {
        ModelClassProvider.ANTHROPIC: lambda model, **kwargs: ChatAnthropic(
            model=model, **kwargs
        ),
        ModelClassProvider.LITE_LLM: lambda model, **kwargs: ChatLiteLLM(
            model=model, **kwargs
        ),
        ModelClassProvider.AMAZON_Q: lambda model, **kwargs: ChatAmazonQ(
            model=model,
            amazon_q_client_factory=Mock(spec=AmazonQClientFactory),
            **kwargs,
        ),
        ModelClassProvider.LITE_LLM_COMPLETION: lambda model, **kwargs: (
            CompletionLiteLLM(model=model, **kwargs)
        ),
        ModelClassProvider.LITE_LLM_EMBEDDING: lambda model, **kwargs: EmbeddingLiteLLM(
            model=model, **kwargs
        ),
    }


@pytest.fixture(name="custom_models_enabled")
def custom_models_enabled_fixture():
    return True


@pytest.fixture(name="disable_streaming")
def disable_streaming_fixture():
    return True


@pytest.fixture(name="registry")
def registry_fixture(
    mock_fs: None,  # pylint: disable=unused-argument  # fixture-on-fixture ordering dep
    model_factories: dict[ModelClassProvider, TypeModelFactory],
    internal_event_client: Mock,
    model_limits: ConfigModelLimits,
    custom_models_enabled: bool,
    disable_streaming: bool,
    monkeypatch: pytest.MonkeyPatch,
):
    # The model metadata builders read the global config, so it serves custom models exactly when the registry does.
    monkeypatch.setattr(get_config().custom_models, "enabled", custom_models_enabled)
    # Use from_local_yaml for lazy loading version
    return LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories=model_factories,
        internal_event_client=internal_event_client,
        model_limits=model_limits,
        custom_models_enabled=custom_models_enabled,
        disable_streaming=disable_streaming,
        decision_model_factories={
            ModelClassProvider.OPENAI: lambda model, **kwargs: OpenAIDecisionsModel(
                model=model, api_key=SecretStr("test-key"), **kwargs
            ),
        },
    )


class TestLocalPromptRegistry:  # pylint: disable=too-many-public-methods
    @pytest.mark.usefixtures("mock_fs")
    @pytest.mark.parametrize(
        ("override_key", "prompt_template_factory"),
        [
            ("chat/react", MockPromptTemplateClass),
            (
                "chat/react",
                "tests.prompts.test_registry.MockPromptTemplateClass",
            ),
        ],
    )
    def test_from_local_yaml(
        self,
        model_factories: dict[ModelClassProvider, TypeModelFactory],
        internal_event_client: Mock,
        model_limits: ConfigModelLimits,
        override_key: str,
        prompt_template_factory: str | TypePromptTemplateFactory,
    ):
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={override_key: prompt_template_factory},
            model_factories=model_factories,
            internal_event_client=internal_event_client,
            model_limits=model_limits,
            custom_models_enabled=False,
            disable_streaming=False,
        )

        # Test behavior instead of checking internal state
        prompt_with_override = registry.get("chat/react", "^1.0.0")
        assert isinstance(prompt_with_override, Prompt)
        assert isinstance(prompt_with_override.prompt_tpl, MockPromptTemplateClass)

        prompt_without_override = registry.get("test", "^1.0.0")
        assert isinstance(prompt_without_override, Prompt)

    @pytest.mark.usefixtures("mock_fs")
    @pytest.mark.parametrize(
        ("override_key", "override_class", "error_class", "error_message"),
        [
            (
                "chat/react",
                "tests.prompts.test_registry",
                TypeError,
                "'module' object is not callable",
            ),
            (
                "chat/react",
                "tests.prompts.test_registry.UnknownClass",
                AttributeError,
                "module 'tests.prompts.test_registry' has no attribute 'UnknownClass'",
            ),
            (
                "chat/react",
                "tests.unknown",
                AttributeError,
                "module 'tests' has no attribute 'unknown'",
            ),
        ],
    )
    def test_from_local_yaml_failure(
        self,
        model_factories: dict[ModelClassProvider, TypeModelFactory],
        internal_event_client: Mock,
        model_limits: ConfigModelLimits,
        override_key: str,
        override_class: str,
        error_class: Type[Exception],
        error_message: str,
    ):
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={override_key: override_class},
            model_factories=model_factories,
            internal_event_client=internal_event_client,
            model_limits=model_limits,
            custom_models_enabled=False,
            disable_streaming=False,
        )

        with pytest.raises(error_class, match=error_message):
            registry.get("chat/react", "^1.0.0")

    @pytest.mark.usefixtures("mock_fs")
    def test_get_prompt_config_no_compatible_versions(
        self,
        registry: LocalPromptRegistry,
    ):
        # Try to get a version 2.0.0 which doesn't exist
        with pytest.raises(ValueError) as exc_info:
            registry.get("test", "2.0.0")

        assert "No version matching '2.0.0'" in str(exc_info.value)

    @pytest.mark.usefixtures("mock_fs")
    @pytest.mark.parametrize(
        ("model_metadata", "expected_identifier"),
        [
            (None, "haiku"),
            (
                {
                    "name": "custom",
                    "endpoint": HttpUrl("http://localhost:4000/"),
                    "api_key": "token",
                    "provider": "custom_openai",
                    "identifier": "custom_model_id",
                },
                "custom_model_id",
            ),
            (
                {
                    "name": "amazon_q",
                    "provider": "amazon_q",
                    "role_arn": "role-arn",
                },
                None,
            ),
            (
                {
                    "provider": "gitlab",
                    "identifier": "test",
                },
                "test",
            ),
            (
                {
                    "provider": "gitlab",
                    "feature_setting": "duo_chat",
                },
                "haiku",
            ),
        ],
    )
    def test_logging_with_model_identifier(
        self,
        registry: LocalPromptRegistry,
        model_metadata: dict[str, Any] | None,
        expected_identifier: str,
    ):
        with patch("ai_gateway.prompts.registry.log") as mock_log:
            registry.get(
                "chat/react",
                "^1.0.0",
                model_metadata=(
                    create_model_metadata(model_metadata) if model_metadata else None
                ),
            )

            call_dict = mock_log.info.call_args[1]
            assert call_dict["model_identifier"] == expected_identifier

    @pytest.mark.usefixtures("mock_fs")
    def test_logging_with_feature_enabled_by_namespace_ids(
        self,
        registry: LocalPromptRegistry,
    ):
        """Test that feature_enabled_by_namespace_ids is correctly logged."""
        with (
            patch("ai_gateway.prompts.registry.log") as mock_log,
            patch("ai_gateway.prompts.registry.current_event_context") as mock_context,
        ):
            mock_event_context = Mock()
            mock_event_context.feature_enabled_by_namespace_ids = [123, 456]
            mock_context.get.return_value = mock_event_context

            registry.get(
                "chat/react",
                "^1.0.0",
            )

            call_dict = mock_log.info.call_args[1]
            assert call_dict["gitlab_feature_enabled_by_namespace_ids"] == [123, 456]

    @pytest.mark.usefixtures("mock_fs")
    def test_logging_with_missing_feature_enabled_by_namespace_ids(
        self,
        registry: LocalPromptRegistry,
    ):
        """Test that logging works when feature_enabled_by_namespace_ids is missing from context."""
        with (
            patch("ai_gateway.prompts.registry.log") as mock_log,
            patch("ai_gateway.prompts.registry.current_event_context") as mock_context,
        ):
            mock_event_context = Mock(spec=[])
            mock_context.get.return_value = mock_event_context

            registry.get(
                "chat/react",
                "^1.0.0",
            )

            call_dict = mock_log.info.call_args[1]
            assert call_dict["gitlab_feature_enabled_by_namespace_ids"] is None

    @pytest.mark.usefixtures("mock_fs")
    @pytest.mark.parametrize("tool_choice", ["auto", "any", None])
    def test_get_with_tool_choice(
        self,
        registry: LocalPromptRegistry,
        tools: list[BaseTool],
        tool_choice: str | None,
    ):
        """Test that tool_choice parameter is correctly passed from get method to Prompt constructor."""
        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            registry.get(
                prompt_id="test",
                prompt_version="^1.0.0",
                tools=tools,
                tool_choice=tool_choice,
            )

        kwargs = prompt_class.call_args.kwargs
        assert kwargs.get("tool_choice") == tool_choice
        assert kwargs.get("tools") == tools

    @pytest.mark.usefixtures("mock_fs")
    def test_file_not_found_error(
        self,
        registry: LocalPromptRegistry,
    ):
        """Test that appropriate error is raised when prompt definition is not found."""
        with pytest.raises(ValueError, match="Failed to load prompt definition"):
            registry.get("nonexistent", "1.0.0")

    @pytest.mark.usefixtures("mock_fs")
    @pytest.mark.parametrize(
        (
            "prompt_id",
            "prompt_version",
            "model_metadata",
            "disable_streaming",
            "expected_name",
            "expected_messages",
            "expected_model",
            "expected_kwargs",
            "expected_model_params",
            "expected_model_class",
        ),
        [
            (
                "test",
                "^1.0.0",
                None,
                True,
                "Test prompt 1.0.1",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-3-5-sonnet-20241022",
                {
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "top_p": 0.1,
                    "top_k": 50,
                    "max_tokens": 256,
                    "max_retries": 3,
                },
                ChatLiteLLM,
            ),
            (
                "test",
                "1.0.2-dev",
                None,
                True,
                "Test prompt 1.0.2-dev",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-3-5-sonnet-20241022",
                {
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "top_p": 0.1,
                    "top_k": 50,
                    "max_tokens": 256,
                    "max_retries": 3,
                },
                ChatLiteLLM,
            ),
            (
                "test",
                "=1.0.0",
                None,
                True,
                "Test prompt 1.0.0",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-3-5-sonnet-20241022",
                {
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "top_p": 0.1,
                    "top_k": 50,
                    "max_tokens": 256,
                    "max_retries": 3,
                },
                ChatLiteLLM,
            ),
            (
                "test",
                "0.0.1",
                None,
                True,
                "Test prompt 0.0.1",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-3-haiku-20240307",
                {},
                {
                    "top_p": 0.1,
                    "top_k": 50,
                    "max_tokens": 256,
                    "max_retries": 3,
                },
                ChatAnthropic,
            ),
            (
                "chat/react",
                "^1.0.0",
                None,
                False,
                "Chat react prompt",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-3-haiku-20240307",
                {"stop": ["Foo", "Bar"], "timeout": 60},
                {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "top_k": 40,
                    "max_tokens": 256,
                    "max_retries": 2,
                },
                ChatAnthropic,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": "amazon_q",
                    "provider": "amazon_q",
                    "role_arn": "role-arn",
                },
                False,
                "Amazon Q React prompt",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "amazon_q",
                {
                    "role_arn": "role-arn",
                    "stop": ["Foo", "Bar"],
                    "timeout": 60.0,
                    "user": None,
                },
                {},
                ChatAmazonQ,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": "custom",
                    "endpoint": HttpUrl("http://localhost:4000/"),
                    "api_key": "token",
                    "provider": "custom_openai",
                    "identifier": "anthropic/claude-3-haiku-20240307",
                },
                True,
                "Chat react custom prompt",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "custom",
                {
                    "stop": ["Foo", "Bar"],
                    "timeout": 60,
                    "model": "claude-3-haiku-20240307",
                    "custom_llm_provider": "anthropic",
                    "api_key": "token",
                    "api_base": "http://localhost:4000",
                    "vertex_location": "us-east1",
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "top_k": 40,
                    "max_tokens": 256,
                    "max_retries": 2,
                },
                ChatLiteLLM,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": "custom",
                    "endpoint": HttpUrl("http://localhost:4000/"),
                    "api_key": "token",
                    "provider": "custom_openai",
                    "identifier": "custom_openai/mistralai/Mistral-7B-Instruct-v0.3",
                },
                False,
                "Chat react custom prompt",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "custom",
                {
                    "stop": ["Foo", "Bar"],
                    "timeout": 60,
                    "model": "mistralai/Mistral-7B-Instruct-v0.3",
                    "custom_llm_provider": "custom_openai",
                    "api_key": "token",
                    "api_base": "http://localhost:4000",
                    "vertex_location": "us-east1",
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "top_k": 40,
                    "max_tokens": 256,
                    "max_retries": 2,
                },
                ChatLiteLLM,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": "multi_family",
                    "endpoint": HttpUrl("http://localhost:4000/"),
                    "api_key": "token",
                    "provider": "custom_openai",
                    "identifier": "custom_openai/mistralai/Mistral-7B-Instruct-v0.3",
                },
                False,
                "Chat react custom prompt",
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "custom",
                {
                    "stop": ["Foo", "Bar"],
                    "timeout": 60,
                    "model": "mistralai/Mistral-7B-Instruct-v0.3",
                    "custom_llm_provider": "custom_openai",
                    "api_key": "token",
                    "api_base": "http://localhost:4000",
                    "vertex_location": "us-east1",
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "top_k": 40,
                    "max_tokens": 256,
                    "max_retries": 2,
                },
                ChatLiteLLM,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": KindLiteLlmModel.GENERAL,
                    "provider": "litellm",
                },
                False,
                "Chat react claude_3 prompt",  # Should map to claude_3 variant
                [
                    ("system", "Template1"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "general",  # The model_metadata.name overrides the prompt file's model name
                {
                    "stop": ["Foo", "Bar"],
                    "timeout": 60,
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "temperature": 0.1,
                    "top_p": 0.8,
                    "top_k": 40,
                    "max_tokens": 256,
                    "max_retries": 2,
                },
                ChatLiteLLM,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": "claude_sonnet_4_5",
                    "provider": "gitlab",
                },
                False,
                "Chat react claude_4_5 prompt",  # Should use claude_4_5 specific prompt
                [
                    ("system", "Claude 4.5 Template"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-sonnet-4-5-20250929",
                {
                    "stop": ["Foo", "Bar"],
                    "timeout": 60,
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "top_k": 50,
                    "max_tokens": 512,
                    "max_retries": 0,
                },
                ChatLiteLLM,
            ),
            (
                "chat/react",
                "^1.0.0",
                {
                    "name": "claude_sonnet_4_5_vertex",
                    "provider": "gitlab",
                },
                False,
                "Chat react claude_vertex_4_5 prompt",  # Should use claude_vertex_4_5 specific prompt
                [
                    ("system", "Claude Vertex 4.5 Template"),
                    ("system", _SECURITY_BLOCK),
                    ("user", "Template2"),
                    MessagesPlaceholder("history", optional=True),
                ],
                "claude-sonnet-4-5@20250929",
                {
                    "stop": ["Foo", "Bar"],
                    "timeout": 60,
                    "vertex_location": "global",
                    "cache_control_injection_points": [
                        {"location": "message", "index": 0}
                    ],
                },
                {
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "top_k": 50,
                    "max_tokens": 512,
                    "max_retries": 0,
                },
                ChatLiteLLM,
            ),
        ],
    )
    def test_get(
        self,
        registry: LocalPromptRegistry,
        prompt_id: str,
        prompt_version: str,
        model_metadata: dict[str, Any] | None,
        disable_streaming: bool,
        expected_name: str,
        expected_messages: Sequence[MessageLikeRepresentation],
        expected_model: str,
        expected_kwargs: dict,
        expected_model_params: dict,
        expected_model_class: Type[Model],
    ):
        prompt = registry.get(
            prompt_id,
            prompt_version=prompt_version,
            model_metadata=(
                create_model_metadata(model_metadata) if model_metadata else None
            ),
        )

        chain = cast(RunnableSequence, prompt.bound)
        actual_messages = cast(ChatPromptTemplate, chain.first).messages
        binding = cast(RunnableBinding, chain.last)
        actual_model = cast(BaseModel, binding.bound)

        assert prompt.name == expected_name
        assert isinstance(prompt, Prompt)
        assert (
            actual_messages
            == ChatPromptTemplate.from_messages(
                expected_messages, template_format="jinja2"
            ).messages
        )
        assert prompt.model_name == expected_model
        assert prompt.model.disable_streaming == disable_streaming
        assert prompt.internal_event_client == registry.internal_event_client
        assert binding.kwargs == expected_kwargs

        actual_model_params = {
            key: value
            for key, value in dict(actual_model).items()
            if key in expected_model_params
        }
        assert actual_model_params == expected_model_params
        assert isinstance(prompt.model, expected_model_class)

    @pytest.mark.usefixtures("mock_fs")
    def test_get_without_prompt_version(self, registry: LocalPromptRegistry):
        prompt = registry.get("test", None)

        assert prompt.name == registry.get("test", "^1.0.0").name

    @pytest.mark.usefixtures("mock_fs")
    def test_get_prompt_directory_without_yaml_files(
        self,
        fs: FakeFilesystem,
        registry: LocalPromptRegistry,
    ):
        """Test that appropriate error is raised when prompt directory exists but has no YAML files."""
        prompts_definitions_dir = (
            Path(__file__).parent.parent.parent
            / "ai_gateway"
            / "prompts"
            / "definitions"
        )
        empty_prompt_dir = prompts_definitions_dir / "empty_prompt" / "base"
        fs.create_dir(empty_prompt_dir)

        fs.create_file(
            empty_prompt_dir / "README.md", contents="This directory has no YAML files"
        )

        with pytest.raises(ValueError) as exc_info:
            registry.get("empty_prompt", "1.0.0")

        assert (
            str(exc_info.value)
            == "Failed to load prompt definition for 'empty_prompt': No version YAML files found for prompt id: "
            "empty_prompt"
        )

    @pytest.mark.parametrize(
        ("tool_choice", "model_identifier", "expected_tool_choice"),
        [
            # Bedrock models: 'any' should be converted to 'required'
            ("any", "bedrock/anthropic.claude-v2", "required"),
            ("any", "bedrock/anthropic.claude-3-sonnet-20240229-v1:0", "required"),
            ("any", "bedrock/meta.llama3-70b-instruct-v1:0", "required"),
            # Bedrock Mantle models: 'any' should be converted to 'required'
            ("any", "bedrock_mantle/openai.gpt-5.5", "required"),
            ("any", "bedrock_mantle/anthropic.claude-mythos-preview", "required"),
            # Azure models: 'any' should be converted to 'required'
            ("any", "azure/gpt-4", "required"),
            ("any", "azure/gpt-35-turbo", "required"),
            ("any", "azure/claude-3-opus", "required"),
            # Non-bedrock/azure models: 'any' should remain 'any'
            ("any", "anthropic/claude-3-opus-20240229", "any"),
            ("any", "openai/gpt-4", "any"),
            ("any", "vertex_ai/claude-3-sonnet", "any"),
            # Other tool_choice values should remain unchanged
            ("auto", "bedrock/anthropic.claude-v2", "auto"),
            ("required", "bedrock/anthropic.claude-v2", "required"),
            ("none", "bedrock/anthropic.claude-v2", "none"),
            (None, "bedrock/anthropic.claude-v2", None),
            ("auto", "azure/gpt-4", "auto"),
            # Edge cases
            ("any", None, "any"),  # No model identifier
            (
                "any",
                "vertex_ai/bedrock-model",
                "any",
            ),  # "bedrock" not in provider position
            (
                "any",
                "vertex_ai/azure-model",
                "any",
            ),  # "azure" not in provider position
        ],
    )
    def test_adjust_tool_choice_for_model(
        self,
        registry: LocalPromptRegistry,
        tool_choice: str | None,
        model_identifier: str | None,
        expected_tool_choice: str | None,
        llm_definition: LLMDefinition,
    ):
        """Test that tool_choice is adjusted correctly based on model identifier."""
        model_metadata = None
        if model_identifier:
            model_metadata = ModelMetadata(
                provider="custom",
                name="test_model",
                identifier=model_identifier,
                llm_definition=llm_definition,
            )

        result = registry._adjust_tool_choice_for_model(tool_choice, model_metadata)
        assert result == expected_tool_choice

    def test_adjust_tool_choice_for_model_without_metadata(
        self,
        registry: LocalPromptRegistry,
    ):
        """Test that tool_choice remains unchanged when model_metadata is None."""
        result = registry._adjust_tool_choice_for_model("any", None)
        assert result == "any"

    @pytest.mark.usefixtures("mock_fs")
    def test_build_prompt_with_bedrock_model_adjusts_tool_choice(
        self,
        registry: LocalPromptRegistry,
        prompt_config: PromptConfig,
        tools: list[BaseTool],
        llm_definition: LLMDefinition,
    ):
        """Test that tool_choice is automatically adjusted when getting a prompt with a Bedrock model."""
        bedrock_metadata = ModelMetadata(
            provider="custom",
            name="bedrock_model",
            identifier="bedrock/anthropic.claude-3-sonnet-20240229-v1:0",
            llm_definition=llm_definition,
        )

        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            registry._build_prompt(
                model_class_provider=ModelClassProvider.ANTHROPIC,
                config=prompt_config,
                prompt_id="test",
                prompt_version="^1.0.0",
                model_metadata=bedrock_metadata,
                tools=tools,
                tool_choice="any",
            )

        kwargs = prompt_class.call_args.kwargs
        # tool_choice should be converted from 'any' to 'required'
        assert kwargs.get("tool_choice") == "required"
        assert kwargs.get("tools") == tools

    def test_completion_prompt_uses_passthrough_template(
        self,
        registry: LocalPromptRegistry,
    ):
        prompt = registry.get(
            "code_suggestions/completions",
            "^1.0.0",
            model_metadata=create_model_metadata(
                {"provider": "gitlab", "identifier": "completion_test"}
            ),
        )

        assert isinstance(prompt, Prompt)
        assert isinstance(prompt.prompt_tpl, RunnableLambda)

    def test_embedding_prompt_uses_passthrough_template(
        self,
        registry: LocalPromptRegistry,
    ):
        prompt = registry.get(
            "embeddings_code",
            "^1.0.0",
            model_metadata=create_model_metadata(
                {"provider": "gitlab", "identifier": "embedding_test"}
            ),
        )

        assert isinstance(prompt, Prompt)
        assert isinstance(prompt.prompt_tpl, RunnableLambda)

    def test_decision_prompt_calls_the_models_decision_endpoint(
        self,
        registry: LocalPromptRegistry,
    ):
        prompt = registry.get(
            "decision_test",
            "^1.0.0",
            model_metadata=create_model_metadata(
                {"provider": "gitlab", "identifier": "openai_test"}
            ),
        )

        assert isinstance(prompt.prompt_tpl, RunnableParallel)
        assert isinstance(prompt.model, OpenAIDecisionsModel)
        assert prompt.model_name == "openai_test"
        assert prompt.operation_type == "decision"
        assert prompt.model_provider == "openai"
        assert prompt.model_vendor == "openai"

    def test_decision_prompt_needs_a_provider_with_a_decision_endpoint(
        self,
        registry: LocalPromptRegistry,
    ):
        with pytest.raises(ValueError, match="no decision endpoint"):
            registry.get(
                "decision_test",
                "^1.0.0",
                model_metadata=create_model_metadata(
                    {"provider": "gitlab", "identifier": "haiku"}
                ),
            )

    @pytest.mark.usefixtures("mock_fs")
    def test_build_prompt_with_azure_model_adjusts_tool_choice(
        self,
        registry: LocalPromptRegistry,
        prompt_config: PromptConfig,
        tools: list[BaseTool],
        llm_definition: LLMDefinition,
    ):
        """Test that tool_choice is automatically adjusted when getting a prompt with an Azure model."""
        azure_metadata = ModelMetadata(
            provider="custom",
            name="azure_model",
            identifier="azure/gpt-4",
            llm_definition=llm_definition,
        )

        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            registry._build_prompt(
                model_class_provider=ModelClassProvider.ANTHROPIC,
                config=prompt_config,
                prompt_id="test",
                prompt_version="^1.0.0",
                model_metadata=azure_metadata,
                tools=tools,
                tool_choice="any",
            )

        kwargs = prompt_class.call_args.kwargs
        # tool_choice should be converted from 'any' to 'required'
        assert kwargs.get("tool_choice") == "required"
        assert kwargs.get("tools") == tools

    def test_build_prompt_calls_prompt_initializer_with_expected_params(
        self,
        registry: LocalPromptRegistry,
        prompt_config: PromptConfig,
        model_metadata: ModelMetadata,
        model_factories: dict[ModelClassProvider, TypeModelFactory],
    ):
        with patch("ai_gateway.prompts.registry.Prompt") as mock_prompt_class:
            registry._build_prompt(
                model_class_provider=ModelClassProvider.ANTHROPIC,
                config=prompt_config,
                model_metadata=model_metadata,
                tool_choice="auto",
                extra_kwarg="value",
            )

        # Verify Prompt was called with expected parameters
        mock_prompt_class.assert_called_once_with(
            ModelClassProvider.ANTHROPIC,
            model_factories[ModelClassProvider.ANTHROPIC],
            prompt_config,
            model_metadata,
            disable_streaming=registry.disable_streaming,
            custom_models_extra_headers=registry.custom_models_extra_headers,
            tool_choice="auto",
            internal_event_client=registry.internal_event_client,
            extra_kwarg="value",
        )

    def test_build_prompt_raises_error_for_unrecognized_model_class_provider(
        self,
        registry: LocalPromptRegistry,
        prompt_config: PromptConfig,
        model_metadata: ModelMetadata,
    ):
        """Test that _build_prompt raises ValueError for unrecognized model class provider."""
        # Create an unrecognized model class provider
        unrecognized_provider = "unrecognized_provider"

        with pytest.raises(ValueError) as exc_info:
            registry._build_prompt(
                model_class_provider=unrecognized_provider,  # type: ignore
                config=prompt_config,
                model_metadata=model_metadata,
                tool_choice=None,
            )

        assert "unrecognized model class provider" in str(exc_info.value)
        assert unrecognized_provider in str(exc_info.value)

    @pytest.mark.usefixtures("mock_fs")
    def test_duo_chat_max_tokens_override_applied_to_chat_prompts(
        self,
        model_factories: dict[ModelClassProvider, TypeModelFactory],
        internal_event_client: Mock,
        model_limits: ConfigModelLimits,
    ):
        """Test that duo_chat_max_tokens override is passed to Prompt for chat/* prompts."""
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={},
            model_factories=model_factories,
            internal_event_client=internal_event_client,
            model_limits=model_limits,
            custom_models_enabled=False,
            disable_streaming=False,
            duo_chat_max_tokens=8192,
        )

        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            registry.get(
                prompt_id="chat/react",
                prompt_version="^1.0.0",
            )

        kwargs = prompt_class.call_args.kwargs
        assert kwargs.get("max_tokens_override") == 8192

    @pytest.mark.usefixtures("mock_fs")
    def test_duo_chat_max_tokens_override_not_applied_to_non_chat_prompts(
        self,
        model_factories: dict[ModelClassProvider, TypeModelFactory],
        internal_event_client: Mock,
        model_limits: ConfigModelLimits,
    ):
        """Test that duo_chat_max_tokens override is NOT passed to Prompt for non-chat prompts."""
        registry = LocalPromptRegistry.from_local_yaml(
            prompt_template_factories={},
            model_factories=model_factories,
            internal_event_client=internal_event_client,
            model_limits=model_limits,
            custom_models_enabled=False,
            disable_streaming=False,
            duo_chat_max_tokens=8192,
        )

        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            registry.get(
                prompt_id="test",
                prompt_version="^1.0.0",
            )

        kwargs = prompt_class.call_args.kwargs
        assert kwargs.get("max_tokens_override") is None

    @pytest.mark.usefixtures("mock_fs")
    def test_duo_chat_max_tokens_none_when_not_configured(
        self,
        registry: LocalPromptRegistry,
    ):
        """Test that max_tokens_override is None when duo_chat_max_tokens is not configured."""
        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            registry.get(
                prompt_id="chat/react",
                prompt_version="^1.0.0",
            )

        kwargs = prompt_class.call_args.kwargs
        assert kwargs.get("max_tokens_override") is None

    @pytest.mark.usefixtures("mock_fs")
    @pytest.mark.parametrize(
        "use_model_max_tokens,model_max_tokens,duo_chat_max_tokens,expected_override",
        [
            # Flag on, model max_tokens set: use the model's value from models.yml.
            (True, 16_384, None, 16_384),
            # Flag on but no max_tokens in models.yml: no override.
            (True, None, None, None),
            # Flag off: no override even when max_tokens is set.
            (False, 16_384, None, None),
            # Operator global cap wins over the per-model flag.
            (True, 16_384, 4096, 4096),
        ],
    )
    def test_use_model_max_tokens(
        self,
        registry: LocalPromptRegistry,
        model_factories: dict[ModelClassProvider, TypeModelFactory],
        internal_event_client: Mock,
        model_limits: ConfigModelLimits,
        use_model_max_tokens: bool,
        model_max_tokens: int | None,
        duo_chat_max_tokens: int | None,
        expected_override: int | None,
    ):
        # Test use_model_max_tokens uses the model's max_tokens from models.yml.
        if duo_chat_max_tokens is not None:
            reg = LocalPromptRegistry.from_local_yaml(
                prompt_template_factories={},
                model_factories=model_factories,
                internal_event_client=internal_event_client,
                model_limits=model_limits,
                custom_models_enabled=False,
                disable_streaming=False,
                duo_chat_max_tokens=duo_chat_max_tokens,
            )
        else:
            reg = registry

        llm_definition = ChatLiteLLMDefinition(
            name="Kimi K2.6",
            gitlab_identifier="kimi_k2_6_fireworks",
            max_context_tokens=256000,
            use_model_max_tokens=use_model_max_tokens,
            params=ChatLiteLLMParams(
                model="accounts/fireworks/models/kimi-k2p6",
                custom_llm_provider="fireworks_ai",
                max_tokens=model_max_tokens,
            ),
        )
        model_metadata = ModelMetadata(
            provider="gitlab",
            name="kimi_k2_6_fireworks",
            llm_definition=llm_definition,
        )

        with patch("ai_gateway.prompts.registry.Prompt") as prompt_class:
            reg.get(
                prompt_id="chat/react",
                prompt_version="^1.0.0",
                model_metadata=model_metadata,
            )

        kwargs = prompt_class.call_args.kwargs
        assert kwargs.get("max_tokens_override") == expected_override


def test_a_prompt_file_cannot_declare_template(tmp_path: Path):
    # A flow that references a prompt file can't be routed by its format, so the file would run on the old path
    # and the model would get the system prompt with nothing to answer.
    version_file = tmp_path / "1.0.0.yml"
    version_file.write_text(
        "name: Test prompt\nunit_primitive: duo_chat\ntemplate:\n  system: instructions\n"
    )

    with pytest.raises(ValueError, match="only available for prompts declared inline"):
        LocalPromptRegistry._process_version_file(  # pylint: disable=protected-access
            version_file
        )


class TestGetRequiredVariables:
    _PROMPT_BASE_DIR = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "prompts" / "definitions"
    )

    def _create_prompt_file(
        self, fs: FakeFilesystem, prompt_id: str, template: str
    ) -> None:
        """Create a minimal prompt YAML file with the given template string."""
        path = self._PROMPT_BASE_DIR / prompt_id / "base" / "1.0.0.yml"
        yaml_content = "\n".join(
            [
                "---",
                "name: Test prompt",
                "unit_primitive: duo_chat",
                "prompt_template:",
                f"  system: {template!r}",
                "",
            ]
        )
        fs.create_file(path, contents=yaml_content)

    def test_no_version_raises(self, registry: LocalPromptRegistry):
        """File-based prompts without a version constraint raise TemplateNotFoundError."""
        with pytest.raises(TemplateNotFoundError, match="no prompt_version provided"):
            registry.get_required_variables("any_prompt", prompt_version=None)

    @pytest.mark.usefixtures("mock_fs")
    def test_returns_variables_from_template(self, registry: LocalPromptRegistry):
        """File-based prompt with matching version returns template variables."""
        result = registry.get_required_variables("chat/react", prompt_version="^1.0.0")
        assert isinstance(result, set)

    def test_unknown_prompt_raises(self, registry: LocalPromptRegistry):
        """Non-existent prompt ID raises TemplateNotFoundError."""
        with pytest.raises(TemplateNotFoundError):
            registry.get_required_variables("nonexistent", prompt_version="^1.0.0")

    def test_simple_variables_extracted(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Variables referenced in a template are returned as a set."""
        self._create_prompt_file(
            fs, "test/simple_vars", "Hello {{ name }}, goal: {{ goal }}"
        )
        result = registry.get_required_variables(
            "test/simple_vars", prompt_version="^1.0.0"
        )
        assert result == {"name", "goal"}

    def test_no_variables_returns_empty_set(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """A template with no Jinja2 variables returns an empty set."""
        self._create_prompt_file(fs, "test/no_vars", "Hello world")
        result = registry.get_required_variables(
            "test/no_vars", prompt_version="^1.0.0"
        )
        assert result == set()

    def test_duplicate_variables_deduplicated(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Each variable name appears only once even if used multiple times."""
        self._create_prompt_file(fs, "test/dup_vars", "{{ x }} and {{ x }}")
        result = registry.get_required_variables(
            "test/dup_vars", prompt_version="^1.0.0"
        )
        assert result == {"x"}

    def test_variables_with_filters_extracted(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Filter expressions do not obscure the underlying variable name."""
        self._create_prompt_file(fs, "test/filter_vars", "{{ name | upper }}")
        result = registry.get_required_variables(
            "test/filter_vars", prompt_version="^1.0.0"
        )
        assert result == {"name"}

    def test_variables_in_conditionals_extracted(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Variables inside conditional blocks are included in the result."""
        self._create_prompt_file(
            fs,
            "test/cond_vars",
            "{% if flag %}{{ a }}{% else %}{{ b }}{% endif %}",
        )
        result = registry.get_required_variables(
            "test/cond_vars", prompt_version="^1.0.0"
        )
        assert result == {"flag", "a", "b"}

    def test_include_collects_variables_from_nested_template(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Variables from included templates are collected transitively."""
        self._create_prompt_file(
            fs, "test/include_vars", '{{ goal }}\n{%- include "fake.jinja" %}'
        )
        fake_loader = patch(
            "ai_gateway.prompts.base.jinja_loader.get_source",
            return_value=("Nested: {{ nested_var }}", "fake.jinja", lambda: True),
        )
        with fake_loader:
            result = registry.get_required_variables(
                "test/include_vars", prompt_version="^1.0.0"
            )
        assert result == {"goal", "nested_var"}

    @pytest.mark.parametrize(
        ("template", "expected"),
        [
            (
                {"system": "{{ goal }}", "message": "{{ inbound_messages.text }}"},
                {"goal"},
            ),
            ({"system": "{{ inbound_messages }}"}, {"inbound_messages"}),
        ],
        ids=["handed to the message block", "required in system"],
    )
    def test_a_template_prompt_is_handed_inbound_messages_in_message_only(
        self,
        fs: FakeFilesystem,
        registry: LocalPromptRegistry,
        template: dict,
        expected: set[str],
    ):
        self._create_prompt_file(fs, "test/template_vars", "unused")
        # Prompt files may not declare `template` yet, so the config is handed to the variable check directly, as it
        # will be once they may.
        config = PromptConfig(
            name="Test prompt",
            unit_primitive="duo_chat",
            template=Template.model_validate(template),
        )

        with patch.object(registry, "_get_prompt_config", return_value=config):
            result = registry.get_required_variables(
                "test/template_vars", prompt_version="^1.0.0"
            )

        assert result == expected

    def test_include_unknown_template_raises(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """An unresolvable include propagates an exception from get_required_variables."""
        self._create_prompt_file(
            fs, "test/bad_include", '{% include "no_such_template.txt" %}'
        )
        with pytest.raises(Exception):
            registry.get_required_variables("test/bad_include", prompt_version="^1.0.0")

    def test_graph_node_falls_back_to_duo_agent_platform(
        self, registry: LocalPromptRegistry
    ):
        """Graph nodes with no matching feature setting fall back to duo_agent_platform model."""
        metadata = registry._default_model_metadata(
            "unknown_graph_step", "1.0.0", is_graph_node=True
        )
        assert (
            metadata.name == "test"
        )  # duo_agent_platform default_model in test fixture

    @pytest.mark.usefixtures("mock_fs")
    def test_non_graph_node_raises_for_unknown_feature_setting(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Non-graph-node callers get a ValueError when neither `models_from` nor the prompt ID names a feature."""
        fs.create_file(
            self._PROMPT_BASE_DIR / "unknown_step" / "base" / "1.0.0.yml",
            contents="\n".join(
                [
                    "---",
                    "name: Unknown step",
                    "unit_primitive: duo_chat",
                    "prompt_template:",
                    "  user: Hello",
                ]
            ),
        )

        with pytest.raises(
            ValueError,
            match="Prompt 'unknown_step' has no default model. Send `model_metadata` with a `feature_setting`.",
        ):
            registry._default_model_metadata(
                "unknown_step", "1.0.0", is_graph_node=False
            )

    def test_list_system_extracts_variables_from_all_items(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Variables from every item in a list-valued system field are collected."""
        path = self._PROMPT_BASE_DIR / "test/list_system" / "base" / "1.0.0.yml"
        fs.create_file(
            path,
            contents="\n".join(
                [
                    "---",
                    "name: List system prompt",
                    "unit_primitive: duo_chat",
                    "prompt_template:",
                    "  system:",
                    "    - 'Static: {{ static_var }}'",
                    "    - 'Dynamic: {{ dynamic_var }}'",
                    "",
                ]
            ),
        )
        result = registry.get_required_variables(
            "test/list_system", prompt_version="^1.0.0"
        )
        assert result == {"static_var", "dynamic_var"}

    def test_list_system_with_no_variables_returns_empty_set(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """A list-valued system field with no Jinja2 variables returns an empty set."""
        path = self._PROMPT_BASE_DIR / "test/list_no_vars" / "base" / "1.0.0.yml"
        fs.create_file(
            path,
            contents="\n".join(
                [
                    "---",
                    "name: List no vars",
                    "unit_primitive: duo_chat",
                    "prompt_template:",
                    "  system:",
                    "    - 'Static content only'",
                    "    - 'More static content'",
                    "",
                ]
            ),
        )
        result = registry.get_required_variables(
            "test/list_no_vars", prompt_version="^1.0.0"
        )
        assert result == set()

    def test_mixed_string_and_list_fields_extract_all_variables(
        self, fs: FakeFilesystem, registry: LocalPromptRegistry
    ):
        """Variables from both str and list[str] fields are combined in the result."""
        path = self._PROMPT_BASE_DIR / "test/mixed_fields" / "base" / "1.0.0.yml"
        fs.create_file(
            path,
            contents="\n".join(
                [
                    "---",
                    "name: Mixed fields prompt",
                    "unit_primitive: duo_chat",
                    "prompt_template:",
                    "  system:",
                    "    - 'Part1: {{ sys_var }}'",
                    "    - 'Part2: {{ sys_var2 }}'",
                    "  user: 'Hello {{ user_var }}'",
                    "",
                ]
            ),
        )
        result = registry.get_required_variables(
            "test/mixed_fields", prompt_version="^1.0.0"
        )
        assert result == {"sys_var", "sys_var2", "user_var"}


# Prompt IDs that are exclusively invoked as DAP graph nodes (is_graph_node=True).
# is_graph_node=True bypasses feature_setting_for_prompt_id entirely and provides
# the duo_agent_platform feature setting directly, so these do not declare `models_from`.
# When adding a new graph-node prompt with unit_primitive=duo_agent_platform, add its
# ID here.
_GRAPH_NODE_PROMPT_IDS: frozenset[str] = frozenset(
    {
        "analyze_prescan_codebase_results",
        "code_review_prescan",
        "commit_changes",
        "conversation_compaction",
        "conversation_compaction_manual",
        "convert_ci_push_changes",
        "convert_to_gl_ci",
        "developer_agent_prompt",
        "ensure_clean_git_state",
        "explore_directories_for_prescan",
        "fix_pipeline_add_comment",
        "fix_pipeline_checkout_existing_branch",
        "fix_pipeline_code_suggestions",
        "fix_pipeline_context",
        "fix_pipeline_create_branch",
        "fix_pipeline_create_new_mr",
        "fix_pipeline_decide_fix",
        "fix_pipeline_execution",
        "fix_pipeline_new_mr_comment",
        "gitlab_duo_mention_agent_prompt",
        "local_code_review",
        "resolve_dep_bump_pipeline_fix",
        "resolve_sast_evaluate_mr_readiness",
        "resolve_sast_vulnerability_commit",
        "resolve_sast_vulnerability_execution",
        "resolve_sast_vulnerability_push",
        "resolve_sast_vulnerability_push_and_create_mr",
        "risk_assessment",
        "sast_fp_detection_agent_prompt",
        "sast_post_results_to_gitlab_agent_prompt",
        "sast_vulnerability_lines_agent_prompt",
        "sast_vulnerability_report_agent_prompt",
        "sast_vulnerability_source_file_agent_prompt",
        "secret_fp_detection_agent_prompt",
        "secret_post_results_to_gitlab_agent_prompt",
        "secret_vulnerability_lines_agent_prompt",
        "secret_vulnerability_report_agent_prompt",
        "secret_vulnerability_source_file_agent_prompt",
        "security_review",
        "security_review_build_context",
        "security_review_prescan",
        "security_review_respond",
        "security_review_validate",
        "standard_code_review_reviewer",
        "standard_code_review_summarizer",
        "tool_approval_review",
        "validate_sast_fix_has_changes",
        "validate_sast_vulnerability_agent_prompt",
    }
)

# Prompt IDs that the Duo Workflow Service runs in-process, never over the prompt routes. It always passes model
# metadata, so these do not declare `models_from`.
_IN_PROCESS_PROMPT_IDS: frozenset[str] = frozenset(
    {
        # The model routing step runs it with the model of the `classifier` or `small` tag.
        "classify_goal_tier",
        # The auto mode classifier runs it with the decision model it names.
        "tool_approval_decision",
    }
)


class TestDuoAgentPlatformPromptRegistration:
    """
    Safeguard: every prompt with unit_primitive=duo_agent_platform that is called
    directly via HTTP from Rails (not as a DAP graph node) must declare `models_from`
    so AIGW can route requests when model_metadata is absent (e.g. self-managed
    instance with ai_gateway_url set but no model selected).

    When adding a new prompt with unit_primitive=duo_agent_platform you must do one of:
    1. Set `models_from` in each version of the prompt
        (for prompts called directly via HTTP without model_metadata).
    2. Add its ID to _GRAPH_NODE_PROMPT_IDS in this file
        (for prompts always invoked as DAP graph nodes via is_graph_node=True),
        or to _IN_PROCESS_PROMPT_IDS (for prompts that the Duo Workflow Service runs in-process).
    3. Add a matching entry to ai_gateway/model_selection/unit_primitives.yml
        (if the prompt warrants its own standalone feature setting).
    """

    _definitions_dir = (
        Path(__file__).parent.parent.parent / "ai_gateway" / "prompts" / "definitions"
    )
    _unit_primitives_path = (
        Path(__file__).parent.parent.parent
        / "ai_gateway"
        / "model_selection"
        / "unit_primitives.yml"
    )

    def _valid_feature_settings(self) -> set[str]:
        with open(self._unit_primitives_path) as f:
            data = yaml.safe_load(f)
        return {
            entry["feature_setting"] for entry in data["configurable_unit_primitives"]
        }

    def _duo_agent_platform_prompt_ids(self) -> list[str]:
        """Return all prompt IDs whose base definition declares unit_primitive=duo_agent_platform."""
        prompt_ids = []
        for path in sorted(self._definitions_dir.glob("**")):
            yml_files = sorted(path.glob("*.yml"))
            if not yml_files:
                continue
            prompt_id_with_family = path.relative_to(self._definitions_dir)
            if prompt_id_with_family.name != "base":
                continue
            with open(yml_files[0]) as f:
                content = yaml.safe_load(f)
            if content and content.get("unit_primitive") == "duo_agent_platform":
                prompt_ids.append(str(prompt_id_with_family.parent))
        # Moved prompts keep their flat id; skip the <domain>/<feature> alias of each.
        for prompt_id, prompts_dir in sorted(feature_prompt_dirs().items()):
            yml_files = sorted((prompts_dir / "base").glob("*.yml"))
            if "/" in prompt_id or not yml_files:
                continue
            with open(yml_files[0]) as f:
                content = yaml.safe_load(f)
            if content and content.get("unit_primitive") == "duo_agent_platform":
                prompt_ids.append(prompt_id)
        return prompt_ids

    def test_direct_http_prompts_are_registered(self) -> None:
        valid_feature_settings = self._valid_feature_settings()
        missing: list[str] = []

        for prompt_id in self._duo_agent_platform_prompt_ids():
            # Passes if the prompt has its own feature setting in unit_primitives.yml
            if feature_setting_for_prompt_id(prompt_id) in valid_feature_settings:
                continue
            # Passes if each version declares the models it runs on
            if all(_declared_models(prompt_dir(prompt_id)).values()):
                continue
            # Passes if acknowledged as a graph-node-only or in-process prompt
            if prompt_id in _GRAPH_NODE_PROMPT_IDS | _IN_PROCESS_PROMPT_IDS:
                continue
            missing.append(prompt_id)

        assert not missing, (
            "The following prompts declare unit_primitive=duo_agent_platform but are not "
            "registered for routing without model_metadata:\n"
            + "\n".join(f"  - {pid}" for pid in missing)
            + "\n\nSee TestDuoAgentPlatformPromptRegistration docstring for remediation options."
        )


def _declared_models(directory: Path) -> dict[Path, str | None]:
    """Return the `models_from` of each version in `directory`, except the `amazon_q` versions.

    The `amazon_q` versions set none: no feature setting lists their `amazon_q_integration` unit primitive, and the
    allowlist check skips the Amazon Q model metadata that selects them.
    """
    return {
        version_file.relative_to(REPO_ROOT): yaml.safe_load(
            version_file.read_text()
        ).get("models_from")
        for version_file in version_files(directory)
        if version_file.parent.name != "amazon_q"
    }


# Prompts besides `_GRAPH_NODE_PROMPT_IDS` and `_IN_PROCESS_PROMPT_IDS` that declare no `models_from`, because no
# GitLab client calls them on the prompt routes with a feature setting of its own.
_PROMPTS_WITHOUT_MODELS_FROM: frozenset[str] = (
    _GRAPH_NODE_PROMPT_IDS
    | _IN_PROCESS_PROMPT_IDS
    | frozenset(
        {
            # GitLab Rails calls this on the prompt routes with self-hosted model metadata only.
            "model_configuration/check",
            # Clients reach these through other routes.
            "chat/agent",
            "chat/react",
            "embeddings_code",
            # The Duo Workflow Service runs these.
            "create_merge_request",
            "create_repository_branch",
            "programming_agent",
            "push_to_remote",
            "recommend_reviewers_assign",
            "recommend_reviewers_post",
            "review_merge_request_dap",
            "workflow/context_builder",
            "workflow/convert_to_gitlab_ci",
            "workflow/create_branch",
            "workflow/executor",
            "workflow/issue_to_merge_request",
            "workflow/planner",
        }
    )
)


# Prompt versions that declare a unit primitive that the feature setting that GitLab Rails sends doesn't list, with the
# feature setting that they declare as `models_from`.
_VERSIONS_WITH_THE_UNIT_PRIMITIVE_OF_ANOTHER_FEATURE: dict[Path, str] = {
    # The Agent Platform edition of the prompt. It declares `duo_agent_platform`. GitLab 18.9 to 18.11 call it from
    # the comment processing step of the Agent Platform code review flow (gitlab!218609). Later releases do not call it.
    Path(
        "ai/features/review/summarize_review/prompts/base/3.0.0.yml"
    ): "duo_agent_platform",
}


class TestPromptFeatureSettings:
    """Safeguard: every prompt declares `models_from` in each version, or is listed as declaring none.

    The prompt routes check client model metadata against the `models_from` of the prompt version that runs. For a
    version without `models_from`, the client's `feature_setting` selects the allowlist. When you add a prompt that
    GitLab Rails or another client calls on the prompt routes, set `models_from` in each version to the feature setting
    that the client sends for it. `models_from` is only for prompts that the AI Gateway serves over HTTP. Otherwise add
    the prompt to `_GRAPH_NODE_PROMPT_IDS` (graph-node prompts), `_IN_PROCESS_PROMPT_IDS` or
    `_PROMPTS_WITHOUT_MODELS_FROM` in this file.
    """

    def test_every_prompt_declares_its_models_or_is_listed(self) -> None:
        listed = {prompt_dir(prompt_id) for prompt_id in _PROMPTS_WITHOUT_MODELS_FROM}

        unclassified = sorted(
            sorted(prompt_ids)
            for directory, prompt_ids in prompt_ids_by_dir().items()
            if directory not in listed and not any(_declared_models(directory).values())
        )

        assert not unclassified, (
            "These prompts declare no `models_from` and are not listed as declaring none: "
            f"{unclassified}. See the TestPromptFeatureSettings docstring."
        )

    def test_every_listed_prompt_exists(self) -> None:
        known_dirs = prompt_ids_by_dir()

        missing = sorted(
            prompt_id
            for prompt_id in _PROMPTS_WITHOUT_MODELS_FROM
            if prompt_dir(prompt_id) not in known_dirs
        )

        assert not missing

    def test_no_listed_prompt_declares_its_models(self) -> None:
        """A listed prompt sets no `models_from` in any version.

        A listed prompt is a graph-node or Duo Workflow Service prompt, or a prompt that a client calls on the prompt
        routes without a feature setting of its own, like `model_configuration/check`. A prompt that only runs in a flow
        must never set `models_from`: the prompt routes would then serve it. The prompts that clients call get
        `models_from` before the prompt routes reject versions without it.
        """
        declared = sorted(
            str(version)
            for directory in {
                prompt_dir(prompt_id) for prompt_id in _PROMPTS_WITHOUT_MODELS_FROM
            }
            for version, models_from in _declared_models(directory).items()
            if models_from is not None
        )

        assert not declared

    def test_every_version_of_a_prompt_with_models_declares_them(self) -> None:
        """A prompt that declares `models_from` declares it in each version.

        The registry picks the default model of a version without `models_from` from the prompt ID, which does not
        always name a feature setting. The prompt routes check such a version against the client's `feature_setting`.
        """
        listed = {prompt_dir(prompt_id) for prompt_id in _PROMPTS_WITHOUT_MODELS_FROM}

        undeclared = sorted(
            str(version)
            for directory in prompt_ids_by_dir()
            if directory not in listed
            for version, models_from in _declared_models(directory).items()
            if models_from is None
        )

        assert not undeclared

    def test_every_version_of_a_prompt_that_rails_calls_declares_the_feature_that_rails_sends(
        self,
    ) -> None:
        """Each version sets `models_from` to the feature setting that GitLab Rails sends for the prompt, or to the one
        listed for it in `_VERSIONS_WITH_THE_UNIT_PRIMITIVE_OF_ANOTHER_FEATURE`."""
        mismatched = []
        for prompt_id, feature_setting in FEATURE_SETTINGS_THAT_RAILS_SENDS.items():
            for version, models_from in _declared_models(prompt_dir(prompt_id)).items():
                expected = _VERSIONS_WITH_THE_UNIT_PRIMITIVE_OF_ANOTHER_FEATURE.get(
                    version, feature_setting
                )
                if models_from != expected:
                    mismatched.append(
                        f"{version}: models_from is {models_from!r}, expected {expected!r}"
                    )

        assert not mismatched
        assert all(
            (REPO_ROOT / version).is_file()
            for version in _VERSIONS_WITH_THE_UNIT_PRIMITIVE_OF_ANOTHER_FEATURE
        )

    def test_every_spelling_of_a_prompt_with_models_finds_them(
        self, repo_registry: LocalPromptRegistry
    ) -> None:
        """Each ID that loads a prompt version gets the `models_from` of that version.

        The prompt routes take `models_from` from the ID in the path, so another spelling of the ID must not skip it.
        """
        feature_roots.discover_feature_prompts()
        listed = {prompt_dir(prompt_id) for prompt_id in _PROMPTS_WITHOUT_MODELS_FROM}

        missed = []
        with patch.object(
            LocalPromptRegistry,
            "_build_prompt",
            lambda self, **kwargs: kwargs["config"],
        ):
            for directory, prompt_ids in prompt_ids_by_dir().items():
                if directory in listed:
                    continue
                for prompt_id in prompt_ids:
                    for spelling in (
                        prompt_id,
                        f"{prompt_id}/",
                        f"./{prompt_id}",
                        prompt_id.replace("/", "//"),
                    ):
                        try:
                            served = repo_registry.get(spelling, None)
                        except ValueError:
                            continue
                        found = repo_registry.models_from(spelling, None)
                        if found is None or found != served.models_from:
                            missed.append(
                                f"{spelling}: {found!r}, serves {served.models_from!r}"
                            )

        assert not missed

    def test_every_model_family_of_a_prompt_declares_the_same_models(self) -> None:
        """A prompt with more than one model family declares one `models_from` in all of them.

        The prompt routes check the model against the `models_from` of the version that the model's family resolves.
        When `fallback` mode serves another model, its family can resolve another version. That version must check
        against the same models. The `amazon_q` versions set no `models_from`.
        """
        mixed = {}
        for directory in prompt_ids_by_dir():
            families: dict[str, set[str | None]] = {}
            for version_file in version_files(directory):
                if version_file.parent.name == "amazon_q":
                    continue
                families.setdefault(version_file.parent.name, set()).add(
                    yaml.safe_load(version_file.read_text()).get("models_from")
                )
            declared = set().union(*families.values())
            if len(families) > 1 and len(declared) > 1:
                mixed[str(directory.relative_to(REPO_ROOT))] = sorted(
                    map(str, declared)
                )

        assert not mixed


@pytest.fixture(name="repo_registry")
def repo_registry_fixture():
    """A registry that loads the prompt definitions of the repository."""
    return LocalPromptRegistry.from_local_yaml(
        prompt_template_factories={},
        model_factories={},
        internal_event_client=Mock(),
        model_limits=ConfigModelLimits(),
    )


class TestModelsFrom:
    @pytest.mark.parametrize(
        ("prompt_version", "expected"),
        [
            ("3.0.0", "duo_agent_platform"),
            ("^2.0.0", "summarize_review"),
            (None, "summarize_review"),
        ],
    )
    def test_returns_the_models_of_the_version(
        self, repo_registry: LocalPromptRegistry, prompt_version, expected
    ):
        assert repo_registry.models_from("summarize_review", prompt_version) == expected

    @pytest.mark.parametrize(
        "model_metadata",
        [
            pytest.param(
                {"provider": "gitlab", "identifier": "amazon_q"}, id="gitlab-model"
            ),
            pytest.param(
                {"name": "amazon_q", "provider": "amazon_q", "role_arn": "role-arn"},
                id="amazon-q-model",
            ),
        ],
    )
    def test_resolves_the_version_in_base_when_the_folder_of_the_model_family_declares_none(
        self, repo_registry: LocalPromptRegistry, model_metadata
    ):
        """The `amazon_q` versions declare no `models_from`, and the `amazon_q` model family resolves their folder.

        In fallback mode, the client's `feature_setting` would otherwise select the allowlist, and the request could
        run on the default model of another feature.
        """
        assert (
            repo_registry.models_from(
                "chat/explain_code", "1.0.0", create_model_metadata(model_metadata)
            )
            == "duo_chat_explain_code"
        )

    @pytest.mark.parametrize(
        ("prompt_id", "prompt_version", "identifier", "expected"),
        [
            (
                "code_suggestions/generations",
                "^2.0.0",
                "codestral_2508_vertex",
                "code_generations",
            ),
            ("chat/write_tests", "1.2.0", "mistral", "duo_chat_write_tests"),
        ],
    )
    def test_resolves_the_version_in_base_when_the_folder_of_the_model_family_lacks_it(
        self,
        repo_registry: LocalPromptRegistry,
        prompt_id,
        prompt_version,
        identifier,
        expected,
    ):
        """In fallback mode, the allowlist check can serve another model whose family resolves `base`."""
        model_metadata = create_model_metadata(
            {"provider": "gitlab", "identifier": identifier}
        )

        assert (
            repo_registry.models_from(prompt_id, prompt_version, model_metadata)
            == expected
        )

    @pytest.mark.parametrize(
        ("prompt_id", "prompt_version"),
        [
            pytest.param("classify_goal_tier", None, id="version-without-models-from"),
            pytest.param("no/such/prompt", None, id="unknown-prompt"),
            pytest.param("summarize_review", "^9.0.0", id="unknown-version"),
            pytest.param("summarize_review", "not a version", id="invalid-version"),
        ],
    )
    def test_returns_none(
        self, repo_registry: LocalPromptRegistry, prompt_id, prompt_version
    ):
        assert repo_registry.models_from(prompt_id, prompt_version) is None


class TestDefaultModelOfAPromptVersion:
    @pytest.mark.parametrize(
        ("prompt_version", "feature_setting"),
        [
            ("3.0.0", "duo_agent_platform"),
            ("^2.0.0", "summarize_review"),
        ],
    )
    def test_serves_the_default_of_the_version_models(
        self, repo_registry: LocalPromptRegistry, prompt_version, feature_setting
    ):
        metadata = repo_registry._default_model_metadata(
            "summarize_review", prompt_version
        )

        assert (
            metadata.llm_definition.gitlab_identifier
            == ModelSelectionConfig.instance()
            .get_unit_primitive_config_map()[feature_setting]
            .default_model_identifiers[0]
        )

    @pytest.mark.parametrize(
        ("prompt_version", "message"),
        [
            ("^9.0.0", "No version matching '\\^9.0.0'"),
            (
                "not a version",
                "Version 'not a version' is not a valid PEP 440 constraint",
            ),
        ],
    )
    def test_raises_for_an_unknown_version_before_the_feature_of_the_prompt_id(
        self, repo_registry: LocalPromptRegistry, prompt_version, message
    ):
        """The ID of `classify_goal_tier` names no feature setting, so the version error must come first."""
        with pytest.raises(ValueError, match=message):
            repo_registry._default_model_metadata("classify_goal_tier", prompt_version)

    def test_raises_for_a_version_without_models_from_whose_prompt_id_names_no_feature(
        self, repo_registry: LocalPromptRegistry
    ):
        with pytest.raises(
            ValueError,
            match="Prompt 'classify_goal_tier' has no default model. Send `model_metadata` with a `feature_setting`.",
        ):
            repo_registry._default_model_metadata("classify_goal_tier", "^1.0.0")

    def test_serves_base_for_a_legacy_version_without_changing_the_shared_definition(
        self, repo_registry: LocalPromptRegistry
    ):
        config = ModelSelectionConfig.instance()
        identifier = LEGACY_MODEL_MAPPING["chat/agent"]["1.0.0"]
        family = list(config.get_model(identifier).family)

        metadata = repo_registry._default_model_metadata("chat/agent", "1.0.0")

        assert metadata.llm_definition.family == ["base"]
        assert config.get_model(identifier).family == family

    def test_serves_the_default_of_the_prompt_id_for_a_version_without_models_from(
        self, repo_registry: LocalPromptRegistry
    ):
        metadata = repo_registry._default_model_metadata("workflow/planner", "^1.0.0")

        assert (
            metadata.llm_definition.gitlab_identifier
            == ModelSelectionConfig.instance()
            .get_unit_primitive_config_map()["workflow"]
            .default_model_identifiers[0]
        )


class TestSelfHostedModelThatRejectsTemperature:
    """Prompts retry without `temperature` when a self-hosted model rejects it.

    A Bedrock application inference profile ARN doesn't name the model, so `ChatLiteLLM` can't strip `temperature` up
    front for models that deprecated it, such as Claude Opus 4.8. It learns this from Bedrock's error instead. These
    tests build real prompts with the model metadata GitLab sends for a self-hosted model with family Claude, and fake
    only `httpx.AsyncClient.send`, so LiteLLM's own Bedrock code decides whether the retry fires.
    https://gitlab.com/gitlab-org/gitlab/-/work_items/633025
    """

    ARN = "arn:aws:bedrock:eu-west-1:123456789012:application-inference-profile/abcdef123456"

    @pytest.fixture(autouse=True)
    def _self_hosted_bedrock(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKE")
        monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "fake")
        monkeypatch.setenv("AWS_REGION_NAME", "eu-west-1")
        monkeypatch.setattr(get_config().custom_models, "enabled", True)
        monkeypatch.setattr(chat_litellm, "_TEMPERATURE_REJECTING_MODELS", set())

    @pytest.fixture(name="sent_inference_configs")
    def sent_inference_configs_fixture(self):
        """Fake Bedrock that rejects any request carrying `temperature` and accepts the rest."""
        sent: list[dict] = []
        error = {
            "message": "The model returned the following errors: `temperature` is deprecated for this model."
        }
        ok = {
            "output": {
                "message": {"role": "assistant", "content": [{"text": "hello"}]}
            },
            "stopReason": "end_turn",
            "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        }

        async def send(_client, request, **_kwargs):
            inference_config = json.loads(request.content).get("inferenceConfig", {})
            sent.append(inference_config)
            if "temperature" in inference_config:
                return httpx.Response(400, json=error, request=request)
            return httpx.Response(200, json=ok, request=request)

        with patch.object(httpx.AsyncClient, "send", new=send):
            yield sent

    @pytest.fixture(name="prompt_registry")
    def prompt_registry_fixture(self, internal_event_client):
        return LocalPromptRegistry.from_local_yaml(
            # The factories that `ai_gateway/prompts/container.py` registers for these prompts.
            prompt_template_factories={
                "chat/react": ReActPromptTemplate,
                "chat/agent": "duo_workflow_service.agents.prompt_adapter.ChatAgentPromptTemplate",
            },
            model_factories={
                ModelClassProvider.LITE_LLM: partial(
                    chat_litellm.ChatLiteLLM, custom_models_enabled=True, max_retries=0
                )
            },
            internal_event_client=internal_event_client,
            model_limits=ConfigModelLimits(),
            custom_models_enabled=True,
        )

    @pytest.fixture(name="self_hosted_claude")
    def self_hosted_claude_fixture(self):
        return create_model_metadata(
            {
                "provider": "bedrock",
                "name": "claude_3",
                "identifier": f"bedrock/converse/{self.ARN}",
            }
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "prompt_id",
        [
            # Classic chat sets `temperature` in the prompt definition, so the `claude_3` params override can't
            # remove it.
            pytest.param("chat/react", id="classic-chat"),
            # Agentic chat gets `temperature` from the `claude_3` model definition.
            pytest.param("chat/agent", id="agentic-chat"),
        ],
    )
    async def test_prompt_definition_retries_without_temperature(
        self, prompt_registry, self_hosted_claude, sent_inference_configs, prompt_id
    ):
        prompt = prompt_registry.get(
            prompt_id, "^1.0.0", model_metadata=self_hosted_claude, tools=[]
        )

        result = await prompt.bound.last.ainvoke([HumanMessage(content="hi")])

        assert result.content == "hello"
        assert ["temperature" in config for config in sent_inference_configs] == [
            True,
            False,
        ]

    @pytest.mark.asyncio
    async def test_flow_inline_prompt_retries_without_temperature(
        self, prompt_registry, self_hosted_claude, sent_inference_configs
    ):
        """A flow config `prompts:` entry takes its model from the model metadata, so `claude_3` sets `temperature`."""
        flow_registry = InMemoryPromptRegistry(prompt_registry)
        flow_registry.register_prompt(
            "inline",
            {
                "prompt_id": "inline",
                "model": {"params": {"model_class_provider": "litellm"}},
                "prompt_template": {"system": "You are helpful", "user": "{{goal}}"},
            },
        )
        prompt = flow_registry.get(
            "inline", None, model_metadata=self_hosted_claude, tools=[]
        )

        result = await prompt.bound.last.ainvoke([HumanMessage(content="hi")])

        assert result.content == "hello"
        assert ["temperature" in config for config in sent_inference_configs] == [
            True,
            False,
        ]
