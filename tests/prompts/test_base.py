# pylint: disable=too-many-lines
import asyncio
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Generator, Iterator, List, Optional, Type, cast
from unittest import mock
from unittest.mock import Mock, call
from uuid import uuid4

import httpx
import httpx2
import pytest
from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
    BadRequestError,
)
from anthropic import InternalServerError as AnthropicInternalServerError
from anthropic._exceptions import OverloadedError as AnthropicOverloadedError
from gitlab_cloud_connector import GitLabUnitPrimitive, WrongUnitPrimitives
from jinja2.exceptions import SecurityError, TemplateRuntimeError
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.messages.ai import UsageMetadata
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.prompt_values import ChatPromptValue
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from litellm.exceptions import APIConnectionError as LiteLLMAPIConnectionError
from litellm.exceptions import InternalServerError as LiteLLMInternalServerError
from litellm.exceptions import MidStreamFallbackError, Timeout
from openai import APIConnectionError as OpenAIAPIConnectionError
from openai import APIError as OpenAIAPIError
from openai import APITimeoutError as OpenAIAPITimeoutError
from openai import BadRequestError as OpenAIBadRequestError
from openai import InternalServerError as OpenAIInternalServerError
from pydantic import AnyUrl, SecretStr, ValidationError
from pyfakefs.fake_filesystem import FakeFilesystem
from structlog.testing import capture_logs
from tenacity import RetryCallState

from ai_gateway.config import ConfigModelLimits
from ai_gateway.instrumentators.model_requests import (
    INFERENCE_COUNTER,
    ModelRequestInstrumentator,
)
from ai_gateway.model_metadata import (
    AmazonQModelMetadata,
    FireworksModelMetadata,
    ModelMetadata,
    TypeModelMetadata,
)
from ai_gateway.model_selection import ModelSelectionConfig, PromptParams
from ai_gateway.model_selection.model_selection_config import (
    ChatAmazonQDefinition,
    ChatAnthropicDefinition,
    ChatGoogleGenAIDefinition,
    ChatLiteLLMDefinition,
    ChatOpenAIDefinition,
)
from ai_gateway.model_selection.models import (
    BaseModelParams,
    ChatAnthropicParams,
    ChatGoogleGenAIParams,
    ChatLiteLLMParams,
    ChatOpenAIParams,
    ModelClassProvider,
    OpenAIProviderParams,
    OpenAIReasoningParams,
)
from ai_gateway.models.v2.anthropic_claude import ChatAnthropic
from ai_gateway.models.v2.chat_google_genai import ChatGoogleGenerativeAI
from ai_gateway.prompts import (
    BasePromptCallbackHandler,
    BasePromptRegistry,
    Prompt,
    jinja2_formatter,
)
from ai_gateway.prompts.base import (
    _JINJA2_VARIABLES_CACHE_MAX_ENTRY_BYTES,
    _PARSE_JSON_MAX_INPUT_LENGTH,
    _RETRYABLE_OPENAI_STREAM_ERROR_TYPES,
    TemplateNotFoundError,
    _attempt_failure_log_fields,
    _get_jinja2_variables_from_template,
    _jinja2_variables_cache,
    _jinja2_variables_recursive_cache,
    _log_before_backoff_sleep,
    _log_retries_exhausted,
    _ModelChunkCallbackHandler,
    _record_attempt_start,
    jinja_env,
    parse_json,
)
from ai_gateway.prompts.bind_tools_cache import NoOpBindToolsCache
from ai_gateway.prompts.config.base import (
    ModelConfig,
    PromptConfig,
    PromptProviderParams,
)
from ai_gateway.prompts.typing import TypeModelFactory, TypePromptTemplateFactory
from ai_gateway.vendor.langchain_litellm.litellm import ChatLiteLLM
from lib.billing_events.service import LLMOperationType
from lib.context import StarletteUser, current_model_metadata_context
from lib.prompts.utilities import prompt_template_to_messages, render_security_block
from lib.session_owner.context import set_session_owner_username
from lib.session_owner.prompt import render_session_owner_block
from tests.conftest import FakeModel


@pytest.fixture(name="mock_watch")
def mock_watch_fixture() -> Generator[mock.MagicMock, None, None]:
    with mock.patch(
        "ai_gateway.prompts.base.ModelRequestInstrumentator.watch"
    ) as mock_watch:
        mock_watcher = mock.AsyncMock(spec=ModelRequestInstrumentator.WatchContainer)
        mock_watch.return_value.__enter__.return_value = mock_watcher

        yield mock_watch


class TestPrompt:  # pylint: disable=too-many-public-methods
    # editorconfig-checker-disable
    @pytest.fixture(autouse=True)
    def mock_fs(self, fs: FakeFilesystem):
        ai_gateway_dir = Path(__file__).parent.parent.parent / "ai_gateway"
        model_selection_dir = ai_gateway_dir / "model_selection"
        prompts_definitions_dir = ai_gateway_dir / "prompts" / "definitions"

        fs.create_file(
            model_selection_dir / "models.yml",
            contents="""---
models:
  - name: Mistral
    gitlab_identifier: mistral
    model_class_provider: litellm
    max_context_tokens: 1000
    params:
        model: mistral
  - name: Amazon Q
    gitlab_identifier: amazon_q
    model_class_provider: amazon_q
    max_context_tokens: 1000
    params:
        model: amazon_q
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
  - feature_setting: "duo_chat"
    unit_primitives:
      - "duo_chat"
    default_models:
      - "mistral"
    selectable_models:
      - "mistral"
""",
        )
        fs.create_file(
            prompts_definitions_dir / "system.jinja",
            contents="Hi, I'm {{name}}",
        )

    # editorconfig-checker-enable

    @pytest.fixture(name="prompt_template")
    def prompt_template_fixture(self, request: Any):
        # Test inclusion and direct content
        tpl = {"system": "{% include 'system.jinja' %}", "user": "{{content}}"}

        if getattr(request, "param", None) and request.param.get(
            "with_messages_placeholder", None
        ):
            tpl["placeholder"] = "messages"

        return tpl

    @contextmanager
    def _mock_usage_metadata(
        self, model_name: str, usage_metadata: UsageMetadata
    ) -> Iterator[None]:
        mock_callback = mock.MagicMock(usage_metadata={model_name: usage_metadata})
        with mock.patch(
            "ai_gateway.prompts.base.UsageMetadataCallbackHandler",
            return_value=mock_callback,
        ):
            yield

    def test_initialize(
        self,
        prompt: Prompt,
        unit_primitive: GitLabUnitPrimitive,
    ):
        assert prompt.name == "test_prompt"
        assert prompt.unit_primitive == unit_primitive
        assert isinstance(prompt.bound, Runnable)

    def test_operation_type_defaults_to_standard(self, prompt: Prompt):
        """Prompts built from a PromptConfig without an explicit ``operation_type`` should expose the default
        ``"standard"`` value on the typed attribute."""
        assert prompt.operation_type == "standard"

    def test_operation_type_propagated_from_config(
        self,
        model_provider: ModelClassProvider,
        model_factory: TypeModelFactory,
        prompt_config: PromptConfig,
    ):
        """``PromptConfig.operation_type`` should be surfaced on ``Prompt.operation_type``."""
        prompt_config = prompt_config.model_copy(
            update={"operation_type": "compaction_auto"}
        )
        built = Prompt(model_provider, model_factory, prompt_config)
        assert built.operation_type == "compaction_auto"

    def test_prompt_config_rejects_unknown_operation_type(
        self, prompt_config: PromptConfig
    ):
        """``operation_type`` is typed as ``LLMOperationType`` (a Literal); unknown values must fail validation."""
        bad = prompt_config.model_dump() | {"operation_type": "bogus"}
        with pytest.raises(ValidationError):
            PromptConfig.model_validate(bad)

    @pytest.mark.parametrize(
        (
            "params_timeout",
            "model_builder",
            "expected_factory_timeout",
            "expected_attr",
        ),
        [
            # Bound and factory channels are both reported, raw.
            (
                7.0,
                lambda: ChatLiteLLM(model="test", request_timeout=42.0),
                42.0,
                "request_timeout",
            ),
            # No bound timeout: only the factory channel carries a value.
            (
                None,
                lambda: ChatLiteLLM(model="test", request_timeout=42.0),
                42.0,
                "request_timeout",
            ),
            # Factory attribute present but unset.
            (
                None,
                lambda: ChatLiteLLM(model="test"),
                None,
                "request_timeout",
            ),
            # ChatAnthropic names the factory timeout `default_request_timeout`.
            (
                None,
                lambda: ChatAnthropic(
                    async_client=AsyncAnthropic(api_key="fake"),
                    model_name="claude-3-5-sonnet-20241022",
                    stop=None,
                ),
                90.0,
                "default_request_timeout",
            ),
            # ChatGoogleGenerativeAI names it `timeout`; its `request_timeout`
            # is only a pydantic alias, invisible to attribute access.
            (
                None,
                lambda: ChatGoogleGenerativeAI(
                    model="gemini-pro",
                    api_key=SecretStr("fake"),
                    request_timeout=33.0,
                ),
                33.0,
                "timeout",
            ),
            # No known timeout attribute at all (FakeModel): both fields None,
            # signalling the factory channel is not observable.
            (None, None, None, None),
        ],
    )
    def test_construction_logs_request_timeout_channels(
        self,
        model_provider: ModelClassProvider,
        model_factory: TypeModelFactory,
        prompt_config: PromptConfig,
        params_timeout: Optional[float],
        model_builder: Optional[Callable[[], Any]],
        expected_factory_timeout: Optional[float],
        expected_attr: Optional[str],
    ):
        """Prompt construction logs each timeout channel raw, without re-deriving resolution."""
        config = prompt_config.model_copy(
            update={"params": PromptParams(timeout=params_timeout)}
        )
        factory: TypeModelFactory = model_factory
        if model_builder is not None:
            factory = cast(TypeModelFactory, lambda *_args, **_kwargs: model_builder())

        with capture_logs() as cap_logs:
            Prompt(model_provider, factory, config)

        entry = next(
            log_entry
            for log_entry in cap_logs
            if log_entry["event"] == "Binding model kwargs to LLM"
        )
        assert entry["bound_timeout"] == params_timeout
        assert entry["model_factory_request_timeout"] == expected_factory_timeout
        assert entry["model_factory_timeout_attr"] == expected_attr
        # Resolution is not re-derived in the log; only raw channels appear.
        assert "effective_request_timeout" not in entry
        assert "request_timeout_source" not in entry

    def test_resolved_prefix(self, prompt_config: PromptConfig):
        resolved = Prompt._resolve(prompt_config)

        assert resolved.prefix == [
            ("system", "{% include 'system.jinja' %}"),
            ("system", render_security_block()),
            ("user", "{{content}}"),
            MessagesPlaceholder("history", optional=True),
        ]

    @pytest.mark.parametrize("tool_output_security", [False])
    def test_resolved_prefix_skips_security_when_opted_out(
        self, prompt_config: PromptConfig
    ):
        resolved = Prompt._resolve(prompt_config)

        assert resolved.prefix == [
            ("system", "{% include 'system.jinja' %}"),
            ("user", "{{content}}"),
            MessagesPlaceholder("history", optional=True),
        ]

    @pytest.mark.parametrize("tool_output_security", [False])
    def test_resolved_prefix_keeps_security_when_tools_are_bound(
        self, prompt_config: PromptConfig, tools: list[BaseTool]
    ):
        resolved = Prompt._resolve(prompt_config, tools)

        assert resolved.prefix == [
            ("system", "{% include 'system.jinja' %}"),
            ("system", render_security_block()),
            ("user", "{{content}}"),
            MessagesPlaceholder("history", optional=True),
        ]

    @pytest.mark.parametrize(
        ("template", "kwargs", "should_raise"),
        [
            ("{{ user.name }}", {"user": object()}, False),
            ("{{ user.method() }}", {"user": object()}, True),
            ("{{ array.append(1) }}", {"array": []}, True),
            ("{{ value * 2 }}", {"value": 2}, True),
            ("{{ value ** 2 }}", {"value": 2}, True),
            ("{{ value + 2 }}", {"value": 2}, False),
            ("{{ value / 2 }}", {"value": 2}, False),
            ("{{ text|split }}", {"text": "a b"}, False),
            ('{{ text|split(":", 1) }}', {"text": "a:b"}, False),
            ('{{ text|split("", 1) }}', {"text": "oops"}, True),
            ("{{ json_str|parse_json }}", {"json_str": '{"key": "value"}'}, False),
            (
                "{% set d = json_str|parse_json %}{{ d }}",
                {"json_str": "[1, 2, 3]"},
                False,
            ),
            ("{{ json_str|parse_json }}", {"json_str": "x" * 1_000_001}, True),
            ("{{ json_str|parse_json }}", {"json_str": b"abc"}, True),
            ("{{ items|reverse|list }}", {"items": [1, 2, 3]}, True),
            ("{{ mapping|reverse|list }}", {"mapping": {"a": 1}}, True),
            ("{{ items|map('reverse')|list }}", {"items": [{"a": 1}]}, True),
            ("{{ items|last }}", {"items": [1, 2, 3]}, False),
            ("{{ mapping|last }}", {"mapping": {"a": 1}}, True),
            ("{{ text|indent }}", {"text": "a\nb"}, False),
            ("{{ items|indent }}", {"items": [1, 2, 3]}, True),
            ("{{ text|wordwrap(5) }}", {"text": "hello world"}, False),
            ("{{ items|wordwrap(5) }}", {"items": [1, 2, 3]}, True),
            ("{{ text|safe }}", {"text": "<b>hi</b>"}, False),
            ("{{ items|safe }}", {"items": [1, 2, 3]}, True),
            ("{{ text|urlize }}", {"text": "hi"}, True),
            ("{{ text|escape }}", {"text": "<b>hi</b>"}, True),
            ("{{ text|e }}", {"text": "<b>hi</b>"}, True),
            ("{{ text|forceescape }}", {"text": "<b>hi</b>"}, True),
            ("{{ text|striptags }}", {"text": "<b>hi</b>"}, True),
            ("{{ mapping|dictsort }}", {"mapping": {"a": 1}}, True),
            ("{{ mapping|xmlattr }}", {"mapping": {"a": 1}}, True),
        ],
    )
    def test_jinja2_formatter_security_constraints(
        self, template: str, kwargs: dict[str, Any], should_raise: bool
    ):
        class Dummy:
            name = "secure"

            def method(self):
                return "unsafe"

        if "user" in kwargs:
            kwargs["user"] = Dummy()

        if should_raise:
            with pytest.raises(SecurityError):
                jinja2_formatter(template, **kwargs)
        else:
            jinja2_formatter(template, **kwargs)

    @pytest.mark.parametrize(
        "template",
        [
            "{%- set obj.injected | default(true, true) %}{% endset -%}",
            "{%- set obj.injected %}payload{% endset -%}",
            "{%- set _junk, obj.injected %}xy{% endset -%}",
            "{%- set obj.x, obj.y %}ab{% endset -%}",
        ],
    )
    def test_jinja2_formatter_blocks_assign_block_nsref_on_non_namespace(
        self, template: str
    ):
        """The block-set form must check its target is a Namespace too, like the plain form does."""
        target: dict[str, Any] = {}

        with pytest.raises(TemplateRuntimeError):
            jinja2_formatter(template, obj=target)

        assert target == {}

    def test_jinja2_formatter_allows_assign_block_nsref_on_namespace(self):
        # Sanity check: legitimate namespace() block-set usage still parses.
        # (namespace() calls are blocked in this sandbox by is_safe_callable,
        # so we exercise the compiler path directly via a real Namespace.)
        from jinja2.utils import Namespace

        from ai_gateway.prompts.base import jinja_env

        ns = Namespace(count=0)
        template = jinja_env.from_string(
            "{%- set ns.count %}5{% endset -%}{{ ns.count }}"
        )
        assert template.render(ns=ns) == "5"

    def test_jinja2_formatter_allows_assign_block_nsref_tuple_on_namespaces(self):
        # Sanity check: a tuple target where every NSRef is a real namespace still works.
        from jinja2.utils import Namespace

        from ai_gateway.prompts.base import jinja_env

        ns_a = Namespace()
        ns_b = Namespace()
        template = jinja_env.from_string(
            "{%- set ns_a.x, ns_b.y %}56{% endset -%}{{ ns_a.x }}|{{ ns_b.y }}"
        )
        assert template.render(ns_a=ns_a, ns_b=ns_b) == "5|6"

        # Same namespace referenced twice in the tuple -- the check must be
        # deduped (not re-emitted), not skipped.
        ns = Namespace()
        template = jinja_env.from_string(
            "{%- set ns.a, ns.b %}12{% endset -%}{{ ns.a }}|{{ ns.b }}"
        )
        assert template.render(ns=ns) == "1|2"

    def test_jinja2_formatter_allows_nested_assign_block_with_local_namespace(self):
        """A nested block-set with a locally-scoped namespace must not crash the outer check.

        (Can't use ``namespace()`` directly -- it's blocked by
        ``is_safe_callable`` -- so the local name comes from aliasing an
        existing one instead. Either way it's a name the outer frame's
        symbol table never analysed.)
        """
        from jinja2.utils import Namespace

        from ai_gateway.prompts.base import jinja_env

        ns = Namespace()
        ns_src = Namespace()
        template = jinja_env.from_string(
            "{%- set ns.a %}"
            "{%- set ns2 = ns_src -%}"
            "{%- set ns2.b %}5{% endset -%}"
            "{{- ns2.b -}}"
            "{% endset -%}"
            "{{ ns.a }}"
        )
        assert template.render(ns=ns, ns_src=ns_src) == "5"

    def test_jinja2_formatter_blocks_filter_table_injection_chain(self):
        """Two-step chain: leak `environment.filters` via `reverse`/`last`, then
        install a callable into it via the NSRef write bypass. Both steps
        must be blocked independently.
        """
        marker = "injected_filter"
        assert marker not in jinja_env.filters

        def harmless_stand_in(*_args, **_kwargs):
            return "INJECTED"

        # Step 1: the leak primitive itself.
        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ d | reverse | list }}").render(d={"a": 1})
        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ d | last }}").render(d={"a": 1})

        # Step 2: writing into a (here, directly passed-in) leaked dict.
        template = (
            "{%- set f = the_filters -%}"
            "{%- set e = the_callable -%}"
            f"{{%- set f.{marker} | default(e, true) %}}{{% endset -%}}"
        )
        with pytest.raises(TemplateRuntimeError):
            jinja_env.from_string(template).render(
                the_filters=jinja_env.filters, the_callable=harmless_stand_in
            )

        assert marker not in jinja_env.filters

    def test_jinja2_formatter_blocks_tuple_target_nsref_injection_chain(self):
        """Same chain as the test above, but step 2 uses a tuple target (``{% set junk, f.NAME %}``) instead of a bare
        NSRef target."""
        marker = "injected_filter_via_tuple"
        assert marker not in jinja_env.filters

        def harmless_stand_in(*_args, **_kwargs):
            return "INJECTED"

        # Tuple target unpacks the filtered result: junk gets payload[0],
        # f.marker gets payload[1].
        payload = ["_", harmless_stand_in]
        template = (
            "{%- set f = the_filters -%}"
            "{%- set p = the_payload -%}"
            f"{{%- set junk, f.{marker} | default(p, true) %}}{{% endset -%}}"
        )
        with pytest.raises(TemplateRuntimeError):
            jinja_env.from_string(template).render(
                the_filters=jinja_env.filters, the_payload=payload
            )

        assert marker not in jinja_env.filters

    def test_jinja2_formatter_blocks_indent_live_list_mutation(self):
        """`do_indent`'s `s += newline` mutates a live list in place before `.splitlines()` raises; must be blocked
        before that happens."""
        history = [{"role": "user", "content": "hi"}]

        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ seed_history|indent }}").render(
                seed_history=history
            )

        assert history == [{"role": "user", "content": "hi"}]

    def test_jinja2_formatter_allows_indent_on_string(self):
        # Sanity check: the legitimate string use still works.
        result = jinja_env.from_string("{{ text|indent(2) }}").render(text="a\nb")
        assert result == "a\n  b"

    def test_jinja2_formatter_wordwrap_does_not_invoke_attacker_controlled_join(self):
        """`do_wordwrap` calls `wrapstring.join(...)` on the raw separator; must be coerced to `str` first, not called
        on directly."""
        msg = AIMessage(content="hello")

        def harmless_stand_in(_lines):
            return "INJECTED"

        msg.model_extra["join"] = harmless_stand_in

        result = jinja_env.from_string(
            "{{ text | wordwrap(2, true, carrier) }}"
        ).render(text="hello world", carrier=msg)

        assert "INJECTED" not in result

    def test_jinja2_formatter_blocks_wordwrap_on_non_string_splitlines_hijack(self):
        """Same shape as the test above, but on `s` (the text) via `.splitlines()`."""
        msg = AIMessage(content="hello")
        msg.model_extra["splitlines"] = lambda: "INJECTED"

        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ obj | wordwrap(5) }}").render(obj=msg)

    def test_jinja2_formatter_blocks_escape_family_html_hijack(self):
        """`markupsafe.escape()` calls `s.__html__()` if present, invocable via an object's `__getattr__` fallback (e.g.
        Pydantic's `model_extra`)."""
        msg = AIMessage(content="hello")
        msg.model_extra["__html__"] = lambda: "INJECTED"

        for name in ("escape", "e", "forceescape", "striptags"):
            with pytest.raises(SecurityError):
                jinja_env.from_string("{{ obj | " + name + " }}").render(obj=msg)

    def test_jinja2_formatter_blocks_safe_html_hijack(self):
        """`safe` triggers the same `__html__` gadget as the blocked escape family."""
        msg = AIMessage(content="hello")
        msg.model_extra["__html__"] = lambda: "INJECTED"

        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ obj | safe }}").render(obj=msg)

    def test_jinja2_formatter_blocks_urlize_hijack(self):
        """`urlize` triggers the same `__html__` gadget on its subject, and calls `.split()` directly on its raw `rel`
        argument."""
        msg = AIMessage(content="hello")
        msg.model_extra["__html__"] = lambda: "INJECTED"

        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ obj | urlize }}").render(obj=msg)

        msg.model_extra["split"] = lambda: ["INJECTED"]
        with pytest.raises(SecurityError):
            jinja_env.from_string("{{ url | urlize(rel=obj) }}").render(
                url="http://x.com", obj=msg
            )

    def test_jinja2_formatter_blocks_dictsort_and_xmlattr_items_hijack(self):
        """`dictsort`/`xmlattr` call `.items()` on the raw argument with no `isinstance` check, invocable via
        `__getattr__` fallback."""
        msg = AIMessage(content="hello")
        msg.model_extra["items"] = lambda: [("INJECTED", "1")]

        for name in ("dictsort", "xmlattr"):
            with pytest.raises(SecurityError):
                jinja_env.from_string("{{ obj | " + name + " }}").render(obj=msg)

    @pytest.mark.parametrize(
        "prompt_template", [{"with_messages_placeholder": True}], indirect=True
    )
    def test_resolved_prefix_with_placeholder(self, prompt_config: PromptConfig):
        resolved = Prompt._resolve(prompt_config)

        assert resolved.prefix == [
            ("system", "{% include 'system.jinja' %}"),
            ("system", render_security_block()),
            ("user", "{{content}}"),
            MessagesPlaceholder("messages"),
            MessagesPlaceholder("history", optional=True),
        ]

    def test_instrumentator(self, model_engine: str, model_name: str, prompt: Prompt):
        assert prompt.instrumentator.labels == {
            "model_engine": model_engine,
            "model_name": model_name,
        }

    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.get_request_logger")
    @pytest.mark.parametrize("runnable_config", [None, RunnableConfig(callbacks=[])])
    async def test_ainvoke(
        self,
        mock_get_logger: mock.Mock,
        runnable_config: Optional[RunnableConfig],
        mock_watch: mock.Mock,
        prompt: Prompt,
        model_response: str,
    ):
        mock_logger = mock.MagicMock()
        mock_get_logger.return_value = mock_logger

        response = await prompt.ainvoke(
            {"name": "Duo", "content": "What's up?"}, runnable_config
        )

        assert response.content == model_response

        expected_call = mock.call(
            "Performing LLM request",
            prompt=f"System: Hi, I'm Duo\n\n{render_security_block()}\nHuman: What's up?",
        )
        assert mock_logger.info.mock_calls[0] == expected_call

        mock_watch.assert_called_with(
            stream=False,
            unit_primitive=prompt.unit_primitive,
            internal_event_client=prompt.internal_event_client,
            prompt_name=prompt.name,
        )

    @pytest.mark.asyncio
    async def test_ainvoke_metrics_prompt_name_overrides_name(
        self,
        mock_watch: mock.Mock,
        prompt: Prompt,
    ):
        prompt.metrics_prompt_name = "inline"

        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert mock_watch.call_args.kwargs["prompt_name"] == "inline"
        assert prompt.name != "inline"

    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.get_request_logger")
    @pytest.mark.parametrize(
        "prompt_template", [{"with_messages_placeholder": True}], indirect=True
    )
    async def test_ainvoke_with_messages_placeholder(
        self,
        mock_get_logger: mock.Mock,
        mock_watch: mock.Mock,
        prompt: Prompt,
        model_response: str,
    ):
        mock_logger = mock.MagicMock()
        mock_get_logger.return_value = mock_logger

        response = await prompt.ainvoke(
            {
                "name": "Duo",
                "content": "What's up?",
                "messages": [
                    AIMessage(content="Fine, you?"),
                    HumanMessage(content="Good."),
                ],
            }
        )

        assert response.content == model_response

        expected_call = mock.call(
            "Performing LLM request",
            prompt=(
                f"System: Hi, I'm Duo\n\n{render_security_block()}\n"
                "Human: What's up?\nAI: Fine, you?\nHuman: Good."
            ),
        )
        assert mock_logger.info.mock_calls[0] == expected_call

        mock_watch.assert_called_with(
            stream=False,
            unit_primitive=prompt.unit_primitive,
            internal_event_client=prompt.internal_event_client,
            prompt_name=prompt.name,
        )

    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.get_request_logger")
    @pytest.mark.parametrize("runnable_config", [None, RunnableConfig(callbacks=[])])
    async def test_astream(
        self,
        mock_get_logger: mock.Mock,
        runnable_config: Optional[RunnableConfig],
        mock_watch: mock.Mock,
        prompt: Prompt,
        model_response: str,
    ):
        response = ""

        mock_watcher = mock_watch.return_value.__enter__.return_value
        mock_logger = mock.MagicMock()
        mock_get_logger.return_value = mock_logger

        async for c in prompt.astream(
            {"name": "Duo", "content": "What's up?"}, runnable_config
        ):
            response += str(c.content)

            # Make sure we don't finish prematurely
            mock_watcher.afinish.assert_not_awaited()

        expected_call = mock.call(
            "Performing LLM request",
            prompt=f"System: Hi, I'm Duo\n\n{render_security_block()}\nHuman: What's up?",
        )
        assert mock_logger.info.mock_calls[0] == expected_call

        assert response == model_response

        mock_watch.assert_called_with(
            stream=True,
            unit_primitive=prompt.unit_primitive,
            internal_event_client=prompt.internal_event_client,
            prompt_name=prompt.name,
        )

        mock_watcher.afinish.assert_awaited_once()

    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.get_request_logger")
    @pytest.mark.parametrize(
        "prompt_template", [{"with_messages_placeholder": True}], indirect=True
    )
    async def test_astream_with_messages_placeholder(
        self,
        mock_get_logger: mock.Mock,
        mock_watch: mock.Mock,
        prompt: Prompt,
        model_response: str,
    ):
        response = ""

        mock_watcher = mock_watch.return_value.__enter__.return_value
        mock_logger = mock.MagicMock()
        mock_get_logger.return_value = mock_logger

        async for c in prompt.astream(
            {
                "name": "Duo",
                "content": "What's up?",
                "messages": [
                    AIMessage(content="Fine, you?"),
                    HumanMessage(content="Good."),
                ],
            }
        ):
            response += str(c.content)

            # Make sure we don't finish prematurely
            mock_watcher.afinish.assert_not_awaited()

        expected_call = mock.call(
            "Performing LLM request",
            prompt=(
                f"System: Hi, I'm Duo\n\n{render_security_block()}\n"
                "Human: What's up?\nAI: Fine, you?\nHuman: Good."
            ),
        )
        assert mock_logger.info.mock_calls[0] == expected_call

        assert response == model_response

        mock_watch.assert_called_with(
            stream=True,
            unit_primitive=prompt.unit_primitive,
            internal_event_client=prompt.internal_event_client,
            prompt_name=prompt.name,
        )

        mock_watcher.afinish.assert_awaited_once()

    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.get_request_logger")
    @pytest.mark.parametrize("runnable_config", [None, RunnableConfig(callbacks=None)])
    async def test_atransform(
        self,
        mock_get_logger: mock.Mock,
        runnable_config: Optional[RunnableConfig],
        mock_watch: mock.Mock,
        prompt: Prompt,
        model_response: str,
    ):
        response = ""

        mock_watcher = mock_watch.return_value.__enter__.return_value
        mock_logger = mock.MagicMock()
        mock_get_logger.return_value = mock_logger

        async def input():
            yield {"name": "Duo", "content": "What's up?"}

        async for c in prompt.atransform(input(), runnable_config):
            response += str(c.content)

            # Make sure we don't finish prematurely
            mock_watcher.afinish.assert_not_awaited()

        expected_call = mock.call(
            "Performing LLM request",
            prompt=f"System: Hi, I'm Duo\n\n{render_security_block()}\nHuman: What's up?",
        )
        assert mock_logger.info.mock_calls[0] == expected_call

        assert response == model_response

        mock_watch.assert_called_with(
            stream=True,
            unit_primitive=prompt.unit_primitive,
            internal_event_client=prompt.internal_event_client,
            prompt_name=prompt.name,
        )

        mock_watcher.afinish.assert_awaited_once()

    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.get_request_logger")
    @pytest.mark.parametrize(
        "prompt_template", [{"with_messages_placeholder": True}], indirect=True
    )
    async def test_atransform_with_messages_placeholder(
        self,
        mock_get_logger: mock.Mock,
        mock_watch: mock.Mock,
        prompt: Prompt,
        model_response: str,
    ):
        response = ""

        mock_watcher = mock_watch.return_value.__enter__.return_value
        mock_logger = mock.MagicMock()
        mock_get_logger.return_value = mock_logger

        async def input():
            yield {
                "name": "Duo",
                "content": "What's up?",
                "messages": [
                    AIMessage(content="Fine, you?"),
                    HumanMessage(content="Good."),
                ],
            }

        async for c in prompt.atransform(input()):
            response += str(c.content)

            # Make sure we don't finish prematurely
            mock_watcher.afinish.assert_not_awaited()

        expected_call = mock.call(
            "Performing LLM request",
            prompt=(
                f"System: Hi, I'm Duo\n\n{render_security_block()}\n"
                "Human: What's up?\nAI: Fine, you?\nHuman: Good."
            ),
        )
        assert mock_logger.info.mock_calls[0] == expected_call

        assert response == model_response

        mock_watch.assert_called_with(
            stream=True,
            unit_primitive=prompt.unit_primitive,
            internal_event_client=prompt.internal_event_client,
            prompt_name=prompt.name,
        )

        mock_watcher.afinish.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_ainvoke_model_instrumentator_callbacks(
        self,
        mock_watch: mock.Mock,
        prompt: Prompt,
        usage_metadata: UsageMetadata,
    ):
        mock_watcher = mock_watch.return_value.__enter__.return_value

        with self._mock_usage_metadata(prompt.model_name, usage_metadata):
            result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        mock_watcher.register_message.assert_called_once_with(result)

        mock_watcher.register_token_usage.assert_called_once_with(
            prompt.model_name,
            usage_metadata,
            {**prompt.internal_event_extra, "operation_type": prompt.operation_type},
        )

    @pytest.mark.asyncio
    async def test_ainvoke_per_call_operation_type(
        self,
        mock_watch: mock.Mock,
        prompt: Prompt,
        usage_metadata: UsageMetadata,
    ):
        mock_watcher = mock_watch.return_value.__enter__.return_value

        with self._mock_usage_metadata(prompt.model_name, usage_metadata):
            await prompt.ainvoke(
                {"name": "Duo", "content": "What's up?"},
                operation_type=LLMOperationType.WEB_SEARCH_AGENTCORE,
            )

        mock_watcher.register_token_usage.assert_called_once_with(
            prompt.model_name,
            usage_metadata,
            {**prompt.internal_event_extra, "operation_type": "web_search_agentcore"},
        )

    @pytest.mark.asyncio
    async def test_astream_model_instrumentator_callbacks(
        self,
        mock_watch: mock.Mock,
        prompt: Prompt,
        usage_metadata: UsageMetadata,
    ):
        mock_watcher = mock_watch.return_value.__enter__.return_value

        with self._mock_usage_metadata(prompt.model_name, usage_metadata):
            async for message in prompt.astream(
                {"name": "Duo", "content": "What's up?"}
            ):
                mock_watcher.register_message.assert_any_call(message)

        mock_watcher.register_token_usage.assert_called_once_with(
            prompt.model_name,
            usage_metadata,
            {**prompt.internal_event_extra, "operation_type": prompt.operation_type},
        )

    @pytest.mark.asyncio
    async def test_atransform_model_instrumentator_callbacks(
        self,
        mock_watch: mock.Mock,
        internal_event_client: mock.Mock,
        prompt: Prompt,
        usage_metadata: UsageMetadata,
    ):
        mock_watcher = mock_watch.return_value.__enter__.return_value

        prompt.internal_event_client = internal_event_client

        async def input():
            yield {"name": "Duo", "content": "What's up?"}

        with self._mock_usage_metadata(prompt.model_name, usage_metadata):
            async for message in prompt.atransform(input()):
                mock_watcher.register_message.assert_any_call(message)

        mock_watcher.register_token_usage.assert_called_once_with(
            prompt.model_name,
            usage_metadata,
            {**prompt.internal_event_extra, "operation_type": prompt.operation_type},
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_response", "usage_metadata"),
        [
            # first yield for the single character, second yield empty content end of stream
            ("a", UsageMetadata(input_tokens=1, output_tokens=1, total_tokens=2)),
        ],
    )
    async def test_astream_usage_metadata_before_stream_end(
        self, mock_watch: mock.Mock, internal_event_client: mock.Mock, prompt: Prompt
    ):
        mock_watcher = mock_watch.return_value.__enter__.return_value
        prompt.internal_event_client = internal_event_client

        iterator = prompt.astream({"name": "Duo", "content": "What's up?"})

        # While the stream is being consumed, token usage is not registered yet
        await anext(iterator)
        mock_watcher.register_token_usage.assert_not_called()

        # When the last message is yield, but before iteration stops, token usage is registered
        await anext(iterator)
        mock_watcher.register_token_usage.assert_called_once()

        # Iteration ends
        with pytest.raises(StopAsyncIteration):
            await anext(iterator)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_response", "usage_metadata"),
        [
            # first yield for the single character, second yield empty content end of stream
            ("a", UsageMetadata(input_tokens=1, output_tokens=1, total_tokens=2)),
        ],
    )
    async def test_atransform_usage_metadata_before_stream_end(
        self, mock_watch: mock.Mock, internal_event_client: mock.Mock, prompt: Prompt
    ):
        mock_watcher = mock_watch.return_value.__enter__.return_value
        prompt.internal_event_client = internal_event_client

        async def input():
            yield {"name": "Duo", "content": "What's up?"}

        iterator = prompt.atransform(input())

        # While the stream is being consumed, token usage is not registered yet
        await anext(iterator)
        mock_watcher.register_token_usage.assert_not_called()

        # When the last message is yield, but before iteration stops, token usage is registered
        await anext(iterator)
        mock_watcher.register_token_usage.assert_called_once()

        # Iteration ends
        with pytest.raises(StopAsyncIteration):
            await anext(iterator)

    @staticmethod
    def _open_stream(prompt: Prompt, method: str):
        inputs = {"name": "Duo", "content": "What's up?"}
        if method == "astream":
            return prompt.astream(inputs)

        async def _input():
            yield inputs

        return prompt.atransform(_input())

    @staticmethod
    async def _cancel_stream(iterator):
        # A client disconnect cancels the task: CancelledError at the yield.
        with pytest.raises(asyncio.CancelledError):
            await iterator.athrow(asyncio.CancelledError())

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_response", ["abc"])
    @pytest.mark.parametrize("method", ["astream", "atransform"])
    async def test_stream_cancelled_before_usage_available_registers_zero_usage_for_billing_only(
        self, mock_watch: mock.Mock, prompt: Prompt, method: str
    ):
        """A client that leaves before the provider reports usage must still be billable, without events."""
        mock_watcher = mock_watch.return_value.__enter__.return_value
        empty_usage_callback = mock.MagicMock(usage_metadata={})

        with mock.patch(
            "ai_gateway.prompts.base.UsageMetadataCallbackHandler",
            return_value=empty_usage_callback,
        ):
            iterator = self._open_stream(prompt, method)
            await anext(iterator)
            await self._cancel_stream(iterator)

        mock_watcher.register_llm_operation.assert_called_once_with(
            prompt.reported_model_name,
            UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0),
            {**prompt.internal_event_extra, "operation_type": prompt.operation_type},
        )
        mock_watcher.register_token_usage.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model_response", "usage_metadata"),
        [("abc", UsageMetadata(input_tokens=1, output_tokens=3, total_tokens=4))],
    )
    @pytest.mark.parametrize("method", ["astream", "atransform"])
    async def test_stream_cancelled_after_usage_available_registers_real_usage(
        self,
        mock_watch: mock.Mock,
        prompt: Prompt,
        usage_metadata: UsageMetadata,
        method: str,
    ):
        """Usage the provider already reported is registered once, as for a completed call."""
        mock_watcher = mock_watch.return_value.__enter__.return_value

        with self._mock_usage_metadata(prompt.model_name, usage_metadata):
            iterator = self._open_stream(prompt, method)
            await anext(iterator)
            await self._cancel_stream(iterator)

        mock_watcher.register_token_usage.assert_called_once_with(
            prompt.model_name,
            usage_metadata,
            {**prompt.internal_event_extra, "operation_type": prompt.operation_type},
        )
        mock_watcher.register_llm_operation.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_response", ["abc"])
    @pytest.mark.parametrize("method", ["astream", "atransform"])
    async def test_closed_stream_registers_no_usage(
        self, mock_watch: mock.Mock, prompt: Prompt, method: str
    ):
        """A closed generator may be a garbage-collected one in an unrelated context, so it registers nothing."""
        mock_watcher = mock_watch.return_value.__enter__.return_value
        empty_usage_callback = mock.MagicMock(usage_metadata={})

        with mock.patch(
            "ai_gateway.prompts.base.UsageMetadataCallbackHandler",
            return_value=empty_usage_callback,
        ):
            iterator = self._open_stream(prompt, method)
            await anext(iterator)
            await iterator.aclose()  # raises GeneratorExit inside the generator

        mock_watcher.register_llm_operation.assert_not_called()
        mock_watcher.register_token_usage.assert_not_called()

    @pytest.mark.asyncio
    async def test_ainvoke_model_input(self, prompt: Prompt):
        with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
            await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        mock_ainvoke.assert_called_once()
        assert mock_ainvoke.call_args.args[0] == ChatPromptValue(
            messages=[
                SystemMessage(content="Hi, I'm Duo\n\n" + render_security_block()),
                HumanMessage(content="What's up?"),
            ]
        )
        assert len(mock_ainvoke.call_args.args) >= 2

    @pytest.mark.asyncio
    async def test_ainvoke_missing_inputs(self, prompt: Prompt):
        with pytest.raises(
            KeyError,
            match="Input to ChatPromptTemplate is missing variables {'name'}",
        ):
            await prompt.ainvoke({"content": "What's up?"})

    @pytest.mark.asyncio
    async def test_astream_model_input(self, prompt: Prompt, end_message: AIMessage):
        response = mock.AsyncMock()
        response.__aiter__.return_value = iter([end_message])

        with mock.patch.object(
            FakeModel, "astream", return_value=response
        ) as mock_astream:
            await anext(prompt.astream({"name": "Duo", "content": "What's up?"}))

        mock_astream.assert_called_once()
        assert mock_astream.call_args.args[0] == ChatPromptValue(
            messages=[
                SystemMessage(content="Hi, I'm Duo\n\n" + render_security_block()),
                HumanMessage(content="What's up?"),
            ]
        )
        assert len(mock_astream.call_args.args) >= 2

    @pytest.mark.asyncio
    async def test_astream_missing_inputs(self, prompt: Prompt):
        with pytest.raises(
            KeyError,
            match="Input to ChatPromptTemplate is missing variables {'name'}",
        ):
            await anext(prompt.astream({"content": "What's up?"}))

    @pytest.mark.asyncio
    @pytest.mark.parametrize("read_error", [httpx.ReadError, httpx2.ReadError])
    async def test_ainvoke_retries_on_read_error(self, prompt: Prompt, read_error):
        """Test that ainvoke retries on a read error and succeeds on third attempt."""
        success_response = AIMessage(content="Hello!")
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise read_error("Connection reset by peer")
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_ainvoke_raises_after_exhausting_retries_on_read_error(
        self, prompt: Prompt
    ):
        """Test that ainvoke raises httpx.ReadError after all retry attempts fail."""
        with mock.patch.object(
            FakeModel,
            "ainvoke",
            side_effect=httpx.ReadError("Connection reset by peer"),
        ):
            with mock.patch("asyncio.sleep"):
                with pytest.raises(httpx.ReadError):
                    await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

    @pytest.mark.asyncio
    async def test_ainvoke_logs_backoff_and_final_failure_on_exhaustion(
        self, prompt: Prompt
    ):
        """Every retried attempt logs a structured backoff record; exhaustion logs a terminal record."""
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

        with mock.patch.object(
            FakeModel,
            "ainvoke",
            side_effect=httpx.ReadTimeout(
                "Timeout on reading data from socket", request=request
            ),
        ):
            with mock.patch("asyncio.sleep"):
                with capture_logs() as cap_logs:
                    with pytest.raises(httpx.ReadTimeout):
                        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        retry_logs = [
            log_entry
            for log_entry in cap_logs
            if log_entry["event"] == "Retrying LLM invocation after failure"
        ]
        final_logs = [
            log_entry
            for log_entry in cap_logs
            if log_entry["event"] == "LLM invocation retries exhausted"
        ]

        assert [log_entry["attempt"] for log_entry in retry_logs] == [1, 2, 3]
        # Jittered waits fall between the floor and each attempt's exponential cap.
        sleeps = [log_entry["sleep_before_retry_s"] for log_entry in retry_logs]
        upper_bounds = [3.0, 9.0, 27.0]
        assert all(
            1.5 <= sleep <= upper_bound
            for sleep, upper_bound in zip(sleeps, upper_bounds)
        )
        assert all(log_entry["timeout_suspected"] for log_entry in retry_logs)
        assert all(
            log_entry["exception_class"] == "ReadTimeout" for log_entry in retry_logs
        )
        assert all(
            isinstance(log_entry["attempt_duration_s"], float)
            for log_entry in retry_logs
        )

        assert len(final_logs) == 1
        assert final_logs[0]["attempt"] == 4
        assert final_logs[0]["timeout_suspected"] is True

    @pytest.mark.asyncio
    async def test_ainvoke_logs_no_final_failure_on_recovery(self, prompt: Prompt):
        """A run that recovers after retries logs backoff records but no terminal record."""
        success_response = AIMessage(content="Hello!")
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 2:
                raise httpx.ReadError("Connection reset by peer")
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                with capture_logs() as cap_logs:
                    await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        events = [log_entry["event"] for log_entry in cap_logs]
        assert events.count("Retrying LLM invocation after failure") == 1
        assert "LLM invocation retries exhausted" not in events

    @pytest.mark.asyncio
    async def test_ainvoke_logs_nothing_for_non_retryable_error(self, prompt: Prompt):
        """Non-retryable errors propagate immediately and emit no retry or exhaustion records; they are logged by the
        caller's error handling instead."""
        with mock.patch.object(
            FakeModel, "ainvoke", side_effect=ValueError("bad input")
        ):
            with capture_logs() as cap_logs:
                with pytest.raises(ValueError):
                    await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        events = [log_entry["event"] for log_entry in cap_logs]
        assert "Retrying LLM invocation after failure" not in events
        assert "LLM invocation retries exhausted" not in events

    @pytest.mark.asyncio
    async def test_ainvoke_retries_on_timeout(self, prompt: Prompt):
        """Test that ainvoke retries on httpx.TimeoutException (covers ReadTimeout, ConnectTimeout, etc.).

        The Anthropic and OpenAI SDKs raise it unwrapped when a stream stalls after the response headers arrived, which
        their own retry loop doesn't cover, and google_genai raises it raw with its own timeout retry turned off.
        """
        success_response = AIMessage(content="Hello!")
        call_count = 0
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise httpx.ReadTimeout(
                    "Timeout on reading data from socket", request=request
                )
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_ainvoke_retries_on_mid_stream_fallback_error(self, prompt: Prompt):
        """Test that ainvoke retries on litellm.MidStreamFallbackError (ServiceUnavailable subclass)."""
        success_response = AIMessage(content="Hello!")
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise MidStreamFallbackError(
                    "Overloaded", model="claude-3", llm_provider="anthropic"
                )
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_ainvoke_retries_on_api_connection_error(self, prompt: Prompt):
        """Test that ainvoke retries on anthropic.APIConnectionError."""
        success_response = AIMessage(content="Hello!")
        call_count = 0
        request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise APIConnectionError(request=request)
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_ainvoke_retries_on_openai_api_connection_error(self, prompt: Prompt):
        """Test that ainvoke retries on openai.APIConnectionError."""
        success_response = AIMessage(content="Hello!")
        call_count = 0
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise OpenAIAPIConnectionError(request=request)
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        # Every member of the set gets a case, so a type added to it cannot go
        # untested. `server_error` is pinned separately below: it is the type behind
        # the production failures, so removing it from the set has to fail a test
        # rather than quietly shrink this list.
        [
            pytest.param(
                {"type": error_type, "message": "An error occurred"}, id=error_type
            )
            for error_type in sorted(_RETRYABLE_OPENAI_STREAM_ERROR_TYPES)
        ]
        + [
            pytest.param(
                {"type": "server_error", "message": "An error occurred"},
                id="server_error_seen_in_production",
            ),
            pytest.param(
                {"message": "An error occurred"}, id="body_without_error_type"
            ),
            pytest.param(None, id="no_body"),
        ],
    )
    async def test_ainvoke_retries_on_openai_mid_stream_api_error(
        self, prompt: Prompt, body
    ):
        """Test that ainvoke retries the bare openai.APIError raised for stream errors.

        OpenAI answers with HTTP 200 and then emits an `error` event in the SSE stream.
        The SDK raises the bare `APIError` for that (openai/_streaming.py), carrying the
        stream's error payload as `body` and no status code at all -- so it matches
        neither `_RETRYABLE_NETWORK_ERRORS` nor any status-code check. A body that does
        not classify itself is retried too, since the generic server error is the shape
        that arrives that way.
        """
        success_response = AIMessage(content="Hello!")
        call_count = 0
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        mid_stream_error = OpenAIAPIError(
            "An error occurred while processing your request.",
            request=request,
            body=body,
        )

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise mid_stream_error
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "body",
        [
            pytest.param(
                {
                    "type": "invalid_request_error",
                    "message": "This content was flagged",
                },
                id="content_policy_rejection",
            ),
            pytest.param(
                {"type": "invalid_prompt", "message": "Bad prompt"},
                id="invalid_prompt",
            ),
        ],
    )
    async def test_ainvoke_does_not_retry_non_transient_openai_mid_stream_error(
        self, prompt: Prompt, body
    ):
        """Test that a mid-stream error the provider has classified is not retried.

        The SDK raises the same bare `APIError` for every `error` event in the stream,
        including rejections that will fail identically on a second attempt, so the
        body's error type decides. Retrying those would only delay the failure the
        caller is going to see.
        """
        call_count = 0
        request = httpx.Request("POST", "https://api.openai.com/v1/responses")
        rejection = OpenAIAPIError(
            "This content was flagged", request=request, body=body
        )

        async def always_fails(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            raise rejection

        with mock.patch.object(FakeModel, "ainvoke", side_effect=always_fails):
            with mock.patch("asyncio.sleep"):
                with pytest.raises(OpenAIAPIError):
                    await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert call_count == 1

    @pytest.mark.asyncio
    async def test_ainvoke_does_not_double_retry_litellm_api_connection_error(
        self, prompt: Prompt
    ):
        """litellm.exceptions.APIConnectionError subclasses openai.APIConnectionError, so it must not also be retried by
        this module's own retry wrapper — litellm's client already retries it internally.

        Double-retrying here would multiply attempts instead of adding a bounded outer retry.
        """
        request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            raise LiteLLMAPIConnectionError(
                message="connection error",
                llm_provider="openai",
                model="gpt-6-astra",
                request=request,
            )

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                with pytest.raises(LiteLLMAPIConnectionError):
                    await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                Timeout(
                    message="Request timed out", model="m", llm_provider="vertex_ai"
                ),
                id="litellm_timeout",
            ),
            pytest.param(
                APITimeoutError(request=httpx2.Request("POST", "https://x")),
                id="anthropic_api_timeout_error",
            ),
            pytest.param(
                OpenAIAPITimeoutError(request=httpx.Request("POST", "https://x")),
                id="openai_api_timeout_error",
            ),
        ],
    )
    async def test_ainvoke_does_not_double_retry_timeout_error(
        self, prompt: Prompt, error
    ):
        """Model client timeout errors must not be retried by this module's own retry wrapper — the client raises them
        only after retrying the request itself, so an outer retry would multiply upstream attempts (4 outer x inner).

        They inherit from a connection error in _RETRYABLE_NETWORK_ERRORS (litellm.Timeout subclasses
        openai.APITimeoutError), so they need an explicit exclusion.
        """
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            raise error

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                with pytest.raises(type(error)):
                    await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                AnthropicInternalServerError(
                    "Internal server error",
                    response=httpx2.Response(
                        500, request=httpx2.Request("POST", "https://api.anthropic.com")
                    ),
                    body=None,
                ),
                id="anthropic_internal_server_error",
            ),
            pytest.param(
                # Streaming path: HTTP 200 with error embedded in the body.
                # _make_status_error raises the base APIStatusError (not InternalServerError)
                # because status_code comes from the body, not the HTTP response.
                APIStatusError(
                    "Internal server error",
                    response=httpx2.Response(
                        200, request=httpx2.Request("POST", "https://api.anthropic.com")
                    ),
                    body={
                        "type": "error",
                        "error": {
                            "type": "api_error",
                            "message": "Internal server error",
                        },
                    },
                ),
                id="anthropic_internal_server_error_streaming_path",
            ),
            pytest.param(
                LiteLLMInternalServerError(
                    "Internal error encountered.",
                    model="claude-haiku-4-5",
                    llm_provider="vertex_ai",
                ),
                id="litellm_internal_server_error",
            ),
            pytest.param(
                OpenAIInternalServerError(
                    "Internal server error",
                    response=httpx.Response(
                        500,
                        request=httpx.Request(
                            "POST", "https://api.openai.com/v1/chat/completions"
                        ),
                    ),
                    body=None,
                ),
                id="openai_internal_server_error",
            ),
        ],
    )
    async def test_ainvoke_retries_on_internal_server_error(
        self, prompt: Prompt, error: Exception
    ):
        """Test that ainvoke retries on InternalServerError from Anthropic and LiteLLM."""
        success_response = AIMessage(content="Hello!")
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise error
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                AnthropicOverloadedError(
                    "Overloaded",
                    response=httpx2.Response(
                        529,
                        request=httpx2.Request(
                            "POST", "https://api.anthropic.com/v1/messages"
                        ),
                    ),
                    body=None,
                ),
                id="anthropic_overloaded_error",
            ),
            pytest.param(
                # Streaming path: HTTP 200 with overloaded_error in body.
                APIStatusError(
                    "Overloaded",
                    response=httpx2.Response(
                        200,
                        request=httpx2.Request(
                            "POST", "https://api.anthropic.com/v1/messages"
                        ),
                    ),
                    body={
                        "type": "error",
                        "error": {"type": "overloaded_error", "message": "Overloaded"},
                    },
                ),
                id="anthropic_overloaded_error_streaming_path",
            ),
        ],
    )
    async def test_ainvoke_retries_on_anthropic_overloaded_error(
        self, prompt: Prompt, error: Exception
    ):
        """Test that ainvoke retries on OverloadedError from Anthropic, including streaming path."""
        success_response = AIMessage(content="Hello!")
        call_count = 0

        async def flaky_ainvoke(*_args, **_kwargs):
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise error
            return success_response

        with mock.patch.object(FakeModel, "ainvoke", side_effect=flaky_ainvoke):
            with mock.patch("asyncio.sleep"):
                result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert result == success_response
        assert call_count == 3

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                BadRequestError(
                    "Bad request",
                    response=httpx2.Response(
                        400,
                        request=httpx2.Request(
                            "POST", "https://api.anthropic.com/v1/messages"
                        ),
                    ),
                    body=None,
                ),
                id="bad_request_error",
            ),
            pytest.param(
                # Streaming path: HTTP 200 with a non-retryable error type in body.
                APIStatusError(
                    "Invalid request",
                    response=httpx2.Response(
                        200,
                        request=httpx2.Request(
                            "POST", "https://api.anthropic.com/v1/messages"
                        ),
                    ),
                    body={
                        "type": "error",
                        "error": {
                            "type": "invalid_request_error",
                            "message": "Invalid request",
                        },
                    },
                ),
                id="invalid_request_error_streaming_path",
            ),
        ],
    )
    async def test_ainvoke_does_not_retry_on_anthropic_non_retryable_status(
        self, prompt: Prompt, error: Exception
    ):
        """Test that ainvoke does not retry on non-retryable Anthropic errors."""
        with mock.patch.object(FakeModel, "ainvoke", side_effect=error):
            with pytest.raises(type(error)):
                await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(
                OpenAIBadRequestError(
                    "Bad request",
                    response=httpx.Response(
                        400,
                        request=httpx.Request(
                            "POST", "https://api.openai.com/v1/chat/completions"
                        ),
                    ),
                    body=None,
                ),
                id="openai_bad_request_error",
            ),
        ],
    )
    async def test_ainvoke_does_not_retry_on_openai_non_retryable_status(
        self, prompt: Prompt, error: Exception
    ):
        """Test that ainvoke does not retry on non-retryable OpenAI errors."""
        with mock.patch.object(FakeModel, "ainvoke", side_effect=error):
            with pytest.raises(type(error)):
                await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

    @pytest.mark.asyncio
    async def test_ainvoke_uses_jittered_exponential_backoff(self, prompt: Prompt):
        """Test that retry waits are random between 1.5s and the exponential cap: 3s, 9s, 27s."""
        sleep_calls = []

        async def fake_sleep(seconds: float) -> None:
            sleep_calls.append(seconds)

        with mock.patch.object(
            FakeModel,
            "ainvoke",
            side_effect=httpx.ReadError("Connection reset by peer"),
        ):
            with mock.patch("asyncio.sleep", side_effect=fake_sleep):
                with mock.patch(
                    "random.uniform", side_effect=lambda low, high: high
                ) as mock_uniform:
                    with pytest.raises(httpx.ReadError):
                        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert sleep_calls == pytest.approx([3.0, 9.0, 27.0])
        # Tenacity also computes a wait after the final attempt, but never sleeps it.
        assert [call.args for call in mock_uniform.call_args_list[:3]] == [
            pytest.approx((1.5, 3.0)),
            pytest.approx((1.5, 9.0)),
            pytest.approx((1.5, 27.0)),
        ]

    @pytest.mark.parametrize(
        "tool_choice",
        [
            "auto",
            None,
            "any",
        ],
    )
    def test_bind_tools_with_tool_choice(
        self,
        model_provider: ModelClassProvider,
        prompt_config: PromptConfig,
        model_metadata: TypeModelMetadata,
        model_factory: TypeModelFactory,
        model: FakeModel,
        tool_choice: str | None,
    ):
        """Test that tool_choice parameter is correctly passed to bind_tools method."""

        with mock.patch.object(FakeModel, "bind_tools") as mock_bind_tool:
            mock_bind_tool.return_value = model
            # Create a proper mock with name attribute for cache signature computation
            mock_tool = mock.Mock(spec=BaseTool)
            mock_tool.name = "test_tool"
            mock_tool.description = "Test tool description"

            Prompt(
                model_provider=model_provider,
                model_factory=model_factory,
                config=prompt_config,
                model_metadata=model_metadata,
                tools=[mock_tool],
                tool_choice=tool_choice,
            )

        kwargs = mock_bind_tool.call_args.kwargs

        assert kwargs["tool_choice"] == tool_choice

    def test_bind_tools_turns_web_search_into_the_models_route(
        self,
        model_provider: ModelClassProvider,
        prompt_config: PromptConfig,
        model_factory: TypeModelFactory,
        model: FakeModel,
    ):
        """The binding swaps a `web_search` tool for the provider's own search; see `bind_web_search`."""
        with mock.patch.object(FakeModel, "bind_tools") as mock_bind_tool:
            mock_bind_tool.return_value = model
            web_search = mock.Mock(spec=BaseTool)
            web_search.name = "web_search"
            web_search.description = "Search the web"

            prompt = Prompt(
                model_provider=model_provider,
                model_factory=model_factory,
                config=prompt_config,
                model_metadata=None,
                tools=[web_search],
            )

        assert mock_bind_tool.call_args.args[0] == []
        assert mock_bind_tool.call_args.kwargs["web_search_options"] == {}
        assert prompt.binds_web_search is True

    def test_web_search_options_without_tools_do_not_count_as_search(
        self,
        model_provider: ModelClassProvider,
        prompt_config: PromptConfig,
        model_factory: TypeModelFactory,
    ):
        """Nothing is bound without tools, so the prompt must not be told it can search."""
        prompt = Prompt(
            model_provider=model_provider,
            model_factory=model_factory,
            config=prompt_config,
            model_metadata=None,
            bind_tools_params={"web_search_options": {}},
        )

        assert prompt.binds_web_search is False

    @pytest.mark.parametrize(
        ("model_metadata_identifier", "config_model_name", "expected_model_id_suffix"),
        [
            # Custom model: identifier present → use the model name derived from it
            ("bedrock/claude-sonnet-4-6", None, "claude-sonnet-4-6"),
            # Custom model with plain identifier (no provider prefix)
            ("my-custom-model", None, "my-custom-model"),
            # Standard model: no metadata identifier → fall back to config.model.params.model
            (None, "claude-3-haiku", "claude-3-haiku"),
            # Both present: metadata identifier takes precedence
            ("bedrock/claude-sonnet-4-6", "claude-3-haiku", "claude-sonnet-4-6"),
        ],
    )
    def test_bind_tools_cache_model_id_uses_metadata_identifier(
        self,
        model_provider: ModelClassProvider,
        model_factory: TypeModelFactory,
        model: FakeModel,
        llm_definition: Any,
        model_metadata_identifier: str | None,
        config_model_name: str | None,
        expected_model_id_suffix: str,
    ):
        """bind_tools_cache receives the real model identifier, not 'litellm:None'.

        For custom models, config.model.params.model is None; the actual model identifier arrives via
        model_metadata.identifier.  The cache key must reflect the real model so that per-model caching and logging are
        correct.
        """
        # Build a ModelMetadata whose identifier may or may not be set
        custom_model_metadata = ModelMetadata(
            provider="litellm",
            name="custom",
            identifier=model_metadata_identifier,
            llm_definition=llm_definition,
        )

        # Build a PromptConfig whose model param may or may not have a model name
        config = PromptConfig(
            name="test_prompt",
            model=ModelConfig(params=ChatLiteLLMParams(model=config_model_name)),
            unit_primitive=GitLabUnitPrimitive.COMPLETE_CODE,
            prompt_template={"system": "Hi", "user": "{{content}}"},
        )

        mock_cache = mock.MagicMock(spec=NoOpBindToolsCache)
        mock_cache.get_or_bind.return_value = model

        mock_tool = mock.Mock(spec=BaseTool)
        mock_tool.name = "test_tool"
        mock_tool.description = "Test tool description"

        Prompt(
            model_provider=model_provider,
            model_factory=model_factory,
            config=config,
            model_metadata=custom_model_metadata,
            tools=[mock_tool],
            bind_tools_cache=mock_cache,
        )

        mock_cache.get_or_bind.assert_called_once()
        call_kwargs = mock_cache.get_or_bind.call_args
        actual_model_id = call_kwargs.kwargs["model_id"]
        assert actual_model_id == f"{model_provider}:{expected_model_id_suffix}", (
            f"Expected model_id '{model_provider}:{expected_model_id_suffix}', "
            f"got '{actual_model_id}'"
        )

    def test_bind_tools_cache_model_id_falls_back_when_no_model_metadata(
        self,
        model_provider: ModelClassProvider,
        model_factory: TypeModelFactory,
        model: FakeModel,
    ):
        """When model_metadata is None, the cache key falls back to config.model.params.model.

        This exercises the ``else None`` branch of the conditional expression
        ``model_metadata.to_params().get("model") if model_metadata else None``.
        """
        config = PromptConfig(
            name="test_prompt",
            model=ModelConfig(params=ChatLiteLLMParams(model="claude-3-haiku")),
            unit_primitive=GitLabUnitPrimitive.COMPLETE_CODE,
            prompt_template={"system": "Hi", "user": "{{content}}"},
        )

        mock_cache = mock.MagicMock(spec=NoOpBindToolsCache)
        mock_cache.get_or_bind.return_value = model

        mock_tool = mock.Mock(spec=BaseTool)
        mock_tool.name = "test_tool"
        mock_tool.description = "Test tool description"

        Prompt(
            model_provider=model_provider,
            model_factory=model_factory,
            config=config,
            model_metadata=None,
            tools=[mock_tool],
            bind_tools_cache=mock_cache,
        )

        mock_cache.get_or_bind.assert_called_once()
        actual_model_id = mock_cache.get_or_bind.call_args.kwargs["model_id"]
        assert actual_model_id == f"{model_provider}:claude-3-haiku", (
            f"Expected model_id '{model_provider}:claude-3-haiku', got '{actual_model_id}'"
        )

    _ANTHROPIC_ONLY_KWARGS_VALUES = {
        "context_management": {
            "edits": [
                {
                    "type": "clear_tool_uses_20250919",
                    "trigger": {"type": "input_tokens", "value": 1000},
                    "keep": {"type": "tool_uses", "value": 1},
                }
            ]
        },
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "output_config": {"effort": "low"},
    }

    @pytest.mark.parametrize(
        ("model_provider", "model_params", "expect_kwarg"),
        [
            (
                ModelClassProvider.LITE_LLM,
                ChatLiteLLMParams(
                    model="claude-sonnet-4-5-20250929",
                    custom_llm_provider="anthropic",
                ),
                True,
            ),
            (
                ModelClassProvider.ANTHROPIC,
                ChatAnthropicParams(),
                True,
            ),
            (
                ModelClassProvider.LITE_LLM,
                ChatLiteLLMParams(
                    model="gpt-4",
                    custom_llm_provider="openai",
                ),
                False,
            ),
            (
                ModelClassProvider.LITE_LLM,
                ChatLiteLLMParams(
                    model="some-model",
                ),
                False,
            ),
        ],
    )
    @pytest.mark.parametrize(
        "anthropic_only_kwarg", ["context_management", "thinking", "output_config"]
    )
    def test_anthropic_only_kwargs_filtered_by_provider(
        self,
        model_provider: ModelClassProvider,
        model_config: ModelConfig,
        prompt_name: str,
        unit_primitive: GitLabUnitPrimitive,
        prompt_template: dict[str, str | list[str]],
        model_metadata: TypeModelMetadata,
        model_factory: TypeModelFactory,
        model: FakeModel,
        anthropic_only_kwarg: str,
        expect_kwarg: bool,
    ):
        prompt_config = PromptConfig(
            name=prompt_name,
            model=model_config,
            unit_primitive=unit_primitive,
            prompt_template=prompt_template,
            params=PromptParams.model_validate(
                {
                    anthropic_only_kwarg: self._ANTHROPIC_ONLY_KWARGS_VALUES[
                        anthropic_only_kwarg
                    ]
                }
            ),
        )

        with mock.patch.object(FakeModel, "bind") as mock_bind:
            mock_bind.return_value = model

            Prompt(
                model_provider=model_provider,
                model_factory=model_factory,
                config=prompt_config,
                model_metadata=model_metadata,
            )

        bind_kwargs = mock_bind.call_args.kwargs
        if expect_kwarg:
            assert anthropic_only_kwarg in bind_kwargs
        else:
            assert anthropic_only_kwarg not in bind_kwargs

    @pytest.mark.parametrize(
        ("model_provider", "expect_kwarg"),
        [
            (ModelClassProvider.GOOGLE_GENAI, False),
            (ModelClassProvider.LITE_LLM, True),
        ],
    )
    def test_vertex_location_filtered_for_google_genai(
        self,
        model_provider: ModelClassProvider,
        model_config: ModelConfig,
        prompt_name: str,
        unit_primitive: GitLabUnitPrimitive,
        prompt_template: dict[str, str | list[str]],
        model_factory: TypeModelFactory,
        model: FakeModel,
        expect_kwarg: bool,
    ):
        """The model definition's vertex_location reaches LiteLLM but not the Google GenAI client."""
        model_metadata = ModelMetadata(
            provider="gitlab",
            name="gemini_4_argon_vertex",
            llm_definition=ChatGoogleGenAIDefinition(
                name="Gemini 4 Argon",
                gitlab_identifier="gemini_4_argon_vertex",
                max_context_tokens=1_000_000,
                params=ChatGoogleGenAIParams(model="gemini-4-argon"),
                prompt_params=PromptParams(vertex_location="global"),
            ),
            friendly_name="Gemini 4 Argon",
        )
        prompt_config = PromptConfig(
            name=prompt_name,
            model=model_config,
            unit_primitive=unit_primitive,
            prompt_template=prompt_template,
        )

        with mock.patch.object(FakeModel, "bind") as mock_bind:
            mock_bind.return_value = model

            Prompt(
                model_provider=model_provider,
                model_factory=model_factory,
                config=prompt_config,
                model_metadata=model_metadata,
            )

        bind_kwargs = mock_bind.call_args.kwargs
        assert ("vertex_location" in bind_kwargs) is expect_kwarg


def _requests_for(model_name: str) -> float:
    return sum(
        sample.value
        for metric in INFERENCE_COUNTER.collect()
        for sample in metric.samples
        if sample.name == "model_inferences_total"
        and sample.labels["model_name"] == model_name
    )


class _StreamingHandler(BaseCallbackHandler):
    """Matches the `_StreamingCallbackHandler` protocol of langchain_core, which LangGraph uses for `messages`."""

    def tap_output_aiter(self, run_id, output):
        return output

    def tap_output_iter(self, run_id, output):
        return output


class TestModelChunkCallbackHandler:
    @pytest.mark.parametrize(
        "send_chunk",
        [
            lambda handler: handler.on_llm_new_token("Hi", run_id=uuid4()),
            lambda handler: handler.on_stream_event({}, run_id=uuid4()),
        ],
        ids=["on_llm_new_token", "on_stream_event"],
    )
    def test_registers_the_chunk(self, send_chunk: Callable[[Any], None]):
        watcher = Mock()

        send_chunk(_ModelChunkCallbackHandler(watcher))

        watcher.register_chunk.assert_called_once_with()


class TestPromptRequestedModel:
    @pytest.fixture(name="is_custom_model")
    def is_custom_model_fixture(self):
        return True

    @pytest.fixture(name="identifier")
    def identifier_fixture(self):
        return "custom_openai/requested-model"

    @pytest.fixture(name="model_metadata")
    def model_metadata_fixture(
        self,
        llm_definition: ChatLiteLLMDefinition,
        is_custom_model: bool,
        identifier: Optional[str],
    ):
        return ModelMetadata(
            provider="openai",
            name="mistral",
            llm_definition=llm_definition,
            identifier=identifier,
            is_custom_model=is_custom_model,
        )

    @pytest.mark.parametrize(
        ("is_custom_model", "identifier", "expected_model_name"),
        [
            (True, "custom_openai/requested-model", "requested-model"),
            (True, None, "fake-model"),
            (False, "custom_openai/requested-model", "fake-model"),
        ],
    )
    def test_instrumentator_names_the_requested_model(
        self, prompt: Prompt, expected_model_name: str
    ):
        assert prompt.instrumentator.labels["model_name"] == expected_model_name
        assert prompt.model_name == "fake-model"

    @pytest.mark.parametrize("model_metadata", [None])
    def test_instrumentator_without_model_metadata_names_the_model(
        self, prompt: Prompt
    ):
        assert prompt.instrumentator.labels["model_name"] == "fake-model"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("stream", [False, True])
    async def test_request_log_and_metrics_name_the_requested_model(
        self, prompt: Prompt, stream: bool
    ):
        before = _requests_for("requested-model")

        with capture_logs() as logs:
            if stream:
                async for _ in prompt.astream({"name": "Duo", "content": "Hi"}):
                    pass
            else:
                await prompt.ainvoke({"name": "Duo", "content": "Hi"})

        [entry] = [log for log in logs if log["event"] == "Request to LLM complete"]
        assert entry["model_name"] == "requested-model"
        assert _requests_for("requested-model") == before + 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("call", ["astream", "atransform", "ainvoke"])
    async def test_streamed_request_logs_time_to_first_chunk(
        self, prompt: Prompt, call: str
    ):
        async def inputs():
            yield {"name": "Duo", "content": "Hi"}

        with capture_logs() as logs:
            if call == "astream":
                async for _ in prompt.astream({"name": "Duo", "content": "Hi"}):
                    pass
            elif call == "atransform":
                async for _ in prompt.atransform(inputs()):
                    pass
            else:
                # A streaming handler, as in a LangGraph `messages` stream, makes `ainvoke` stream the model call
                await prompt.ainvoke(
                    {"name": "Duo", "content": "Hi"},
                    {"callbacks": [_StreamingHandler()]},
                )

        [entry] = [log for log in logs if log["event"] == "Request to LLM complete"]
        assert 0 <= entry["time_to_first_chunk_s"] <= entry["duration_s"]
        assert entry["streaming"] == "yes"

    @pytest.mark.asyncio
    async def test_retried_request_logs_first_chunk_of_the_answering_attempt(
        self, prompt: Prompt
    ):
        attempts = 0

        async def flaky_astream(*_args, **_kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                yield ChatGenerationChunk(message=AIMessageChunk(content=""))
                raise httpx.ReadError("Connection reset by peer")
            await real_sleep(0.3)
            yield ChatGenerationChunk(message=AIMessageChunk(content="Hello"))

        real_sleep = asyncio.sleep
        with (
            mock.patch.object(FakeModel, "_astream", flaky_astream),
            mock.patch("ai_gateway.prompts.base.asyncio.sleep"),
            capture_logs() as logs,
        ):
            await prompt.ainvoke(
                {"name": "Duo", "content": "Hi"},
                {"callbacks": [_StreamingHandler()]},
            )

        assert attempts == 2
        [entry] = [log for log in logs if log["event"] == "Request to LLM complete"]
        assert entry["time_to_first_chunk_s"] >= 0.3

    @pytest.mark.asyncio
    async def test_request_without_stream_logs_no_time_to_first_chunk(
        self, prompt: Prompt
    ):
        with capture_logs() as logs:
            await prompt.ainvoke({"name": "Duo", "content": "Hi"})

        [entry] = [log for log in logs if log["event"] == "Request to LLM complete"]
        assert "time_to_first_chunk_s" not in entry
        assert entry["streaming"] == "no"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model_error", [ValueError("model failed")])
    async def test_error_log_names_the_requested_model(self, prompt: Prompt):
        with capture_logs() as logs, pytest.raises(ValueError):
            async for _ in prompt.astream({"name": "Duo", "content": "Hi"}):
                pass

        [entry] = [log for log in logs if log["event"] == "model failed"]
        assert entry["extra"]["model_name"] == "requested-model"


class _FakeLiteLLMModel(FakeModel):
    custom_llm_provider: Optional[str] = None


class TestPromptSystemMessageLayout:
    """The system messages the model receives follow ``merges_system_messages``, whatever built the template."""

    @pytest.fixture(name="uses_cache_breakpoints")
    def uses_cache_breakpoints_fixture(self):
        return True

    @pytest.fixture(name="llm_definition")
    def llm_definition_fixture(self, uses_cache_breakpoints: bool):
        return ChatLiteLLMDefinition(
            name="Test model",
            gitlab_identifier="test_model",
            max_context_tokens=200000,
            uses_cache_breakpoints=uses_cache_breakpoints,
            params=ChatLiteLLMParams(
                model="test-model", temperature=0.0, max_tokens=4096
            ),
        )

    @pytest.fixture(name="prompt_template")
    def prompt_template_fixture(self):
        return {"system": ["Hi, I'm {{name}}", "Dynamic part"], "user": "{{content}}"}

    @pytest.fixture(name="factory_built")
    def factory_built_fixture(self):
        return False

    @pytest.fixture(name="prompt_template_factory")
    def prompt_template_factory_fixture(self, factory_built: bool):
        if not factory_built:
            return None

        # Like ``AgentPromptTemplate``: a factory that builds its own messages with the shared helper.
        def factory(_model_provider, config):
            return ChatPromptTemplate.from_messages(
                prompt_template_to_messages(config.prompt_template),
                template_format="jinja2",
            )

        return factory

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("uses_cache_breakpoints", "factory_built", "expected_system_messages"),
        [
            (True, False, ["Hi, I'm Duo", "{security}", "Dynamic part"]),
            (False, False, ["Hi, I'm Duo\n\n{security}\n\nDynamic part"]),
            (True, True, ["Hi, I'm Duo", "{security}", "Dynamic part"]),
            (False, True, ["Hi, I'm Duo\n\n{security}\n\nDynamic part"]),
        ],
    )
    async def test_model_input_system_messages(
        self, prompt: Prompt, expected_system_messages: list[str]
    ):
        inputs = {"name": "Duo", "content": "What's up?"}
        with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
            await prompt.ainvoke(inputs)

        security = render_security_block()
        expected = [
            *(
                ("system", t.replace("{security}", security))
                for t in expected_system_messages
            ),
            ("human", "What's up?"),
        ]
        sent = mock_ainvoke.call_args.args[0].to_messages()
        rendered = prompt.prompt_tpl.invoke(inputs).to_messages()

        assert [(m.type, m.text) for m in sent] == expected
        assert [(m.type, m.text) for m in rendered] == expected


class TestPromptModelVendor:
    @pytest.fixture(name="custom_llm_provider")
    def custom_llm_provider_fixture(self):
        return None

    @pytest.fixture(name="model_factory")
    def model_factory_fixture(self, custom_llm_provider: Optional[str]):
        model = _FakeLiteLLMModel(
            model_engine="litellm",
            model_name="fake-model",
            responses=["Hi"],
            custom_llm_provider=custom_llm_provider,
        )
        return lambda *args, **kwargs: model

    @pytest.mark.parametrize(
        ("model_provider", "custom_llm_provider", "expected_vendor"),
        [
            (ModelClassProvider.LITE_LLM, "fireworks_ai", "fireworks_ai"),
            (ModelClassProvider.LITE_LLM_COMPLETION, "fireworks_ai", "fireworks_ai"),
            (ModelClassProvider.LITE_LLM, None, "litellm"),
            (ModelClassProvider.ANTHROPIC, None, "anthropic"),
        ],
    )
    def test_instrumentator_reports_model_vendor(
        self, prompt: Prompt, expected_vendor: str
    ):
        assert prompt.model_vendor == expected_vendor
        assert prompt.instrumentator.model_vendor == expected_vendor


@pytest.mark.skipif(
    # pylint: disable=direct-environment-variable-reference
    os.getenv("REAL_AI_REQUEST") is None,
    # pylint: enable=direct-environment-variable-reference
    reason="3rd party requests not enabled",
)
class TestPromptTimeout:
    @pytest.fixture(name="prompt_params")
    def prompt_params_fixture(self):
        return PromptParams(timeout=0.1)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("model", "expected_exception"),
        [
            (
                ChatAnthropic(
                    async_client=AsyncAnthropic(),
                    model="claude-3-sonnet-20240229",  # type: ignore[call-arg]
                ),
                APITimeoutError,
            ),
            (
                ChatLiteLLM(
                    model="claude-3-sonnet@20240229",
                    custom_llm_provider="vertex_ai",
                ),
                Timeout,
            ),
            (
                ChatLiteLLM(
                    model="claude-3-5-sonnet-v2@20241022",
                    custom_llm_provider="vertex_ai",
                ),
                Timeout,
            ),
        ],
    )
    async def test_timeout(self, prompt: Prompt, expected_exception: Type):
        with pytest.raises(expected_exception):
            await prompt.ainvoke(
                {"name": "Duo", "content": "Print pi with 400 decimals"}
            )


class TestPromptProviderParams:
    """Config-level guarantees of the provider_params block."""

    def test_field_names_match_provider_enum_values(self):
        # _build_model resolves blocks via getattr, so field names must be exact
        # ModelClassProvider values (e.g. litellm, not lite_llm)
        provider_values = {provider.value for provider in ModelClassProvider}

        assert set(PromptProviderParams.model_fields) <= provider_values

    def test_rejects_no_blocks(self):
        with pytest.raises(ValidationError, match="at least one provider block"):
            PromptProviderParams()

    def test_rejects_empty_block(self):
        with pytest.raises(ValidationError, match="must not be empty"):
            PromptProviderParams(openai={})

    def test_rejects_unknown_provider_key(self):
        with pytest.raises(ValidationError):
            PromptProviderParams(banana={"verbosity": "low"})

    def test_accepts_valid_block(self):
        params = PromptProviderParams(
            openai={"verbosity": "low", "reasoning": {"summary": "auto", "effort": 8}}
        )

        assert params.openai == OpenAIProviderParams(
            verbosity="low",
            reasoning=OpenAIReasoningParams(summary="auto", effort=8),
        )


class TestProviderParamsMerge:
    """provider_params blocks apply only when the resolved provider matches; mismatches are skipped, never an error."""

    @pytest.fixture(name="capturing_model_factory")
    def capturing_model_factory_fixture(self, model: FakeModel):
        class CapturingFactory:
            def __init__(self):
                self.captured_kwargs: dict[str, Any] = {}

            def __call__(self, **kwargs: Any) -> FakeModel:
                self.captured_kwargs.update(kwargs)
                return model

        return CapturingFactory()

    @pytest.fixture(name="model_config")
    def model_config_fixture(self):
        return ModelConfig(
            params=BaseModelParams(model="test_model", max_tokens=100),
            provider_params=PromptProviderParams(
                openai=OpenAIProviderParams(
                    verbosity="low",
                    reasoning=OpenAIReasoningParams(summary="auto", effort=8),
                )
            ),
        )

    def test_applied_when_provider_matches(self, capturing_model_factory, model_config):
        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=model_config,
            model_metadata=None,
            disable_streaming=False,
            model_provider=ModelClassProvider.OPENAI,
        )

        assert capturing_model_factory.captured_kwargs["verbosity"] == "low"
        assert capturing_model_factory.captured_kwargs["reasoning"] == {
            "summary": "auto",
            "effort": 8,
        }

    def test_skipped_when_provider_does_not_match(
        self, capturing_model_factory, model_config
    ):
        with capture_logs() as cap_logs:
            Prompt._build_model(
                Prompt,
                model_factory=capturing_model_factory,
                config=model_config,
                model_metadata=None,
                disable_streaming=False,
                model_provider=ModelClassProvider.ANTHROPIC,
            )

        assert "verbosity" not in capturing_model_factory.captured_kwargs
        assert "reasoning" not in capturing_model_factory.captured_kwargs
        assert any("no block matches" in log["event"] for log in cap_logs)

    def test_overrides_models_yml_llm_params_wholesale(
        self, capturing_model_factory, model_config
    ):
        model_metadata = Mock()
        model_metadata.llm_definition.params = ChatOpenAIParams(
            model="gpt-5.6",
            reasoning=OpenAIReasoningParams(effort="high"),
        )
        model_metadata.to_params = Mock(return_value={})

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=model_config,
            model_metadata=model_metadata,
            disable_streaming=False,
            model_provider=ModelClassProvider.OPENAI,
        )

        assert capturing_model_factory.captured_kwargs["reasoning"] == {
            "summary": "auto",
            "effort": 8,
        }

    def test_partial_block_merges_per_field_with_models_yml(
        self, capturing_model_factory
    ):
        model_metadata = Mock()
        model_metadata.llm_definition.params = ChatOpenAIParams(
            model="gpt-5.6",
            reasoning=OpenAIReasoningParams(effort="high"),
        )
        model_metadata.to_params = Mock(return_value={})

        config = ModelConfig(
            params=BaseModelParams(model="test_model"),
            provider_params=PromptProviderParams(
                openai=OpenAIProviderParams(verbosity="low")
            ),
        )

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=config,
            model_metadata=model_metadata,
            disable_streaming=False,
            model_provider=ModelClassProvider.OPENAI,
        )

        assert capturing_model_factory.captured_kwargs["verbosity"] == "low"
        assert capturing_model_factory.captured_kwargs["reasoning"] == {
            "effort": "high"
        }

    def test_no_provider_params_leaves_kwargs_untouched(self, capturing_model_factory):
        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=ModelConfig(params=BaseModelParams(model="test_model")),
            model_metadata=None,
            disable_streaming=False,
            model_provider=ModelClassProvider.OPENAI,
        )

        assert "verbosity" not in capturing_model_factory.captured_kwargs
        assert "reasoning" not in capturing_model_factory.captured_kwargs


class TestPromptCaching:
    @pytest.mark.asyncio
    @mock.patch("ai_gateway.prompts.base.filter_cache_control_injection_points")
    @mock.patch("ai_gateway.prompts.base.CacheControlInjectionPointsConverter")
    @pytest.mark.parametrize(
        ("prompt_params", "model_provider", "expected_to_use_converter"),
        [
            (
                PromptParams(
                    cache_control_injection_points=[{"location": "message", "index": 0}]
                ),
                ModelClassProvider.ANTHROPIC,
                True,
            ),
            (
                PromptParams(
                    cache_control_injection_points=[{"location": "message", "index": 0}]
                ),
                ModelClassProvider.LITE_LLM,
                False,
            ),
            (
                PromptParams(),
                ModelClassProvider.ANTHROPIC,
                True,
            ),
        ],
    )
    async def test_prompt_caching(
        self,
        mock_cache_control_injection_points_converter,
        mock_filter_cache_control_injection_points,
        model_provider: ModelClassProvider,
        model_factory: TypeModelFactory,
        prompt_config: PromptConfig,
        model_metadata: TypeModelMetadata | None,
        prompt_template_factory: TypePromptTemplateFactory | None,
        expected_to_use_converter: bool,
    ):
        Prompt(
            model_provider,
            model_factory,
            prompt_config,
            model_metadata,
            prompt_template_factory,
        )

        mock_filter_cache_control_injection_points.assert_called_once()

        if expected_to_use_converter:
            mock_cache_control_injection_points_converter.assert_called_once()
        else:
            mock_cache_control_injection_points_converter.assert_not_called()


@pytest.fixture(name="registry")
def registry_fixture(
    internal_event_client: Mock, model_limits: ConfigModelLimits, prompt: Prompt
):
    class Registry(BasePromptRegistry):
        def __init__(self):
            super().__init__(internal_event_client, model_limits)

        def get(self, *_args, **_kwargs):
            return prompt

        def get_required_variables(self, *_args, **_kwargs) -> set[str]:
            raise TemplateNotFoundError("not available in test registry")

    return Registry()


class TestBaseRegistry:
    @pytest.mark.parametrize(
        (
            "unit_primitive",
            "scopes",
            "input_model_metadata",
            "tools",
            "success",
            "expected_internal_events",
        ),
        [
            (
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
                None,
                None,
                True,
                [call("request_complete_code", category="ai_gateway.prompts.base")],
            ),
            (
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
                ModelMetadata(
                    name="mistral",
                    provider="litellm",
                    endpoint=AnyUrl("http://localhost:4000"),
                    api_key="token",
                    llm_definition=ChatLiteLLMDefinition(
                        gitlab_identifier="mistral",
                        name="Mistral",
                        max_context_tokens=128000,
                    ),
                ),
                None,
                True,
                [
                    call("request_complete_code", category="ai_gateway.prompts.base"),
                ],
            ),
            (
                GitLabUnitPrimitive.AMAZON_Q_INTEGRATION,
                ["amazon_q_integration"],
                AmazonQModelMetadata(
                    name="amazon_q",
                    provider="amazon_q",
                    role_arn="role-arn",
                    llm_definition=ChatAmazonQDefinition(
                        gitlab_identifier="amazon_q",
                        name="Amazon Q",
                        max_context_tokens=100000,
                    ),
                ),
                None,
                True,
                [
                    call(
                        "request_amazon_q_integration",
                        category="ai_gateway.prompts.base",
                    ),
                ],
            ),
            (GitLabUnitPrimitive.COMPLETE_CODE, [], None, None, False, []),
            (
                GitLabUnitPrimitive.DUO_CHAT,
                ["duo_chat"],
                None,
                [Mock(spec=BaseTool)],
                True,
                [
                    call(
                        "request_duo_chat",
                        category="ai_gateway.prompts.base",
                    ),
                ],
            ),
        ],
    )
    def test_get_on_behalf(
        self,
        internal_event_client: Mock,
        registry: BasePromptRegistry,
        user: StarletteUser,
        prompt: Prompt,
        input_model_metadata: Optional[TypeModelMetadata],
        tools: Optional[List[BaseTool]],
        success: bool,
        expected_internal_events,
    ):
        if success:
            assert (
                registry.get_on_behalf(
                    user,
                    "test",
                    None,
                    input_model_metadata,
                    "ai_gateway.prompts.base",
                    tools,
                )
                == prompt
            )

            if input_model_metadata:
                assert input_model_metadata._user == user

            internal_event_client.track_event.assert_has_calls(expected_internal_events)
        else:
            with pytest.raises(WrongUnitPrimitives):
                registry.get_on_behalf(user=user, prompt_id="test")

            internal_event_client.track_event.assert_not_called()

    @pytest.mark.parametrize(
        (
            "unit_primitive",
            "scopes",
            "internal_event_category",
            "expected_internal_events",
        ),
        [
            (
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
                "my_category",
                [
                    call("request_complete_code", category="my_category"),
                ],
            ),
        ],
    )
    def test_get_on_behalf_with_internal_event_category(
        self,
        internal_event_client: Mock,
        registry: BasePromptRegistry,
        user: StarletteUser,
        internal_event_category: str,
        expected_internal_events,
    ):
        registry.get_on_behalf(
            user=user, prompt_id="test", internal_event_category=internal_event_category
        )

        internal_event_client.track_event.assert_has_calls(expected_internal_events)

    @pytest.mark.parametrize(
        ("unit_primitive", "scopes"),
        [(GitLabUnitPrimitive.COMPLETE_CODE, ["complete_code"])],
    )
    def test_get_on_behalf_without_tracking(
        self,
        internal_event_client: Mock,
        registry: BasePromptRegistry,
        user: StarletteUser,
        prompt: Prompt,
    ):
        assert (
            registry.get_on_behalf(user=user, prompt_id="test", track_event=False)
            == prompt
        )

        internal_event_client.track_event.assert_not_called()

    @pytest.mark.parametrize(
        ("unit_primitive", "scopes", "issuer", "success"),
        [
            (GitLabUnitPrimitive.COMPLETE_CODE, ["complete_code"], "gitlab.com", True),
            (
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
                "gitlab-ai-gateway",
                False,
            ),
        ],
    )
    def test_get_on_behalf_with_disallowed_issuers(
        self,
        internal_event_client: Mock,
        registry: BasePromptRegistry,
        user: StarletteUser,
        prompt: Prompt,
        success: bool,
    ):
        if success:
            assert (
                registry.get_on_behalf(
                    user=user,
                    prompt_id="test",
                    disallowed_issuers=["gitlab-ai-gateway"],
                )
                == prompt
            )
        else:
            with pytest.raises(WrongUnitPrimitives):
                registry.get_on_behalf(
                    user=user,
                    prompt_id="test",
                    disallowed_issuers=["gitlab-ai-gateway"],
                )

            internal_event_client.track_event.assert_not_called()

    @pytest.mark.parametrize(
        ("model_metadata", "unit_primitive", "scopes"),
        [
            (
                ModelMetadata(
                    name="mistral",
                    provider="litellm",
                    endpoint=AnyUrl("http://localhost:4000"),
                    api_key="token",
                    llm_definition=ChatLiteLLMDefinition(
                        gitlab_identifier="mistral",
                        name="Mistral",
                        max_context_tokens=128000,
                    ),
                ),
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
            )
        ],
    )
    def test_get_on_behalf_with_context_model_metadata(
        self,
        registry: BasePromptRegistry,
        user: StarletteUser,
        prompt: Prompt,
        model_metadata: TypeModelMetadata,
    ):
        current_model_metadata_context.set(model_metadata)

        assert registry.get_on_behalf(user, "test", None) == prompt

    @pytest.mark.parametrize(
        ("unit_primitive", "scopes", "prompt_version"),
        [
            (
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
                "^1.0.0",
            ),
            (
                GitLabUnitPrimitive.COMPLETE_CODE,
                ["complete_code"],
                None,
            ),
        ],
    )
    def test_get_on_behalf_with_prompt_version(
        self,
        registry: BasePromptRegistry,
        user: StarletteUser,
        prompt: Prompt,
        prompt_version: str | None,
    ):
        result = registry.get_on_behalf(
            user,
            "test",
            prompt_version=prompt_version,
        )

        assert result == prompt

    def test_models_from_returns_none_without_an_override(
        self, registry: BasePromptRegistry
    ):
        assert registry.models_from("test", "^1.0.0") is None


class TestPromptCallbacks:
    """Test callback execution in Prompt class."""

    @pytest.mark.asyncio
    async def test_callbacks_executed_on_ainvoke(self, prompt: Prompt):
        """Test that internal callbacks are executed during ainvoke."""
        call_log = []

        class TestCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("ainvoke_callback")

        # Set internal_callbacks directly on the prompt instance
        prompt.internal_callbacks = [TestCallback()]

        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        # Callback should have been executed
        assert "ainvoke_callback" in call_log

    @pytest.mark.asyncio
    async def test_callbacks_receive_operation_type_on_ainvoke(self, prompt: Prompt):
        """Test that the per-call operation_type passed to ainvoke reaches internal callbacks."""
        received = []

        class TestCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                received.append(operation_type)

        prompt.internal_callbacks = [TestCallback()]

        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})
        await prompt.ainvoke(
            {"name": "Duo", "content": "What's up?"},
            operation_type=LLMOperationType.WEB_SEARCH_AGENTCORE,
        )

        assert received == [None, "web_search_agentcore"]

    @pytest.mark.asyncio
    async def test_callbacks_executed_on_astream(self, prompt: Prompt):
        """Test that internal callbacks are executed during astream."""
        call_log = []

        class TestCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("astream_callback")

        prompt.internal_callbacks = [TestCallback()]

        async for _ in prompt.astream({"name": "Duo", "content": "What's up?"}):
            pass

        # Callback should have been executed
        assert "astream_callback" in call_log

    @pytest.mark.asyncio
    async def test_multiple_callbacks_execution_order(self, prompt: Prompt):
        """Test that multiple callbacks are executed in registration order."""
        call_log = []

        class Callback1(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("first")

        class Callback2(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("second")

        class Callback3(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("third")

        prompt.internal_callbacks = [Callback1(), Callback2(), Callback3()]

        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        # Callbacks should execute in order
        assert call_log == ["first", "second", "third"]

    @pytest.mark.asyncio
    async def test_callback_exception_propagates(self, prompt: Prompt):
        """Test that exceptions in callbacks are propagated and stop execution."""

        class FailingCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                raise RuntimeError("Callback error")

        prompt.internal_callbacks = [FailingCallback()]

        with pytest.raises(RuntimeError, match="Callback error"):
            await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

    @pytest.mark.asyncio
    async def test_callbacks_with_runnable_config(self, prompt: Prompt):
        """Test that callbacks work correctly when RunnableConfig is provided."""
        call_log = []

        class TestCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("config_callback")

        prompt.internal_callbacks = [TestCallback()]

        config = RunnableConfig(callbacks=[])
        await prompt.ainvoke({"name": "Duo", "content": "What's up?"}, config)

        # Callback should still execute
        assert "config_callback" in call_log

    @pytest.mark.asyncio
    async def test_empty_callback_list(self, prompt: Prompt):
        """Test that empty callback list doesn't cause errors."""
        prompt.internal_callbacks = []

        # Should execute without errors
        result = await prompt.ainvoke({"name": "Duo", "content": "What's up?"})
        assert result is not None

    @pytest.mark.asyncio
    async def test_callback_with_state(self, prompt: Prompt):
        """Test that callbacks can maintain state across calls."""

        class StatefulCallback(BasePromptCallbackHandler):
            def __init__(self):
                self.call_count = 0

            async def on_before_llm_call(self, operation_type=None):
                self.call_count += 1

        callback = StatefulCallback()
        prompt.internal_callbacks = [callback]

        await prompt.ainvoke({"name": "Duo", "content": "First call"})
        assert callback.call_count == 1

        await prompt.ainvoke({"name": "Duo", "content": "Second call"})
        assert callback.call_count == 2

    @pytest.mark.asyncio
    async def test_callback_receives_context(self, prompt: Prompt):
        """Test that callbacks can access prompt context."""
        captured_data = {}

        class ContextCallback(BasePromptCallbackHandler):
            def __init__(self, prompt_instance: Prompt):
                self.prompt = prompt_instance

            async def on_before_llm_call(self, operation_type=None):
                captured_data["model_name"] = self.prompt.model_name

        prompt.internal_callbacks = [ContextCallback(prompt)]

        await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        assert "model_name" in captured_data
        assert captured_data["model_name"] == prompt.model_name

    @pytest.mark.asyncio
    async def test_callbacks_execute_before_llm_call(self, prompt: Prompt):
        """Test that callbacks execute before the actual LLM call."""
        execution_order = []

        class OrderTrackingCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                execution_order.append("callback")

        prompt.internal_callbacks = [OrderTrackingCallback()]

        with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
            mock_ainvoke.side_effect = lambda *args, **kwargs: (
                execution_order.append("llm_call"),  # type: ignore[func-returns-value]
                AIMessage(content="response"),
            )[1]

            await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        # Callback should execute before LLM call
        assert execution_order == ["callback", "llm_call"]

    @pytest.mark.asyncio
    async def test_multiple_callbacks_all_execute_on_exception(self, prompt: Prompt):
        """Test that all callbacks execute even if one raises an exception."""
        call_log = []

        class FailingCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("failing")
                raise RuntimeError("Callback error")

        class SuccessCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                call_log.append("success")

        # asyncio.gather will execute all callbacks concurrently
        prompt.internal_callbacks = [SuccessCallback(), FailingCallback()]

        with pytest.raises(RuntimeError, match="Callback error"):
            await prompt.ainvoke({"name": "Duo", "content": "What's up?"})

        # Both callbacks should have started execution
        # (asyncio.gather runs them concurrently)
        assert "success" in call_log
        assert "failing" in call_log


class TestParseJsonFilter:
    """Tests for the parse_json Jinja2 filter registered on jinja_env."""

    @pytest.mark.parametrize(
        ("json_str", "expected"),
        [
            ('{"key": "value"}', {"key": "value"}),
            ("[1, 2, 3]", [1, 2, 3]),
            ('"hello"', "hello"),
            ("42", 42),
            ("3.14", 3.14),
            ("true", True),
            ("false", False),
            ("null", None),
            ('{"nested": {"a": 1}}', {"nested": {"a": 1}}),
        ],
    )
    def test_parse_json_valid_inputs(self, json_str: str, expected: Any):
        """parse_json correctly parses valid JSON strings."""
        assert parse_json(json_str) == expected

    def test_parse_json_in_template_dict_access(self):
        """parse_json result can be used to access dict keys in a template."""
        template = "{% set d = json_str|parse_json %}{{ d.key }}"
        result = jinja2_formatter(template, json_str='{"key": "hello"}')
        assert result == "hello"

    def test_parse_json_in_template_list_access(self):
        """parse_json result can be used to index into a list in a template."""
        template = "{% set lst = json_str|parse_json %}{{ lst[0] }}"
        result = jinja2_formatter(template, json_str="[42, 43]")
        assert result == "42"

    def test_parse_json_invalid_json_raises(self):
        """parse_json raises SecurityError for invalid JSON."""
        with pytest.raises(SecurityError):
            parse_json("not valid json")

    def test_parse_json_oversized_input_raises_security_error(self):
        """parse_json raises SecurityError when input exceeds the maximum length."""
        oversized = "x" * (_PARSE_JSON_MAX_INPUT_LENGTH + 1)
        with pytest.raises(SecurityError):
            parse_json(oversized)

    def test_parse_json_method_calls_on_result_are_blocked(self):
        """Methods on objects returned by parse_json cannot be called in templates."""
        # dict.keys() is callable — the sandbox should block it
        template = "{% set d = json_str|parse_json %}{{ d.keys() }}"
        with pytest.raises(SecurityError):
            jinja2_formatter(template, json_str='{"key": "hello"}')

    def test_parse_json_registered_on_jinja_env(self):
        """parse_json is registered as a filter on the shared jinja_env."""
        assert "parse_json" in jinja_env.filters
        assert jinja_env.filters["parse_json"] is parse_json


class TestValidateDefaultModels:
    @pytest.fixture
    def prompt_template(self):
        return {"system": "Just say hi"}

    @pytest.fixture(autouse=True)
    def mock_fs(self, fs: FakeFilesystem):
        ai_gateway_dir = Path(__file__).parent.parent.parent / "ai_gateway"
        model_selection_dir = ai_gateway_dir / "model_selection"
        prompts_definitions_dir = ai_gateway_dir / "prompts" / "definitions"

        # editorconfig-checker-disable
        fs.create_file(
            model_selection_dir / "models.yml",
            contents="""---
models:
  - name: Model A
    gitlab_identifier: model_a
    model_class_provider: anthropic
    max_context_tokens: 1000
  - name: Model B
    gitlab_identifier: model_b
    model_class_provider: litellm
    max_context_tokens: 1000
  - name: Model C
    gitlab_identifier: model_c
    model_class_provider: amazon_q
    max_context_tokens: 1000
  - name: Model Fireworks
    gitlab_identifier: model_fireworks
    model_class_provider: litellm
    max_context_tokens: 1000
    params:
      model: "accounts/fireworks/models/some-model"
      custom_llm_provider: "fireworks_ai"
  - name: "text-embedding-005 - Vertex"
    provider: "Vertex"
    gitlab_identifier: text_embedding_005_vertex
    description: "Natural language processing technique that converts textual data into numerical vectors."
    cost_indicator: "$"
    max_context_tokens: 20000
    model_class_provider: litellm_embedding
    family:
      - vertex
    params:
      model: "text-embedding-005"
      custom_llm_provider: vertex_ai
    prompt_params:
      vertex_location: global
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
  - feature_setting: "setting_a"
    unit_primitives:
      - "duo_chat"
    default_models:
      - "model_a"
    selectable_models:
      - "model_a"
      - "model_c"
  - feature_setting: "b"
    unit_primitives:
      - "code_suggestions"
    default_models:
      - "model_b"
      - "model_fireworks"
    selectable_models:
      - "model_b"
      - "model_fireworks"
  - feature_setting: "c"
    unit_primitives:
      - "complete_code"
    default_models:
      - "model_b"
    selectable_models:
      - "model_b"
  - feature_setting: "embeddings_code"
    unit_primitives:
      - "generate_embeddings_codebase"
    default_models:
      - "text_embedding_005_vertex"
    selectable_models:
      - "text_embedding_005_vertex"
""",
        )
        # editorconfig-checker-enable
        fs.create_file(
            prompts_definitions_dir / "system.jinja",
            contents="Hi, I'm {{name}}",
        )

    @pytest.mark.asyncio
    async def test_success(
        self,
        registry: BasePromptRegistry,
    ):
        """Test successful validation of all default models."""
        with capture_logs() as cap_logs:
            with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
                result = await registry.validate_default_models()

        assert result is True
        # Should validate unique default models
        assert mock_ainvoke.call_count == 3

        # Verify logging - should have 3 log entries for the 3 models
        log_messages = [
            log for log in cap_logs if log.get("event") == "Validating default model"
        ]
        assert len(log_messages) == 3
        logged_models = {log["model"] for log in log_messages}
        assert logged_models == {"model_a", "model_b", "model_fireworks"}

    @pytest.mark.asyncio
    async def test_skips_embedding_model_in_validation(
        self,
        registry: BasePromptRegistry,
    ):
        with mock.patch.object(registry, "get", wraps=registry.get) as mock_get:
            await registry.validate_default_models()

        validated_models = {
            call.kwargs["model_metadata"].name
            for call in mock_get.mock_calls
            if call.args and call.args[0] == "model_configuration/check"
        }
        assert validated_models == {"model_a", "model_b", "model_fireworks"}
        assert registry.validations is not None
        assert "text_embedding_005_vertex" in registry.validations

    @pytest.mark.asyncio
    async def test_with_unit_primitive_filter_matching(
        self,
        registry: BasePromptRegistry,
    ):
        with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
            result = await registry.validate_default_models(
                unit_primitive=GitLabUnitPrimitive("duo_chat")
            )

        assert result is True
        mock_ainvoke.assert_called_once()

    @pytest.mark.asyncio
    async def test_with_non_matching_unit_primitive(
        self,
        registry: BasePromptRegistry,
    ):
        """Test validation skips models when unit primitive doesn't match.

        Using a unit primitive that doesn't exist in the config should skip all validations.
        """
        with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
            result = await registry.validate_default_models(
                unit_primitive=GitLabUnitPrimitive("duo_agent_platform")
            )

        assert result is True
        # Should not invoke any prompts since the unit primitive is not in the config
        mock_ainvoke.assert_not_called()

    @pytest.mark.asyncio
    async def test_caches_validations(
        self,
        registry: BasePromptRegistry,
    ):
        """Test that validations are cached per model.

        Validating model_a first, then all models should only validate model_b and model_fireworks on the second call.
        """
        with mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke:
            # First call - validate only model_a
            result1 = await registry.validate_default_models(
                unit_primitive=GitLabUnitPrimitive("duo_chat")
            )
            assert result1 is True
            assert mock_ainvoke.call_count == 1

            # Second call - validate all models, but model_a is already cached
            result2 = await registry.validate_default_models()
            assert result2 is True
            # Should be 3 total (1 from first call + 2 new for model_b and model_fireworks)
            assert mock_ainvoke.call_count == 3

            # Third call - validate all models, but all models are cached
            result2 = await registry.validate_default_models()
            assert result2 is True
            # Call count shouldn't have changed
            assert mock_ainvoke.call_count == 3

    @pytest.mark.asyncio
    async def test_calls_get_with_correct_params(
        self,
        prompt: Prompt,
        registry: BasePromptRegistry,
    ):
        """Test that validate_default_models calls get() with correct parameters.

        Should call get() three times (once for model_a, model_b and model_fireworks) with proper metadata, including
        the injected Fireworks provider key.
        """
        mock_config = mock.Mock()
        mock_config.model_keys.model_dump.return_value = {
            "fireworks_provider_api_key": "test-key"
        }
        mock_config.fireworks_api_base_url = "https://api.fireworks.ai/inference/v1"
        mock_config.mock_model_responses = False

        with (
            mock.patch("ai_gateway.prompts.base.get_config", return_value=mock_config),
            mock.patch.object(registry, "get", return_value=prompt) as mock_get,
        ):
            await registry.validate_default_models()

            # Verify get was called once per unique non-embedding default model
            mock_get.assert_has_calls(
                [
                    mock.call(
                        "model_configuration/check",
                        None,
                        model_metadata=ModelMetadata(
                            provider="gitlab",
                            name="model_a",
                            friendly_name="Model A",
                            llm_definition=ChatAnthropicDefinition(
                                name="Model A",
                                gitlab_identifier="model_a",
                                max_context_tokens=1000,
                            ),
                        ),
                    ),
                    mock.call(
                        "model_configuration/check",
                        None,
                        model_metadata=ModelMetadata(
                            provider="gitlab",
                            name="model_b",
                            friendly_name="Model B",
                            llm_definition=ChatLiteLLMDefinition(
                                name="Model B",
                                gitlab_identifier="model_b",
                                max_context_tokens=1000,
                            ),
                        ),
                    ),
                    mock.call(
                        "model_configuration/check",
                        None,
                        model_metadata=FireworksModelMetadata(
                            provider="fireworks_ai",
                            name="model_fireworks",
                            friendly_name="Model Fireworks",
                            endpoint=AnyUrl("https://api.fireworks.ai/inference/v1"),
                            api_key="test-key",
                            model_identifier="accounts/fireworks/models/some-model",
                            llm_definition=ModelSelectionConfig.instance().get_model(
                                "model_fireworks"
                            ),
                        ),
                    ),
                ]
            )

    @pytest.mark.asyncio
    async def test_validation_failed(
        self,
        registry: BasePromptRegistry,
    ):
        """Test that exceptions from prompt invocation are propagated."""
        validations = []
        validate_model = registry.validate_model

        async def track_validation(model: str):
            validation = asyncio.ensure_future(validate_model(model))
            validations.append(validation)
            await validation

        async def settle():
            # gather() raises on the first failure and leaves the other
            # validations running, so wait for them before counting calls
            await asyncio.gather(*validations, return_exceptions=True)

        with (
            mock.patch.object(FakeModel, "ainvoke") as mock_ainvoke,
            mock.patch.object(registry, "validate_model", side_effect=track_validation),
        ):
            mock_ainvoke.side_effect = Exception("Model validation failed")

            with pytest.raises(Exception, match="Model validation failed"):
                await registry.validate_default_models()

            await settle()
            # Tried to validate all three models independently, all failed
            assert mock_ainvoke.call_count == 3

            with pytest.raises(Exception, match="Model validation failed"):
                await registry.validate_default_models()

            await settle()
            # Doesn't cache the failed results, tries to validate all models again
            assert mock_ainvoke.call_count == 6

    @pytest.mark.asyncio
    async def test_fireworks_model_gets_provider_key(
        self,
        prompt: Prompt,
        registry: BasePromptRegistry,
    ):
        """Fireworks-backed default models are validated with the provider API key injected."""
        mock_config = mock.Mock()
        mock_config.model_keys.model_dump.return_value = {
            "fireworks_provider_api_key": "test-key"
        }
        mock_config.fireworks_api_base_url = "https://api.fireworks.ai/inference/v1"
        mock_config.mock_model_responses = False

        with (
            mock.patch("ai_gateway.prompts.base.get_config", return_value=mock_config),
            mock.patch.object(registry, "get", return_value=prompt) as mock_get,
        ):
            await registry.validate_model("model_fireworks")

        metadata = mock_get.call_args.kwargs["model_metadata"]
        assert metadata.provider == "fireworks_ai"
        assert metadata.api_key == "test-key"


@pytest.mark.skipif(
    # pylint: disable=direct-environment-variable-reference
    os.getenv("REAL_AI_REQUEST") is None,
    # pylint: enable=direct-environment-variable-reference
    reason="3rd party requests not enabled",
)
class TestContextManagementTokenReduction:
    """Integration test demonstrating that Anthropic context management reduces input tokens.

    Uses aggressive thresholds to trigger tool result clearing quickly.
    The test builds a conversation with simulated tool use/result pairs to
    generate enough token volume, then verifies that context_management
    clears old tool results and reduces input tokens.

    Run with: REAL_AI_REQUEST=1 pytest tests/prompts/test_base.py::TestContextManagementTokenReduction -v
    """

    AGGRESSIVE_CONTEXT_MANAGEMENT = {
        "edits": [
            {
                "type": "clear_tool_uses_20250919",
                "trigger": {"type": "input_tokens", "value": 1000},
                "keep": {"type": "tool_uses", "value": 1},
                "clear_at_least": {"type": "input_tokens", "value": 500},
                "exclude_tools": [],
            }
        ]
    }

    BULKY_TOOL_RESULT = (
        "Lorem ipsum dolor sit amet, consectetur adipiscing elit. "
        "Sed do eiusmod tempor incididunt ut labore et dolore magna aliqua. "
        "Ut enim ad minim veniam, quis nostrud exercitation ullamco laboris "
        "nisi ut aliquip ex ea commodo consequat. Duis aute irure dolor in "
        "reprehenderit in voluptate velit esse cillum dolore eu fugiat nulla "
        "pariatur. Excepteur sint occaecat cupidatat non proident, sunt in "
        "culpa qui officia deserunt mollit anim id est laborum. "
    ) * 3

    NUM_TOOL_TURNS = 5

    @pytest.fixture(name="model_params")
    def model_params_fixture(self):
        return ChatLiteLLMParams(
            custom_llm_provider="anthropic",
            model="claude-sonnet-4-5-20250929",
            max_tokens=100,
        )

    @pytest.fixture(name="prompt_template")
    def prompt_template_fixture(self):
        return {
            "system": "You are a helpful assistant. Keep responses very short.",
            "placeholder": "messages",
            "user": "{{content}}",
        }

    @pytest.fixture(name="tools")
    def tools_fixture(self):
        def read_file(_path: str) -> str:
            return ""

        return [
            StructuredTool.from_function(
                func=read_file,
                name="read_file",
                description="Read a file from disk.",
            )
        ]

    @pytest.fixture(name="tool_history")
    def tool_history_fixture(self):
        messages = []
        for i in range(self.NUM_TOOL_TURNS):
            tool_use_id = f"toolu_{i:04d}"
            messages.append(
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": tool_use_id,
                            "name": "read_file",
                            "args": {"path": f"/tmp/file_{i}.txt"},
                        }
                    ],
                )
            )
            messages.append(
                ToolMessage(
                    content=f"File {i} contents: {self.BULKY_TOOL_RESULT}",
                    tool_call_id=tool_use_id,
                )
            )
        return messages

    @staticmethod
    def _build_prompt(
        model_params: ChatLiteLLMParams,
        prompt_template: dict,
        tools: list[BaseTool],
        prompt_params: PromptParams | None = None,
    ) -> Prompt:
        config = PromptConfig(
            name="context_management_test",
            model=ModelConfig(params=model_params),
            unit_primitive="duo_chat",
            prompt_template=prompt_template,
            params=prompt_params,
        )

        def model_factory(**kwargs):
            return ChatLiteLLM(**kwargs)

        return Prompt(
            model_provider=ModelClassProvider.LITE_LLM,
            model_factory=model_factory,
            config=config,
            tools=tools,
        )

    @pytest.mark.asyncio
    async def test_context_management_reduces_input_tokens(
        self,
        model_params: ChatLiteLLMParams,
        prompt_template: dict,
        tools: list[BaseTool],
        tool_history: list,
    ):
        prompt_with_cm = self._build_prompt(
            model_params,
            prompt_template,
            tools,
            prompt_params=PromptParams(
                context_management=self.AGGRESSIVE_CONTEXT_MANAGEMENT,
            ),
        )
        prompt_without_cm = self._build_prompt(model_params, prompt_template, tools)

        response_with_cm = await prompt_with_cm.ainvoke(
            {"content": "Summarize all files you read.", "messages": tool_history}
        )
        response_without_cm = await prompt_without_cm.ainvoke(
            {"content": "Summarize all files you read.", "messages": tool_history}
        )

        assert isinstance(response_with_cm, AIMessage)
        assert isinstance(response_without_cm, AIMessage)
        assert response_with_cm.usage_metadata is not None
        assert response_without_cm.usage_metadata is not None
        tokens_with_cm = response_with_cm.usage_metadata.get("input_tokens", 0)
        tokens_without_cm = response_without_cm.usage_metadata.get("input_tokens", 0)

        assert tokens_without_cm > 0, "Baseline should have recorded input tokens"
        assert tokens_with_cm > 0, (
            "Context management run should have recorded input tokens"
        )
        assert tokens_with_cm < tokens_without_cm, (
            f"Context management should reduce input tokens: "
            f"with_cm={tokens_with_cm}, without_cm={tokens_without_cm}"
        )


class TestBuildModelExtraHeaders:
    """Tests for merging AIGW_CUSTOM_MODELS__EXTRA_HEADERS with YAML extra_headers."""

    @pytest.fixture(name="capturing_model_factory")
    def capturing_model_factory_fixture(self, model: FakeModel):
        class CapturingFactory:
            def __init__(self):
                self.captured_kwargs: dict[str, Any] = {}

            def __call__(self, **kwargs: Any) -> FakeModel:
                self.captured_kwargs.update(kwargs)
                return model

        return CapturingFactory()

    def test_custom_models_extra_headers_none(
        self,
        capturing_model_factory,
        model_config,
    ):
        """When custom_models_extra_headers is None, no extra_headers should be set beyond what the model config
        provides."""
        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=model_config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers=None,
            model_provider=ModelClassProvider.LITE_LLM,
        )

        assert "extra_headers" not in capturing_model_factory.captured_kwargs

    def test_custom_models_extra_headers_empty_dict(
        self,
        capturing_model_factory,
        model_config,
    ):
        """When custom_models_extra_headers is an empty dict, it should be treated as falsy and no merging should
        occur."""
        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=model_config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers={},
            model_provider=ModelClassProvider.LITE_LLM,
        )

        assert "extra_headers" not in capturing_model_factory.captured_kwargs

    def test_extra_headers_merged_env_and_yaml(
        self,
        capturing_model_factory,
    ):
        """When both env and YAML extra_headers are set, they should be merged with YAML values taking precedence over
        env values."""
        env_headers = {
            "x-env-header": "env-value",
            "x-shared-header": "env-shared-value",
        }
        config = ModelConfig(
            params=ChatLiteLLMParams(
                model="test_model",
                extra_headers={
                    "anthropic-beta": "yaml-value",
                    "x-shared-header": "yaml-shared-value",
                },
            )
        )

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers=env_headers,
            model_provider=ModelClassProvider.LITE_LLM,
        )

        result_headers = capturing_model_factory.captured_kwargs["extra_headers"]
        # Env-only header is preserved
        assert result_headers["x-env-header"] == "env-value"
        # YAML-only header is preserved
        assert result_headers["anthropic-beta"] == "yaml-value"
        # Shared key: YAML wins over env
        assert result_headers["x-shared-header"] == "yaml-shared-value"

    def test_extra_headers_env_only(
        self,
        capturing_model_factory,
        model_config,
    ):
        """When only env extra_headers are set (no YAML), only env headers should appear."""
        env_headers = {"x-env-header": "env-value"}

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=model_config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers=env_headers,
            model_provider=ModelClassProvider.LITE_LLM,
        )

        result_headers = capturing_model_factory.captured_kwargs["extra_headers"]
        assert result_headers == {"x-env-header": "env-value"}

    def test_warning_logged_when_yaml_overrides_env_headers(
        self,
        capturing_model_factory,
    ):
        """A warning should be logged when YAML extra_headers override keys from AIGW_CUSTOM_MODELS__EXTRA_HEADERS."""
        env_headers = {
            "x-env-only": "env-value",
            "x-shared": "env-shared-value",
        }
        config = ModelConfig(
            params=ChatLiteLLMParams(
                model="test_model",
                extra_headers={
                    "anthropic-beta": "yaml-value",
                    "x-shared": "yaml-shared-value",
                },
            )
        )

        with capture_logs() as cap_logs:
            Prompt._build_model(
                Prompt,
                model_factory=capturing_model_factory,
                config=config,
                model_metadata=None,
                disable_streaming=False,
                custom_models_extra_headers=env_headers,
                model_provider=ModelClassProvider.LITE_LLM,
            )

        warning_logs = [log for log in cap_logs if log.get("log_level") == "warning"]
        assert len(warning_logs) == 1
        assert "overriding" in warning_logs[0]["event"].lower()
        assert warning_logs[0]["overridden_keys"] == ["x-shared"]

    @pytest.mark.parametrize(
        "bad_header",
        [
            {"Host": "example.test"},
            {"X-Goog-User-Project": "example"},
            {"X-Custom-Header": "value"},
        ],
    )
    def test_non_allowlisted_config_header_is_rejected(
        self, capturing_model_factory, bad_header
    ):
        """A config-set header outside the allowlist blocks the model build."""
        config = ModelConfig(
            params=ChatLiteLLMParams(model="test_model", extra_headers=bad_header)
        )

        with pytest.raises(ValueError, match="is not permitted"):
            Prompt._build_model(
                Prompt,
                model_factory=capturing_model_factory,
                config=config,
                model_metadata=None,
                disable_streaming=False,
                custom_models_extra_headers=None,
                model_provider=ModelClassProvider.LITE_LLM,
            )

    def test_allowlisted_config_header_is_allowed(self, capturing_model_factory):
        """A config-set header on the allowlist passes."""
        config = ModelConfig(
            params=ChatLiteLLMParams(
                model="test_model", extra_headers={"anthropic-beta": "x"}
            )
        )

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers=None,
            model_provider=ModelClassProvider.LITE_LLM,
        )

        assert capturing_model_factory.captured_kwargs["extra_headers"] == {
            "anthropic-beta": "x"
        }

    def test_operator_env_header_is_allowed(self, capturing_model_factory):
        """Operator-configured env headers are allowed by the allowlist union, even though the header name is not in the
        static allowlist."""
        config = ModelConfig(params=ChatLiteLLMParams(model="test_model"))

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers={"X-Api-Subscription": "uuid"},
            model_provider=ModelClassProvider.LITE_LLM,
        )

        assert capturing_model_factory.captured_kwargs["extra_headers"] == {
            "X-Api-Subscription": "uuid"
        }

    def test_non_allowlisted_default_headers_is_rejected(self, capturing_model_factory):
        """The check also covers the default_headers field, not only extra_headers."""
        config = ModelConfig(
            params=ChatAnthropicParams(
                model="test_model", default_headers={"Host": "example.test"}
            )
        )

        with pytest.raises(ValueError, match="is not permitted"):
            Prompt._build_model(
                Prompt,
                model_factory=capturing_model_factory,
                config=config,
                model_metadata=None,
                disable_streaming=False,
                custom_models_extra_headers=None,
                model_provider=ModelClassProvider.ANTHROPIC,
            )

    def test_allowlisted_default_headers_is_allowed(self, capturing_model_factory):
        """An allowlisted default_headers value passes the check."""
        config = ModelConfig(
            params=ChatAnthropicParams(
                model="test_model", default_headers={"anthropic-version": "2023-06-01"}
            )
        )

        Prompt._build_model(
            Prompt,
            model_factory=capturing_model_factory,
            config=config,
            model_metadata=None,
            disable_streaming=False,
            custom_models_extra_headers=None,
            model_provider=ModelClassProvider.ANTHROPIC,
        )

        assert capturing_model_factory.captured_kwargs["default_headers"] == {
            "anthropic-version": "2023-06-01"
        }


class TestRetryHooks:
    """Unit tests for the tenacity retry hook helpers."""

    def _make_retry_state(self) -> RetryCallState:
        return RetryCallState(mock.MagicMock(), fn=None, args=(), kwargs={})

    def test_record_attempt_start_stamps_monotonic(self):
        """``_record_attempt_start`` sets ``attempt_start_monotonic`` on the retry state."""
        state = self._make_retry_state()
        assert not hasattr(state, "attempt_start_monotonic")
        _record_attempt_start(state)
        assert hasattr(state, "attempt_start_monotonic")
        assert isinstance(state.attempt_start_monotonic, float)

    def test_attempt_failure_log_fields_returns_none_when_outcome_is_none(self):
        """``_attempt_failure_log_fields`` returns ``None`` when ``outcome`` is ``None``."""
        state = self._make_retry_state()
        assert state.outcome is None
        assert _attempt_failure_log_fields(state) is None

    def test_attempt_failure_log_fields_returns_none_when_outcome_succeeded(self):
        """``_attempt_failure_log_fields`` returns ``None`` when the outcome is a success (not failed)."""
        state = self._make_retry_state()
        state.set_result("ok")
        assert not state.outcome.failed
        assert _attempt_failure_log_fields(state) is None

    def test_log_before_backoff_sleep_is_noop_when_fields_none(self):
        """``_log_before_backoff_sleep`` returns early without logging when ``_attempt_failure_log_fields`` is
        ``None``."""
        state = self._make_retry_state()
        # outcome is None → _attempt_failure_log_fields returns None → early return
        with capture_logs() as cap_logs:
            _log_before_backoff_sleep(state)
        assert cap_logs == []

    def test_log_retries_exhausted_is_noop_when_fields_none(self):
        """``_log_retries_exhausted`` returns early without logging when ``_attempt_failure_log_fields`` is ``None``."""
        from ai_gateway.prompts.base import _RETRY_STOP_AFTER_ATTEMPT

        state = self._make_retry_state()
        # Simulate the final attempt so the attempt_number guard passes
        state.attempt_number = _RETRY_STOP_AFTER_ATTEMPT
        # outcome is None → _attempt_failure_log_fields returns None → early return
        with capture_logs() as cap_logs:
            _log_retries_exhausted(state)
        assert cap_logs == []


class TestJinja2VariablesCache:
    TEMPLATE = "{{ outer }} {% include 'cache_test/partial.jinja' %}"

    @pytest.fixture(name="get_source")
    def get_source_fixture(self) -> Iterator[mock.MagicMock]:
        from ai_gateway.prompts import base

        with mock.patch.object(
            base.jinja_loader,
            "get_source",
            return_value=("{{ inner }}", None, None),
        ) as get_source:
            yield get_source

    @pytest.mark.parametrize(
        "collect",
        [
            pytest.param(_get_jinja2_variables_from_template, id="from-template"),
            pytest.param(BasePromptRegistry._collect_jinja2_variables, id="recursive"),
        ],
    )
    def test_reads_includes_once_and_returns_a_fresh_set(self, get_source, collect):
        first = collect(self.TEMPLATE)
        first.add("mutated by a caller")
        second = collect(self.TEMPLATE)

        assert first - {"mutated by a caller"} == {"outer", "inner"}
        assert second == {"outer", "inner"}
        get_source.assert_called_once_with(mock.ANY, "cache_test/partial.jinja")

    def test_recursive_collection_reads_a_repeated_include_once(self, get_source):
        template = (
            "{% include 'cache_test/partial.jinja' %} "
            "{% include 'cache_test/partial.jinja' %}"
        )

        assert BasePromptRegistry._collect_jinja2_variables(template) == {"inner"}
        get_source.assert_called_once_with(mock.ANY, "cache_test/partial.jinja")

    def test_recursive_collection_follows_includes_of_includes(self):
        from ai_gateway.prompts import base

        sources = {
            "cache_test/outer.jinja": "{{ outer }} {% include 'cache_test/inner.jinja' %}",
            "cache_test/inner.jinja": "{{ middle }} {% include 'cache_test/leaf.jinja' %}",
            "cache_test/leaf.jinja": "{{ leaf }}",
        }

        with mock.patch.object(
            base.jinja_loader,
            "get_source",
            side_effect=lambda _env, name: (sources[name], None, None),
        ):
            variables = BasePromptRegistry._collect_jinja2_variables(
                "{{ root }} {% include 'cache_test/outer.jinja' %}"
            )

        assert variables == {"root", "outer", "middle", "leaf"}

    @pytest.mark.parametrize("recursive_first", [True, False])
    def test_the_two_lookups_keep_separate_results(self, recursive_first):
        from ai_gateway.prompts import base

        sources = {
            "cache_test/outer.jinja": "{{ outer }} {% include 'cache_test/inner.jinja' %}",
            "cache_test/inner.jinja": "{{ middle }}",
        }
        template = "{{ root }} {% include 'cache_test/outer.jinja' %}"

        with mock.patch.object(
            base.jinja_loader,
            "get_source",
            side_effect=lambda _env, name: (sources[name], None, None),
        ):
            if recursive_first:
                BasePromptRegistry._collect_jinja2_variables(template)

            assert _get_jinja2_variables_from_template(template) == {"root", "outer"}
            assert BasePromptRegistry._collect_jinja2_variables(template) == {
                "root",
                "outer",
                "middle",
            }

    @pytest.mark.parametrize(
        "collect,cache",
        [
            pytest.param(
                _get_jinja2_variables_from_template,
                _jinja2_variables_cache,
                id="from-template",
            ),
            pytest.param(
                BasePromptRegistry._collect_jinja2_variables,
                _jinja2_variables_recursive_cache,
                id="recursive",
            ),
        ],
    )
    def test_an_entry_heavier_than_the_entry_limit_is_not_kept(
        self, get_source, collect, cache
    ):
        names = {f"name_{index}" for index in range(8000)}
        template = (
            "{{ "
            + ",".join(sorted(names))
            + " }} {% include 'cache_test/partial.jinja' %}"
        )
        assert sys.getsizeof(template) < _JINJA2_VARIABLES_CACHE_MAX_ENTRY_BYTES

        assert collect(template) == names | {"inner"}
        assert collect(template) == names | {"inner"}

        assert len(cache) == 0
        assert get_source.call_count == 2

    @pytest.mark.parametrize(
        "collect",
        [
            pytest.param(_get_jinja2_variables_from_template, id="from-template"),
            pytest.param(BasePromptRegistry._collect_jinja2_variables, id="recursive"),
        ],
    )
    @pytest.mark.parametrize(
        "render",
        [
            pytest.param(render_security_block, id="security-policy"),
            pytest.param(render_session_owner_block, id="session-owner"),
        ],
    )
    def test_rendered_security_blocks_stay_out_of_the_cache(
        self, get_source, collect, render
    ):
        set_session_owner_username("cache-test-user")
        try:
            block = render()
        finally:
            set_session_owner_username(None)

        assert block
        assert collect(block) == set()
        assert len(_jinja2_variables_cache) == 0
        assert len(_jinja2_variables_recursive_cache) == 0
        get_source.assert_not_called()

    def test_prompt_messages_cache_only_the_authored_templates(self, get_source):
        # `from_messages` also parses the inserted policy and session owner messages. The owner text names a user, so
        # neither may be cached.
        set_session_owner_username("cache-test-user")
        try:
            messages = prompt_template_to_messages(
                {"system": "Hi {{ name }}", "user": "{{ question }}"}
            )
        finally:
            set_session_owner_username(None)
        assert any("@cache-test-user" in str(message) for message in messages)

        ChatPromptTemplate.from_messages(messages, template_format="jinja2")

        assert len(_jinja2_variables_cache) == 2

    @pytest.mark.parametrize(
        "collect",
        [
            pytest.param(_get_jinja2_variables_from_template, id="from-template"),
            pytest.param(BasePromptRegistry._collect_jinja2_variables, id="recursive"),
        ],
    )
    def test_dynamic_include_is_a_variable_not_a_template(self, get_source, collect):
        assert collect("{% include partial_name %}") == {"partial_name"}
        get_source.assert_not_called()


class TestEffortLevel:
    """The user's effort level reaches the client as `reasoning_effort`, whatever the provider."""

    @staticmethod
    def _definition(definition_cls, family, **params):
        return definition_cls(
            name="m",
            gitlab_identifier="m",
            max_context_tokens=1,
            family=family,
            params=params,
            effort_levels=["low", "medium", "high"],
        )

    @pytest.fixture(name="bind_kwargs")
    def bind_kwargs_fixture(
        self,
        model_config: ModelConfig,
        prompt_name: str,
        unit_primitive: GitLabUnitPrimitive,
        prompt_template: dict[str, str | list[str]],
        model_factory: TypeModelFactory,
        model: FakeModel,
    ):
        def _bind_kwargs(
            model_provider: ModelClassProvider, llm_definition, effort: Optional[str]
        ) -> dict[str, Any]:
            prompt_config = PromptConfig(
                name=prompt_name,
                model=model_config,
                unit_primitive=unit_primitive,
                prompt_template=prompt_template,
            )
            with mock.patch.object(FakeModel, "bind", return_value=model) as mock_bind:
                Prompt(
                    model_provider=model_provider,
                    model_factory=model_factory,
                    config=prompt_config,
                    model_metadata=ModelMetadata(
                        provider="gitlab",
                        name="m",
                        llm_definition=llm_definition,
                        effort=effort,
                    ),
                )
            return dict(mock_bind.call_args.kwargs)

        return _bind_kwargs

    @pytest.mark.parametrize(
        ("model_provider", "definition"),
        [
            (
                ModelClassProvider.ANTHROPIC,
                _definition(
                    ChatAnthropicDefinition, ["claude"], model="claude-opus-4-6"
                ),
            ),
            (
                ModelClassProvider.LITE_LLM,
                _definition(
                    ChatLiteLLMDefinition,
                    ["claude"],
                    model="claude-opus-4-6",
                    custom_llm_provider="vertex_ai",
                ),
            ),
            (
                ModelClassProvider.GOOGLE_GENAI,
                _definition(
                    ChatGoogleGenAIDefinition, ["gemini"], model="gemini-4-argon"
                ),
            ),
            (
                ModelClassProvider.OPENAI,
                _definition(ChatOpenAIDefinition, ["gpt_5"], model="gpt-5-6-sol"),
            ),
        ],
        ids=["anthropic", "litellm", "gemini", "openai"],
    )
    def test_binds_reasoning_effort(self, bind_kwargs, model_provider, definition):
        assert (
            bind_kwargs(model_provider, definition, "high")["reasoning_effort"]
            == "high"
        )

    def test_no_level_binds_nothing(self, bind_kwargs):
        definition = self._definition(
            ChatAnthropicDefinition, ["claude"], model="claude-opus-4-6"
        )

        assert "reasoning_effort" not in bind_kwargs(
            ModelClassProvider.ANTHROPIC, definition, None
        )

    def test_logs_the_level(self, bind_kwargs):
        definition = self._definition(
            ChatAnthropicDefinition, ["claude"], model="claude-opus-4-6"
        )

        with capture_logs() as logs:
            bind_kwargs(ModelClassProvider.ANTHROPIC, definition, "medium")

        binding = next(
            log for log in logs if log["event"] == "Binding model kwargs to LLM"
        )
        assert binding["effort"] == "medium"
