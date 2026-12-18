from typing import Any, Optional, cast, override

import structlog
from gitlab_cloud_connector import GitLabUnitPrimitive
from langchain_core.tools import BaseTool

from ai_gateway.model_metadata import TypeModelMetadata
from ai_gateway.model_selection.models import validate_client_headers
from ai_gateway.prompts.base import BasePromptRegistry, Prompt, TemplateNotFoundError
from ai_gateway.prompts.config import ModelConfig, PromptConfig
from ai_gateway.prompts.config.formats import parse_format
from ai_gateway.prompts.registry import LocalPromptRegistry

log = structlog.stdlib.get_logger("prompts")

# The `prompt_name` metric label of every inline prompt. The inline prompt's own name is the client-supplied
# `prompt_id`, so using it would let a caller create unbounded Prometheus series.
_INLINE_PROMPT_METRICS_NAME = "inline"


class InMemoryPromptRegistry(BasePromptRegistry):
    """Registry for flow-local prompts defined inline within flow YAML configurations.

    This registry enables flows to define prompts locally within their YAML config
    rather than requiring separate prompt definition files. It provides automatic
    routing between local (in-memory) and remote (repo-based) prompts based on
    whether prompt_version is provided.

    Routing Logic:
        - prompt_version=None: Use local prompts from flow YAML
        - prompt_version="^1.0.0": Delegate to shared file-based registry

    Example Flow YAML:
        prompts:
            - prompt_id: "my_local_prompt"
            model: {...}
            prompt_template:
                system: "You are a helpful assistant"
                user: "Task: {{goal}}"
    """

    def __init__(self, shared_registry: BasePromptRegistry):
        if not isinstance(shared_registry, LocalPromptRegistry):
            raise TypeError("only LocalPromptRegistry is supported at this moment")

        super().__init__(
            shared_registry.internal_event_client, shared_registry.model_limits
        )

        # Shared singleton to avoid duplication
        self.shared_registry = cast(LocalPromptRegistry, shared_registry)
        self._raw_prompt_data: dict[str, dict] = {}

    def register_prompt(self, prompt_id: str, prompt_data: dict) -> None:
        """Register a prompt from flow yaml data.

        Args:
            prompt_id: The prompt identifier from flow yaml
            prompt_data: Raw prompt dict from flow yaml (contains model, prompt_template, etc.)
        """
        self._raw_prompt_data[prompt_id] = prompt_data

    def _process_prompt_data(self, prompt_id: str) -> dict:
        """Process raw prompt data and resolve config_file references."""
        raw_data = self._raw_prompt_data.get(prompt_id)
        if not raw_data:
            raise ValueError(f"Local prompt not found: {prompt_id}")

        return raw_data

    def _get_in_memory_prompt(
        self,
        prompt_id: str,
        model_metadata: Optional[TypeModelMetadata] = None,
        tools: Optional[list[BaseTool]] = None,
        tool_choice: Optional[str] = None,
        **kwargs: Any,
    ) -> Prompt:
        """Retrieve and instantiate a local prompt from in-memory storage.

        Converts flow YAML prompt data to PromptConfig format and creates a Prompt instance with the appropriate model
        factory.
        """
        raw_data = self._process_prompt_data(prompt_id)

        # Signal that this request resolved to an inline (flow-config) prompt
        # rather than a file-based prompt definition, and surface any params the
        # flow config carried. Only keys with non-null values are reported: the
        # flow-config serializer normalizes params to the full PromptParams
        # schema with nulls, so key presence alone does not mean a value was
        # set. `inline_timeout` in particular shows whether the client-sent
        # config bound its own request timeout (which outranks
        # AIGW_DUO_CHAT__MODEL_REQUEST_TIMEOUT / the model factory default).
        inline_params = raw_data.get("params")
        log.info(
            "Resolving inline flow prompt",
            prompt_id=prompt_id,
            inline_params_keys=(
                sorted(key for key, value in inline_params.items() if value is not None)
                if isinstance(inline_params, dict)
                else None
            ),
            inline_timeout=(
                inline_params.get("timeout")
                if isinstance(inline_params, dict)
                else None
            ),
            has_model_metadata=model_metadata is not None,
        )

        model_params: dict[str, Any]
        model_from_prompt = cast(dict, raw_data.get("model"))

        if model_metadata:
            model_params = {}
            model_class_provider = model_metadata.llm_definition.model_class_provider
        elif model_from_prompt:
            model_params = model_from_prompt["params"]
            validate_client_headers(model_params.get("extra_headers"))
            validate_client_headers(model_params.get("default_headers"))
            model_class_provider = model_params.pop("model_class_provider")
        else:
            raise ValueError(f"Model config not provided for prompt {prompt_id}")

        # provider_params are provider-conditional, so they apply regardless of
        # whether the model comes from the flow config or from model_metadata.
        provider_params = (model_from_prompt or {}).get("provider_params")

        # `raw_data` is produced by `InMemoryPromptConfig.to_prompt_data()`, which
        # collapses the plural `unit_primitives` list into a single `unit_primitive` value.
        unit_primitive = raw_data.get("unit_primitive")
        # Each field is named on purpose: a flow author writes this config, so a field added to `PromptConfig` later
        # doesn't reach the prompt from it until someone decides it should. `operation_type`, for one, stays at its
        # default, because it decides billing and how the prompt renders.
        prompt_config = PromptConfig(
            name=prompt_id,
            model=ModelConfig(
                params=model_params,  # type: ignore[arg-type]
                provider_params=provider_params,
            ),
            unit_primitive=(
                GitLabUnitPrimitive(unit_primitive)
                if unit_primitive
                else GitLabUnitPrimitive.DUO_AGENT_PLATFORM
            ),
            prompt_template=raw_data.get("prompt_template"),
            template=raw_data.get("template"),
            params=raw_data.get("params"),
            tool_output_security=raw_data.get("tool_output_security", True),
        )

        if self.shared_registry.custom_models_enabled:
            max_tokens = self.shared_registry.custom_models_max_tokens
            if max_tokens is not None:
                kwargs["max_tokens_override"] = max_tokens

        return self.shared_registry._build_prompt(
            model_class_provider=model_class_provider,
            config=prompt_config,
            model_metadata=model_metadata,
            tool_choice=tool_choice,
            tools=tools,
            metrics_prompt_name=_INLINE_PROMPT_METRICS_NAME,
            **kwargs,
        )

    @override
    def get_required_variables(
        self,
        prompt_id: str,
        prompt_version: Optional[str],
    ) -> set[str]:
        """Return Jinja2 variables required by an inline or file-based prompt.

        Inline prompts (``prompt_version=None``) are resolved from in-memory
        storage.  Registry-based prompts (``prompt_version`` set) are delegated
        to the shared ``LocalPromptRegistry``.

        Args:
            prompt_id: Prompt identifier to inspect.
            prompt_version: Version constraint, or ``None`` for inline prompts.

        Returns:
            Flat set of required variable names.

        Raises:
            TemplateNotFoundError: When the prompt cannot be resolved (not
                registered inline and no version provided, or the file-based
                registry cannot find it).
        """
        if prompt_version:
            return self.shared_registry.get_required_variables(
                prompt_id, prompt_version
            )

        raw_data = self._raw_prompt_data.get(prompt_id)
        if not raw_data:
            raise TemplateNotFoundError(
                f"Cannot resolve required variables for '{prompt_id}': "
                "prompt is not registered inline and no prompt_version was provided"
            )

        # Registered data is a mapping, so the format is parsed back from it: one shape inside, and a mapping that
        # isn't a template is refused here rather than at the first model call.
        return self._required_variables(
            parse_format(raw_data.get("prompt_template"), raw_data.get("template"))
        )

    @override
    def get(
        self,
        prompt_id: str,
        prompt_version: Optional[str],
        model_metadata: Optional[TypeModelMetadata] = None,
        tools: Optional[list[BaseTool]] = None,
        tool_choice: Optional[str] = None,  # auto, any, <tool name>. By default, auto.
        is_graph_node: bool = False,
        **kwargs: Any,
    ) -> Prompt:
        if not prompt_version:
            return self._get_in_memory_prompt(
                prompt_id,
                model_metadata,
                tools,
                tool_choice,
                **kwargs,
            )
        return self.shared_registry.get(
            prompt_id,
            prompt_version,
            model_metadata,
            tools,
            tool_choice,
            is_graph_node=is_graph_node,
            **kwargs,
        )
