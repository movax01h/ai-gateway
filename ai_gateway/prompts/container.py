from dependency_injector import containers, providers

from ai_gateway.chat import agents as chat
from ai_gateway.config import ConfigModelLimits
from ai_gateway.prompts.bind_tools_cache import BindToolsCache, NoOpBindToolsCache
from ai_gateway.prompts.config import ModelClassProvider
from ai_gateway.prompts.registry import LocalPromptRegistry

__all__ = [
    "ContainerPrompts",
]


class ContainerPrompts(containers.DeclarativeContainer):
    config = providers.Configuration(strict=True)
    models = providers.DependenciesContainer()
    internal_event = providers.DependenciesContainer()

    # Selector to convert boolean to string for bind_tools_cache
    _bind_tools_cache_selector = providers.Callable(
        lambda enabled: "enabled" if enabled else "disabled",
        config.bind_tools_cache.enabled,
    )

    # Conditionally create cache implementation based on enabled flag
    _bind_tools_cache_enabled = providers.Singleton(
        BindToolsCache,
        max_size=config.bind_tools_cache.max_size,
    )

    _bind_tools_cache_disabled = providers.Singleton(
        NoOpBindToolsCache,
    )

    bind_tools_cache = providers.Selector(
        _bind_tools_cache_selector,
        enabled=_bind_tools_cache_enabled,
        disabled=_bind_tools_cache_disabled,
    )

    prompt_registry = providers.Singleton(
        LocalPromptRegistry.from_local_yaml,
        prompt_template_factories={
            "chat/react": chat.ReActPromptTemplate,
            "chat/agent": "duo_workflow_service.agents.prompt_adapter.ChatAgentPromptTemplate",
            "workflow/convert_to_gitlab_ci": "duo_workflow_service.agents.AgentPromptTemplate",
            "workflow/executor": "duo_workflow_service.agents.AgentPromptTemplate",
            "workflow/context_builder": "duo_workflow_service.agents.AgentPromptTemplate",
            "workflow/planner": "duo_workflow_service.agents.AgentPromptTemplate",
            "workflow/issue_to_merge_request": "duo_workflow_service.agents.AgentPromptTemplate",
            "workflow/create_branch": "duo_workflow_service.agents.AgentPromptTemplate",
        },
        model_factories={
            ModelClassProvider.ANTHROPIC: providers.Factory(
                models.anthropic_claude_chat_fn
            ),
            ModelClassProvider.OPENAI: providers.Factory(models.openai_chat_fn),
            ModelClassProvider.LITE_LLM: providers.Factory(models.lite_llm_chat_fn),
            ModelClassProvider.AMAZON_Q: providers.Factory(models.amazon_q_chat_fn),
            ModelClassProvider.LITE_LLM_COMPLETION: providers.Factory(
                models.lite_llm_completion_fn
            ),
            ModelClassProvider.LITE_LLM_EMBEDDING: providers.Factory(
                models.lite_llm_embedding_fn
            ),
            ModelClassProvider.GOOGLE_GENAI: providers.Factory(
                models.google_chat_gen_vertex_ai_global_fn
            ),
        },
        decision_model_factories={
            ModelClassProvider.OPENAI: providers.Factory(models.openai_decisions_fn),
        },
        internal_event_client=internal_event.client,
        model_limits=providers.Factory(ConfigModelLimits, config.model_engine_limits),
        custom_models_enabled=config.custom_models.enabled,
        disable_streaming=config.custom_models.disable_streaming,
        custom_models_extra_headers=config.custom_models.extra_headers,
        custom_models_max_tokens=config.custom_models.max_tokens,
        bind_tools_cache=bind_tools_cache,
        duo_chat_max_tokens=config.duo_chat.max_tokens,
    )
