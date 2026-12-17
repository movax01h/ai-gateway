"""Load and register external LiteLLM model metadata.

This module provides a mechanism to register custom model metadata with LiteLLM
at AI Gateway startup, without requiring a LiteLLM proxy.

When LiteLLM has no built-in metadata for a model (e.g., a self-hosted or
third-party model on Fireworks AI), parameters like ``tool_choice`` may be
stripped or rejected. Operators can supply a JSON file declaring the model's
capabilities, which is then injected into LiteLLM's internal registry via
``litellm.register_model``.

The file path is read from the ``AIGW_LITELLM__MODEL_METADATA_FILE``
environment variable. If the variable is unset, no external metadata is
registered. If the file is missing or invalid, a warning is logged and the
application continues to start (graceful degradation).

Expected JSON structure::

    {
        "models": {
            "fireworks_ai/accounts/gitlab/deployments/my-model": {
                "litellm_provider": "fireworks_ai",
                "mode": "chat",
                "max_input_tokens": 262144,
                "max_output_tokens": 262144,
                "supports_function_calling": true,
                "supports_tool_choice": true,
                "supports_response_schema": true,
                "supports_vision": false
            }
        }
    }

``supports_vision`` is what the vision gate and LiteLLM's own Fireworks check
read; set it per deployment when LiteLLM's bundled table is wrong or silent.
"""

import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import litellm
import structlog
from litellm import register_model

from ai_gateway.model_selection import LLMDefinition
from ai_gateway.model_selection.models import ChatLiteLLMParams

__all__ = [
    "CONVERSE_REASONING_EFFORT_BLOCK_FLAG",
    "ENV_VAR_NAME",
    "load_external_model_metadata",
    "register_builtin_models",
    "register_external_models",
    "register_fireworks_models",
    "register_fireworks_vision_flags",
]

ENV_VAR_NAME = "AIGW_LITELLM__MODEL_METADATA_FILE"

log = structlog.stdlib.get_logger("litellm_model_registry")

# Models that ship in our model_selection registry but are absent from the
# pinned LiteLLM bundled `model_cost` registry. Anthropic/LiteLLM routinely
# announce "Day 0" support for new Claude releases (e.g.
# https://docs.litellm.ai/blog/claude_opus_4_8) well before that metadata
# lands in a stable, pinned PyPI release, so any model_selection entry that
# outpaces our LiteLLM pin needs to be registered here by hand. Doing so lets
# the AI Gateway route requests without waiting on a LiteLLM dependency bump.
# Capability flags mirror the predecessor entry that already ships
# natively (Opus 4.6 for Opus 4.8, Sonnet 4.6 for Sonnet 5), since each was
# launched at parity. Remove the manual entry once LiteLLM ships a native one
# and the pin is bumped past it.
_OPUS_4_8_BEDROCK_METADATA: Dict[str, Any] = {
    "litellm_provider": "bedrock_converse",
    "mode": "chat",
    "max_input_tokens": 1_000_000,
    "max_output_tokens": 128_000,
    "max_tokens": 128_000,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_response_schema": True,
    "supports_prompt_caching": True,
    "supports_pdf_input": True,
    "supports_vision": True,
    "supports_reasoning": True,
    "supports_computer_use": True,
}

_SONNET_5_BEDROCK_METADATA: Dict[str, Any] = {
    "litellm_provider": "bedrock_converse",
    "mode": "chat",
    "max_input_tokens": 1_000_000,
    "max_output_tokens": 64_000,
    "max_tokens": 64_000,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_response_schema": True,
    "supports_prompt_caching": True,
    "supports_pdf_input": True,
    "supports_vision": True,
    "supports_reasoning": True,
    "supports_computer_use": True,
}

_HAIKU_5_5_BEDROCK_METADATA: Dict[str, Any] = {
    "litellm_provider": "bedrock_converse",
    "mode": "chat",
    "max_input_tokens": 1_000_000,
    "max_output_tokens": 128_000,
    "max_tokens": 128_000,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_response_schema": True,
    "supports_prompt_caching": True,
    "supports_pdf_input": True,
    "supports_vision": True,
    "supports_reasoning": True,
    "supports_computer_use": True,
}

# Mirrors LiteLLM's bundled bedrock_mantle/openai.gpt-5.6-terra entry.
_GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA: Dict[str, Any] = {
    "litellm_provider": "bedrock_mantle",
    "mode": "responses",
    "use_openai_responses_path": True,
    "supported_endpoints": ["/v1/chat/completions", "/v1/responses"],
    "supported_modalities": ["text", "image"],
    "supported_output_modalities": ["text"],
    "max_input_tokens": 1_050_000,
    "max_output_tokens": 128_000,
    "max_tokens": 128_000,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_response_schema": True,
    "supports_prompt_caching": True,
    "supports_vision": True,
    "supports_reasoning": True,
}

_GPT_6_1_SOL_BEDROCK_MANTLE_METADATA: Dict[str, Any] = {
    **_GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    "max_input_tokens": 1_000_000,
    "max_output_tokens": 131_072,
}

# The effort and thinking flags mirror LiteLLM's bundled Fable 5.1 Bedrock entry.
# Without them LiteLLM refuses `reasoning_effort="xhigh"` before sending the request.
_FABLE_5_2_BEDROCK_METADATA: Dict[str, Any] = {
    "litellm_provider": "bedrock_converse",
    "mode": "chat",
    "max_input_tokens": 1_000_000,
    "max_output_tokens": 128_000,
    "max_tokens": 128_000,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_response_schema": True,
    "supports_prompt_caching": True,
    "supports_pdf_input": True,
    "supports_vision": True,
    "supports_reasoning": True,
    "supports_computer_use": True,
    "supports_adaptive_thinking": True,
    "thinking_always_on": True,
    "supports_output_config": True,
    "supports_xhigh_reasoning_effort": True,
    "supports_max_reasoning_effort": True,
    "bedrock_output_config_effort_ceiling": "xhigh",
    "supports_sampling_params": False,
    "supports_assistant_prefill": False,
}

CONVERSE_REASONING_EFFORT_BLOCK_FLAG = (
    "supports_bedrock_converse_reasoning_effort_block"
)

# From the Bedrock model card: text in and out, tool use, structured outputs,
# prompt caching and summarized reasoning.
# https://docs.aws.amazon.com/bedrock/latest/userguide/model-card-amazon-ergo-1-0.html
_ERGO_1_0_BEDROCK_METADATA: Dict[str, Any] = {
    "litellm_provider": "bedrock_converse",
    "mode": "chat",
    "max_input_tokens": 1_000_000,
    "max_output_tokens": 131_072,
    "max_tokens": 131_072,
    "supports_function_calling": True,
    "supports_tool_choice": True,
    "supports_response_schema": True,
    "supports_prompt_caching": True,
    "supports_vision": False,
    "supports_reasoning": True,
    # Converse takes Ergo's effort as `reasoning.effort`, as it does for GPT. Same key as LiteLLM main.
    CONVERSE_REASONING_EFFORT_BLOCK_FLAG: True,
}

BUILTIN_MODEL_METADATA: Dict[str, Dict[str, Any]] = {
    # Bedrock cross-region inference profiles for Claude Opus 4.8.
    "global.anthropic.claude-opus-4-8-v1:0": _OPUS_4_8_BEDROCK_METADATA,
    "us.anthropic.claude-opus-4-8-v1:0": _OPUS_4_8_BEDROCK_METADATA,
    "eu.anthropic.claude-opus-4-8-v1:0": _OPUS_4_8_BEDROCK_METADATA,
    "bedrock/global.anthropic.claude-opus-4-8": _OPUS_4_8_BEDROCK_METADATA,
    # Bedrock cross-region inference profiles for Claude Sonnet 5.
    "global.anthropic.claude-sonnet-5-v1:0": _SONNET_5_BEDROCK_METADATA,
    "us.anthropic.claude-sonnet-5-v1:0": _SONNET_5_BEDROCK_METADATA,
    "eu.anthropic.claude-sonnet-5-v1:0": _SONNET_5_BEDROCK_METADATA,
    "bedrock/global.anthropic.claude-sonnet-5": _SONNET_5_BEDROCK_METADATA,
    # Bedrock cross-region inference profiles for Claude Haiku 5.5.
    "global.anthropic.claude-haiku-5-5": _HAIKU_5_5_BEDROCK_METADATA,
    "us.anthropic.claude-haiku-5-5": _HAIKU_5_5_BEDROCK_METADATA,
    "eu.anthropic.claude-haiku-5-5": _HAIKU_5_5_BEDROCK_METADATA,
    "bedrock/global.anthropic.claude-haiku-5-5": _HAIKU_5_5_BEDROCK_METADATA,
    # Bedrock Mantle in-region endpoint for GPT-6.1 Terra.
    "bedrock_mantle/openai.gpt-6.1-terra": _GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    # Same capabilities as GPT-6.1 Terra on Bedrock Mantle.
    "bedrock_mantle/openai.gpt-6-astra": _GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    "bedrock_mantle/openai.gpt-6.2-astra": _GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    "bedrock_mantle/openai.gpt-6.1-sol": _GPT_6_1_SOL_BEDROCK_MANTLE_METADATA,
    "bedrock_mantle/openai.gpt-6.2-sol": _GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    "bedrock_mantle/openai.gpt-6-sol": _GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    "bedrock_mantle/openai.gpt-6-luna": _GPT_6_1_TERRA_BEDROCK_MANTLE_METADATA,
    # Bedrock cross-region inference profiles for Claude Fable 5.2 (global and US, no EU profile).
    "global.anthropic.claude-fable-5-2": _FABLE_5_2_BEDROCK_METADATA,
    "us.anthropic.claude-fable-5-2": _FABLE_5_2_BEDROCK_METADATA,
    "bedrock/global.anthropic.claude-fable-5-2": _FABLE_5_2_BEDROCK_METADATA,
    # Bedrock cross-region inference profiles for Amazon Ergo 1.0 (no in-Region profile).
    "global.amazon.ergo-1.0": _ERGO_1_0_BEDROCK_METADATA,
    "us.amazon.ergo-1.0": _ERGO_1_0_BEDROCK_METADATA,
    "bedrock/global.amazon.ergo-1.0": _ERGO_1_0_BEDROCK_METADATA,
}


# Without an entry in its bundled `bedrock_converse_models`, LiteLLM sends a Bedrock
# model to InvokeModel. Ergo answers only on Converse, and Fable 5.2 takes
# `output_config.effort` only on Converse (on InvokeModel the effort is dropped and
# xhigh is refused), so both are added to that set until a LiteLLM release ships them.
# Remove each with its metadata entry above:
# Ergo https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/4332,
# Fable 5.2 (and the effort flags in `_FABLE_5_2_BEDROCK_METADATA`) once the pinned LiteLLM
# has it in `bedrock_converse_models` with those flags in its bundled map, as 1.113.1 does:
# https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/4434
_BUILTIN_CONVERSE_BASE_MODELS = (
    "amazon.ergo-1.0",
    "anthropic.claude-fable-5-2",
)


def register_builtin_models() -> None:
    """Register model metadata for entries that ship in `models.yml` but are missing from the pinned LiteLLM bundled
    registry.

    Safe to call multiple
    times; LiteLLM's `register_model` is idempotent for identical metadata.
    """
    litellm.bedrock_converse_models.update(_BUILTIN_CONVERSE_BASE_MODELS)

    try:
        register_model(BUILTIN_MODEL_METADATA)
    except Exception as exc:  # pylint: disable=broad-except
        log.warning(
            "Failed to register built-in LiteLLM model metadata",
            error=str(exc),
        )
        return

    log.info(
        "Registered built-in LiteLLM models",
        count=len(BUILTIN_MODEL_METADATA),
        models=list(BUILTIN_MODEL_METADATA.keys()),
    )


def register_fireworks_models(llm_definitions: dict[str, LLMDefinition]) -> None:
    """Register LiteLLM metadata for Fireworks AI models among the given LLM definitions.

    Custom Fireworks deployment identifiers (e.g. ``accounts/gitlab/deployments/<id>``)
    are absent from LiteLLM's bundled ``model_cost`` registry, so LiteLLM assumes they
    do not support ``tools``/``tool_choice`` and rejects agentic requests client-side.
    The Fireworks chat completions API supports tool calling unconditionally, so every
    Fireworks model in the given definitions is registered with the corresponding
    capability flags. New Fireworks entries in ``models.yml`` are picked up
    automatically; nothing needs to be declared per model.

    https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2587

    Args:
        llm_definitions: LLM definitions keyed by GitLab identifier, as returned by
            ``ModelSelectionConfig.instance().get_llm_definitions()``. Entries whose
            params do not declare ``custom_llm_provider: "fireworks_ai"``, and
            embedding models, are ignored.
    """

    metadata: Dict[str, Dict[str, Any]] = {}
    for llm_def in llm_definitions.values():
        params = llm_def.params
        if not isinstance(params, ChatLiteLLMParams):
            continue
        if params.custom_llm_provider != "fireworks_ai":
            continue

        entry: Dict[str, Any] = {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            "supports_function_calling": True,
            "supports_tool_choice": True,
        }
        if llm_def.max_context_tokens:
            entry["max_input_tokens"] = llm_def.max_context_tokens
        if params.max_tokens:
            entry["max_output_tokens"] = params.max_tokens
            entry["max_tokens"] = params.max_tokens
        # LiteLLM rejects `reasoning_effort` for a Fireworks model it does not know to reason.
        if llm_def.effort_levels:
            entry["supports_reasoning"] = True
            entry["reasoning_effort_levels"] = list(llm_def.effort_levels)

        # `model` holds deployment-style IDs (accounts/gitlab/deployments/...);
        # router-style entries additionally set `identifier`
        # (accounts/gitlab/routers/...). Register both when present.
        for model_id in (params.model, params.identifier):
            if not model_id:
                continue
            key = f"fireworks_ai/{model_id}"
            # Never clobber entries LiteLLM already ships: those carry real
            # cost data and verified capability flags.
            if key in litellm.model_cost or model_id in litellm.model_cost:
                continue
            metadata[key] = {**entry}

    if not metadata:
        return

    try:
        register_model(metadata)
    except Exception as exc:  # pylint: disable=broad-except
        log.warning(
            "Failed to register Fireworks LiteLLM model metadata",
            error=str(exc),
            error_type=type(exc).__name__,
            models=list(metadata.keys()),
        )
        return

    log.info(
        "Registered Fireworks LiteLLM models from model selection config",
        count=len(metadata),
        models=list(metadata.keys()),
    )


def register_fireworks_vision_flags(llm_definitions: dict[str, LLMDefinition]) -> None:
    """Write each Fireworks chat definition's ``supports_vision`` flag into LiteLLM's registry.

    LiteLLM refuses images client-side when its own table says a Fireworks model has no vision (it is wrong about
    Minimax M3), and its lookup tries ``fireworks_ai/<short name>`` before the full path, so both keys get the flag,
    for ``params.model`` and for a router's ``params.identifier``. ``register_model`` merges, so only the flag changes.
    A short key claimed by two definitions with different flags is left to LiteLLM and logged.
    """
    flags: Dict[str, bool] = {}
    owners: Dict[str, str] = {}
    collisions: set[str] = set()
    for llm_def in llm_definitions.values():
        params = llm_def.params
        if not isinstance(params, ChatLiteLLMParams):
            continue
        if (
            params.custom_llm_provider != "fireworks_ai"
            or llm_def.supports_vision is None
        ):
            continue
        for model_id in (params.model, params.identifier):
            if not model_id:
                continue
            for key in (
                f"fireworks_ai/{model_id}",
                f"fireworks_ai/{model_id.rsplit('/', 1)[-1]}",
            ):
                if key in flags and flags[key] != llm_def.supports_vision:
                    collisions.add(key)
                    log.warning(
                        "Fireworks vision flag collision; key left to LiteLLM",
                        key=key,
                        models=[owners[key], llm_def.gitlab_identifier],
                    )
                    continue
                flags[key] = llm_def.supports_vision
                owners[key] = llm_def.gitlab_identifier

    metadata = {
        key: {
            "litellm_provider": "fireworks_ai",
            "mode": "chat",
            **litellm.model_cost.get(key, {}),
            "supports_vision": flag,
        }
        for key, flag in flags.items()
        if key not in collisions
    }
    if not metadata:
        return
    try:
        register_model(metadata)
    except Exception as exc:  # pylint: disable=broad-except
        log.warning(
            "Failed to register Fireworks vision flags in LiteLLM",
            error=str(exc),
            error_type=type(exc).__name__,
            keys=sorted(metadata),
        )
        return
    log.info(
        "Registered Fireworks vision flags in LiteLLM",
        count=len(metadata),
        keys=sorted(metadata),
    )


def load_external_model_metadata(file_path: str) -> Dict[str, Dict[str, Any]]:
    """Load model metadata from an external JSON file.

    Args:
        file_path: Path to the JSON file containing model metadata.

    Returns:
        A dict mapping model identifiers to their metadata dicts, suitable
        for passing to ``litellm.register_model``. Returns an empty dict if
        the file contains no models.

    Raises:
        FileNotFoundError: If the file does not exist.
        json.JSONDecodeError: If the file contains invalid JSON.
        ValueError: If the JSON structure is not as expected.
    """
    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"LiteLLM model metadata file not found: {file_path}")

    with open(path, "r", encoding="utf-8") as fp:
        contents = fp.read()

    # An empty file is treated as "no models to register" rather than a
    # JSON parse error, mirroring the previous YAML behaviour.
    if not contents.strip():
        return {}

    data = json.loads(contents)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object at the top level of {file_path}, "
            f"got {type(data).__name__}"
        )

    models = data.get("models")
    if models is None:
        # `models` key is required by convention; missing key yields no models.
        return {}

    if not isinstance(models, dict):
        raise ValueError(
            f"Expected `models` to be a JSON object in {file_path}, "
            f"got {type(models).__name__}"
        )

    # Validate that each entry is a mapping (LiteLLM expects dicts)
    for model_name, model_info in models.items():
        if not isinstance(model_info, dict):
            raise ValueError(
                f"Expected metadata for model `{model_name}` to be a JSON object, "
                f"got {type(model_info).__name__}"
            )

    return models


def _load_metadata_safely(
    file_path: str,
) -> Optional[Dict[str, Dict[str, Any]]]:
    """Load metadata from ``file_path``, logging and returning ``None`` on failure.

    Each known failure mode is logged with a tailored message so operators can diagnose the misconfiguration from the AI
    Gateway logs.
    """
    try:
        return load_external_model_metadata(file_path)
    except FileNotFoundError:
        log.warning(
            "External LiteLLM model metadata file not found; skipping registration",
            path=file_path,
        )
    except json.JSONDecodeError as exc:
        log.warning(
            "Invalid JSON in external LiteLLM model metadata file; skipping registration",
            path=file_path,
            error=str(exc),
        )
    except ValueError as exc:
        log.warning(
            "Invalid structure in external LiteLLM model metadata file; skipping registration",
            path=file_path,
            error=str(exc),
        )
    except OSError as exc:
        log.warning(
            "Failed to read external LiteLLM model metadata file; skipping registration",
            path=file_path,
            error=str(exc),
        )
    return None


def register_external_models(file_path: Optional[str] = None) -> None:
    """Register external model metadata with LiteLLM.

    Reads the file path from the ``AIGW_LITELLM__MODEL_METADATA_FILE``
    environment variable when ``file_path`` is not provided. Logs a warning
    and returns silently if the file is missing, empty, or invalid - this
    ensures the application can start even when external configuration is
    misconfigured.

    Args:
        file_path: Optional explicit path to the JSON file. When ``None``,
            the path is read from the environment variable.
    """
    if file_path is None:
        # pylint: disable=direct-environment-variable-reference
        file_path = os.getenv(ENV_VAR_NAME)
        # pylint: enable=direct-environment-variable-reference

    if not file_path:
        # No external file configured; this is the default state and not an error.
        return

    metadata = _load_metadata_safely(file_path)
    if metadata is None:
        return

    if not metadata:
        log.info(
            "External LiteLLM model metadata file contains no models",
            path=file_path,
        )
        return

    try:
        register_model(metadata)
    except Exception as exc:  # pylint: disable=broad-except
        # `register_model` raises generic exceptions; we don't want a bad
        # entry to prevent startup, so log and continue.
        log.warning(
            "Failed to register external LiteLLM models; skipping registration",
            path=file_path,
            error=str(exc),
        )
        return

    log.info(
        "Registered external LiteLLM models",
        path=file_path,
        count=len(metadata),
        models=list(metadata.keys()),
    )
