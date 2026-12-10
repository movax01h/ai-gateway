# pylint: disable=direct-environment-variable-reference

import logging
from pathlib import Path
from typing import IO, Any, Optional

import structlog
from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from structlog.dev import ConsoleRenderer
from structlog.processors import JSONRenderer
from structlog.typing import EventDict, Processor

from duo_workflow_service.interceptors.correlation_id_interceptor import (
    correlation_id,
    gitlab_global_user_id,
)
from duo_workflow_service.tracking.monitoring_context import current_monitoring_context
from lib.context.request_metadata import gitlab_instance_id, gitlab_realm
from lib.context.workflow import _workflow_id, set_workflow_id

__all__ = ["set_workflow_id", "setup_logging"]


class LoggingConfig(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DUO_WORKFLOW_LOGGING__")

    level: str = "INFO"
    json_format: Optional[bool] = None
    to_file: Optional[str] = None
    environment: str = Field(
        default="development", alias="DUO_WORKFLOW_SERVICE_ENVIRONMENT"
    )

    # https://no-color.org: any non-empty value disables ANSI colors.
    no_color: str = Field(default="", alias="NO_COLOR")

    @field_validator("level")
    @classmethod
    def level_to_upper(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def set_json_format_default(self) -> "LoggingConfig":
        """Set json_format based on environment if not explicitly provided."""
        if self.json_format is None:
            self.json_format = self.environment != "development"
        return self

    def colors_enabled(self, stream: Optional[IO[Any]]) -> bool:
        """Return whether ANSI colors may be written to the stream.

        Colors are only used when NO_COLOR is unset or empty and the stream is a TTY, so container logs that are
        collected by a log shipper stay free of escape codes.
        """
        if self.no_color:
            return False
        return bool(stream is not None and stream.isatty())


def setup_logging(cache_logger_on_first_use: bool = True):
    logging_config = LoggingConfig()

    # Initialize AI Gateway logging globals so can_log_request_data() works correctly
    # when DWS uses AI Gateway's model factories through the prompt registry
    _setup_ai_gateway_logging_globals()

    # Configure basic logging
    logging.basicConfig(format="%(message)s", level=logging_config.level)

    def add_correlation_id(_, __, event_dict):
        """Add correlation ID to structured log events."""
        event_dict["correlation_id"] = correlation_id.get()
        return event_dict

    def add_gitlab_global_user_id(_, __, event_dict):
        """Add gitlab_global_user_id to structured log events."""
        event_dict["gitlab_global_user_id"] = gitlab_global_user_id.get()
        return event_dict

    def add_workflow_id(_, __, event_dict):
        """Add workflow ID to structured log events."""
        event_dict["workflow_id"] = _workflow_id.get()
        return event_dict

    def add_workflow_identity(_: Any, __: str, event_dict: EventDict) -> EventDict:
        """Add workflow, flow and model identity fields to structured log events."""
        context = current_monitoring_context.get()
        fields = {
            "workflow_definition": context.workflow_definition,
            "flow_name": context.flow_id,
            "item_version": context.flow_version,
            "schema_version": context.schema_version,
            "model_identifier": context.model_identifier,
        }

        explicit_extra = event_dict.get("extra")
        explicit_keys = (
            explicit_extra.keys() if isinstance(explicit_extra, dict) else ()
        )

        for key, value in fields.items():
            if value and key not in event_dict and key not in explicit_keys:
                event_dict[key] = value

        return event_dict

    def add_gitlab_realm(_: Any, __: str, event_dict: EventDict) -> EventDict:
        """Add gitlab_realm to structured log events."""
        value = gitlab_realm.get()
        if value is not None:
            event_dict["gitlab_realm"] = value
        return event_dict

    def add_gitlab_instance_id(_: Any, __: str, event_dict: EventDict) -> EventDict:
        """Add gitlab_instance_id to structured log events."""
        value = gitlab_instance_id.get()
        if value is not None:
            event_dict["gitlab_instance_id"] = value
        return event_dict

    # Setup shared processors
    shared_processors: list[Processor] = [
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.contextvars.merge_contextvars,
        add_correlation_id,
        add_gitlab_global_user_id,
        add_workflow_id,
        add_gitlab_realm,
        add_gitlab_instance_id,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.stdlib.ExtraAdder(),
        add_workflow_identity,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.TimeStamper(fmt="iso"),
    ]
    # Create the handler first: the console renderer needs to know where it writes
    handler: logging.Handler
    if logging_config.to_file:
        try:
            file = Path(logging_config.to_file).resolve()
            handler = logging.FileHandler(filename=str(file), mode="a")
        except IOError:
            handler = (
                logging.StreamHandler()
            )  # switch to logs stream when logging to file fails
    else:
        handler = logging.StreamHandler()

    processor: JSONRenderer | ConsoleRenderer
    # Configure formatter based on environment
    if logging_config.json_format:
        shared_processors.append(structlog.processors.format_exc_info)
        processor = structlog.processors.JSONRenderer()
    else:
        processor = structlog.dev.ConsoleRenderer(
            colors=logging_config.colors_enabled(getattr(handler, "stream", None))
        )

    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processor=processor,
    )

    handler.setFormatter(formatter)

    # Remove existing handlers and add our new one
    root_logger = logging.getLogger()
    root_logger.handlers = []
    root_logger.addHandler(handler)
    root_logger.setLevel(logging_config.level)

    # Configure structlog
    structlog.configure(
        processors=[
            structlog.stdlib.filter_by_level,
            *shared_processors,
            structlog.stdlib.PositionalArgumentsFormatter(),
            structlog.processors.format_exc_info,
            structlog.stdlib.render_to_log_kwargs,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=cache_logger_on_first_use,
    )


def _setup_ai_gateway_logging_globals():
    """Initialize only the AI Gateway logging globals needed by model factories in DWS.

    This sets the global constants that can_log_request_data() depends on, without running AI Gateway's full logging
    setup which would interfere with DWS logging.
    """
    # pylint: disable=import-outside-toplevel
    import os

    import ai_gateway.structured_logging as aigw_logging

    # Read AI Gateway environment variables directly
    enable_request_logging = (
        os.getenv("AIGW_LOGGING__ENABLE_REQUEST_LOGGING", "false").lower() == "true"
    )
    custom_models_enabled = (
        os.getenv("AIGW_CUSTOM_MODELS__ENABLED", "false").lower() == "true"
    )
    enable_litellm_logging = (
        os.getenv("AIGW_LOGGING__ENABLE_LITELLM_LOGGING", "false").lower() == "true"
    )

    # Set only the global constants needed by can_log_request_data()
    aigw_logging.ENABLE_REQUEST_LOGGING = enable_request_logging
    aigw_logging.CUSTOM_MODELS_ENABLED = custom_models_enabled

    # Optionally enable LiteLLM debugging if configured
    if enable_litellm_logging:
        import litellm

        litellm._turn_on_debug()
