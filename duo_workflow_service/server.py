# pylint: disable=direct-environment-variable-reference,invalid-overridden-method,too-many-branches,too-many-lines,too-many-statements
import ast
import asyncio
import contextvars
import functools
import hmac
import json
import os
import re
import signal
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import chain
from typing import Any, AsyncIterable, AsyncIterator, Optional, cast, override

import grpc
import litellm
import structlog
from anthropic import APIStatusError
from dependency_injector.wiring import Provide, inject
from gitlab_cloud_connector import (
    CloudConnectorConfig,
    CloudConnectorUser,
    GitLabUnitPrimitive,
    TokenAuthority,
    data_model,
)
from google.protobuf.json_format import MessageToDict
from google.protobuf.struct_pb2 import Struct
from grpc_health.v1 import health, health_pb2, health_pb2_grpc
from grpc_reflection.v1alpha import reflection
from langchain_core.utils.function_calling import convert_to_openai_tool
from litellm.exceptions import APIConnectionError as LiteLLMAPIConnectionError
from litellm.exceptions import BadRequestError as LiteLLMBadRequestError
from litellm.exceptions import (
    ContextWindowExceededError as LiteLLMContextWindowExceededError,
)
from pydantic import ValidationError as PydanticValidationError

import duo_workflow_service.workflows.registry as flow_registry
from ai.serving.grpc.flows import register_served_flows
from ai_gateway.config import Config, get_config, setup_litellm
from ai_gateway.container import ContainerApplication
from ai_gateway.model_metadata import TypeModelMetadata
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    PaidCreditsModelAccessError,
    RestrictedModelAccessError,
    ensure_paid_credits_model_access,
    ensure_restricted_model_access,
    load_model_catalog,
)
from ai_gateway.model_selection.boundary import served_model_of
from ai_gateway.prompts import BasePromptRegistry
from ai_gateway.response_schemas.registry import schema_index
from contract import contract_pb2, contract_pb2_grpc
from duo_workflow_service.agent_platform.constants import RESUMABLE_STREAM_FLOWS
from duo_workflow_service.agent_platform.utils.exceptions import (
    FlowConfigLimitExceededError,
    FlowValidationError,
    MissingAdditionalContextError,
)
from duo_workflow_service.agent_platform.utils.validation import FlowValidator
from duo_workflow_service.agent_platform.v1.catalog.errors import (
    CatalogItemsFetchError,
    is_catalog_refusal,
)
from duo_workflow_service.asyncio_io_context import install_clean_io_handle_context
from duo_workflow_service.client_capabilities import (
    FILE_ACCESS_POLICY_CAPABILITY,
    client_owns_path_policy,
)
from duo_workflow_service.components import tools_registry
from duo_workflow_service.errors.error_handler import ModelError
from duo_workflow_service.errors.typing import (
    BOUNDARY_TOKEN_EXPIRED_DETAILS,
    CheckpointSaveError,
    EnvelopeVersionMismatchException,
    InvalidRequestException,
    InvalidWorkflowIdException,
    ModelBoundaryRejectedError,
    ToolApprovalUnavailableError,
    WorkflowAlreadyFinishedException,
    WorkflowTokenRejectedError,
    find_model_boundary_refusal,
)
from duo_workflow_service.executor.outbox import (
    ACTION_TYPES_WITHOUT_RESPONSES,
    OutboxSignal,
    OutgoingMessageTooLargeError,
)
from duo_workflow_service.flow_config_digest import flow_config_digest
from duo_workflow_service.flow_request import (
    FetchedFlowRequest,
    FlowRequest,
    InlineFlowRequest,
    RegistryFlowRequest,
    normalize_catalog_items,
    normalize_flow_request,
)
from duo_workflow_service.gitlab.gitlab_api import extract_id_from_global_id
from duo_workflow_service.gitlab.mailbox import MailboxListError
from duo_workflow_service.interceptors.authentication_interceptor import (
    AuthenticationInterceptor,
    oidc_gitlab_url,
)
from duo_workflow_service.interceptors.authentication_interceptor import (
    current_user as current_user_context_var,
)
from duo_workflow_service.interceptors.correlation_id_interceptor import (
    CorrelationIdInterceptor,
)
from duo_workflow_service.interceptors.feature_flag_interceptor import (
    FeatureFlagInterceptor,
)
from duo_workflow_service.interceptors.internal_events_interceptor import (
    InternalEventsInterceptor,
)
from duo_workflow_service.interceptors.metadata_context_interceptor import (
    MetadataContextInterceptor,
)
from duo_workflow_service.interceptors.model_metadata_interceptor import (
    ModelMetadataInterceptor,
    bound_tag_models,
)
from duo_workflow_service.interceptors.monitoring_interceptor import (
    MonitoringInterceptor,
)
from duo_workflow_service.interceptors.request_metadata_log_interceptor import (
    RequestMetadataLogInterceptor,
)
from duo_workflow_service.interceptors.route import has_sufficient_usage_quota
from duo_workflow_service.interceptors.trusted_restricted_issuers import (
    TrustedRestrictedIssuerVerifier,
)
from duo_workflow_service.model_scope import (
    log_flow_model_feature,
    scope_flat_rate_flow_models,
)
from duo_workflow_service.monitoring import duo_workflow_metrics, setup_monitoring
from duo_workflow_service.profiling import setup_profiling
from duo_workflow_service.security.exceptions import SecurityException
from duo_workflow_service.server_capabilities import (
    get_dws_capabilities,
    get_dws_capabilities_with_metadata,
)
from duo_workflow_service.server_helpers import (
    build_logging_context,
    clean_start_request,
)
from duo_workflow_service.status_updater.gitlab_status_updater import (
    BadStatusEvent,
    CreatedWorkflowHasCheckpoints,
    ForbiddenStatusEvent,
    SessionAlreadyStopped,
)
from duo_workflow_service.structured_logging import set_workflow_id, setup_logging
from duo_workflow_service.tools.duo_base_tool import (
    STABLE_VERSION_THRESHOLD,
    DuoBaseTool,
)
from duo_workflow_service.tracking import MonitoringContext, current_monitoring_context
from duo_workflow_service.tracking.errors import log_exception
from duo_workflow_service.tracking.sentry_error_tracking import (
    setup_async_error_tracking,
    setup_error_tracking,
)
from duo_workflow_service.tracking.source_type import trackable_source_type
from duo_workflow_service.workflows.abstract_workflow import AbstractWorkflow
from duo_workflow_service.workflows.registry import ResolvedFlow, resolve_flow
from duo_workflow_service.workflows.type_definitions import (
    AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED,
    AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST,
    AIO_CANCEL_SERVICE_ERROR,
    AIO_CANCEL_STOP_WORKFLOW_REQUEST,
    DWS_SERVER_SHUTDOWN_STOP_REASON,
    DWS_STREAM_LIMIT_STOP_REASON,
    INFRA_STOP_REASONS,
    MAX_MESSAGE_SIZE,
    OUTGOING_MESSAGE_TOO_LARGE,
    SERVER_SHUTDOWN_STOP_REASONS,
    AdditionalContext,
)
from lib.billing_events import (
    BILL_ONCE_PER_WORKFLOW_FEATURES,
    BillingEvent,
    BillingEventService,
    ExecutionEnvironment,
    SelfHostedLLMOperations,
)
from lib.billing_events.validation import (
    is_billing_validation_enforced,
    validate_billing_event_context,
)
from lib.container_wiring import wire_and_validate
from lib.context import agent_mode, client_capabilities, language_server_version
from lib.context.model import (
    current_model_metadata_context,
    current_model_metadata_with_size_context,
    model_boundary_ctx,
    model_boundary_refusal_ctx,
    restricted_access_ctx,
    stream_token_expires_at_ctx,
)
from lib.events import GLReportingEventContext
from lib.flow_enablement import (
    FLOW_GITLAB_COM_ONLY_MESSAGE,
    FLOW_NOT_ENABLED_MESSAGE,
    GATED_FLOWS,
    GITLAB_COM_VERIFIED_CLAIM,
    LISTED_OPEN_FLOWS,
    SAAS_REALM,
    _canonical_uid,
    flow_enablement_enforced,
    is_flow_enabled,
    is_gitlab_com_caller,
    is_gitlab_com_signed,
    listed_open_flow_allowed,
    refused_while_not_enforced,
)
from lib.internal_events import InternalEventsClient
from lib.internal_events.context import (
    InternalEventAdditionalProperties,
    current_event_context,
    merge_event_context_extra,
)
from lib.internal_events.event_enum import EventEnum, EventLabelEnum, EventPropertyEnum
from lib.jwt import (
    FEATURE_ENABLEMENT_TYPE_CLAIM,
    GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM,
    GITLAB_BILLING_SUBJECT_ID_CLAIM,
    GITLAB_ORGANIZATION_UUID_CLAIM,
    MODEL_BOUNDARY_APPLIED_HEADER,
    MODEL_BOUNDARY_CLAIM,
    MODEL_BOUNDARY_HEADER,
    PAID_CREDIT_MODELS_ALLOWED_CLAIM,
    SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM,
    applied_policy_versions,
    boundary_in_header,
    instance_uid_claim,
    load_signing_key,
    model_boundary_claim_from_header,
    organization_uuid,
    served_model_headers,
    trusted_instance_id,
    user_without_gated_claims,
)
from lib.jwt.model_boundary import ModelBoundary
from lib.jwt.user_identity import global_user_id_from_claims_extra
from lib.usage_quota import UsageQuotaEvent
from lib.usage_quota.client import SKIP_USAGE_CUTOFF_CLAIM

# "ai.features" is wired recursively so a moved feature keeps its DWS @inject
# sites resolving. The list must not include ai/apps/: wiring imports every
# module it walks, and the AIGW root configures logging at import.
CONTAINER_APPLICATION_PACKAGES = ["duo_workflow_service", "ai.features"]
FLOW_CONFIG_ID_CLAIM = "flow_config_id"
FLOW_VERSION_CLAIM = "flow_version"
FLOW_CONFIG_SCHEMA_VERSION_CLAIM = "flow_config_schema_version"
# Set by GenerateToken only after the caller passed the restricted-flow instance check.
RESTRICTED_FLOW_VERIFIED_CLAIM = "restricted_flow_verified"
FLOW_CONFIG_DIGEST_CLAIM = "flow_config_digest"
WORKFLOW_ID_CLAIM = "workflow_id"
# Rails sets this on every token it self-signs for DWS, so with no workflow_id the token is unbound.
BINDS_WORKFLOW_CLAIM = "binds_workflow"
WORKFLOW_BINDING_DETAILS = "Workflow token is not authorized for the requested workflow"
CATALOG_REFUSAL_DETAILS = "The AI Catalog items for this flow are not available"
# A fetch failure GitLab could not refuse (5xx with retries exhausted, or a 2xx with a
# malformed body) is a server fault. Its message embeds GitLab's raw response body, so
# the details are static like the refusal branch and the body stays in the server log.
CATALOG_FETCH_FAILED_DETAILS = "The AI Catalog items for this flow could not be loaded"
# Static, so the tool names stay in the logs.
TOOL_APPROVAL_UNAVAILABLE_DETAILS = (
    "A tool needs approval and this session cannot ask for it"
)
FETCHED_FLOW_BINDING_DETAILS = (
    "fetch_flow_config requires a plain workflow ID and a workflow token bound to it"
)
UNBOUND_WORKFLOW_TOKEN_DETAILS = "Workflow token is not bound to a workflow"
# Comma-separated instance UUIDs (the `sub` of GitLab.com's own instance token). Only
# these get workflow tokens that unlock the restricted models of the flow they are
# minted for, and ExecuteWorkflow accepts their instance token's flow claim for
# restricted models. Empty means no instance qualifies.
RESTRICTED_FLOW_INSTANCE_UIDS_ENV = "DUO_WORKFLOW_AUTH__RESTRICTED_FLOW_INSTANCE_UIDS"
# A trusted restricted-flow issuer's proof for one flow and workflow (see trusted_restricted_issuers), sent on
# ExecuteWorkflow next to the usual token.
RESTRICTED_FLOW_PROOF_HEADER = "x-gitlab-restricted-flow-proof"

_PROPAGATED_EXTRA_CLAIMS = {
    SKIP_USAGE_CUTOFF_CLAIM,
    BINDS_WORKFLOW_CLAIM,
    FEATURE_ENABLEMENT_TYPE_CLAIM,
    PAID_CREDIT_MODELS_ALLOWED_CLAIM,
    SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM,
    "tool_access_policies",
    "gitlab_root_namespace_id",
    "gitlab_global_user_id",
    "gitlab_user_id",
    "gitlab_subject_type",
    MODEL_BOUNDARY_CLAIM,
}

_GITLAB_COM_ONLY_CLAIMS = {
    GITLAB_BILLING_SUBJECT_ID_CLAIM,
    GITLAB_BILLING_SUBJECT_GLOBAL_USER_ID_CLAIM,
}


def _propagated_extra_claims(claims: Any) -> dict[str, Any]:
    names = _PROPAGATED_EXTRA_CLAIMS
    if is_gitlab_com_caller(claims, oidc_gitlab_url()):
        names = names | _GITLAB_COM_ONLY_CLAIMS
    extra = claims.extra or {}
    propagated = {name: extra[name] for name in names if name in extra}
    # The re-minted token takes its realm from an unsigned request header, so re-mint the organization UUID only for a
    # GitLab.com caller, as AI Gateway's /code/user_access_token does for the saas realm. A claim an instance reported
    # is never copied into a token that may then read as GitLab.com's.
    if (
        is_gitlab_com_caller(claims, oidc_gitlab_url())
        and (uuid := organization_uuid(claims)) is not None
    ):
        propagated[GITLAB_ORGANIZATION_UUID_CLAIM] = uuid
    return propagated


# Defines the limit for metadata/headers sent by the client:
# https://github.com/grpc/grpc/blob/06f6f5d376a8c7abf067d060a28bf12afb664a7e/include/grpc/impl/channel_arg_names.h#L216C37-L216C59
# Default is 8KB, we increase it to 24KB
MAX_METADATA_SIZE = 24 * 1024

WORKFLOW_TASK_NAME_PREFIX = "workflow:"
DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_S = 3.0
# Cloud Run sends SIGKILL 10s after SIGTERM; drain plus the gRPC grace period must finish before that.
DEFAULT_SHUTDOWN_KILL_DEADLINE_S = 10.0


_WORKFLOW_ID_FORMS = re.compile(
    r"(?:#|gid://gitlab/Ai::DuoWorkflows::Workflow/)?([1-9][0-9]{0,19})"
)

_PLAIN_WORKFLOW_ID = re.compile(r"[1-9][0-9]{0,19}")


def _workflow_id_number(value: Any) -> Optional[int]:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and (match := _WORKFLOW_ID_FORMS.fullmatch(value)):
        return int(match.group(1))
    return None


def _names_a_session(requested: str) -> bool:
    """Whether the requested workflow id is one a dropped run can PATCH to Rails.

    Only a plain positive decimal id is. A `#`-prefixed id or a global id matches a token binding (see
    :func:`_workflow_binding_matches`) but is carried raw into the run, where the drop PATCHes
    ``/workflows/<id>``; the `#` reads as a URL fragment at Workhorse, so the drop would miss the session.
    Such a mismatch is aborted up front instead.
    """
    return _PLAIN_WORKFLOW_ID.fullmatch(requested) is not None


async def _boundary_rejection(
    context: grpc.ServicerContext, refusal: ModelBoundaryRefusal, requested: str
) -> ModelBoundaryRejectedError:
    """The rejection that fails the run with the refusal's sentence, or an abort when the run has no session to drop.

    The call then ends with PERMISSION_DENIED and the refusal body as JSON.
    """
    boundary_rejection = ModelBoundaryRejectedError(refusal)
    log.info("Model boundary refused the request", **refusal.log_fields())
    if not _names_a_session(requested):
        await context.abort(
            grpc.StatusCode.PERMISSION_DENIED, boundary_rejection.details
        )
    return boundary_rejection


def _workflow_binding_matches(bound: Any, requested: str) -> bool:
    """Compare a token's bound workflow id with the one the client asked to run.

    Only a plain id, a `#`-prefixed id or a workflow global id is accepted, matched in full. Anything else, or a bound
    id that is not positive, is a mismatch.
    """
    bound_id = _workflow_id_number(bound)
    return (
        bound_id is not None
        and bound_id > 0
        and bound_id == _workflow_id_number(requested)
    )


_flow_config_digest = flow_config_digest


async def _require_registry_claim(
    context: grpc.ServicerContext,
    claims_extra: dict[str, Any],
    claim: str,
    actual: Optional[str],
    message: str,
) -> None:
    if claim not in claims_extra:
        return

    authorized = claims_extra[claim]
    if not isinstance(authorized, str) or not authorized or authorized != actual:
        await context.abort(grpc.StatusCode.PERMISSION_DENIED, message)


# Mapping as in some versions of GitLab.com these are hard-coded as `experimental`
# even though the flows were built upon v1 architecture.
# References:
# - https://gitlab.com/gitlab-org/gitlab/blob/master/ee/lib/ai/foundational_chat_agents_definitions.rb#L20
# - https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/4413#note_3040240202
_FLOW_VERSION_MAPPING = [
    "duo_planner/experimental",
    "security_analyst_agent/experimental",
]

log = structlog.stdlib.get_logger("server")

# ValidateFlowConfig runs its CPU-bound validation off the event loop. A dedicated single worker, rather than the
# shared default executor, keeps N concurrent validations from becoming N threads competing with the event loop and
# with workflow graph compiles for the GIL. Because calls queue behind the single worker, one the caller has already
# cancelled is dropped before it starts. The GIL serialises the work anyway, so one worker costs no throughput; the
# trade is latency, since a validation waits for the ones queued ahead of it, each bounded by the caps.
_FLOW_VALIDATION_EXECUTOR = ThreadPoolExecutor(
    max_workers=1, thread_name_prefix="flow-validation"
)

catalog = data_model.load_catalog()
allowed_ijwt_scopes = {
    unit_primitive.name
    for unit_primitive in catalog.unit_primitives
    if "duo_workflow_service" in unit_primitive.backend_services
}

CUSTOMERSDOT_URL: str | None = (
    os.environ.get("AIGW_MOCK_USAGE_QUOTA_SERVER__URL", "http://localhost:4567")
    if os.environ.get("AIGW_MOCK_USAGE_CREDITS", "").lower() == "true"
    else os.environ.get(
        "DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL",
        "https://customers.gitlab.com",
    )
)


# Pydantic prefixes messages raised from custom validators, e.g. a
# `raise ValueError("toolset is required")` inside a `model_validator` surfaces as
# "Value error, toolset is required". The prefix adds nothing once the exception type
# is already reported alongside the message, so it is stripped.
_PYDANTIC_MSG_PREFIXES = ("Value error, ", "Assertion failed, ")

# Cap on the number of individual validation errors surfaced in the gRPC details.
_MAX_PYDANTIC_ERRORS = 3


def _format_pydantic_validation_error(error: PydanticValidationError) -> str:
    """Collapse a Pydantic ValidationError to its stable, low-cardinality parts.

    ``str(ValidationError)`` embeds the offending input for every error, e.g.::

        1 validation error for DeterministicStepComponent
        Value error, toolset is required [type=value_error, input_value={'name':
        'git_unshallow', ...object at 0x7fd3bc43c4a0>}, input_type=dict]
        For further information visit https://errors.pydantic.dev/2.13/v/value_error

    That payload holds per-request values and object reprs with memory addresses, so it
    fragments log/SLO grouping and leaks internals to the client. Only the model title,
    the field location and the message are kept, producing e.g.
    "DeterministicStepComponent: toolset is required".
    """
    errors = error.errors()
    parts: list[str] = []

    for err in errors[:_MAX_PYDANTIC_ERRORS]:
        msg = str(err.get("msg", ""))
        for prefix in _PYDANTIC_MSG_PREFIXES:
            msg = msg.removeprefix(prefix)

        # Model-level validators report an empty `loc`; field errors report the path.
        loc = ".".join(str(item) for item in err.get("loc", ()))
        parts.append(f"{loc}: {msg}" if loc else msg)

    if len(errors) > _MAX_PYDANTIC_ERRORS:
        parts.append(f"(+{len(errors) - _MAX_PYDANTIC_ERRORS} more)")

    message = "; ".join(part for part in parts if part)

    return f"{error.title}: {message}" if message else error.title


def _collapse_message_patterns(raw: str) -> str | None:
    """Collapse known per-request message patterns to stable, generic messages.

    Returns None when no known pattern matches, so the caller falls through to the remaining isinstance checks and the
    str(error) default.
    """
    if re.match(
        r"Failed to create flow from FlowConfig protobuf: \d+ validation errors? for ",
        raw,
    ):
        # FlowConfig parsing wraps a Pydantic ValidationError, embedding the full
        # field-by-field breakdown (e.g. "2 validation errors for FlowConfig\n
        # prompts.0.unit_primitives.0\n..."). Collapse it to a generic message so we
        # don't surface the enum list / internals. The count varies ("1 validation
        # error" / "N validation errors"), which is why the pattern matches both.
        return "Failed to create flow from FlowConfig protobuf: validation error"
    if schema_match := re.match(r"input '.*?' does not match specified schema", raw):
        # Additional-context validation wraps a jsonschema.ValidationError, whose str()
        # dumps the full schema and offending instance (e.g. "... does not match
        # specified schema: ...\n\nFailed validating ...\n\nOn instance: {...}").
        # Keep only the "input '<category>' does not match specified schema" prefix so
        # we don't surface the schema/instance internals to the client.
        return schema_match.group()
    if graphql_match := re.search(r"GraphQL errors: \[.*\]", raw, re.DOTALL):
        # GraphQL failures are raised as Exception("GraphQL errors: {data['errors']}"),
        # embedding a per-request payload (variable names, locations, messages) e.g.
        # "GraphQL errors: [{'message': 'Variable $workflowId of type
        # AiDuoWorkflowsWorkflowID! was provided invalid value', ...}]". The list
        # varies per request and fragments SLO grouping, so strip the ": [...]" payload
        # and keep only the stable "GraphQL errors" label. Any leading prefix (e.g.
        # "Invalid workflow ID: ") is preserved.
        return raw[: graphql_match.start()] + "GraphQL errors"
    if openai_match := re.search(
        r"An error occurred while processing your request\.", raw
    ):
        # OpenAI APIError messages append retry/help-center guidance and a per-request
        # ID, e.g. "An error occurred while processing your request. You can retry your
        # request, or contact us through our help center at help.openai.com if the
        # error persists. Please include the request ID req_0003666c... in your
        # message." The request ID varies per request and fragments SLO grouping, so
        # keep only the stable leading sentence. Any leading prefix (e.g. a LiteLLM
        # wrapper) is preserved.
        return raw[: openai_match.end()]
    if re.search(r"Missing required input '.*?' not found in state\.", raw):
        # Flow state inputs raise KeyError("Missing required input
        # 'context:issue_iid': 'issue_iid' not found in state. If this is populated
        # from a flow's additional_context, ..."). The input path and missing key
        # vary per flow and fragment error grouping, so collapse it to a stable
        # message.
        return "Missing required input not found in state"
    return None


def _extract_error_message(error: BaseException) -> str:
    """Extract a clean, normalized error message from a workflow error.

    Parses structured error bodies from LiteLLM and Anthropic exceptions to surface only the human-readable message.
    Also normalizes dynamic token counts (e.g. '205531 tokens') to '<N> tokens' for consistent log grouping.
    """
    if isinstance(error, LiteLLMContextWindowExceededError):
        # The provider wrappers and JSON payload vary per provider/model, e.g.
        # "litellm.ContextWindowExceededError: litellm.BadRequestError:
        # BedrockException: Context Window Error - {"message":"The model returned
        # the following errors: Input is too long for requested model."}", which
        # fragments log/SLO grouping. Collapse the details to a stable message.
        # This branch MUST come before LiteLLMBadRequestError:
        # ContextWindowExceededError is a subclass of BadRequestError (verified
        # via ContextWindowExceededError.__mro__), so it would otherwise be
        # captured by the more general branch.
        message = "Context window exceeded"
    elif isinstance(error, LiteLLMBadRequestError):
        raw = (error.message or "").removeprefix("litellm.BadRequestError: ")
        # Bedrock validation errors embed a per-request, position-dependent payload,
        # e.g. "BedrockException - {\"message\":\"1 validation error detected: Value at
        # 'messages.2.member.content.1.member.toolUse.name' ...\"}".  The embedded
        # message/index varies per request and fragments SLO grouping, so strip the
        # "BedrockException - {...}" payload and keep only the stable "BedrockException"
        # label.  Match anywhere (not anchored) because LiteLLM may leave one or more
        # "litellm.BadRequestError: " wrappers in front.  For non-Bedrock errors the
        # regex won't match and we fall through.
        if re.search(r"BedrockException - \{.*\}", raw, flags=re.DOTALL):
            message = "BedrockException"
        elif re.search(
            r"Fireworks_aiException - \{.*\d+ request validation errors?: .*\}",
            raw,
            flags=re.DOTALL,
        ):
            # Fireworks request validation errors embed a per-request payload listing
            # every offending field along with its value (often the full conversation
            # content), e.g. "Fireworks_aiException - {\"error\":{...,\"message\":\"51
            # request validation errors: Input should be a valid string, field:
            # 'messages[4].content.str', value: [...]\"}}". The count, indices and
            # values vary per request and fragment error grouping, so collapse it to a
            # stable message.
            message = "Fireworks_aiException - validation error"
        else:
            # Find the JSON bytes repr anywhere in the string, e.g.:
            # "Vertex_aiException BadRequestError - b'{...}'"
            match = re.search(r"b'(\{.*\})'|b\"(\{.*\})\"", raw)
            if match:
                raw = match.group(1) or match.group(2)
            try:
                body = json.loads(raw)
                message = body.get("error", {}).get("message") or raw
            except (json.JSONDecodeError, AttributeError):
                message = raw or str(error)
    elif isinstance(error, LiteLLMAPIConnectionError):
        # Strip the variable BedrockException payload so that per-request ARN/action/resource
        # values don't fragment SLO grouping.  str(error) looks like:
        #   "litellm.APIConnectionError: litellm.APIConnectionError: BedrockException - {"Message":"User: <ARN>..."}"
        # We keep only the stable "litellm.APIConnectionError" prefix so the caller assembles:
        #   "workflow execution failure: APIConnectionError: litellm.APIConnectionError"
        # For non-Bedrock errors the regex won't match and we fall back to str(error).
        raw = str(error)
        stripped = re.sub(r": BedrockException - \{.*\}$", "", raw, flags=re.DOTALL)
        if stripped != raw:
            # Remove the outer "litellm.APIConnectionError: " wrapper added by LiteLLM
            message = re.sub(r"^litellm\.APIConnectionError: ", "", stripped)
        else:
            message = raw
    elif isinstance(error, APIStatusError):
        body = error.body
        error_field = body.get("error") if isinstance(body, dict) else None
        message = (
            error_field.get("message") if isinstance(error_field, dict) else None
        ) or str(error)
    elif isinstance(error, SecurityException):
        message = "Flow configuration failed security validation"
    elif isinstance(error, BadStatusEvent):
        # The rejected status event and the Rails error body vary per request
        # (e.g. "bad status event: retry, error: {'message': 'Can not retry workflow
        # that has status finished'}"), which fragments log grouping. Keep only the
        # stable part; both are available as attributes on the exception.
        message = "Session status cannot be updated due to bad status event"
    elif isinstance(error, CheckpointSaveError):
        # The Rails error body embedded in the message varies per request (PG error,
        # SQL fragment, offending JSON), which fragments log grouping and leaks
        # internals to the client. Collapse it to a stable, generic message.
        message = "Failed to save checkpoint"
    elif isinstance(error, PydanticValidationError):
        # Component/flow construction failures raised straight from a Pydantic model
        # (e.g. a DeterministicStepComponent whose tool isn't enabled for the flow).
        # str(error) embeds the whole offending input dict, so keep only the stable part.
        message = _format_pydantic_validation_error(error)
    elif (collapsed := _collapse_message_patterns(str(error))) is not None:
        message = collapsed
    elif isinstance(error, ModelError):
        raw = error.message
        # agent_node sets message=str(APIStatusError) which embeds a Python dict, e.g.:
        # "Error code: 400 - {'type': 'error', 'error': {'message': '...'}, ...}"
        # Extract the inner error.message using ast.literal_eval for robustness.
        dict_match = re.search(r"\{.*\}", raw, re.DOTALL)
        message = raw
        if dict_match:
            try:
                body = ast.literal_eval(dict_match.group())
                error_field = body.get("error") if isinstance(body, dict) else None
                message = (
                    error_field.get("message")
                    if isinstance(error_field, dict)
                    else None
                ) or raw
            except (ValueError, SyntaxError):
                pass
    else:
        message = str(error)

    message = re.sub(r"\b\d+\b(?= tokens)", "<N>", message)
    message = re.sub(r"(max_tokens:).*", r"\1 too large", message)
    return message


def _find_restricted_model_access_error(
    error: Optional[BaseException],
) -> Optional[RestrictedModelAccessError]:
    """Return the first RestrictedModelAccessError in the error's explicit cause chain, if any.

    `__context__` is not followed: Python sets it on any exception raised inside an except block, so an unrelated
    failure would be reported as a denial.
    """
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, RestrictedModelAccessError):
            return error
        seen.add(id(error))
        error = error.__cause__
    return None


async def _sign_in_model_boundary(
    context: grpc.ServicerContext,
    user: CloudConnectorUser,
    metadata: dict[str, Any],
    extra_claims: dict[str, Any],
) -> None:
    """Put the caller's model boundary in the claims of the token GenerateToken mints.

    A CustomersDot token can't carry the boundary, so Rails sends it in a header beside it, and that header is signed
    in. A header that can't be read stops the mint: a token without it would run with no boundary at all. For any
    other caller the boundary is the claim, which ``_PROPAGATED_EXTRA_CLAIMS`` already copied.
    """
    if not boundary_in_header(user.claims, oidc_gitlab_url()):
        return
    extra_claims.pop(MODEL_BOUNDARY_CLAIM, None)
    if (header := metadata.get(MODEL_BOUNDARY_HEADER)) is None:
        return
    if (boundary := model_boundary_claim_from_header(header)) is None:
        # The header itself is never logged.
        log.warning("Model boundary header unreadable", reason="boundary_unreadable")
        await context.abort(
            grpc.StatusCode.PERMISSION_DENIED,
            "The model boundary for this request can't be read, so no token was created",
        )
    extra_claims[MODEL_BOUNDARY_CLAIM] = boundary


def _served_model_metadata(boundary: Optional[ModelBoundary]) -> list[tuple[str, str]]:
    """The run's default model as response metadata, or nothing when the call names no model the server resolved."""
    try:
        served = served_model_of(current_model_metadata_context.get())
    except Exception as error:  # pylint: disable=broad-except
        log.warning("Could not tell which model runs", error=str(error))
        return []
    return served_model_headers(boundary, served)


def _ends_refused(error: Optional[BaseException]) -> bool:
    """Whether a run's ending error is a refusal: the model boundary's, the token's, or the governed token's expiry."""
    if error is None:
        return False
    return (
        isinstance(error, WorkflowTokenRejectedError)
        or find_model_boundary_refusal(error) is not None
        or AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED in str(error)
    )


def _served_trailers_stand(
    workflow: AbstractWorkflow, cancel: Optional[BaseException]
) -> bool:
    """Whether the trailers still name what ran when the call ends.

    The graph must have run: an exit before it, such as a session already finished or stopped, ran no model. A run that
    ended refused withdraws them, and so does one whose default classifier routing replaced, since they name the
    default settled before routing.
    """
    return (
        workflow.graph_ended
        and not workflow.routing_replaced_default
        and not (_ends_refused(workflow.last_error) or _ends_refused(cancel))
    )


def _is_gitlab_com_instance_token(user: CloudConnectorUser) -> bool:
    """Whether the caller token is GitLab.com's own instance token.

    Requires the token to pass is_gitlab_com_signed for the configured GitLab OIDC issuer, and its subject to be an
    allowlisted instance UUID. The instance UUID list is an explicit opt-in for restricted models; an empty list matches
    nothing.
    """
    claims = user.claims
    if user.is_debug or not claims:
        return False
    allowlist = _restricted_flow_instance_uids(
        os.environ.get(RESTRICTED_FLOW_INSTANCE_UIDS_ENV, "")
    )
    return (
        is_gitlab_com_signed(claims, oidc_gitlab_url())
        and _canonical_uid(claims.subject) in allowlist
    )


@functools.lru_cache(maxsize=4)
def _restricted_flow_instance_uids(raw: str) -> frozenset[str]:
    """Parse the comma-separated instance UUID allowlist; invalid entries are dropped."""
    canonical = [
        _canonical_uid(entry.strip()) for entry in raw.split(",") if entry.strip()
    ]
    if None in canonical:
        log.warning(
            "Ignoring invalid instance UUIDs",
            env_var=RESTRICTED_FLOW_INSTANCE_UIDS_ENV,
            dropped=canonical.count(None),
        )
    return frozenset(uid for uid in canonical if uid)


def warn_if_restricted_flows_lack_instance_uids() -> None:
    """Warn at startup when restricted models are configured but the instance UUID allowlist is empty."""
    flows = ModelSelectionConfig.instance().all_restricted_flows()
    raw = os.environ.get(RESTRICTED_FLOW_INSTANCE_UIDS_ENV, "")
    if flows and not _restricted_flow_instance_uids(raw):
        log.warning(
            "Restricted models are configured but the instance UUID allowlist is empty",
            env_var=RESTRICTED_FLOW_INSTANCE_UIDS_ENV,
            restricted_flows=sorted(flows),
        )


def _restricted_access_flow(user: CloudConnectorUser) -> Optional[str]:
    """Return the signed flow id a workflow token may use restricted models for.

    The token must carry a flow_config_id claim and be either one this service minted (see GenerateToken) with the SaaS
    realm claim and the restricted_flow_verified claim, or GitLab.com's allowlisted instance token (see
    _is_gitlab_com_instance_token). Debug users never qualify.

    The SaaS realm claim alone doesn't prove the instance check ran: GenerateToken copies the caller's x-gitlab-realm
    header unless that check passed. Only the restricted_flow_verified claim, set after that check passed, does.
    """
    claims = user.claims
    if user.is_debug or not claims or not claims.extra:
        return None
    flow_config_id = claims.extra.get(FLOW_CONFIG_ID_CLAIM)
    if not isinstance(flow_config_id, str) or not flow_config_id:
        return None
    issued_by_dws = (
        claims.issuer == CloudConnectorConfig().service_name
        and claims.gitlab_realm == SAAS_REALM
        and claims.extra.get(RESTRICTED_FLOW_VERIFIED_CLAIM) is True
    )
    if not issued_by_dws and not _is_gitlab_com_instance_token(user):
        return None
    return flow_config_id


def _model_references(
    metadata: TypeModelMetadata,
) -> dict[str, list[Optional[str]]]:
    """Return the identifiers and provider model strings a restricted model is matched on."""
    llm_definition = metadata.llm_definition
    return {
        "identifiers": [
            llm_definition.gitlab_identifier,
            getattr(metadata, "name", None),
        ],
        "models": [metadata.to_params().get("model"), llm_definition.params.model],
    }


def _drop_denied_tagged_models(authorized_flow: Optional[str]) -> None:
    """Remove tags whose restricted model the authorized flow may not use.

    Tags are routing hints, not a security boundary, so a step asking for such a tag gets the default model instead of
    refusing the run.
    """
    by_tag_metadata = current_model_metadata_with_size_context.get()
    if by_tag_metadata is None:
        return
    config = ModelSelectionConfig.instance()
    kept = {}
    for tag, metadata in by_tag_metadata.by_tag.items():
        allowed = config.restricted_flows_for(**_model_references(metadata))
        if allowed is None or authorized_flow in allowed:
            kept[tag] = metadata
            continue
        log.warning(
            "Restricted tagged model falls back to the default model",
            flow_config_id=authorized_flow,
            feature_setting=by_tag_metadata.feature_setting,
            tag=tag,
            model=metadata.llm_definition.gitlab_identifier,
        )
    if len(kept) < len(by_tag_metadata.by_tag):
        current_model_metadata_with_size_context.set(
            by_tag_metadata.model_copy(update={"by_tag": kept})
        )


@functools.cache
def _restricted_flow_proof_verifier() -> TrustedRestrictedIssuerVerifier:
    return TrustedRestrictedIssuerVerifier()


async def _restricted_access_flow_from_proof(
    context: grpc.ServicerContext,
    user: CloudConnectorUser,
    flow_request: FlowRequest,
    workflow_id: str,
) -> Optional[str]:
    """Return the requested flow if a trusted restricted-flow issuer's proof grants it restricted models.

    The proof must verify against its issuer's own keys, the issuer's configured `uid` must be the instance ID the
    request's signed main token vouches for (lib.jwt.trusted_instance_id), and the proof must name the requested
    registry flow, enabled for that issuer, and the requested workflow. Request headers are not used for this binding:
    they are not signed. Any other proof, or none, grants nothing; the request goes on without restricted access.
    Debug users never qualify.
    """
    metadata = dict(context.invocation_metadata() or ())
    proof_token = metadata.get(RESTRICTED_FLOW_PROOF_HEADER)
    if user.is_debug or not isinstance(proof_token, str) or not proof_token:
        return None

    # Off the event loop: a cache miss fetches the issuer's keys.
    proof = await asyncio.to_thread(
        _restricted_flow_proof_verifier().verify_proof, proof_token
    )
    if proof is None:
        log.info("Restricted-flow proof ignored", reason="not verified")
        return None

    requested_flow = (
        flow_request.config_id
        if isinstance(flow_request, RegistryFlowRequest)
        else None
    )
    reason = None
    if trusted_instance_id(user.claims) != proof.issuer.uid:
        reason = "instance id mismatch"
    elif proof.flow_config_id != requested_flow:
        reason = "flow mismatch"
    elif not _workflow_binding_matches(proof.workflow_id, workflow_id):
        reason = "workflow mismatch"
    if reason:
        log.info(
            "Restricted-flow proof ignored", reason=reason, issuer=proof.issuer.issuer
        )
        return None
    return proof.flow_config_id


class DuoWorkflowService(contract_pb2_grpc.DuoWorkflowServicer):
    # Set to 10 seconds to provide a reasonable balance between:
    # - Giving tasks enough time to properly clean up resources
    # - Not delaying the server response for too long when handling errors
    TASK_CANCELLATION_TIMEOUT = 10.0

    @override
    @has_sufficient_usage_quota(event=UsageQuotaEvent.DAP_FLOW_ON_EXECUTE)
    @inject
    async def ExecuteWorkflow(  # noqa: PLR0912, PLR0915  # top-level gRPC handler
        self,
        request_iterator: AsyncIterable[contract_pb2.ClientEvent],
        context: grpc.ServicerContext,
        internal_event_client: InternalEventsClient = Provide[
            ContainerApplication.internal_event.client
        ],
    ) -> AsyncIterator[contract_pb2.Action]:
        user: CloudConnectorUser = current_user_context_var.get()
        monitoring_context: MonitoringContext = current_monitoring_context.get()

        # Workhorse lets no action through until this confirms the boundary Rails expects, so it is sent first, and
        # Workhorse checks it when the stream opens. Only a call with a boundary sends it: early headers end the
        # trailers-only response grpc needs to retry an UNAVAILABLE, so other calls keep their headers for the first
        # action. What runs isn't known yet: it goes in the trailers once the run's models are settled.
        boundary = model_boundary_ctx.get()
        applied = applied_policy_versions(boundary)
        if applied is not None:
            await context.send_initial_metadata(
                ((MODEL_BOUNDARY_APPLIED_HEADER, applied),)
            )

        # Fetch the start workflow call
        start_workflow_request: contract_pb2.ClientEvent = await anext(
            aiter(request_iterator)
        )

        start_req = start_workflow_request.startRequest
        monitoring_context.workflow_id = start_req.workflowID
        monitoring_context.workflow_definition = start_req.workflowDefinition
        monitoring_context.set_model_identifier(current_model_metadata_context.get())

        client_capabilities.set(set(start_req.clientCapabilities))
        if client_owns_path_policy():
            log.info(
                "Client owns file-path policy: DWS default path checks are skipped",
                workflow_id=start_req.workflowID,
                capability=FILE_ACCESS_POLICY_CAPABILITY,
            )
        agent_mode.set(start_req.agent_mode)

        try:
            flow_request = normalize_flow_request(
                start_req, language_server_version.get()
            )
            # Normalized here so that unusable items abort the call before any workflow
            # setup happens.
            catalog_items = normalize_catalog_items(start_req, flow_request)
        except ValueError as e:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(e))

        # Checked on the requested flow, not a token claim. With enforcement off, only
        # callers using their own token are checked: tokens this service minted and
        # debug users are exempt.
        if isinstance(flow_request, RegistryFlowRequest):
            if flow_enablement_enforced():
                if not is_flow_enabled(
                    user, flow_request.config_id, gitlab_issuer=oidc_gitlab_url()
                ):
                    await context.abort(
                        grpc.StatusCode.PERMISSION_DENIED,
                        FLOW_NOT_ENABLED_MESSAGE.format(flow=flow_request.config_id),
                    )
            elif refused_while_not_enforced(
                user, flow_request.config_id, gitlab_issuer=oidc_gitlab_url()
            ):
                # Listed open flows are not GitLab.com only: the caller lacks the
                # minimum GitLab version or an allowlist entry.
                message = (
                    FLOW_NOT_ENABLED_MESSAGE
                    if flow_request.config_id in LISTED_OPEN_FLOWS
                    else FLOW_GITLAB_COM_ONLY_MESSAGE
                )
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    message.format(flow=flow_request.config_id),
                )

        claims_extra = user.claims.extra if user.claims else None
        if not user.is_debug and claims_extra is not None:
            registry = (
                flow_request if isinstance(flow_request, RegistryFlowRequest) else None
            )
            await _require_registry_claim(
                context,
                claims_extra,
                FLOW_CONFIG_ID_CLAIM,
                registry.config_id if registry else None,
                "Workflow token is not authorized for the requested flow",
            )
            # Compared as the unresolved string (e.g. "^3.0.0") Rails sent to both
            # the token and the executor; legacy requests normalize to 1.0.0.
            await _require_registry_claim(
                context,
                claims_extra,
                FLOW_VERSION_CLAIM,
                registry.version if registry else None,
                "Workflow token is not authorized for the requested flow version",
            )
            # The same config ID and version can exist under both v1 and experimental.
            await _require_registry_claim(
                context,
                claims_extra,
                FLOW_CONFIG_SCHEMA_VERSION_CLAIM,
                registry.schema_version if registry else None,
                "Workflow token is not authorized for the requested flow schema version",
            )

        # A fetched flow has no inline config to compare yet. Its token must hold a
        # digest, which the flow compares with the definition GitLab serves, so a client
        # that answers the fetch itself cannot change the flow.
        authorized_fetched_digest: Optional[str] = None
        if isinstance(flow_request, FetchedFlowRequest) and not user.is_debug:
            authorized_fetched_digest = (claims_extra or {}).get(
                FLOW_CONFIG_DIGEST_CLAIM
            )
            if not isinstance(authorized_fetched_digest, str) or not (
                authorized_fetched_digest
            ):
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    "Workflow token is not authorized for the supplied flow config",
                )
        elif (
            not user.is_debug
            and claims_extra is not None
            and FLOW_CONFIG_DIGEST_CLAIM in claims_extra
        ):
            authorized_digest = claims_extra[FLOW_CONFIG_DIGEST_CLAIM]
            if (
                not isinstance(authorized_digest, str)
                or not authorized_digest
                or not isinstance(flow_request, InlineFlowRequest)
                or not hmac.compare_digest(
                    authorized_digest, _flow_config_digest(flow_request.config_struct)
                )
            ):
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    "Workflow token is not authorized for the supplied flow config",
                )

        # The flow of a fetched request is chosen by workflow ID alone, so its token must
        # be bound to a workflow. The match itself is checked below with every other
        # request. The ID goes into the fetch path, so only a plain ID is accepted.
        if isinstance(flow_request, FetchedFlowRequest) and (
            not _names_a_session(start_req.workflowID)
            or (not user.is_debug and WORKFLOW_ID_CLAIM not in (claims_extra or {}))
        ):
            log.warning(
                "Fetched flow requested without a plain workflow ID and a bound token",
                requested_workflow_id=start_req.workflowID[:64],
            )
            await context.abort(
                grpc.StatusCode.PERMISSION_DENIED, FETCHED_FLOW_BINDING_DETAILS
            )

        token_rejection: WorkflowTokenRejectedError | None = None
        if not user.is_debug and claims_extra is not None:
            if WORKFLOW_ID_CLAIM in claims_extra:
                if not _workflow_binding_matches(
                    claims_extra[WORKFLOW_ID_CLAIM], start_req.workflowID
                ):
                    log.warning(
                        "Workflow token bound to a different workflow",
                        bound_workflow_id=str(claims_extra[WORKFLOW_ID_CLAIM]),
                        requested_workflow_id=start_req.workflowID[:64],
                    )
                    # A mismatch on a real, droppable session is not aborted here:
                    # with no workflow yet, an abort reads to the client as a normal
                    # end, so the run drops the session and fails loudly instead. An
                    # id not safe to drop (see _names_a_session) aborts up front.
                    if _names_a_session(start_req.workflowID):
                        token_rejection = WorkflowTokenRejectedError(
                            WORKFLOW_BINDING_DETAILS
                        )
                    else:
                        await context.abort(
                            grpc.StatusCode.PERMISSION_DENIED, WORKFLOW_BINDING_DETAILS
                        )
            elif claims_extra.get(BINDS_WORKFLOW_CLAIM) is True:
                log.warning(
                    "Workflow token without a workflow binding",
                    token_issuer=user.claims.issuer if user.claims else None,
                    requested_workflow_id=start_req.workflowID[:64],
                )
                if _names_a_session(start_req.workflowID):
                    token_rejection = WorkflowTokenRejectedError(
                        UNBOUND_WORKFLOW_TOKEN_DETAILS
                    )
                else:
                    await context.abort(
                        grpc.StatusCode.PERMISSION_DENIED,
                        UNBOUND_WORKFLOW_TOKEN_DETAILS,
                    )

        # The model boundary refused a model of this call (ModelMetadataInterceptor). Like a token rejection, the run
        # drops the session and shows the refusal's sentence, then the call ends with PERMISSION_DENIED and the
        # refusal body as JSON.
        if token_rejection is None and (
            boundary_refusal := model_boundary_refusal_ctx.get()
        ):
            token_rejection = await _boundary_rejection(
                context, boundary_refusal, start_req.workflowID
            )

        workflow_definition = map_workflow_definition(
            flow_request.to_legacy_identifier()
        )
        unit_primitive = choose_unit_primitive(workflow_definition)
        legacy_unit_primitive = choose_legacy_unit_primitive(workflow_definition)
        monitoring_context.workflow_definition = (
            workflow_definition  # Overriding monitoring context by mapped data
        )

        if not user.can(unit_primitive):
            # DUO_WORKFLOW_EXECUTE_WORKFLOW unit primitive is being deprecated and replaced with DUO_AGENT_PLATFORM
            # While the migration is in progress, also check DUO_WORKFLOW_EXECUTE_WORKFLOW
            if legacy_unit_primitive is None:
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    f"Unauthorized to execute {workflow_definition or 'workflow'}",
                )

            if not user.can(legacy_unit_primitive):
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    f"Unauthorized to execute {workflow_definition or 'workflow'}",
                )

        # Restricted models (model_restrictions.yml) are usable only by the flows they are
        # restricted to, on a signed flow claim; no debug bypass. Prompt construction
        # enforces this for every model. A tagged model the caller may not use falls back
        # to the default model; the default model is checked here so a denied run fails
        # before any workflow setup. Paid models are checked the same way for trials
        # without purchased credits.
        authorized_flow = _restricted_access_flow(
            user
        ) or await _restricted_access_flow_from_proof(
            context, user, flow_request, start_req.workflowID
        )
        restricted_access_ctx.set(authorized_flow)
        if (default_metadata := current_model_metadata_context.get()) is not None:
            llm_definition = default_metadata.llm_definition
            try:
                ensure_restricted_model_access(**_model_references(default_metadata))
            except RestrictedModelAccessError as e:
                log.warning(
                    "Restricted model denied at workflow start",
                    flow_config_id=authorized_flow,
                    workflow_definition=workflow_definition,
                    restricted_flow_verified=(claims_extra or {}).get(
                        RESTRICTED_FLOW_VERIFIED_CLAIM
                    )
                    is True,
                    gitlab_realm=user.claims.gitlab_realm if user.claims else None,
                    model=llm_definition.gitlab_identifier,
                )
                await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(e))
        _drop_denied_tagged_models(authorized_flow)

        by_tag_metadata = current_model_metadata_with_size_context.get()
        for metadata in filter(
            None,
            [
                current_model_metadata_context.get(),
                *(by_tag_metadata.by_tag.values() if by_tag_metadata else []),
            ],
        ):
            llm_definition = metadata.llm_definition
            try:
                ensure_paid_credits_model_access(**_model_references(metadata))
            except PaidCreditsModelAccessError as e:
                log.warning(
                    "Paid credits model denied at workflow start",
                    workflow_definition=workflow_definition,
                    gitlab_realm=user.claims.gitlab_realm if user.claims else None,
                    model=llm_definition.gitlab_identifier,
                )
                await context.abort(grpc.StatusCode.PERMISSION_DENIED, str(e))

        workflow_id = start_req.workflowID
        set_workflow_id(workflow_id)

        flow_config = start_req.flowConfig
        gl_event_context = GLReportingEventContext.from_workflow_definition(
            workflow_definition,
            bool(flow_config) or isinstance(flow_request, FetchedFlowRequest),
        )
        # Log the client's feature before the flat-rate check replaces the models.
        log_flow_model_feature(
            gl_event_context.feature_qualified_name,
            workflow_definition,
            client_flow=bool(gl_event_context.feature_ai_catalog_item),
        )
        # A flat-rate flow is billed once whatever models it runs, so its models come from the allowlist of the
        # feature it is billed as, not from the client's choice.
        try:
            scope_flat_rate_flow_models(gl_event_context.feature_qualified_name, user)
        except ModelBoundaryRefusal as refusal:
            if token_rejection is None:
                token_rejection = await _boundary_rejection(
                    context, refusal, start_req.workflowID
                )
        # The flat-rate check can replace the requested model, so record the model that runs.
        monitoring_context.set_model_identifier(current_model_metadata_context.get())

        # Logged after the flat-rate check, so that this line names the model that runs.
        cleaned_request, request_extra = clean_start_request(start_workflow_request)
        log.info(
            "Starting workflow %s",
            cleaned_request,
            extra={
                **build_logging_context(workflow_id, workflow_definition),
                **request_extra,
            },
        )

        # Validate billing mandatory fields once the flow is known and before the
        # workflow runs, so an invalid request is rejected before any LLM call.
        # See https://gitlab.com/gitlab-org/gitlab/-/work_items/605103
        billing_config = get_config().billing_event
        if billing_config.enabled:
            feature = gl_event_context.feature_qualified_name
            enforce = is_billing_validation_enforced(
                billing_config.validation_mode_dws, feature
            )
            missing_billing_fields = validate_billing_event_context(
                current_event_context.get(),
                feature,
                enforce=enforce,
                grpc_method="/DuoWorkflow/ExecuteWorkflow",
            )
            if missing_billing_fields and enforce:
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT,
                    "Missing mandatory billing fields: "
                    + ", ".join(missing_billing_fields),
                )

        duo_workflow_metrics.count_agent_platform_receive_start_counter(
            flow_type=gl_event_context.value
        )
        internal_event_client.track_event(
            event_name=EventEnum.RECEIVE_START_REQUEST.value,
            additional_properties=InternalEventAdditionalProperties(
                label=EventLabelEnum.WORKFLOW_RECEIVE_START_REQUEST_LABEL.value,
                property=EventPropertyEnum.WORKFLOW_ID.value,
                value=extract_id_from_global_id(workflow_id),
            ),
            category=gl_event_context.value,
        )

        goal = start_req.goal

        if start_req.additional_context:
            additional_context = [
                AdditionalContext(
                    category=e.category,
                    id=e.id,
                    content=e.content,
                    metadata=json.loads(e.metadata),
                )
                for e in start_req.additional_context
            ]
        else:
            additional_context = None

        workflow_metadata = {}
        if start_req.workflowMetadata:
            workflow_metadata = json.loads(start_req.workflowMetadata)

        mcp_tools = []
        if start_req.mcpTools:
            mcp_tools = list(start_req.mcpTools)

        try:
            resolved_flow: ResolvedFlow = resolve_flow(flow_request)
        except SecurityException as e:
            log.error(
                "Flow config security validation failed",
                workflow_id=workflow_id,
                workflow_definition=workflow_definition,
                error=str(e),
            )
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, _extract_error_message(e)
            )
        except ValueError as e:
            log.error(
                "Flow resolution failed",
                workflow_id=workflow_id,
                workflow_definition=workflow_definition,
                error=str(e),
            )
            await context.abort(
                grpc.StatusCode.INVALID_ARGUMENT, _extract_error_message(e)
            )

        monitoring_context.set_flow_identity(**resolved_flow.tracking_fields())

        # Only now is the flow known, and with it the tags the run can use: their models must be inside the boundary
        # before the run starts. Any other tag is checked where a step asks for it.
        if token_rejection is None:
            try:
                bound_tag_models(resolved_flow.model_tags, user)
            except ModelBoundaryRefusal as refusal:
                token_rejection = await _boundary_rejection(
                    context, refusal, start_req.workflowID
                )

        # The run's models are settled now: its default after any re-route and the flat-rate check, and its tags. The
        # trailers go out when the call ends, and are withdrawn if no model ran or the run ended refused.
        served_trailers = (
            _served_model_metadata(boundary)
            if token_rejection is None and model_boundary_refusal_ctx.get() is None
            else []
        )
        if served_trailers:
            context.set_trailing_metadata(tuple(served_trailers))

        # Mirror the resolved flow identity onto the event context so every
        # internal event for this session carries it, under the same names the
        # structured logs already use (structured_logging.add_workflow_identity).
        merge_event_context_extra(**monitoring_context.event_context_fields())

        # Only some request shapes can carry items or a digest; the workflow classes behind the rest
        # do not accept the argument.
        flow_kwargs: dict[str, Any] = (
            {"catalog_items": catalog_items}
            if flow_request.supports_catalog_items()
            else {}
        )
        if isinstance(flow_request, FetchedFlowRequest):
            flow_kwargs["authorized_flow_config_digest"] = authorized_fetched_digest

        workflow: AbstractWorkflow = resolved_flow.factory(
            workflow_id=workflow_id,
            workflow_metadata=workflow_metadata,
            workflow_type=gl_event_context,
            user=user,
            mcp_tools=mcp_tools,
            additional_context=additional_context,
            approval=start_workflow_request.startRequest.approval,
            language_server_version=language_server_version.get(),
            preapproved_tools=list(
                start_workflow_request.startRequest.preapproved_tools
            ),
            streaming=start_workflow_request.startRequest.streaming,
            # Proto3 yields "" for an unset optional string; normalize to None so
            # the workflow only pins a checkpoint when one was actually requested.
            resume_checkpoint_ts=start_workflow_request.startRequest.resume_checkpoint_ts
            or None,
            **flow_kwargs,
        )
        workflow.token_rejection = token_rejection

        workflow_task = asyncio.create_task(
            workflow.run(goal), name=f"{WORKFLOW_TASK_NAME_PREFIX}{workflow_id}"
        )

        # A governed stream runs on the boundary in the token it opened with, so it ends when that token expires.
        # Otherwise a token minted just before an admin tightens the boundary keeps a blocked model running for up to
        # the token's lifetime plus the stream's.
        token_expires_at = stream_token_expires_at_ctx.get()

        def end_run_at_token_expiry() -> None:
            # A stop already under way (e.g. the user's) keeps its own outcome,
            # and a finished graph only has teardown left, which a stop would fail.
            if (
                workflow.graph_ended
                or monitoring_context.workflow_stop_reason
                or workflow_task.cancelling()
                or workflow_task.done()
            ):
                return
            log.info(
                "Model boundary ended the run: the token it opened with expired",
                token_expires_at=token_expires_at,
            )
            workflow_task.cancel(AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED)

        # A run the boundary already rejects is failed (and its session dropped) by the rejection, so it needs no
        # deadline that could cut that drop short.
        token_expiry_deadline = (
            asyncio.get_running_loop().call_later(
                max(0.0, token_expires_at - time.time()), end_run_at_token_expiry
            )
            if token_expires_at is not None
            and token_rejection is None
            and _boundary_token_expiry_enabled()
            else None
        )

        async def receive_events():
            while True:
                event = await next_client_event(request_iterator)

                if event is None:
                    log.info("Skipping ClientEvent None")
                    workflow.mark_client_stream_closed()
                    workflow_task.cancel("Client-side streaming has been closed.")
                    break

                log.info(
                    "Received a client event.",
                    responseType=event.WhichOneof("response"),
                    request_id=event.actionResponse.requestID,
                )

                if event.HasField("heartbeat"):
                    continue

                if event.HasField("actionResponse"):
                    workflow.set_action_response(event)
                    continue

                if event.HasField("stopWorkflow"):
                    stop_reason = event.stopWorkflow.reason
                    log.info(
                        "Stopping workflow...",
                        reason=stop_reason,
                    )
                    monitoring_context.workflow_stop_reason = stop_reason
                    # Use a distinct cancellation message for infrastructure-initiated
                    # stops so that __aexit__ can skip the Rails status update without
                    # consulting MonitoringContext.
                    if stop_reason in INFRA_STOP_REASONS:
                        workflow_task.cancel(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST)
                    else:
                        workflow_task.cancel(AIO_CANCEL_STOP_WORKFLOW_REQUEST)
                    continue

        receive_events_task = asyncio.create_task(receive_events())

        async def abort_workflow(
            workflow_task: Optional[asyncio.Task], err: BaseException
        ):
            if workflow_task and not workflow_task.done():
                log.info("Aborting workflow...")
                message = f"Terminated workflow {workflow_id} execution due to an {type(err).__name__}: {err}"
                if isinstance(err, Exception):
                    # The RPC failed on the GitLab side. A `BaseException` such as `CancelledError`, or the
                    # `GeneratorExit` gRPC raises when it closes the response stream, means the RPC was ended from
                    # outside.
                    message = f"{AIO_CANCEL_SERVICE_ERROR}: {message}"
                workflow_task.cancel(message)
                # https://docs.python.org/3/library/asyncio-task.html#asyncio.Task.cancel
                # The asyncio documentation states that cancel() only "arranges for a CancelledError
                # to be thrown into the wrapped coroutine on the next cycle through the event loop."
                # By awaiting the task after cancellation, the code now allows the event loop to
                # complete that cycle and properly handle the cancellation before proceeding
                try:
                    await asyncio.wait_for(
                        workflow_task, timeout=self.TASK_CANCELLATION_TIMEOUT
                    )
                except asyncio.TimeoutError as ex:
                    # The task ignored the cancellation for too long.
                    log_exception(ex, extra={"source": __name__})
                except asyncio.CancelledError as ex:
                    # The cancellation requested above has been honoured.
                    log.info("Workflow task cancelled", reason=str(ex))

        # Ends the stream resumably before the platform's request timeout would end it for good.
        stream_limit = _stream_limit_seconds_for(flow_request)
        stream_limit_timer = None
        if stream_limit > 0:

            def end_stream_at_limit() -> None:
                # A stop already under way (e.g. the user's) keeps its own outcome,
                # and a finished graph only has teardown left, which a stop would fail.
                if (
                    workflow.graph_ended
                    or monitoring_context.workflow_stop_reason
                    or workflow_task.cancelling()
                    or workflow_task.done()
                ):
                    return
                log.info(
                    "Workflow stream reached its time limit",
                    stream_limit_s=stream_limit,
                )
                _cancel_as_infra_stop(workflow_task, DWS_STREAM_LIMIT_STOP_REASON)

            stream_limit_timer = asyncio.get_running_loop().call_later(
                stream_limit, end_stream_at_limit
            )

        cancel: Optional[BaseException] = None
        try:
            async for action in self.send_events(workflow, workflow_task):
                yield action

            await workflow_task

            if workflow.successful_execution():
                context.set_code(grpc.StatusCode.OK)
                context.set_details("workflow execution success")
            elif isinstance(workflow.last_error, WorkflowAlreadyFinishedException):
                # Rails already reports the session as `finished`, so the graph never
                # started and no status event was sent. There is nothing to run and
                # nothing went wrong, so the RPC ends cleanly.
                context.set_code(grpc.StatusCode.OK)
                context.set_details("workflow already finished")
            elif isinstance(workflow.last_error, SessionAlreadyStopped):
                # Rails stopped the session, e.g. a newer session superseded it, and
                # rejected this run's status event. The session ended the way Rails
                # wants, so the RPC ends cleanly, like a user stop.
                context.set_code(grpc.StatusCode.OK)
                context.set_details("workflow already stopped")
            elif AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST in str(workflow.last_error):
                # Infrastructure-initiated stop. UNAVAILABLE is the code Workhorse
                # treats as "the session is resumable": for its own pod drain or run
                # limit it is the ack its stop handshake waits for, and for a DWS drain it makes
                # Workhorse send CloseGoingAway (1001) so the client reconnects and
                # resumes from the last checkpoint. Workhorse never retries the gRPC
                # call itself. Other infra stops (e.g. WebSocket ping failure) return OK.
                if (
                    monitoring_context.workflow_stop_reason
                    in SERVER_SHUTDOWN_STOP_REASONS
                ):
                    context.set_code(grpc.StatusCode.UNAVAILABLE)
                    context.set_details(
                        f"workflow execution interrupted: {workflow.last_gitlab_status}"
                    )
                else:
                    context.set_code(grpc.StatusCode.OK)
                    context.set_details("workflow execution stopped")
            elif AIO_CANCEL_STOP_WORKFLOW_REQUEST in str(workflow.last_error):
                context.set_code(grpc.StatusCode.OK)
                context.set_details("workflow execution stopped")
            elif AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED in str(workflow.last_error):
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(BOUNDARY_TOKEN_EXPIRED_DETAILS)
            # ForbiddenStatusEvent (HTTP 403) indicates Rails API rejected a status update request.
            # This typically occurs when using deprecated direct connections, as Rails requires all workflow
            # requests (including checkpoints) to route through Workhorse (websocket). We distinguish between:
            # - Workflow startup failure: Return PERMISSION_DENIED to signal client-side configuration issue
            # - Mid-workflow failure: Return INTERNAL error as this suggests a service setup problem
            elif (
                workflow.last_error
                and isinstance(workflow.last_error, ForbiddenStatusEvent)
                and workflow.last_error.status_event == "start"
            ):
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(
                    "workflow execution didn't start due to forbidden response"
                )
            elif workflow.last_error and isinstance(
                workflow.last_error, InvalidWorkflowIdException
            ):
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(f"Invalid workflow ID: {workflow.last_error}")
            elif workflow.last_error and isinstance(
                getattr(workflow.last_error, "__cause__", None),
                EnvelopeVersionMismatchException,
            ):
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(str(workflow.last_error.__cause__))
            elif workflow.last_error and isinstance(
                workflow.last_error, CreatedWorkflowHasCheckpoints
            ):
                # The session's stored data is inconsistent (a `created` workflow with
                # checkpoints), not a service fault. The checkpoint is left out of the
                # details: it varies per request and can carry conversation content.
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(CreatedWorkflowHasCheckpoints.DETAILS)
            elif isinstance(workflow.last_error, MailboxListError):
                # GitLab could not list the session's messages: a fault on its side, not bad input. Not UNAVAILABLE,
                # which has Workhorse tell the client to reconnect, and the reconnect would list again at once.
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(str(workflow.last_error))
            elif workflow.last_error and isinstance(
                workflow.last_error, InvalidRequestException
            ):
                # The request contained invalid input (e.g. an empty goal on resume).
                # The workflow state remains unchanged in Rails; we return
                # INVALID_ARGUMENT so the caller gets a clear signal that the input
                # itself was wrong, not the system state.
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(str(workflow.last_error))
            elif workflow.last_error and isinstance(
                workflow.last_error, MissingAdditionalContextError
            ):
                # A required flow input reads an additional context category the
                # caller never supplied: the request lacked input the flow needs, not
                # a service fault. Unlike InvalidRequestException the run had already
                # started, so the workflow still fails as usual; only the gRPC status
                # tells the caller its input was wrong.
                context.set_code(grpc.StatusCode.INVALID_ARGUMENT)
                context.set_details(workflow.last_error.message)
            elif isinstance(workflow.last_error, WorkflowTokenRejectedError):
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(workflow.last_error.details)
            elif is_catalog_refusal(workflow.last_error):
                # Every turn gets the same answer, so this is a refusal and not a service fault.
                # The error text can hold GitLab's answer, so the details are static.
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(CATALOG_REFUSAL_DETAILS)
            elif isinstance(workflow.last_error, CatalogItemsFetchError):
                # A fetch failure that is not a refusal (a 5xx with retries exhausted, or a 2xx
                # with a malformed body) is a server fault, so INTERNAL. Its message embeds
                # GitLab's raw response body via _message_of, so the details are static like the
                # refusal branch; the body stays in the server log, never the gRPC status.
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(CATALOG_FETCH_FAILED_DETAILS)
            elif isinstance(workflow.last_error, ToolApprovalUnavailableError):
                # The flow ran in a session that can't ask anyone for approval, so this is
                # the caller's setup rather than a service fault.
                context.set_code(grpc.StatusCode.FAILED_PRECONDITION)
                context.set_details(TOOL_APPROVAL_UNAVAILABLE_DETAILS)
            elif boundary_refusal := find_model_boundary_refusal(workflow.last_error):
                # A model the run reached later, such as one a flow's configuration names. A run refused before it
                # started is a WorkflowTokenRejectedError, answered above and logged where it was refused.
                log.info(
                    "Model boundary refused the request",
                    **boundary_refusal.log_fields(),
                    phase="during_run",
                )
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(
                    ModelBoundaryRejectedError(boundary_refusal).details
                )
            elif restricted_error := _find_restricted_model_access_error(
                workflow.last_error
            ):
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(str(restricted_error))
            elif workflow.last_error:
                context.set_code(grpc.StatusCode.INTERNAL)
                context.set_details(
                    "workflow execution failure: "
                    f"{type(workflow.last_error).__name__}: "
                    f"{_extract_error_message(workflow.last_error)}"
                )
            else:
                log.warning(
                    "gRPC status set to UNKNOWN - workflow completed without proper terminal status",
                    workflow_id=workflow_id,
                    workflow_definition=workflow_definition,
                    last_gitlab_status=str(workflow.last_gitlab_status),
                    last_error=(
                        str(workflow.last_error) if workflow.last_error else None
                    ),
                    is_done=workflow.is_done,
                )
                context.set_code(grpc.StatusCode.UNKNOWN)
                context.set_details(
                    f"RPC ended with unknown workflow state: {workflow.last_gitlab_status}"
                )
        except asyncio.CancelledError as err:
            cancel = err
            err_str = str(err)
            if (
                AIO_CANCEL_STOP_WORKFLOW_REQUEST in err_str
                or AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST in err_str
            ):
                context.set_code(grpc.StatusCode.OK)
                context.set_details("workflow execution stopped")
            elif AIO_CANCEL_BOUNDARY_TOKEN_EXPIRED in err_str:
                # The token-expiry cancel landed outside the run's own handler, such as in its teardown.
                context.set_code(grpc.StatusCode.PERMISSION_DENIED)
                context.set_details(BOUNDARY_TOKEN_EXPIRED_DETAILS)
            else:
                # This exception is raised when RPC is cancelled by the client.
                context.set_code(grpc.StatusCode.CANCELLED)
                context.set_details("RPC cancelled by client")
                log.info("RPC cancelled by client", reason=err_str)
                # Nothing reads the client stream any more, so actions sent while aborting
                # (error checkpoint, audit events) would only wait out their timeouts.
                workflow.mark_client_stream_closed()

            await abort_workflow(workflow_task, err)
            # Task cancellation must be reraised to the grpc server side so that the rpc task can be shutdown properly.
            raise
        except BaseException as err:
            err_str = str(err)
            if (
                AIO_CANCEL_STOP_WORKFLOW_REQUEST not in err_str
                and AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST not in err_str
            ):
                log_exception(
                    err,
                    extra={
                        "workflow_id": workflow_id,
                        "source": __name__,
                    },
                )
            context.set_code(grpc.StatusCode.INTERNAL)
            context.set_details(f"Something went wrong: {type(err).__name__}: {err}")
            await abort_workflow(workflow_task, err)
        finally:
            if served_trailers and not _served_trailers_stand(workflow, cancel):
                context.set_trailing_metadata(())
            if stream_limit_timer:
                stream_limit_timer.cancel()
            if token_expiry_deadline:
                token_expiry_deadline.cancel()
            await workflow.cleanup(workflow_id)
            receive_events_task.cancel()
            monitoring_context.workflow_last_gitlab_status = workflow.last_gitlab_status

    async def send_events(
        self, workflow: AbstractWorkflow, workflow_task: asyncio.Task
    ) -> AsyncIterator[contract_pb2.Action]:
        last_checkpoint_notified: Optional[int] = None
        while True:
            item: contract_pb2.Action | OutboxSignal = await workflow.get_from_outbox()

            if item == OutboxSignal.NO_MORE_OUTBOUND_REQUESTS:
                log.info("No more outbound requests. End send_events loop.")
                break

            if not isinstance(item, contract_pb2.Action):
                raise RuntimeError(
                    "Can not send an action that is not the Action type or UserInterface"
                )

            if item.HasField("newCheckpoint"):
                # We use special optimized code path for
                # newCheckpoint as they happen very frequently.
                # If they get backed up in the queue we always
                # jump to the latest version and can save
                # ourselves sending incremental checkpoints.
                checkpoint_number = (
                    workflow.checkpoint_notifier.most_recent_checkpoint_number()  # type: ignore[union-attr]
                )
                if last_checkpoint_notified == checkpoint_number:
                    log.info(
                        "Skipping already sent checkpoint",
                        checkpoint_number=checkpoint_number,
                    )
                    continue

                item.newCheckpoint.CopyFrom(
                    workflow.checkpoint_notifier.most_recent_new_checkpoint()  # type: ignore[union-attr]
                )
                last_checkpoint_notified = checkpoint_number

            action_class = item.WhichOneof("action")
            payload_size = item.ByteSize()
            duo_workflow_metrics.observe_outgoing_action_bytes(
                action_class=action_class, num_bytes=payload_size
            )

            if payload_size > MAX_MESSAGE_SIZE:
                log.error(
                    "Failed to send an outgoing action: Message size too large",
                    request_id=item.requestID,
                    payload_size=payload_size,
                    action_class=action_class,
                )
                duo_workflow_metrics.count_oversized_outgoing_action(
                    action_class=action_class
                )

                if action_class in ACTION_TYPES_WITHOUT_RESPONSES:
                    # These action types register no future in the outbox, so nothing
                    # is blocked on them — dropping one costs the client a UI frame,
                    # not the run. The notifier bounds checkpoints against
                    # MAX_MESSAGE_SIZE so arriving here means that bound was violated;
                    # this is the fail-safe, not the mechanism.
                    continue

                # For response-awaiting actions (e.g. runHTTPRequest, runCommand)
                # the tool is blocked on a future.  Reject only that future: the
                # tool's await raises and surfaces as a recoverable ToolException
                # (see executor/action.py), letting the agent adapt instead of
                # losing the whole run.
                workflow.fail_outbox_action(
                    item.requestID,
                    OutgoingMessageTooLargeError(OUTGOING_MESSAGE_TOO_LARGE),
                )
                continue

            log.info(
                "Sending an outgoing action",
                request_id=item.requestID,
                payload_size=payload_size,
                action_class=action_class,
            )

            yield item

            log.info(
                "Sent an outgoing action",
                request_id=item.requestID,
                action_class=action_class,
            )

    @override
    async def ListCapabilities(
        self,
        request: contract_pb2.ListCapabilitiesRequest,
        context: grpc.ServicerContext,
    ) -> contract_pb2.ListCapabilitiesResponse:
        log.info("Listing DWS server capabilities")

        capabilities = get_dws_capabilities_with_metadata()

        return contract_pb2.ListCapabilitiesResponse(
            capabilities=[
                contract_pb2.Capability(
                    name=capability.name, metadata=capability.metadata
                )
                for capability in capabilities
            ]
        )

    @functools.cached_property
    def _list_tools_response(self) -> contract_pb2.ListToolsResponse:
        """Build the response once per process from the built-in tool classes.

        These are the module-level lists in ``tools_registry``, which only change
        when a new image is deployed. Tools that vary per workflow, such as MCP
        tools from a StartRequest or the subset a subagent selects, live on that
        workflow's ``ToolsRegistry`` instance and are never part of this response.
        """
        tool_classes = set(
            (
                tools_registry._DEFAULT_TOOLS
                + tools_registry._READ_ONLY_GITLAB_TOOLS
                + list(chain.from_iterable(tools_registry._AGENT_PRIVILEGES.values()))
            )
        )
        response = contract_pb2.ListToolsResponse()
        for tool_cls in tool_classes:
            duo_tool_cls = cast(type[DuoBaseTool], tool_cls)
            if (
                not hasattr(duo_tool_cls, "tool_version")
                or duo_tool_cls.tool_version < STABLE_VERSION_THRESHOLD
                # A flow-restricted tool is not public, whatever its version.
                or getattr(duo_tool_cls, "allowed_flows", None) is not None
            ):
                continue

            spec_struct = Struct()
            tool = duo_tool_cls()  # type: ignore[call-arg]
            spec_struct.update(convert_to_openai_tool(tool))
            response.tools.append(spec_struct)

            for prompt in tool.eval_prompts or []:
                struct = Struct()
                struct.update({"prompt": prompt})
                response.eval_dataset.append(struct)

        return response

    @functools.cached_property
    def _flow_configs(self) -> list[dict[str, str]]:
        """Bundled flow configs, loaded once per process."""
        return flow_registry.list_configs()

    @override
    async def ListTools(
        self, request: contract_pb2.ListToolsRequest, context: grpc.ServicerContext
    ):
        log.info("Listing all available tools")
        return self._list_tools_response

    @override
    async def ListFlows(
        self, request: contract_pb2.ListFlowsRequest, context: grpc.ServicerContext
    ):
        log.info("Listing all available flows")
        response = contract_pb2.ListFlowsResponse()

        configs = self._flow_configs

        # Apply filters if provided
        if request.filters:
            filtered_configs = []
            for config in configs:
                # Filter by name if provided
                if (
                    request.filters.flow_identifier
                    and config.get("flow_identifier")
                    not in request.filters.flow_identifier
                ):
                    continue

                # Filter by environment if provided
                if (
                    request.filters.environment
                    and config.get("environment") not in request.filters.environment
                ):
                    continue

                # Filter by version if provided
                if (
                    request.filters.version
                    and config.get("version") not in request.filters.version
                ):
                    continue

                filtered_configs.append(config)
            configs = filtered_configs

        for config in configs:
            spec_struct = Struct()
            spec_struct.update(config)
            response.configs.append(spec_struct)

        return response

    @override
    @inject
    async def ValidateFlowConfig(
        self,
        request: contract_pb2.ValidateFlowConfigRequest,
        context: grpc.ServicerContext,
        max_bytes: int = Provide[
            ContainerApplication.config.duo_workflow.flow_validation.max_bytes
        ],
        max_components: int = Provide[
            ContainerApplication.config.duo_workflow.flow_validation.max_components
        ],
    ) -> contract_pb2.ValidateFlowConfigResponse:
        """Validate a flow configuration without executing it.

        Accepts a flow config payload and returns a structured validation result (valid/invalid + list of errors). Uses
        the existing DryRunFlowValidator to exercise the full compilation path without touching external systems.

        Validation is CPU-bound, so it runs on a dedicated worker thread to keep the event loop responsive for other
        sessions. The GIL still serialises the work, so the request is also rejected up front when it exceeds the
        configured size or component-count caps; those bound how much CPU a single call can take.
        """
        log.info("Validating flow config")

        if not request.HasField("flow_config"):
            return contract_pb2.ValidateFlowConfigResponse(
                valid=False,
                errors=["Missing required field: flow_config"],
            )

        size_bytes = request.flow_config.ByteSize()
        if size_bytes > max_bytes:
            log.warning(
                "Flow config rejected: exceeds size limit",
                size_bytes=size_bytes,
                max_bytes=max_bytes,
            )
            return contract_pb2.ValidateFlowConfigResponse(
                valid=False,
                errors=[
                    f"Flow config is {size_bytes} bytes; the maximum is {max_bytes} bytes"
                ],
            )

        try:
            # FlowValidator uses @inject in its __init__ to resolve the prompt registry.
            flow_validator = FlowValidator(max_components=max_components)
            # Struct decoding and validation are both CPU-bound; run them on the dedicated worker so the event loop
            # stays responsive. Unlike asyncio.to_thread, run_in_executor does not copy contextvars, so copy them
            # explicitly to keep the request-bound logging context in the worker.
            context_copy = contextvars.copy_context()
            await asyncio.get_running_loop().run_in_executor(
                _FLOW_VALIDATION_EXECUTOR,
                context_copy.run,
                lambda: flow_validator.validate_dict(
                    MessageToDict(request.flow_config)
                ),
            )
            log.info("Flow config validation succeeded", size_bytes=size_bytes)
            return contract_pb2.ValidateFlowConfigResponse(valid=True, errors=[])
        except FlowConfigLimitExceededError as e:
            log.warning(
                "Flow config rejected: exceeds component limit",
                errors=e.errors,
                max_components=max_components,
                size_bytes=size_bytes,
            )
            return contract_pb2.ValidateFlowConfigResponse(
                valid=False,
                errors=e.errors,
            )
        except FlowValidationError as e:
            log.info(
                "Flow config validation failed", errors=e.errors, size_bytes=size_bytes
            )
            return contract_pb2.ValidateFlowConfigResponse(
                valid=False,
                errors=e.errors,
            )
        except Exception as e:  # pylint: disable=broad-except
            log.error("Unexpected error during flow config validation", error=str(e))
            return contract_pb2.ValidateFlowConfigResponse(
                valid=False,
                errors=[f"Unexpected validation error: {type(e).__name__}: {e}"],
            )

    # Usage check is performed only for Self-Managed instances on GitLab 18.8 or less
    # please see usage_quota interceptor for more details
    @override
    @has_sufficient_usage_quota(event=UsageQuotaEvent.DAP_FLOW_ON_GENERATE_TOKEN)
    async def GenerateToken(
        self, request: contract_pb2.GenerateTokenRequest, context: grpc.ServicerContext
    ) -> contract_pb2.GenerateTokenResponse:
        user: CloudConnectorUser = current_user_context_var.get()

        workflow_definition = map_workflow_definition(request.workflowDefinition)
        unit_primitive = choose_unit_primitive(workflow_definition)
        legacy_unit_primitive = choose_legacy_unit_primitive(workflow_definition)

        if not user.can(
            unit_primitive=unit_primitive,
            disallowed_issuers=[CloudConnectorConfig().service_name],
        ):
            # DUO_WORKFLOW_EXECUTE_WORKFLOW unit primitive is being deprecated and replaced with DUO_AGENT_PLATFORM
            # While the migration is in progress, also check DUO_WORKFLOW_EXECUTE_WORKFLOW
            if legacy_unit_primitive is None:
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED, "Unauthorized to generate token"
                )

            if not user.can(
                unit_primitive=legacy_unit_primitive,
                disallowed_issuers=[CloudConnectorConfig().service_name],
            ):
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED, "Unauthorized to generate token"
                )

        if request.flow_config_id and flow_enablement_enforced():
            if not is_flow_enabled(
                user, request.flow_config_id, gitlab_issuer=oidc_gitlab_url()
            ):
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    FLOW_NOT_ENABLED_MESSAGE.format(flow=request.flow_config_id),
                )
        elif request.flow_config_id in LISTED_OPEN_FLOWS:
            if not listed_open_flow_allowed(
                user, request.flow_config_id, gitlab_issuer=oidc_gitlab_url()
            ):
                await context.abort(
                    grpc.StatusCode.PERMISSION_DENIED,
                    FLOW_NOT_ENABLED_MESSAGE.format(flow=request.flow_config_id),
                )
        elif (
            request.flow_config_id in GATED_FLOWS
            and not user.is_debug
            and not is_gitlab_com_caller(user.claims, oidc_gitlab_url())
        ):
            await context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                FLOW_GITLAB_COM_ONLY_MESSAGE.format(flow=request.flow_config_id),
            )

        metadata = dict(context.invocation_metadata())
        global_user_id = metadata.get("x-gitlab-global-user-id")
        gitlab_realm = metadata.get("x-gitlab-realm")
        gitlab_instance_id = metadata.get("x-gitlab-instance-id")

        extra_claims: dict[str, Any] = {}

        if hasattr(user, "claims") and user.claims:
            extra_claims = instance_uid_claim(user.claims)
            if user.claims.extra:
                incoming_extra = dict(user.claims.extra)
                extra_claims.update(_propagated_extra_claims(user.claims))
                # Rails-signed claim wins over the client-supplied header; header
                # remains the fallback for tokens that carry no claim.
                global_user_id = (
                    global_user_id_from_claims_extra(incoming_extra) or global_user_id
                )

        await _sign_in_model_boundary(context, user, metadata, extra_claims)

        # Restricted models are enforced per model, not per flow: any caller gets a token
        # for a flow that has restricted models and can use its other models. Only
        # GitLab.com's instance token gets the restricted_flow_verified claim, which
        # ExecuteWorkflow requires before the flow may use its restricted models.
        if request.flow_config_id:
            if request.flow_config_id in (
                ModelSelectionConfig.instance().all_restricted_flows()
            ) and _is_gitlab_com_instance_token(user):
                # A caller token already bound to a flow can't mint one for another flow.
                caller_flow_config_id = (user.claims.extra or {}).get(
                    FLOW_CONFIG_ID_CLAIM
                )
                if (
                    caller_flow_config_id
                    and caller_flow_config_id != request.flow_config_id
                ):
                    await context.abort(
                        grpc.StatusCode.PERMISSION_DENIED,
                        f"Caller token is not authorized for flow '{request.flow_config_id}'",
                    )
                # The caller's signed realm claim is SaaS; don't trust the header here.
                gitlab_realm = SAAS_REALM
                extra_claims[RESTRICTED_FLOW_VERIFIED_CLAIM] = True
            extra_claims[FLOW_CONFIG_ID_CLAIM] = request.flow_config_id

        # Lets ExecuteWorkflow recognise GitLab.com on this token, whose realm claim is unsigned.
        if is_gitlab_com_caller(user.claims, oidc_gitlab_url()):
            extra_claims[GITLAB_COM_VERIFIED_CLAIM] = True

        if request.flow_version:
            extra_claims[FLOW_VERSION_CLAIM] = request.flow_version

        if request.flow_config_schema_version:
            extra_claims[FLOW_CONFIG_SCHEMA_VERSION_CLAIM] = (
                request.flow_config_schema_version
            )

        if request.HasField("flow_config"):
            extra_claims[FLOW_CONFIG_DIGEST_CLAIM] = _flow_config_digest(
                request.flow_config
            )

        if request.workflowID:
            extra_claims[WORKFLOW_ID_CLAIM] = request.workflowID

        scopes = []
        if user.is_debug:
            scopes = list(allowed_ijwt_scopes)
        else:
            scopes = list(set(user.claims.scopes) & allowed_ijwt_scopes)

        token_authority = TokenAuthority(
            load_signing_key(
                os.environ.get("DUO_WORKFLOW_SELF_SIGNED_JWT__SIGNING_KEY")
            )
        )
        token, expires_at = token_authority.encode(
            global_user_id,
            gitlab_realm,
            user_without_gated_claims(user),
            gitlab_instance_id,
            scopes,
            extra_claims=extra_claims,
        )

        # Get DWS capabilities for capability negotiation with Rails
        capabilities = get_dws_capabilities()

        return contract_pb2.GenerateTokenResponse(
            token=token, expiresAt=expires_at, server_capabilities=capabilities
        )

    @override
    @has_sufficient_usage_quota(event=UsageQuotaEvent.DAP_FLOW_ON_EXECUTE)
    @inject
    async def TrackSelfHostedExecuteWorkflow(
        self,
        request_iterator: AsyncIterable[contract_pb2.TrackSelfHostedClientEvent],
        context: grpc.ServicerContext,
        billing_service: BillingEventService = Provide[
            ContainerApplication.billing_event.service
        ],
    ) -> AsyncIterator[contract_pb2.TrackSelfHostedAction]:
        user: CloudConnectorUser = current_user_context_var.get()

        if not user.can(
            unit_primitive=GitLabUnitPrimitive.DUO_AGENT_PLATFORM,
            disallowed_issuers=[CloudConnectorConfig().service_name],
        ):
            await context.abort(
                grpc.StatusCode.PERMISSION_DENIED,
                "Unauthorized to track self-hosted workflow execution",
            )

        log.info("Starting self-hosted workflow execution tracking")

        # Some features (e.g. code_review/v1) are billed at most once per workflow
        # even though they make multiple LLM calls. Membership is keyed on the
        # feature name prefix (everything before the first "/") so different
        # versions of the same feature share the once-per-workflow budget.
        billed_once_features: set[str] = set()

        async for client_event in request_iterator:
            source = trackable_source_type(client_event.sourceType)

            log.info(
                "Received self-hosted client event",
                request_id=client_event.requestID,
                workflow_id=client_event.workflowID,
                source=source,
            )

            gl_context = GLReportingEventContext.from_workflow_definition(
                client_event.featureQualifiedName,
                is_ai_catalog_item=client_event.featureAiCatalogItem,
            )

            feature = client_event.featureQualifiedName
            feature_prefix = feature.split("/", 1)[0] if feature else ""
            is_bill_once_feature = feature_prefix in BILL_ONCE_PER_WORKFLOW_FEATURES
            skip_billing = (
                is_bill_once_feature and feature_prefix in billed_once_features
            )

            if skip_billing:
                log.info(
                    "Skipping billing event for once-per-workflow feature already billed",
                    request_id=client_event.requestID,
                    workflow_id=client_event.workflowID,
                    feature=feature,
                )
            else:
                try:
                    tracked = billing_service.track_billing(
                        user,
                        gl_context,
                        workflow_id=client_event.workflowID,
                        event=BillingEvent.DAP_FLOW_ON_COMPLETION,
                        execution_env=ExecutionEnvironment.DAP,
                        category=self.__class__.__name__,
                        unit_of_measure="request",
                        quantity=1,
                        llm_ops=SelfHostedLLMOperations.get_operations(),
                        source=source,
                    )

                    if is_bill_once_feature:
                        billed_once_features.add(feature_prefix)

                    if tracked:
                        log.info(
                            "Successfully sent billing event for self-hosted LLM auth",
                            request_id=client_event.requestID,
                            workflow_id=client_event.workflowID,
                        )
                except Exception as e:
                    log_exception(
                        e,
                        extra={
                            "context": "Error sending billing event for self-hosted LLM auth",
                            "request_id": client_event.requestID,
                            "workflow_id": client_event.workflowID,
                        },
                    )

            action = contract_pb2.TrackSelfHostedAction(
                requestID=client_event.requestID
            )

            log.info(
                "Sending self-hosted action",
                request_id=action.requestID,
            )

            yield action

    # pylint: enable=invalid-overridden-method
    # pylint: enable=too-many-statements


async def next_client_event(
    request_iterator: AsyncIterable[contract_pb2.ClientEvent],
) -> contract_pb2.ClientEvent | None:
    """Fetch a client event from gRPC stream.

    Return:
        contract_pb2.ClientEvent: A client event sent from the client via gRPC stream.
    """

    try:
        log.info("Waiting for next ClientEvent")
        event = await anext(aiter(request_iterator))
    except StopAsyncIteration:
        log.info("Client-side streaming has been closed.")
        return None

    return event


async def set_health_status(
    health_servicer: health.aio.HealthServicer,
    status: int,
) -> None:
    """Sets the health status as both global and service-specific."""
    await health_servicer.set("", status)
    await health_servicer.set(
        contract_pb2.DESCRIPTOR.services_by_name["DuoWorkflow"].full_name,
        status,
    )


async def serve(config: Config, port: int) -> None:
    """grpc.keepalive_time_ms: The period (in milliseconds) after which a keepalive ping is sent on the transport.

    grpc.keepalive_timeout_ms: The amount of time (in milliseconds) the sender of the keepalive     ping waits for an
    acknowledgement. If it does not receive an acknowledgement within     this time, it will close the connection.
    grpc.http2.min_ping_interval_without_data_ms: Minimum allowed time (in milliseconds)     between a server receiving
    successive ping frames without sending any data/header frame. grpc.keepalive_permit_without_calls: If set to 1 (0 :
    false; 1 : true), allows keepalive     pings to be sent even if there are no calls in flight. For more details,
    check:
    https://github.com/grpc/grpc/blob/master/doc/keepalive.md
    """
    # Has to run here rather than in `setup_error_tracking`: the asyncio
    # instrumentation patches the event loop, which is only running by now.
    setup_async_error_tracking()

    server_options = [
        ("grpc.keepalive_time_ms", 20 * 1000),
        ("grpc.http2.min_ping_interval_without_data_ms", 10 * 1000),
        ("grpc.keepalive_permit_without_calls", 1),
        ("grpc.so_reuseport", 0),
        (
            "grpc.max_receive_message_length",
            MAX_MESSAGE_SIZE,
        ),
        (
            "grpc.max_send_message_length",
            MAX_MESSAGE_SIZE,
        ),
        (
            "grpc.max_metadata_size",
            MAX_METADATA_SIZE,
        ),
    ]

    reflection_enabled = (
        os.environ.get("DUO_WORKFLOW_GRPC_REFLECTION_ENABLED", "false").lower()
        == "true"
    )
    server = grpc.aio.server(
        interceptors=[
            MetadataContextInterceptor(config),
            CorrelationIdInterceptor(),
            RequestMetadataLogInterceptor(),
            AuthenticationInterceptor(config, reflection_enabled=reflection_enabled),
            FeatureFlagInterceptor(
                disallowed_flags=config.feature_flags.disallowed_flags
            ),
            InternalEventsInterceptor(),
            ModelMetadataInterceptor(),
            MonitoringInterceptor(),
        ],
        options=server_options,
    )
    contract_pb2_grpc.add_DuoWorkflowServicer_to_server(DuoWorkflowService(), server)
    # A catalog not shipped in the image (storage env) is loaded and checked before the service reports SERVING,
    # and an invalid one stops startup. Off the event loop, because decoding and checking the catalog takes a while.
    await asyncio.to_thread(load_model_catalog)
    health_servicer = health.aio.HealthServicer()
    await set_health_status(health_servicer, health_pb2.HealthCheckResponse.SERVING)
    health_pb2_grpc.add_HealthServicer_to_server(health_servicer, server)

    duo_workflow_config = config.duo_workflow
    if duo_workflow_config.tls.enabled:
        cert_file = duo_workflow_config.tls.cert_file or ""
        key_file = duo_workflow_config.tls.key_file or ""
        with open(cert_file, "rb") as f:
            certificate_chain = f.read()
        with open(key_file, "rb") as f:
            private_key = f.read()
        server_credentials = grpc.ssl_server_credentials(
            [(private_key, certificate_chain)]
        )
        server.add_secure_port(f"[::]:{port}", server_credentials)
        log.info("TLS enabled: gRPC server will use secure port (gRPCS)")
    else:
        server.add_insecure_port(f"[::]:{port}")
    if reflection_enabled:
        service_names = (
            contract_pb2.DESCRIPTOR.services_by_name["DuoWorkflow"].full_name,
            health_pb2.DESCRIPTOR.services_by_name["Health"].full_name,
            reflection.SERVICE_NAME,
        )
        reflection.enable_server_reflection(service_names, server)
    log.info("Starting gRPC server on port %d", port)
    await server.start()
    log.info("Started server")

    # Set up graceful shutdown
    loop = asyncio.get_running_loop()
    setup_signal_handlers(server, loop, health_servicer)

    await server.wait_for_termination()
    log.info("Server shutdown complete")

    # litellm's exit hook only closes clients in its own cache, not the one
    # ContainerModels installs. Left open, it is collected at interpreter
    # teardown, where logging its "Unclosed client session" warning fails.
    # Best-effort: a failure here must not replace one shutdown traceback
    # with another.
    try:
        await litellm.module_level_aclient.close()
    except Exception:
        log.exception("Failed to close litellm module-level client")


def _running_workflow_tasks() -> list[asyncio.Task]:
    return [
        task
        for task in asyncio.all_tasks()
        if task.get_name().startswith(WORKFLOW_TASK_NAME_PREFIX) and not task.done()
    ]


def _stream_limit_seconds_for(flow_request: FlowRequest) -> float:
    """Seconds after which a workflow stream ends resumably; 0 disables the limit.

    Only registry flows in RESUMABLE_STREAM_FLOWS get the limit.
    """
    if (
        isinstance(flow_request, RegistryFlowRequest)
        and flow_request.config_id in RESUMABLE_STREAM_FLOWS
    ):
        return _configured_stream_limit_s()
    return 0.0


@functools.cache
def _configured_stream_limit_s() -> float:
    """DUO_WORKFLOW_STREAM_LIMIT_S, read once; unset, 0 or outside 60-3599 disables the limit."""
    limit = _float_env("DUO_WORKFLOW_STREAM_LIMIT_S", 0.0)
    if limit and not 60 <= limit < 3600:
        log.warning("Invalid DUO_WORKFLOW_STREAM_LIMIT_S, limit disabled", value=limit)
        return 0.0
    return limit


@functools.cache
def _boundary_token_expiry_enabled() -> bool:
    """DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED, read once: only "false" stops ending a run at token expiry."""
    return (
        os.environ.get("DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED", "true").lower()
        != "false"
    )


def _cancel_as_infra_stop(task: asyncio.Task, stop_reason: str) -> None:
    """Cancel a workflow task so its RPC returns UNAVAILABLE and the client resumes the session."""
    if task.done():
        return
    # The task's context shares the MonitoringContext object with its RPC handler, which reads the stop reason.
    monitoring_context = task.get_context().get(current_monitoring_context)
    if monitoring_context:
        monitoring_context.workflow_stop_reason = stop_reason
    task.cancel(AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST)


async def drain_workflow_tasks(timeout: float) -> None:
    """Cancel every in-flight workflow task so each RPC ends through the resumable infra-stop path.

    Each task is cancelled with `AIO_CANCEL_INFRA_STOP_WORKFLOW_REQUEST` after its MonitoringContext stop reason is
    set to `DWS_SERVER_SHUTDOWN_STOP_REASON`, which makes the handler return UNAVAILABLE. Waits at most `timeout`
    seconds for the tasks to finish and never raises: stragglers are logged as a warning and left to `server.stop`.

    Args:
        timeout: Seconds to wait for cancelled workflow tasks to finish.
    """
    tasks = _running_workflow_tasks()
    if not tasks:
        return

    log.info("Draining in-flight workflows before shutdown", workflow_count=len(tasks))
    for task in tasks:
        _cancel_as_infra_stop(task, DWS_SERVER_SHUTDOWN_STOP_REASON)

    _, pending = await asyncio.wait(tasks, timeout=timeout)
    if pending:
        log.warning(
            "Workflows still running after shutdown drain timeout",
            workflow_count=len(pending),
            workflow_tasks=[task.get_name() for task in pending],
        )


def _float_env(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        log.warning(f"Invalid {name}, using default", value=raw, default=default)
        return default


def setup_signal_handlers(
    server: grpc.aio.Server,
    loop: asyncio.AbstractEventLoop,
    health_servicer: health.aio.HealthServicer,
) -> None:
    """Set up signal handlers for graceful server shutdown."""

    grace_period_env = os.environ.get("DUO_WORKFLOW_SHUTDOWN_GRACE_PERIOD_S")
    grace_period = int(grace_period_env) if grace_period_env else None
    drain_timeout = _float_env(
        "DUO_WORKFLOW_SHUTDOWN_DRAIN_TIMEOUT_S", DEFAULT_SHUTDOWN_DRAIN_TIMEOUT_S
    )
    kill_deadline = _float_env(
        "DUO_WORKFLOW_SHUTDOWN_KILL_DEADLINE_S", DEFAULT_SHUTDOWN_KILL_DEADLINE_S
    )
    if drain_timeout + (grace_period or 0) >= kill_deadline:
        log.warning(
            "Shutdown drain plus gRPC grace period reaches the SIGKILL deadline; "
            "workflows still draining at that point will be killed mid-flight",
            drain_timeout_s=drain_timeout,
            grace_period_s=grace_period,
            kill_deadline_s=kill_deadline,
        )

    async def shutdown():
        await set_health_status(
            health_servicer, health_pb2.HealthCheckResponse.NOT_SERVING
        )
        await drain_workflow_tasks(drain_timeout)
        await server.stop(grace=grace_period)

    def handle_shutdown(sig):
        log.info(f"Received signal {sig}, initiating graceful shutdown")
        asyncio.create_task(shutdown())

    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, functools.partial(handle_shutdown, sig))


@inject
def validate_llm_access(
    prompt_registry: BasePromptRegistry = Provide[
        ContainerApplication.pkg_prompts.prompt_registry
    ],
):
    asyncio.get_event_loop().run_until_complete(
        prompt_registry.validate_default_models(GitLabUnitPrimitive.DUO_AGENT_PLATFORM)
    )


def setup_cloud_connector():
    cloud_connector_service_name = os.environ.get(
        "DUO_WORKFLOW_CLOUD_CONNECTOR_SERVICE_NAME", "gitlab-duo-workflow-service"
    )
    os.environ["CLOUD_CONNECTOR_SERVICE_NAME"] = cloud_connector_service_name


def map_workflow_definition(value: str) -> str:
    """For mapping workflow definitions from experimental to v1."""

    if value in _FLOW_VERSION_MAPPING:
        updated_flow_definition = value.replace("experimental", "v1")
        log.info(f"Updating mapping for {value} to {updated_flow_definition}")
        return updated_flow_definition

    return value


def choose_unit_primitive(workflow_definition: str) -> GitLabUnitPrimitive:
    if workflow_definition == "chat":
        return GitLabUnitPrimitive.DUO_CHAT

    return GitLabUnitPrimitive.DUO_AGENT_PLATFORM


def choose_legacy_unit_primitive(
    workflow_definition: str,
) -> Optional[GitLabUnitPrimitive]:
    if workflow_definition == "chat":
        return None

    return GitLabUnitPrimitive.DUO_WORKFLOW_EXECUTE_WORKFLOW


def setup_container(config: Config):
    container_application = ContainerApplication()
    wire_and_validate(container_application, packages=CONTAINER_APPLICATION_PACKAGES)
    container_application.config.from_dict(config.model_dump())


def run(config: Config):
    self_hosted_mode = config.custom_models.enabled

    if config.mock_usage_credits:
        from lib.usage_quota.mock_server import (  # pylint: disable=import-outside-toplevel
            start_mock_server,
        )

        start_mock_server(port=config.mock_usage_quota_server.port)

    setup_container(config)
    setup_litellm(config)
    setup_cloud_connector()
    setup_error_tracking()
    setup_monitoring()
    setup_logging()
    # After observability setup, so a duplicate feature or schema id is reported, not lost.
    register_served_flows()
    schema_index()
    setup_profiling()
    loop = asyncio.get_event_loop()
    # Before validate_llm_access() opens the first pooled connection, so every
    # I/O handle of this process goes through the wrapper; see asyncio_io_context.
    if config.duo_workflow.clean_io_handle_context:
        install_clean_io_handle_context(loop)
    if not self_hosted_mode:
        validate_llm_access()
        warn_if_restricted_flows_lack_instance_uids()
    port = int(os.environ.get("PORT", "50052"))
    loop.run_until_complete(serve(config, port))


def run_app():
    run(get_config())
