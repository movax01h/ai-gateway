import os
import re
import ssl
from typing import Annotated, Literal, Optional, Set, Tuple, TypedDict, Union
from urllib.parse import urlparse

import httpx
import litellm
from dotenv import find_dotenv
from pydantic import (
    BaseModel,
    Field,
    Json,
    RootModel,
    SecretStr,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

__all__ = [
    "ActorLimitMode",
    "Config",
    "ConfigActorLimits",
    "ConfigAuditEvent",
    "ConfigAuth",
    "ConfigBedrockGuardrail",
    "ConfigCachingProxy",
    "ConfigCodeSuggestions",
    "ConfigCustomModels",
    "ConfigCustomersDot",
    "ConfigDecision",
    "ConfigDuoChat",
    "ConfigDuoWorkflow",
    "ConfigFastApi",
    "ConfigFlowValidation",
    "ConfigGoogleCloudProfiler",
    "ConfigInstrumentator",
    "ConfigLogging",
    "ConfigMockUsageQuotaServer",
    "ConfigModelKeys",
    "ConfigModelLimits",
    "ConfigModelSelection",
    "ConfigMtls",
    "ConfigPrompts",
    "ConfigProxyEndpoints",
    "ConfigRequestBodyLimit",
    "ConfigSnowplow",
    "ConfigTLS",
    "ConfigVertexTextModel",
    "FeatureAllowlistMode",
    "ModelReleaseFeatureAttachment",
    "ModelReleasesPayload",
    "PaidCreditModelsGateMode",
    "get_config",
]

ENV_PREFIX = "AIGW"


class ConfigLogging(BaseModel):
    level: str = "INFO"
    format_json: bool = True
    to_file: Optional[str] = None
    enable_request_logging: bool = False
    enable_litellm_logging: bool = False


class ConfigSelfSignedJwt(BaseModel):
    signing_key: str = ""
    validation_key: str = ""


class ConfigTLS(BaseModel):
    """TLS configuration for enabling HTTPS / gRPCS."""

    enabled: bool = False
    cert_file: Optional[str] = None
    key_file: Optional[str] = None
    ssl_ciphers: str = "TLSv1"

    @model_validator(mode="after")
    def validate_when_enabled(self) -> "ConfigTLS":
        if not self.enabled:
            return self
        if not (self.cert_file and self.key_file):
            raise ValueError(
                "cert_file and key_file must both be set when TLS is enabled"
            )
        if not os.path.isfile(self.cert_file):
            raise ValueError(f"cert_file does not point to a file: {self.cert_file}")
        if not os.path.isfile(self.key_file):
            raise ValueError(f"key_file does not point to a file: {self.key_file}")
        return self


class ConfigMtls(BaseModel):
    """Client-certificate (mutual TLS) auth for upstream model endpoints.

    Applies to any endpoint LiteLLM reaches through the OpenAI/Azure SDK client
    (self-hosted OpenAI-compatible proxies, Azure OpenAI, custom models). LiteLLM
    exposes no per-request hook for a client certificate on that path, so the cert
    is installed process-wide via litellm.client_session / litellm.aclient_session
    in setup_litellm.

    `verify` / `ca_bundle` control server-certificate trust. Without `ca_bundle`,
    httpx trusts certifi plus whatever SSL_CERT_FILE or SSL_CERT_DIR name. Setting
    `ca_bundle` replaces that trust set outright: neither variable is consulted
    once it is set, so the bundle must carry every root the gateway needs. httpx
    never reads REQUESTS_CA_BUNDLE. LiteLLM's experimental
    EXPERIMENTAL_OPENAI_BASE_LLM_HTTP_HANDLER flag routes custom_openai past the
    sessions installed here, where none of this configuration applies.
    """

    enabled: bool = Field(
        default=False,
        description="Enable client-certificate (mTLS) auth for upstream model endpoints.",
    )
    cert_file: Optional[str] = Field(
        default=None,
        description="Path to the client certificate PEM (cert only, or combined cert+key).",
    )
    key_file: Optional[str] = Field(
        default=None,
        description="Path to the client private key, if not bundled into cert_file.",
    )
    key_password: Optional[SecretStr] = Field(
        default=None,
        description="Password for an encrypted client private key.",
    )
    verify: bool = Field(
        default=True,
        description="Verify the upstream server certificate.",
    )
    ca_bundle: Optional[str] = Field(
        default=None,
        description="CA bundle to verify the upstream server certificate (e.g. a corporate CA).",
    )

    @model_validator(mode="after")
    def validate_when_enabled(self) -> "ConfigMtls":
        if not self.enabled:
            return self
        if not self.cert_file:
            raise ValueError("cert_file must be set when mTLS is enabled")
        if not os.path.isfile(self.cert_file):
            raise ValueError(f"cert_file does not point to a file: {self.cert_file}")
        if self.key_file and not os.path.isfile(self.key_file):
            raise ValueError(f"key_file does not point to a file: {self.key_file}")
        if self.key_password and not self.key_file:
            raise ValueError("key_file must be set when key_password is provided")
        if self.ca_bundle and not os.path.isfile(self.ca_bundle):
            raise ValueError(f"ca_bundle does not point to a file: {self.ca_bundle}")
        return self


class ConfigFastApi(BaseModel):
    api_host: str = "0.0.0.0"
    api_port: int = 5000
    metrics_host: str = "0.0.0.0"
    metrics_port: int = 8082
    uvicorn_logger: dict = {"version": 1, "disable_existing_loggers": False}
    docs_url: Optional[str] = None
    openapi_url: Optional[str] = None
    redoc_url: Optional[str] = None
    reload: bool = False
    tls: ConfigTLS = Field(default_factory=ConfigTLS)


class ConfigAuth(BaseModel):
    bypass_external: bool = False
    bypass_external_with_header: bool = False
    bypass_jwt_signature: bool = False


class ConfigGoogleCloudProfiler(BaseModel):
    enabled: bool = False
    verbose: int = 2
    period_ms: int = 10


class ConfigInstrumentator(BaseModel):
    thread_monitoring_enabled: bool = False
    thread_monitoring_interval: int = 60


class ConfigInternalEvent(BaseModel):
    enabled: bool = False
    app_id: str = "gitlab_ai_gateway"
    namespace: str = "gl"
    endpoint: Optional[str] = None
    api_key: Optional[SecretStr] = None
    batch_size: Optional[int] = 1
    thread_count: Optional[int] = 1
    sidecar_enabled: bool = Field(
        default=False,
        description="Send unified events to the events sidecar.",
    )
    sidecar_url: str = Field(
        default="http://localhost:8130",
        description="Base URL of the events sidecar.",
    )


BillingValidationMode = Literal["log", "enforce"]


class ConfigBillingEvent(BaseModel):
    enabled: bool = False
    app_id: str = "gitlab_ai_gateway-billing"
    namespace: str = "gl"
    endpoint: Optional[str] = None
    api_key: Optional[SecretStr] = None
    batch_size: Optional[int] = 1
    thread_count: Optional[int] = 1
    validation_mode_http: BillingValidationMode = Field(
        default="log",
        description=(
            "How the HTTP routes handle billable requests that miss fields required by billing events. "
            "'log': log the missing fields only. 'enforce': reject the request (HTTP 422) "
            "before any LLM call when its feature is in the enforced features list, "
            "and log otherwise."
        ),
    )
    validation_mode_dws: BillingValidationMode = Field(
        default="log",
        description=(
            "The same check on the Duo Workflow Service ExecuteWorkflow RPC, with the same modes. "
            "'enforce' rejects the call with gRPC INVALID_ARGUMENT."
        ),
    )


class ConfigAuditEvent(BaseModel):
    enabled: bool = False
    buffer_size: int = 100
    flush_interval_seconds: float = 10.0
    max_retries: int = 3


# TODO: Migrate to InternalEvent
# See https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/698
class ConfigSnowplow(ConfigInternalEvent):
    enabled: bool = False
    endpoint: Optional[str] = None
    api_key: Optional[SecretStr] = None
    batch_size: Optional[int] = 1
    thread_count: Optional[int] = 1


# Header names that must never be repurposed to carry the user identity: they
# control transport or authentication on the upstream request, or are already
# set per call by the gateway itself and would be silently overwritten.
_RESERVED_USER_ID_HEADER_NAMES = frozenset(
    {
        "authorization",
        "proxy-authorization",
        "api-key",
        "x-api-key",
        "host",
        "accept",
        "accept-encoding",
        "content-length",
        "content-type",
        "transfer-encoding",
        "connection",
        "user-agent",
        "x-session-affinity",
        "anthropic-version",
        "anthropic-beta",
    }
)

# RFC 9110 token characters permitted in an HTTP field name.
_HTTP_FIELD_NAME_RE = re.compile(r"^[!#$%&'*+.^_`|~0-9A-Za-z-]+$")


class ConfigCustomModels(BaseModel):
    enabled: bool = False
    disable_streaming: bool = False
    extra_headers: dict[str, str] | None = None
    user_id_header: str | None = Field(
        default=None,
        description=(
            "Name of the header carrying the instance-local GitLab user ID on "
            "every upstream model request this gateway makes (OpenAI-compatible "
            "endpoints, Bedrock, Vertex). Unset disables the feature. Cleared "
            "and never validated unless `enabled` is true, so it only ever "
            "applies to a self-hosted AIGW."
        ),
    )

    @field_validator("user_id_header", mode="before")
    @classmethod
    def _normalize_user_id_header(cls, value: object) -> str | None:
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError("user_id_header must be a string")

        name = value.strip()
        return name or None

    @model_validator(mode="after")
    def _user_id_header_requires_custom_models(self) -> "ConfigCustomModels":
        if not self.enabled:
            # Custom models are off, so this header is never sent. Clear it
            # rather than validate it, so a stale/invalid value left over from
            # a previous configuration does not block startup.
            self.user_id_header = None
            return self

        if self.user_id_header is None:
            return self

        if not _HTTP_FIELD_NAME_RE.match(self.user_id_header):
            raise ValueError(
                f"user_id_header '{self.user_id_header}' is not a valid HTTP header field name"
            )

        if self.user_id_header.lower() in _RESERVED_USER_ID_HEADER_NAMES:
            raise ValueError(
                f"user_id_header '{self.user_id_header}' is reserved and cannot carry the user ID"
            )

        return self


class ConfigDuoChat(BaseModel):
    max_tokens: Optional[int] = None
    model_request_timeout: float = Field(
        default=300.0,
        gt=0,
        description=(
            "Default timeout in seconds for a single chat model request on the "
            "AI Gateway -> model leg. Applies to the litellm, anthropic, openai "
            "and google_genai chat model classes; a per-prompt `params: timeout:` "
            "or a per-model `prompt_params.timeout` takes priority over this "
            "value. Increase this for long-running agentic prompts against "
            "slower self-hosted models. "
            "Set via AIGW_DUO_CHAT__MODEL_REQUEST_TIMEOUT."
        ),
    )


class ConfigDecision(BaseModel):
    """OpenAI Decisions classification calls.

    A decision is a fast classification that callers fall back from, so it must fail quickly rather than retry or wait
    out a slow request.
    """

    request_timeout: float = Field(
        default=10.0,
        gt=0,
        description=(
            "Timeout in seconds for a single OpenAI Decisions request on the "
            "AI Gateway -> model leg. Decision calls classify and are meant to "
            "fail fast so callers can fall back, so this is far shorter than "
            "the chat model request timeout. "
            "Set via AIGW_DECISION__REQUEST_TIMEOUT."
        ),
    )
    max_retries: int = Field(
        default=0,
        ge=0,
        description=(
            "Retries the OpenAI client attempts for a failed Decisions request. "
            "Defaults to 0 so a classification fails fast and the caller can "
            "fall back instead of waiting on retries. "
            "Set via AIGW_DECISION__MAX_RETRIES."
        ),
    )


class ConfigAbuseDetection(BaseModel):
    enabled: bool = False
    sampling_rate: float = 0.1  # 1/10 of requests are sampled


class ConfigCustomersDot(BaseModel):
    api_user: Optional[str] = None
    api_token: Optional[str] = None


class ConfigAgenticMock(BaseModel):
    auto_tool_approval: Optional[bool] = False
    use_last_human_message: Optional[bool] = True


class ConfigMockUsageQuotaServer(BaseModel):
    """Configuration for the mock CustomersDot usage quota server.

    When ``AIGW_MOCK_USAGE_CREDITS=true`` the server is started automatically alongside AIGW and DWS
    """

    url: str = Field(
        default="http://localhost:4567",
        description=(
            "URL where the mock CustomersDot usage quota server listens. "
            "Used only when AIGW_MOCK_USAGE_CREDITS=true."
        ),
    )

    @property
    def port(self) -> int:
        """Port parsed from the configured ``url``.

        Falls back to the URL scheme's default port (80 for http, 443 for https) when the URL has no explicit port.
        """
        parsed = urlparse(self.url)
        if parsed.port is not None:
            return parsed.port
        return 443 if parsed.scheme == "https" else 80


class ConfigModelKeys(BaseModel):
    mistral_api_key: Optional[str] = None
    fireworks_provider_api_key: Optional[str] = None


def _build_location(default: str = "us-central1") -> str:
    """Reads the GCP region from the environment.

    Returns the default argument when not configured.
    """
    # pylint: disable=direct-environment-variable-reference
    return os.getenv("RUNWAY_REGION", default)
    # pylint: enable=direct-environment-variable-reference


def _build_endpoint() -> str:
    """Returns the default endpoint for Vertex AI.

    This code assumes that the Runway region (i.e. Cloud Run region) is the same as the Vertex AI region. To support
    other Cloud Run regions, this code will need to be updated to map to a nearby Vertex AI region instead.
    """
    return f"{_build_location()}-aiplatform.googleapis.com"


def _build_vertexai_location() -> Optional[str]:
    """Reads the self-hosted Vertex AI location override from the environment.

    Returns None when not configured.
    """
    # pylint: disable=direct-environment-variable-reference
    return os.getenv("VERTEXAI_LOCATION") or None
    # pylint: enable=direct-environment-variable-reference


class ConfigGoogleCloudPlatform(BaseModel):
    project: str = ""
    service_account_json_key: str = ""
    location: str = Field(default_factory=_build_location)


class ConfigVertexTextModel(ConfigGoogleCloudPlatform):
    endpoint: str = Field(default_factory=_build_endpoint)


class ConfigVertexSearch(ConfigGoogleCloudPlatform):
    fallback_datastore_version: str = ""


class ConfigAmazonQ(BaseModel):
    region: str = ""
    endpoint_url: str = ""


class ConfigBindToolsCache(BaseModel):
    enabled: bool = False
    max_size: int = 128


class ConfigBedrockGuardrail(BaseModel):
    """Bedrock guardrail configuration.

    See https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_GuardrailConfiguration.html
    """

    guardrailIdentifier: Annotated[
        str,
        Field(
            min_length=1,
            max_length=2048,
            pattern=r"^([a-z0-9]+|arn:aws(-[^:]+)?:bedrock:[a-z0-9-]{1,20}:[0-9]{12}:guardrail/[a-z0-9]+)$",
            description="The guardrail identifier (short ID or full ARN).",
        ),
    ]
    guardrailVersion: Optional[
        Annotated[
            str,
            Field(
                pattern=r"^(([1-9][0-9]{0,7})|(DRAFT))$",
                description="The guardrail version ('DRAFT' or a numeric string).",
            ),
        ]
    ] = None
    trace: Literal["enabled", "disabled"] = Field(
        default="disabled",
        description="Whether to enable guardrail trace in Bedrock responses.",
    )


class ModelReleaseFeatureAttachment(BaseModel):
    selectable_models: list[str] = Field(
        default_factory=list,
        description="Gitlab_identifier values to add to selectable_models for this feature_setting.",
    )
    beta_models: list[str] = Field(
        default_factory=list,
        description="Gitlab_identifier values to add to beta_models for this feature_setting.",
    )
    default_models: list[str] = Field(
        default_factory=list,
        description="Gitlab_identifier values to replace default_models for this feature_setting.",
    )


class ModelReleasesPayload(BaseModel):
    models: list[dict] = Field(
        default_factory=list,
        description="Env-injected LLMDefinition dicts, keyed by their own gitlab_identifier field.",
    )
    feature_attachments: dict[str, ModelReleaseFeatureAttachment] = Field(
        default_factory=dict,
        description="Feature_setting name to the env-injected model lists attached to it.",
    )


FeatureAllowlistMode = Literal["off", "log", "fallback", "enforce"]
ActorLimitMode = Literal["off", "log", "enforce"]

PaidCreditModelsGateMode = Literal["off", "log", "enforce"]

CatalogStorage = Literal["file", "repo", "env"]

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


class ConfigModelCatalog(BaseModel):
    """Where the model catalog (models, feature model lists and restrictions) is read from."""

    storage: CatalogStorage = Field(
        default="file",
        description=(
            "'file': the models.yml, unit_primitives.yml and model_restrictions.yml shipped in the "
            "image. 'repo': a single catalog file in a GitLab repository, read through the GitLab API "
            "(GitLab.com only). 'env': a single-file catalog in content, set at deploy time (GitLab.com only)."
        ),
    )
    content: Optional[SecretStr] = Field(
        default=None,
        description=(
            "The catalog for storage 'env': the value `python -m ai_gateway.catalog encode` prints (compact "
            "JSON, gzip, then base64), or a single-file catalog as plain JSON or YAML. Required when storage "
            "is 'env'."
        ),
    )
    feature_flag_rollout: bool = Field(
        default=False,
        description=(
            "Serve the catalog from storage only to requests with the ai_model_catalog feature flag; every "
            "other request, and any use outside a request, gets the catalog files shipped in the image. For "
            "rolling out a new storage on GitLab.com. Has no effect when storage is 'file'."
        ),
    )
    repo_gitlab_url: str = Field(
        default="https://gitlab.com",
        description=(
            "GitLab instance that hosts the catalog repository. Must use https://, except for a "
            "loopback host (localhost, 127.0.0.1, ::1) in local development."
        ),
    )
    repo_project: str = Field(
        default="",
        description="Full path or ID of the catalog repository. Required when storage is 'repo'.",
    )
    repo_ref: str = Field(
        default="",
        description=(
            "Tag, branch or commit to read the catalog at. Empty (default): the tag of the latest release, "
            "which is the active catalog."
        ),
    )
    repo_path: str = Field(
        default="catalog.yml",
        description="Path of the catalog file in the repository.",
    )
    repo_token: Optional[SecretStr] = Field(
        default=None,
        description="Read-only project access token for the catalog repository. Required when storage is 'repo'.",
    )
    repo_timeout: float = Field(
        default=10.0,
        gt=0,
        description="Timeout in seconds for one read of the catalog repository.",
    )

    @field_validator("repo_gitlab_url")
    @classmethod
    def _repo_gitlab_url_is_https(cls, value: str) -> str:
        # The catalog token is sent to this host, so never send it in plain text.
        parsed = urlparse(value)
        if not parsed.hostname:
            raise ValueError("repo_gitlab_url must be an absolute URL with a host")
        if parsed.scheme == "https":
            return value
        if parsed.scheme == "http" and parsed.hostname in _LOOPBACK_HOSTS:
            return value
        raise ValueError(
            "repo_gitlab_url must use https:// (http:// is allowed only for localhost, "
            "127.0.0.1 and ::1)"
        )

    @model_validator(mode="after")
    def _repo_settings_present(self) -> "ConfigModelCatalog":
        if self.storage == "repo":
            missing = [
                name
                for name, value in (
                    ("repo_project", self.repo_project),
                    ("repo_token", self.repo_token),
                )
                if not value
            ]
            if missing:
                raise ValueError(
                    f"model catalog storage 'repo' needs {', '.join(missing)}"
                )
        if self.storage == "env" and not self.content:
            raise ValueError("model catalog storage 'env' needs content")
        return self


class ConfigModelSelection(BaseModel):
    default_models: dict[str, list[str]] = Field(
        default_factory=dict,
        description=(
            "JSON object mapping feature_setting names to a list of model identifiers. "
            "Overrides the default_models from unit_primitives.yml for matching keys. "
            'Example: \'{"duo_chat": ["claude_sonnet_4_5_20250929_vertex"]}\''
        ),
    )
    models_for_tags: dict[str, dict[str, str]] = Field(
        default_factory=dict,
        description=(
            "JSON object mapping feature_setting names (or '*' for all features) to a "
            "tag -> model identifier map. Replaces models_for_tags from "
            "unit_primitives.yml for matching keys; an empty map clears a "
            "feature's tag routing so every tag falls back to default_models. The "
            "wildcard '*' applies to all features unless a feature-specific "
            "key is also present. "
            "Examples: '{\"duo_developer\": {}}' clears duo_developer, "
            "'{\"*\": {}}' clears all tag routing."
        ),
    )
    model_params: dict[str, dict] = Field(
        default_factory=dict,
        description=(
            "JSON object whose keys are gitlab_identifier values from models.yml, "
            "and whose values are param dicts to be merged into the corresponding model's params. "
            'Example: \'{"claude_sonnet_4_20250514_bedrock": '
            '{"model_id": "arn:aws:bedrock:us-east-2:681816819199:application-inference-profile/oitsuvtb0pij"}}\''
        ),
    )
    prompt_params: dict[str, dict] = Field(
        default_factory=dict,
        description=(
            "JSON object whose keys are gitlab_identifier values from models.yml, "
            "and whose values are prompt_param dicts to be merged into the corresponding "
            "model's prompt_params. Use this for params that must be passed at model "
            "invocation rather than initialization. "
            'Example: \'{"claude_sonnet_4_5_20250929_vertex": {"vertex_location": "us-east5"}}\''
        ),
    )
    identifier_aliases: dict[str, str] = Field(
        default_factory=lambda: {
            "claude_sonnet_4_5_20250929": "claude_sonnet_4_5_20250929_bedrock",
            "claude_sonnet_4_5_20250929_vertex": "claude_sonnet_4_5_20250929_bedrock",
        },
        description=(
            "JSON object mapping a pinned gitlab_identifier to the identifier that serves it "
            "for code completions and code generations. The target must be selectable for both features. "
            'Example: \'{"claude_sonnet_4_5_20250929": "claude_sonnet_4_5_20250929_bedrock"}\''
        ),
    )
    model_releases: Optional[SecretStr] = Field(
        default=None,
        description=(
            "JSON payload for pre-launch model injection via Vault-backed env var. "
            'Format: {"models": [{...LLMDefinition fields...}], '
            '"feature_attachments": {"<feature_setting>": {"selectable_models": [...], '
            '"beta_models": [...], "default_models": [...]}}}. '
            "Env-defined models take precedence over models.yml entries with the same "
            "gitlab_identifier when the ai_model_release feature flag is enabled."
        ),
    )
    feature_allowlist_mode_http: FeatureAllowlistMode = Field(
        default="fallback",
        description=(
            "How the HTTP routes check client-supplied model metadata that names a "
            "GitLab-managed model against the feature's allowlist (default, selectable, beta, "
            "dev and tag models). 'off': no check. 'log': log mismatches only. 'fallback': "
            "serve the feature's default model instead. 'enforce': reject a model that is not "
            "allowed (HTTP 403)."
        ),
    )
    feature_allowlist_mode_dws: FeatureAllowlistMode = Field(
        default="fallback",
        description=(
            "The same check on the Duo Workflow Service, with the same modes. 'enforce' "
            "rejects the call with gRPC PERMISSION_DENIED."
        ),
    )
    paid_credit_models_gate_mode: PaidCreditModelsGateMode = Field(
        default="log",
        description=(
            "How models marked requires_paid_credits in models.yml are checked for a "
            "token whose signed gitlab_paid_credit_models_allowed claim is false (a "
            "self-managed trial without purchased credits). A token without the claim is "
            "not checked. 'off': no check. 'log': log the model that would be denied. "
            "'enforce': reject it (HTTP 403, gRPC PERMISSION_DENIED)."
        ),
    )
    catalog: ConfigModelCatalog = Field(
        default_factory=ConfigModelCatalog,
        description="Where the model catalog is read from.",
    )


class ConfigActorLimits(BaseModel):
    """Per-actor limits on in-flight requests for one route group, counted per gateway process."""

    actor_limit_mode: ActorLimitMode = Field(
        default="off",
        description=(
            "How the per-actor limits on in-flight requests are applied on each gateway "
            "process. Every request counts against its user; a request from a self-managed "
            "instance also counts against that instance, and a GitLab.com request against "
            "its root namespace. 'off': no check. 'log': log and count the requests that "
            "would be rejected, then serve them. 'enforce': answer HTTP 429 when any of "
            "those counters is at its limit. A request without a user id counts only "
            "against its instance or namespace."
        ),
    )
    user_limit: int = Field(
        default=5,
        ge=1,
        description="Maximum in-flight requests per user on one gateway process.",
    )
    instance_limit: int = Field(
        default=20,
        ge=1,
        description=(
            "Maximum in-flight requests per self-managed instance on one gateway process; "
            "the token's duo_seat_count times instance_limit_per_seat applies instead when "
            "it is larger."
        ),
    )
    instance_limit_per_seat: float = Field(
        default=0.05,
        ge=0,
        allow_inf_nan=False,
        description=(
            "In-flight requests granted per Duo seat of a self-managed instance when that "
            "exceeds instance_limit."
        ),
    )
    namespace_limit: int = Field(
        default=20,
        ge=1,
        description=(
            "Maximum in-flight requests per GitLab.com root namespace on one gateway process."
        ),
    )


class ConfigCodeSuggestions(ConfigActorLimits):
    """Limits on the code suggestion routes (/v2/completions, /v2/code/, /v3/code/, /v4/code/)."""


class ConfigPrompts(ConfigActorLimits):
    """Limits on the prompt routes: /v1/prompts/ and /v2/prompts/."""


class ConfigRequestBodyLimit(BaseModel):
    """A size limit on request bodies for the HTTP routes, except the proxy routes (/v1/proxy/)."""

    max_bytes: int = Field(
        default=0,
        ge=0,
        description=(
            "Answer HTTP 413 for a request body larger than this many bytes, before the gateway "
            "buffers it. It applies to every HTTP route except /v1/proxy/, where legitimate "
            "bodies are larger. The code suggestion routes keep their own 600 KB limit. "
            "0 (the default) turns the limit off. GitLab.com sets it; self-hosted gateways "
            "do not need it."
        ),
    )


class ConfigFeatureFlags(BaseModel):
    disallowed_flags: dict[str, Set[str]] = {}
    excl_post_process: list[str] = []
    fireworks_score_threshold: dict[str, float] = {}
    cancel_on_client_disconnect: bool = True


class ConfigProxyEndpoints(ConfigActorLimits):
    """Configuration for the proxy endpoints (/v1/proxy/): the per-realm allowlist and the actor limits.

    The per-actor limits on in-flight requests are inherited from ``ConfigActorLimits`` and are off by
    default, so a gateway only rejects proxy requests when the operator sets
    ``AIGW_PROXY_ENDPOINTS__ACTOR_LIMIT_MODE``.

    Proxy endpoints are allowed per realm (allowlist model).

    Each realm is controlled by a single environment variable accepting a
    comma-separated list of IDs:

    - Absent or empty string → all instances/namespaces are allowed (no restriction).
    - ``"id1,id2"`` → only those instance UIDs (self-managed) or root namespace IDs (SaaS) are allowed.

    Environment variables::

        # Allow only specific self-managed instance UIDs
        AIGW_PROXY_ENDPOINTS__SELF_MANAGED_ENABLED="uid-a,uid-b"

        # Allow only specific SaaS root namespace IDs
        AIGW_PROXY_ENDPOINTS__SAAS_ENABLED="12345,67890"

        # Limit the in-flight requests per actor on the proxy routes
        AIGW_PROXY_ENDPOINTS__ACTOR_LIMIT_MODE="log"
    """

    self_managed_enabled: str = Field(
        default="",
        description=(
            "Controls which self-managed instances have proxy endpoints enabled. "
            "Comma-separated instance UIDs allow only those instances; "
            "empty string (default) allows all."
        ),
    )
    saas_enabled: str = Field(
        default="",
        description=(
            "Controls which SaaS namespaces have proxy endpoints enabled. "
            "Comma-separated root namespace IDs allow only those namespaces; "
            "empty string (default) allows all."
        ),
    )

    def self_managed_enabled_ids(self) -> list[str]:
        """Return the parsed allowlist of self-managed instance UIDs.

        Returns an empty list when the value is absent or empty (meaning all allowed).
        """
        return [v.strip() for v in self.self_managed_enabled.split(",") if v.strip()]

    def saas_enabled_ids(self) -> list[str]:
        """Return the parsed allowlist of SaaS root namespace IDs.

        Returns an empty list when the value is absent or empty (meaning all allowed).
        """
        return [v.strip() for v in self.saas_enabled.split(",") if v.strip()]


class ModelLimits(TypedDict, total=False):
    concurrency: int
    input_tokens: int
    output_tokens: int
    total_tokens: int


class ConfigModelLimits(RootModel):
    root: dict[str, dict[str, ModelLimits]] = {}

    def for_model(self, engine: str, name: str) -> Optional[ModelLimits]:
        return self.root.get(engine, {}).get(name, None)


class ConfigCachingProxy(BaseSettings):
    """Configuration for the caching proxy used during load testing."""

    model_config = SettingsConfigDict(
        env_prefix="DUO_WORKFLOW_CACHING_PROXY_",
    )

    url: str = Field(
        default="http://localhost:8888",
        description="URL of the caching proxy server",
    )


class ConfigFlowValidation(BaseModel):
    """Input caps for the ``ValidateFlowConfig`` gRPC method.

    Validating a flow config is CPU-bound: it parses the config with Pydantic, scans the prompts, and dry-run compiles
    the graph. The cost grows with the number of components, so an unbounded request can occupy an instance for
    seconds. Requests above either cap are rejected before that work starts.

    ``max_bytes`` applies to the serialized ``flow_config`` Struct and is checked before decoding. ``max_components``
    applies to the ``components`` list and is checked before parsing. GitLab already limits flow YAML to 40 KiB, but
    its request can carry the raw YAML alongside the parsed config, so a flow at that limit arrives as roughly 80 KiB.
    The byte default stays above that so this service never rejects a config GitLab accepted.
    """

    max_bytes: int = Field(
        default=160 * 1024,
        gt=0,
        description="Maximum serialized size of the flow_config Struct, in bytes",
    )
    max_components: int = Field(
        default=100,
        gt=0,
        description="Maximum number of entries allowed in the flow config components list",
    )


class ConfigDuoWorkflow(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="DUO_WORKFLOW_",
        env_nested_delimiter="__",
    )

    use_caching_proxy: bool = Field(
        default=False,
        description="Enable routing requests through caching proxy for load testing",
    )
    caching_proxy: ConfigCachingProxy = Field(default_factory=ConfigCachingProxy)
    tls: ConfigTLS = Field(default_factory=ConfigTLS)
    clean_io_handle_context: bool = Field(
        default=True,
        description=(
            "Create asyncio I/O handles outside the request context so that pooled "
            "connections do not keep finished workflows in memory"
        ),
    )
    flow_validation: ConfigFlowValidation = Field(default_factory=ConfigFlowValidation)

    def caching_proxy_url(self) -> str | None:
        if self.use_caching_proxy:
            return self.caching_proxy.url
        return None


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_prefix=f"{ENV_PREFIX}_",
        protected_namespaces=(),
        env_file=find_dotenv(),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: str = "production"
    gitlab_url: str = "https://gitlab.com"
    gitlab_api_url: str = "https://gitlab.com/api/v4/"
    customer_portal_url: str = "https://customers.gitlab.com"
    glgo_base_url: str = "http://auth.token.gitlab.com"
    fireworks_api_base_url: str = "https://api.fireworks.ai/inference/v1"
    cloud_connector_service_name: str = "gitlab-ai-gateway"
    mock_model_responses: bool = False
    mock_usage_credits: bool = Field(
        default=False,
        description=(
            "When true, starts an in-process mock CustomersDot usage quota server "
            "so local development does not require a real CustomersDot. "
            "Intended for development only — never enable in production."
        ),
    )
    use_agentic_mock: bool = False
    anthropic_facilitator_key: Optional[SecretStr] = Field(
        default=None,
        # Read unprefixed so it matches the Runway/Vault secret name directly. AI Gateway and
        # Duo Workflow Service each hold their own value under this name.
        validation_alias="ANTHROPIC_FACILITATOR_KEY",
        description=(
            "Sent as the `anthropic-facilitator-key` header on requests to the "
            "Anthropic API. The header is omitted when this is unset."
        ),
    )
    bedrock_guardrail_config: Optional[Json[ConfigBedrockGuardrail]] = Field(
        default=None,
        description=(
            "Bedrock guardrail configuration as a JSON string. "
            "Set via AIGW_BEDROCK_GUARDRAIL_CONFIG. "
            'Example: \'{"guardrailIdentifier": "abc123", "guardrailVersion": "1", "trace": "disabled"}\''
        ),
    )

    logging: Annotated[ConfigLogging, Field(default_factory=ConfigLogging)]
    self_signed_jwt: Annotated[
        ConfigSelfSignedJwt, Field(default_factory=ConfigSelfSignedJwt)
    ]
    fastapi: Annotated[ConfigFastApi, Field(default_factory=ConfigFastApi)]
    auth: Annotated[ConfigAuth, Field(default_factory=ConfigAuth)]
    google_cloud_profiler: Annotated[
        ConfigGoogleCloudProfiler, Field(default_factory=ConfigGoogleCloudProfiler)
    ]
    instrumentator: Annotated[
        ConfigInstrumentator, Field(default_factory=ConfigInstrumentator)
    ]
    snowplow: Annotated[ConfigSnowplow, Field(default_factory=ConfigSnowplow)]
    internal_event: Annotated[
        ConfigInternalEvent, Field(default_factory=ConfigInternalEvent)
    ]
    billing_event: Annotated[
        ConfigBillingEvent, Field(default_factory=ConfigBillingEvent)
    ]
    audit_event: Annotated[ConfigAuditEvent, Field(default_factory=ConfigAuditEvent)]
    google_cloud_platform: Annotated[
        ConfigGoogleCloudPlatform, Field(default_factory=ConfigGoogleCloudPlatform)
    ]
    vertexai_location: Annotated[
        Optional[str],
        Field(
            default_factory=_build_vertexai_location,
            description=(
                "Self-hosted override for the Vertex AI location, read from the "
                "VERTEXAI_LOCATION environment variable. Sets the litellm default "
                "location and takes precedence over the runway-region mapping "
                "for completions. None when not configured."
            ),
        ),
    ]
    amazon_q: Annotated[ConfigAmazonQ, Field(default_factory=ConfigAmazonQ)]
    custom_models: Annotated[
        ConfigCustomModels, Field(default_factory=ConfigCustomModels)
    ]
    mtls: Annotated[ConfigMtls, Field(default_factory=ConfigMtls)]
    duo_chat: Annotated[ConfigDuoChat, Field(default_factory=ConfigDuoChat)]
    decision: Annotated[ConfigDecision, Field(default_factory=ConfigDecision)]
    model_keys: Annotated[ConfigModelKeys, Field(default_factory=ConfigModelKeys)]
    vertex_text_model: Annotated[
        ConfigVertexTextModel, Field(default_factory=ConfigVertexTextModel)
    ]
    vertex_search: Annotated[
        ConfigVertexSearch, Field(default_factory=ConfigVertexSearch)
    ]
    model_engine_limits: Annotated[
        ConfigModelLimits, Field(default_factory=ConfigModelLimits)
    ]
    model_selection: Annotated[
        ConfigModelSelection, Field(default_factory=ConfigModelSelection)
    ]
    code_suggestions: Annotated[
        ConfigCodeSuggestions, Field(default_factory=ConfigCodeSuggestions)
    ]
    prompts: Annotated[ConfigPrompts, Field(default_factory=ConfigPrompts)]
    request_body_limit: Annotated[
        ConfigRequestBodyLimit, Field(default_factory=ConfigRequestBodyLimit)
    ]
    bind_tools_cache: Annotated[
        ConfigBindToolsCache, Field(default_factory=ConfigBindToolsCache)
    ]
    feature_flags: Annotated[
        ConfigFeatureFlags, Field(default_factory=ConfigFeatureFlags)
    ]
    customersdot: Annotated[
        ConfigCustomersDot, Field(default_factory=ConfigCustomersDot)
    ]
    agentic_mock: Annotated[ConfigAgenticMock, Field(default_factory=ConfigAgenticMock)]
    duo_workflow: Annotated[ConfigDuoWorkflow, Field(default_factory=ConfigDuoWorkflow)]
    mock_usage_quota_server: Annotated[
        ConfigMockUsageQuotaServer, Field(default_factory=ConfigMockUsageQuotaServer)
    ]
    proxy_endpoints: Annotated[
        ConfigProxyEndpoints, Field(default_factory=ConfigProxyEndpoints)
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self._apply_global_configs(
            parent=self.google_cloud_platform,
            children=[self.vertex_text_model, self.vertex_search],
        )

        # pylint: disable=direct-environment-variable-reference
        os.environ["CLOUD_CONNECTOR_SERVICE_NAME"] = self.cloud_connector_service_name
        # pylint: enable=direct-environment-variable-reference

    def validate_required(self) -> None:
        """Fail at startup when a required setting is missing.

        Run from `run_app`, not `__init__`, so building a `Config` in tests stays cheap.
        """
        if self.auth.bypass_external:
            return

        # Self-hosted gateways validate tokens through their GitLab's OIDC
        # provider and may never have needed a signing key.
        if self.custom_models.enabled:
            return

        # The validation key only holds the outgoing key during a rotation.
        if not self.self_signed_jwt.signing_key:
            raise ValueError(
                "AIGW_SELF_SIGNED_JWT__SIGNING_KEY must be set unless "
                "AIGW_AUTH__BYPASS_EXTERNAL or AIGW_CUSTOM_MODELS__ENABLED is true"
            )

    def _apply_global_configs(self, parent: BaseModel, children: list[BaseModel]):
        """Set a parent config to child configs if the field value is not specified."""
        for field in parent.model_fields_set:
            parent_value = getattr(parent, field)

            if not parent_value:
                continue

            for child in children:
                if field in child.model_fields_set:
                    continue

                setattr(child, field, parent_value)


_config = Config()


def get_config() -> Config:
    return _config


def setup_litellm(config: Config):
    litellm.vertex_project = config.google_cloud_platform.project
    # GitLab's AIGW deployment uses "global", but self-hosted Duo customers may use
    # a different location for vertex. Since the initialization path for vertex via litellm is
    # this method, we need to consider both cases.
    # Presence of VERTEXAI_LOCATION will take precedence (and hence work for self-hosted customers)
    # while "global" works for GitLab's AIGW deployments.
    litellm.vertex_location = config.vertexai_location or "global"

    _setup_litellm_mtls(config.mtls)


def _setup_litellm_mtls(mtls: ConfigMtls) -> None:
    """Install a client certificate for mutual TLS with upstream model endpoints.

    litellm.client_session / litellm.aclient_session is the only hook LiteLLM
    consults when building the OpenAI/Azure SDK client, which is the path used for
    self-hosted OpenAI-compatible and Azure endpoints. Setting them process-wide is
    harmless for other endpoints: a client certificate is only sent when the server
    requests one during the TLS handshake.
    """
    if not mtls.enabled:
        return

    # cert_file presence is guaranteed by ConfigMtls.validate_when_enabled.
    assert mtls.cert_file is not None

    # httpx `cert`: single PEM, (cert, key), or (cert, key, password).
    # key_password without key_file is rejected by ConfigMtls.validate_when_enabled.
    cert: Union[str, Tuple[str, str], Tuple[str, str, str]]
    if mtls.key_file and mtls.key_password:
        cert = (mtls.cert_file, mtls.key_file, mtls.key_password.get_secret_value())
    elif mtls.key_file:
        cert = (mtls.cert_file, mtls.key_file)
    else:
        cert = mtls.cert_file

    # Installed once at startup and reused for the process lifetime; cleaned up on
    # process exit. setup_litellm is not re-invoked at runtime, so any previous
    # sessions are intentionally not closed here — they may still be serving
    # in-flight requests, and AsyncClient.aclose() cannot be awaited from here.
    litellm.client_session = httpx.Client(cert=cert, verify=_mtls_verify(mtls))
    litellm.aclient_session = httpx.AsyncClient(cert=cert, verify=_mtls_verify(mtls))


def _mtls_verify(mtls: ConfigMtls) -> Union[bool, ssl.SSLContext]:
    """Build the httpx `verify` argument: disabled > CA bundle > certifi default.

    A CA bundle is handed to httpx as an ssl.SSLContext, never as a path: given a
    string `verify`, httpx 0.28 returns the context it builds before reaching the
    branch that loads the client certificate (httpx/_config.py:52-54 vs :58-67),
    so the certificate is silently dropped and the handshake completes as
    server-only TLS. Built once per client because httpx and httpcore mutate the
    context they are given.
    """
    if not mtls.verify:
        return False
    if mtls.ca_bundle:
        return ssl.create_default_context(cafile=mtls.ca_bundle)
    return True
