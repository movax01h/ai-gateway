import asyncio
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import (
    Any,
    AsyncIterator,
    Awaitable,
    Callable,
    List,
    Mapping,
    MutableMapping,
    NamedTuple,
    NoReturn,
    Optional,
    cast,
    override,
)

import httpx
import httpx2
import structlog
from anthropic import APIConnectionError as AnthropicAPIConnectionError
from anthropic import APIStatusError as AnthropicAPIStatusError
from anthropic import APITimeoutError as AnthropicAPITimeoutError
from anthropic import InternalServerError as AnthropicInternalServerError
from anthropic._exceptions import OverloadedError as AnthropicOverloadedError
from gitlab_cloud_connector import (
    CloudConnectorUser,
    GitLabUnitPrimitive,
    WrongUnitPrimitives,
)
from jinja2 import (
    BaseLoader,
    ChoiceLoader,
    Environment,
    PackageLoader,
    meta,
    nodes,
    pass_environment,
)
from jinja2.compiler import CodeGenerator
from jinja2.compiler import Frame as JinjaFrame
from jinja2.exceptions import SecurityError, TemplateNotFound
from jinja2.filters import FILTERS as _JINJA_DEFAULT_FILTERS
from jinja2.filters import do_indent as _jinja_do_indent
from jinja2.filters import do_last as _jinja_do_last
from jinja2.filters import do_mark_safe as _jinja_do_mark_safe
from jinja2.filters import do_wordwrap as _jinja_do_wordwrap
from jinja2.sandbox import ImmutableSandboxedEnvironment
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.callbacks.usage import UsageMetadataCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.messages.ai import UsageMetadata
from langchain_core.prompt_values import PromptValue
from langchain_core.prompts import ChatPromptTemplate, string
from langchain_core.prompts.string import DEFAULT_FORMATTER_MAPPING
from langchain_core.runnables import (
    Runnable,
    RunnableBinding,
    RunnableConfig,
    RunnableLambda,
)
from langchain_core.runnables.config import merge_configs
from langchain_core.tools import BaseTool
from langsmith import tracing_context
from litellm.exceptions import APIConnectionError as LiteLLMAPIConnectionError
from litellm.exceptions import InternalServerError as LiteLLMInternalServerError
from litellm.exceptions import ServiceUnavailableError as LiteLLMServiceUnavailableError
from litellm.exceptions import Timeout as LiteLLMTimeout
from openai import APIConnectionError as OpenAIAPIConnectionError
from openai import APIError as OpenAIAPIError
from openai import APITimeoutError as OpenAIAPITimeoutError
from openai import InternalServerError as OpenAIInternalServerError
from tenacity import (
    RetryCallState,
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from ai_gateway.config import ConfigModelLimits, ModelLimits, get_config
from ai_gateway.instrumentators.model_requests import ModelRequestInstrumentator
from ai_gateway.instrumentators.timeouts import is_timeout_error
from ai_gateway.model_metadata import (
    TypeModelMetadata,
    resolve_provider_aware_metadata,
)
from ai_gateway.model_selection import (
    ModelSelectionConfig,
    PromptParams,
    ensure_paid_credits_model_access,
    ensure_restricted_model_access,
)
from ai_gateway.model_selection.boundary import (
    check_model_metadata,
    record_served_model,
)
from ai_gateway.model_selection.model_selection_config import fallback_models
from ai_gateway.model_selection.models import (
    BaseModelParams,
    ModelClassProvider,
    validate_client_headers,
)
from ai_gateway.models.permanent_errors import is_permanent_model_error
from ai_gateway.prompts.bind_tools_cache import BindToolsCacheProtocol
from ai_gateway.prompts.caching import (
    CACHE_CONTROL_INJECTION_POINTS_KEY,
    CacheControlInjectionPointsConverter,
    caches_conversation_history,
    default_cache_control_injection_points,
    filter_cache_control_injection_points,
    merges_system_messages,
    should_inject_default_cache_control,
)
from ai_gateway.prompts.config.base import ModelConfig, PromptConfig
from ai_gateway.prompts.config.formats import PromptTemplateFormat
from ai_gateway.prompts.feature_roots import (
    LEGACY_INCLUDE_ALIASES,
    feature_prompt_root,
    nested_prompt_roots,
)
from ai_gateway.prompts.jinja2_variables_cache import TemplateVariablesCache
from ai_gateway.prompts.model_variables import bind_model_variables
from ai_gateway.prompts.typing import Model, TypeModelFactory, TypePromptTemplateFactory
from ai_gateway.structured_logging import get_request_logger
from lib.billing_events.service import LLMOperationType
from lib.context import StarletteUser, current_model_metadata_context
from lib.internal_events.client import InternalEventsClient
from lib.prompts.utilities import (
    ResolvedPromptTemplate,
    merge_leading_system_messages,
    prompt_template_to_messages,
    render_security_block,
)

__all__ = [
    "BasePromptCallbackHandler",
    "BasePromptRegistry",
    "Prompt",
    "TemplateNotFoundError",
    "jinja2_formatter",
    "prompt_template_to_messages",
    "render_security_block",
]


class TemplateNotFoundError(Exception):
    """Raised when a prompt template cannot be resolved.

    Callers that want to skip validation when a template is unavailable
    should catch this exception explicitly rather than relying on a ``None``
    sentinel return value.
    """


# Total attempts (initial call + retries) performed by `_ainvoke_with_retry`.
# Named so the retry logging below can tell "will retry" apart from "gave up".
_RETRY_STOP_AFTER_ATTEMPT = 4

# Transient network errors that are safe to retry
_RETRYABLE_NETWORK_ERRORS = (
    httpx.ReadError,
    httpx.ConnectError,
    httpx.RemoteProtocolError,
    httpx.TimeoutException,
    httpx2.ReadError,
    httpx2.ConnectError,
    httpx2.RemoteProtocolError,
    httpx2.TimeoutException,
    AnthropicAPIConnectionError,
    AnthropicInternalServerError,
    AnthropicOverloadedError,
    OpenAIAPIConnectionError,
    OpenAIInternalServerError,
    LiteLLMInternalServerError,
    LiteLLMServiceUnavailableError,
)

# Retryable HTTP status codes for Anthropic errors surfaced via the non-streaming
# path, where _make_status_error dispatches on response.status_code.
_RETRYABLE_ANTHROPIC_STATUS_CODES = {500, 529}

# In the streaming path the HTTP response always has status 200 (the stream
# opened successfully) and the real error is embedded in the SSE body as e.g.
# {'type': 'error', 'error': {'type': 'api_error', ...}}.  _make_status_error
# therefore raises the base APIStatusError with status_code=200, so we cannot
# match on status_code.  Instead we inspect the body's error type string.
_RETRYABLE_ANTHROPIC_STREAM_ERROR_TYPES = {"api_error", "overloaded_error"}

# OpenAI's equivalent: the stream opens with HTTP 200 and the error arrives as an
# `error` event, which the SDK raises as the bare APIError with the event payload as
# `body`. Only server-side failures are worth another attempt -- a content-policy or
# invalid-request rejection fails identically however many times it is sent.
# Deliberately limited to the two types observed in production. Rate limiting is left
# out: we don't retry HTTP 429 either, or honour Retry-After, so retrying would add
# load to an already-throttled provider.
_RETRYABLE_OPENAI_STREAM_ERROR_TYPES = {"server_error", "overloaded_error"}


def _is_retryable_openai_stream_error(exc: OpenAIAPIError) -> bool:
    # OpenAI reports stream failures as an `error` event after the HTTP response
    # has already returned 200, and the SDK raises the bare `APIError` for those
    # (its streaming decoder is the only place that does). There is no status code
    # to match on, and every subclass carries one, so an exact type check at the
    # call site identifies the mid-stream case without swallowing classified errors.
    #
    # The class alone says nothing about whether the failure is transient. In one
    # production day these arrived as a generic server error (109), a content-policy
    # rejection (33) and an overload notice (2), so classify on the body's error
    # type the way the Anthropic branch in `_is_retryable` does: a policy rejection
    # should fail fast rather than burn the full backoff.
    body = exc.body
    if isinstance(body, dict) and isinstance(body.get("type"), str):
        return body["type"] in _RETRYABLE_OPENAI_STREAM_ERROR_TYPES
    # An unclassified body means the stream broke without saying why, which is the
    # shape of the generic server error above. Retrying is the better bet, and the
    # bounded attempt count caps the cost when it isn't.
    return True


# Timeout classes the model clients raise only after retrying the request
# themselves, so the outer `_ainvoke_with_retry` loop must leave them alone —
# retrying them there too would multiply upstream attempts (4 outer x inner).
# They inherit from a connection error in `_RETRYABLE_NETWORK_ERRORS`
# (`litellm.Timeout` subclasses `openai.APITimeoutError`, which subclasses
# `openai.APIConnectionError`), so they need an explicit exclusion ahead of
# that check. `LiteLLMTimeout` and `OpenAIAPITimeoutError` are listed
# separately for clarity even though the latter alone would catch both.
#
# Raw `httpx.TimeoutException` stays retryable. The Anthropic and OpenAI SDKs
# raise it unwrapped only when the stream stalls after the response headers
# arrived, which their own retry loop doesn't cover, so the outer loop is the
# only retry for it. google_genai raises it raw in both cases, so it can't be
# excluded here without losing that mid-stream retry; google_genai's own
# timeout retry stays off instead (`max_retries: 1` maps to `attempts=1`).
_NON_RETRYABLE_TIMEOUT_ERRORS = (
    LiteLLMTimeout,
    AnthropicAPITimeoutError,
    OpenAIAPITimeoutError,
)


def _is_retryable(exc: BaseException) -> bool:
    if is_permanent_model_error(exc) or isinstance(
        exc, (LiteLLMAPIConnectionError, *_NON_RETRYABLE_TIMEOUT_ERRORS)
    ):
        # litellm.exceptions.APIConnectionError subclasses openai.APIConnectionError
        # (litellm's whole exception hierarchy mirrors openai's for compatibility),
        # so without this guard the OpenAIAPIConnectionError entry below would also
        # match litellm's own connection error, which litellm's client already
        # retries internally (max_retries + 1 attempts, so 2 with the default
        # max_retries: 1). Retrying it again here would multiply attempts
        # (4 outer x 2 inner) instead of adding a bounded retry.
        return False
    if isinstance(exc, _RETRYABLE_NETWORK_ERRORS):
        return True
    if type(exc) is OpenAIAPIError:  # pylint: disable=unidiomatic-typecheck
        return _is_retryable_openai_stream_error(exc)
    if isinstance(exc, AnthropicAPIStatusError):
        if exc.status_code in _RETRYABLE_ANTHROPIC_STATUS_CODES:
            return True
        # Streaming-path errors arrive with HTTP 200; fall back to body inspection.
        body = exc.body
        if isinstance(body, dict):
            error = body.get("error", {})
            if isinstance(error, dict):
                return error.get("type") in _RETRYABLE_ANTHROPIC_STREAM_ERROR_TYPES
    return False


# Provider chat classes name the factory-level request timeout differently:
# ChatLiteLLM/ChatOpenAI use `request_timeout`, ChatAnthropic uses
# `default_request_timeout`, and ChatGoogleGenerativeAI uses `timeout` (its
# `request_timeout` is only a pydantic alias, invisible to attribute access).
_MODEL_REQUEST_TIMEOUT_ATTRS = ("request_timeout", "default_request_timeout", "timeout")


class _ModelRequestTimeout(NamedTuple):
    """Factory-configured request timeout read off a provider chat model."""

    value: float | None
    """The timeout value; ``None`` with ``attr_name`` set means the attribute is present but unset, so the HTTP client
    default governs."""

    attr_name: str | None
    """The model attribute carrying the value; ``None`` means no known timeout attribute exists on the model class, so
    the factory channel is unknown."""


def _model_request_timeout(model: Any) -> _ModelRequestTimeout:
    """Return the first timeout attribute from ``_MODEL_REQUEST_TIMEOUT_ATTRS`` present on ``model``."""
    for attr in _MODEL_REQUEST_TIMEOUT_ATTRS:
        if hasattr(model, attr):
            return _ModelRequestTimeout(getattr(model, attr), attr)
    return _ModelRequestTimeout(None, None)


def _record_attempt_start(retry_state: RetryCallState) -> None:
    """Tenacity ``before`` hook: stamp the start of each attempt so per-attempt duration can be logged."""
    retry_state.attempt_start_monotonic = time.monotonic()  # type: ignore[attr-defined]


def _attempt_failure_log_fields(retry_state: RetryCallState) -> dict[str, Any] | None:
    """Build the shared structured fields for a failed retry attempt."""
    outcome = retry_state.outcome
    if outcome is None or not outcome.failed:
        return None

    exc = outcome.exception()
    attempt_start = getattr(retry_state, "attempt_start_monotonic", None)
    attempt_duration_s = (
        round(time.monotonic() - attempt_start, 3)
        if attempt_start is not None
        else None
    )

    return {
        "attempt": retry_state.attempt_number,
        "max_attempts": _RETRY_STOP_AFTER_ATTEMPT,
        "attempt_duration_s": attempt_duration_s,
        "total_elapsed_s": round(retry_state.seconds_since_start or 0.0, 3),
        "exception_class": type(exc).__name__,
        "exception_message": str(exc)[:200],
        "timeout_suspected": is_timeout_error(exc),
    }


def _log_before_backoff_sleep(retry_state: RetryCallState) -> None:
    """Tenacity ``before_sleep`` hook: log every retried failure with its backoff.

    ``attempt_duration_s`` together with ``timeout_suspected`` is what allows
    correlating a failure with the request timeout in effect (e.g. an idle-read
    timeout of N seconds shows up as attempts dying at ~N plus upstream bytes).
    """
    fields = _attempt_failure_log_fields(retry_state)
    if fields is None:
        return

    fields["sleep_before_retry_s"] = (
        round(retry_state.next_action.sleep, 3) if retry_state.next_action else None
    )
    log.warning("Retrying LLM invocation after failure", **fields)


def _log_retries_exhausted(retry_state: RetryCallState) -> None:
    """Tenacity ``after`` hook: log when the final attempt fails.

    ``after`` only fires for retry-eligible failures (non-retryable exceptions
    propagate immediately and are logged by the caller's error handling);
    attempts followed by another retry are covered by the ``before_sleep``
    hook, so this logs exactly once per invocation — when retries run out.
    """
    if retry_state.attempt_number < _RETRY_STOP_AFTER_ATTEMPT:
        return

    fields = _attempt_failure_log_fields(retry_state)
    if fields is None:
        return

    log.warning("LLM invocation retries exhausted", **fields)


@retry(
    reraise=True,
    stop=stop_after_attempt(_RETRY_STOP_AFTER_ATTEMPT),
    # Full jitter: each wait is random between 1.5s and the exponential cap
    # (3s, 9s, 27s), so sessions failing together don't retry in waves.
    wait=wait_random_exponential(multiplier=3, min=1.5, max=29, exp_base=3),
    retry=retry_if_exception(_is_retryable),
    before=_record_attempt_start,
    after=_log_retries_exhausted,
    before_sleep=_log_before_backoff_sleep,
)
async def _ainvoke_with_retry(
    invoke: Callable[[], Awaitable[BaseMessage]],
) -> BaseMessage:
    """Invoke a coroutine factory with retry on transient network errors."""
    return await invoke()


# cspell:ignore binops, binop, Sandboxed, NSRef, nsref
class _NamespaceCheckedCodeGenerator(CodeGenerator):
    """Close a gap in Jinja2's ``{% set ns.attr %}`` handling.

    ``CodeGenerator.visit_Assign`` (the plain form, ``{% set ns.attr = value %}``)
    checks ``ns`` is a ``Namespace`` before allowing the write.
    ``visit_AssignBlock`` (the block form, ``{% set ns.attr %}...{% endset %}``)
    never emits that check, so it can write an arbitrary key/attribute onto
    *any* object exposed to the template, not just ``namespace()`` objects.
    No sandbox hook sees this either way -- the assignment compiles straight
    into the rendered template's exec'd code.
    """

    def visit_AssignBlock(self, node: nodes.AssignBlock, frame: JinjaFrame) -> None:
        # `node.target` isn't always a bare NSRef -- it can be a tuple
        # containing one, e.g. `{% set junk, ns.attr %}`. Collect all NSRefs
        # in it (deduped), same idea as `visit_Assign`'s `find_all`, but
        # rooted at `target` rather than the whole node: `node.body` can
        # contain nested block-sets, and checking their targets too would
        # crash on a name the outer frame never learned about. `find_all`
        # only checks descendants, not the node itself, so a bare `NSRef`
        # target needs a separate check.
        target = node.target
        candidate_refs = ([target] if isinstance(target, nodes.NSRef) else []) + list(
            target.find_all(nodes.NSRef)
        )
        seen_refs: set[str] = set()
        for nsref in candidate_refs:
            if nsref.name in seen_refs:
                continue
            seen_refs.add(nsref.name)
            ref = frame.symbols.ref(nsref.name)
            self.writeline(f"if not isinstance({ref}, Namespace):")
            self.indent()
            self.writeline(
                "raise TemplateRuntimeError"
                '("cannot assign attribute on non-namespace object")'
            )
            self.outdent()
        super().visit_AssignBlock(node, frame)


class PromptSandboxedEnvironment(ImmutableSandboxedEnvironment):
    """Sandboxed environment that forbids method access on bound objects."""

    code_generator_class = _NamespaceCheckedCodeGenerator

    intercepted_binops = frozenset(["*", "**"])

    @override
    def is_safe_attribute(self, obj: Any, attr: str, value: Any) -> bool:
        if callable(value):
            log.warning(
                "Blocked callable attribute access in prompt template",
                object_type=type(obj).__name__,
                attribute=attr,
            )
            return False
        return super().is_safe_attribute(obj, attr, value)

    @override
    def is_safe_callable(self, obj: Any) -> bool:
        return False

    @override
    def call_binop(self, context: Any, operator: str, left: Any, right: Any) -> Any:
        if operator in self.intercepted_binops:
            raise SecurityError(
                "Multiplication operators are not allowed in prompt templates"
            )
        return super().call_binop(context, operator, left, right)


def split_filter(
    value: Any,
    delimiter: str = " ",
    maxsplit: Optional[int] = None,
) -> list[str]:
    """Safe string split filter exposed to prompt templates."""

    if delimiter == "":
        raise SecurityError("Empty delimiter is not allowed for split filter")

    split_limit = maxsplit if maxsplit is not None else -1

    return str(value).split(delimiter, split_limit)


# Maximum number of characters allowed as input to the parse_json filter.
# This guards against DoS via extremely large JSON payloads in templates.
_PARSE_JSON_MAX_INPUT_LENGTH = 1_000_000


def parse_json(value: Any) -> Any:
    """Parse a JSON string into a Python object for use in prompt templates.

    This filter allows prompt templates to deserialise JSON-encoded tool output
    (e.g. from a ``DeterministicStepComponent``) so that individual fields can
    be accessed directly inside the template.

    Example usage in a Jinja2 template::

        {% set data = prepared_data_json | parse_json %}
        {{ data.some_field }}

    Security notes:

    * Input length is capped at ``_PARSE_JSON_MAX_INPUT_LENGTH`` characters to
        prevent DoS via oversized payloads.
    * ``json.loads`` only produces Python primitives (``dict``, ``list``,
        ``str``, ``int``, ``float``, ``bool``, ``None``).  The surrounding
        ``ImmutableSandboxedEnvironment`` already blocks method calls and
        callable attribute access on any object returned by this filter, so no
        additional sandboxing is required.

    Args:
        value: A JSON-encoded string to parse.

    Returns:
        The deserialised Python object.

    Raises:
        SecurityError: When the input does not conform to the security requirement.
    """
    if not isinstance(value, str):
        raise SecurityError("Value for parse_json must be string.")

    str_value = str(value)

    if len(str_value) > _PARSE_JSON_MAX_INPUT_LENGTH:
        raise SecurityError(
            f"Input to parse_json filter exceeds maximum allowed length of {_PARSE_JSON_MAX_INPUT_LENGTH} characters"
        )

    try:
        return json.loads(str_value)
    except Exception as e:
        raise SecurityError("Invalid json value") from e


def _make_blocked_filter(name: str) -> Callable[..., NoReturn]:
    """Build a filter that unconditionally blocks a built-in Jinja2 filter.

    Used for filters that call a named method directly on their argument
    without checking its type (e.g. ``reverse``'s ``reversed()``,
    ``escape``'s ``s.__html__()``, ``dictsort``'s ``value.items()``).
    Filter calls skip every sandbox check, so a template can pass any live
    object it holds and have that method invoked, including one resolved
    through an object's own ``__getattr__`` fallback (e.g. Pydantic's
    ``model_extra``). None of these have a legitimate use here, so each is
    blocked outright rather than sanitised.

    Raises:
        SecurityError: Always, when the returned filter is called.
    """

    def blocked_filter(*_args: Any, **_kwargs: Any) -> NoReturn:
        log.warning(f"Blocked use of {name} filter in prompt template")
        raise SecurityError(f"The '{name}' filter is not allowed in prompt templates")

    blocked_filter.__name__ = f"blocked_{name}_filter"
    return blocked_filter


def guarded_indent_filter(value: Any, *args: Any, **kwargs: Any) -> Any:
    """Block the built-in ``indent`` filter on non-string values.

    ``do_indent`` runs ``s += newline`` before calling ``s.splitlines()``.
    On a mutable non-string such as a list, that ``+=`` mutates the
    caller's live object in place before ``.splitlines()`` raises. Strings
    are immutable, so this is only a risk for non-strings, which
    ``do_indent`` doesn't support anyway.

    Raises:
        SecurityError: If ``value`` is not a string.
    """
    if not isinstance(value, str):
        log.warning("Blocked use of 'indent' filter on a non-string value")
        raise SecurityError(
            "The 'indent' filter is not allowed on non-string values in prompt templates"
        )
    return _jinja_do_indent(value, *args, **kwargs)


def guarded_safe_filter(value: Any) -> Any:
    """Block the built-in ``safe`` filter on non-string values.

    ``do_mark_safe`` calls ``Markup(value)``, whose ``__new__`` calls
    ``value.__html__()`` if present -- the same gadget as the
    already-blocked ``escape``/``e``/``forceescape``/``striptags``, and
    invocable the same way via an object's ``__getattr__`` fallback (e.g.
    Pydantic's ``model_extra``).

    Raises:
        SecurityError: If ``value`` is not a string.
    """
    if not isinstance(value, str):
        log.warning("Blocked use of 'safe' filter on a non-string value")
        raise SecurityError(
            "The 'safe' filter is not allowed on non-string values in prompt templates"
        )
    return _jinja_do_mark_safe(value)


@pass_environment
def guarded_last_filter(environment: Environment, seq: Any) -> Any:
    """Block the built-in ``last`` filter on mapping values.

    ``last`` also calls ``reversed()``, same as the blocked ``reverse``
    filter, so it's just as risky on a mapping. Unlike ``reverse``, ``last``
    has a legitimate use on lists and strings (e.g. ``goal | split(...) |
    last``), so only mapping input is blocked.

    Raises:
        SecurityError: If ``seq`` is a mapping.
    """
    if isinstance(seq, MutableMapping):
        log.warning("Blocked use of 'last' filter on a mapping in prompt template")
        raise SecurityError(
            "The 'last' filter is not allowed on mapping values in prompt templates"
        )
    return _jinja_do_last(environment, seq)


@pass_environment
def guarded_wordwrap_filter(
    environment: Environment,
    s: Any,
    width: int = 79,
    break_long_words: bool = True,
    wrapstring: Any = None,
    break_on_hyphens: bool = True,
) -> Any:
    """Block non-string ``s``, and coerce ``wordwrap``'s separator to a string.

    ``do_wordwrap`` calls ``s.splitlines()`` on the text being wrapped, and
    ``wrapstring.join(...)`` on the separator -- both call a named method
    on the raw value instead of coercing it first (unlike the built-in
    ``join`` filter, which does ``str(d).join(...)``). Either can invoke
    an attacker-controlled method via an object's ``__getattr__`` fallback
    (e.g. Pydantic's ``model_extra``). ``s`` has no legitimate non-string
    use, so it's rejected; ``wrapstring`` does (a custom separator), so
    it's coerced via ``str()`` instead, which resolves ``__str__`` on the
    type directly and so can't be hijacked the same way.

    Raises:
        SecurityError: If ``s`` is not a string.
    """
    if not isinstance(s, str):
        log.warning("Blocked use of 'wordwrap' filter on a non-string value")
        raise SecurityError(
            "The 'wordwrap' filter is not allowed on non-string values in prompt templates"
        )
    if wrapstring is not None and not isinstance(wrapstring, str):
        log.warning("Coerced a non-string 'wordwrap' separator in prompt template")
        wrapstring = str(wrapstring)
    return _jinja_do_wordwrap(
        environment, s, width, break_long_words, wrapstring, break_on_hyphens
    )


# Patch Jinja2's own filter table, not just this module's `jinja_env` instance
# below, so that every Environment built anywhere in this process - including
# duo_workflow_service's own separate `PromptSandboxedEnvironment(...)`
# instances - copies these blocks too. `Environment.__init__` does
# `self.filters = DEFAULT_FILTERS.copy()`, and `DEFAULT_FILTERS` is this exact
# dict object, so patching it here, before any Environment is constructed,
# applies process-wide. `jinja_env` below inherits it automatically.
for _blocked_name in (
    "reverse",
    "escape",
    "e",
    "forceescape",
    "striptags",
    "dictsort",
    "xmlattr",
    "urlize",
):
    _JINJA_DEFAULT_FILTERS[_blocked_name] = _make_blocked_filter(_blocked_name)

_JINJA_DEFAULT_FILTERS["last"] = guarded_last_filter
_JINJA_DEFAULT_FILTERS["indent"] = guarded_indent_filter
_JINJA_DEFAULT_FILTERS["safe"] = guarded_safe_filter
_JINJA_DEFAULT_FILTERS["wordwrap"] = guarded_wordwrap_filter


class FeatureRootLoader(BaseLoader):
    """Resolve a self-namespaced include to a registered ``prompts/`` dir.

    Template name ``<prompt_id>/<rest>`` maps to ``<registered_root>/<rest>``,
    so include strings need no rewrite when a prompt moves. A two-part id such
    as ``chat/react`` is tried before a one-part id. A file in the dir of a
    prompt that a ``subprompts_index.yml`` lists resolves only under that
    prompt's id.
    """

    def get_source(
        self, environment: Environment, template: str
    ) -> tuple[str, str, Callable[[], bool] | None]:
        parts = template.split("/")
        for depth in (2, 1):
            root = feature_prompt_root("/".join(parts[:depth]))
            if root is not None and len(parts) > depth:
                return self._read(root, "/".join(parts[depth:]), template)
        raise TemplateNotFound(template)

    @staticmethod
    def _read(
        root: Path, rest: str, template: str
    ) -> tuple[str, str, Callable[[], bool] | None]:
        path = (root / rest).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            raise TemplateNotFound(template)
        if any(path.is_relative_to(n.resolve()) for n in nested_prompt_roots(root)):
            raise TemplateNotFound(template)

        source = path.read_text(encoding="utf-8")
        mtime = path.stat().st_mtime
        return (
            source,
            str(path),
            lambda: path.is_file() and path.stat().st_mtime == mtime,
        )


class LegacyIncludeLoader(BaseLoader):
    """Serve an include name that a move retired, from the current name of the file."""

    def __init__(self, delegate: BaseLoader) -> None:
        self._delegate = delegate

    def get_source(
        self, environment: Environment, template: str
    ) -> tuple[str, str | None, Callable[[], bool] | None]:
        target = LEGACY_INCLUDE_ALIASES.get(template)
        if target is None:
            raise TemplateNotFound(template)
        return self._delegate.get_source(environment, target)


# Legacy root first, then moved features, then retired names; first match wins.
_current_loaders = ChoiceLoader(
    [PackageLoader("ai_gateway.prompts", "definitions"), FeatureRootLoader()]
)
jinja_loader = ChoiceLoader([_current_loaders, LegacyIncludeLoader(_current_loaders)])
jinja_env = PromptSandboxedEnvironment(loader=jinja_loader)
jinja_env.filters["split"] = split_filter
jinja_env.filters["parse_json"] = parse_json

log = structlog.stdlib.get_logger("prompts")


# Bundled includes don't change at runtime (an edited one keeps its old variables until a restart). Authored templates
# take under 1 MiB; 512 KiB per entry fits the largest catalog flow prompt (80 KiB of JSON, up to ~320 KB in memory).
_JINJA2_VARIABLES_CACHE_MAX_BYTES = 16 * 1024 * 1024
_JINJA2_VARIABLES_CACHE_MAX_ENTRY_BYTES = 512 * 1024


def _has_jinja2_syntax(template: str) -> bool:
    """Rendered text without ``{``, like the security and session owner blocks, has no variables and skips the cache."""
    return "{" in template


def _parse_jinja2_variables(template: str) -> frozenset[str]:
    ast = jinja_env.parse(template)
    variables = meta.find_undeclared_variables(ast)

    for template_name in meta.find_referenced_templates(ast):
        if not template_name:
            continue

        template_source, _, _ = jinja_loader.get_source(jinja_env, template_name)
        ast = jinja_env.parse(template_source)
        variables = variables.union(meta.find_undeclared_variables(ast))

    return frozenset(variables)


def _parse_jinja2_variables_recursively(template: str) -> frozenset[str]:
    variables: set[str] = set()
    visited: set[str] = set()

    def _collect(source: str) -> None:
        ast = jinja_env.parse(source)
        variables.update(meta.find_undeclared_variables(ast))
        for tpl_name in meta.find_referenced_templates(ast):
            if not tpl_name or tpl_name in visited:
                continue
            visited.add(tpl_name)
            tpl_source, _, _ = jinja_loader.get_source(jinja_env, tpl_name)
            _collect(tpl_source)

    _collect(template)
    return frozenset(variables)


_jinja2_variables_cache = TemplateVariablesCache(
    max_bytes=_JINJA2_VARIABLES_CACHE_MAX_BYTES,
    max_entry_bytes=_JINJA2_VARIABLES_CACHE_MAX_ENTRY_BYTES,
)
_jinja2_variables_recursive_cache = TemplateVariablesCache(
    max_bytes=_JINJA2_VARIABLES_CACHE_MAX_BYTES,
    max_entry_bytes=_JINJA2_VARIABLES_CACHE_MAX_ENTRY_BYTES,
)


def _cached_variables(
    template: str,
    cache: TemplateVariablesCache,
    parse: Callable[[str], frozenset[str]],
) -> set[str]:
    if not _has_jinja2_syntax(template):
        return set()
    return set(cache.get(template, parse))


def _get_jinja2_variables_from_template(template: str) -> set[str]:
    return _cached_variables(template, _jinja2_variables_cache, _parse_jinja2_variables)


string._get_jinja2_variables_from_template = _get_jinja2_variables_from_template


def jinja2_formatter(template: str, /, **kwargs: Any) -> str:
    return jinja_env.from_string(template).render(**kwargs)


# Override LangChain's jinja2 formatter so we can specify a loader with access to all our templates
DEFAULT_FORMATTER_MAPPING["jinja2"] = jinja2_formatter


class _ModelChunkCallbackHandler(BaseCallbackHandler):
    """Register each streamed model chunk with the watcher of the request."""

    run_inline = True

    def __init__(self, watcher: ModelRequestInstrumentator.WatchContainer):
        self.watcher = watcher

    def on_chat_model_start(self, *args: Any, **kwargs: Any) -> None:
        # A retry starts a new model run, so the time of a failed attempt must not count.
        self.watcher.first_chunk_time = None

    def on_llm_new_token(self, *args: Any, **kwargs: Any) -> None:
        self.watcher.register_chunk()

    def on_stream_event(self, *args: Any, **kwargs: Any) -> None:
        # When a handler inherits `_V2StreamingCallbackHandler`, the model sends protocol events instead of tokens.
        self.watcher.register_chunk()


class PromptLoggingHandler(BaseCallbackHandler):
    """Logs the full prompt that is sent to the LLM."""

    @override
    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        **_kwargs: Any,
    ) -> Any:
        get_request_logger("prompt").info(
            "Performing LLM request", prompt="\n".join(prompts)
        )


class BasePromptCallbackHandler:
    """Base class for defining custom prompt callbacks without LangChain dependencies.

    This class provides a LangChain-agnostic interface for implementing callbacks.
    Developers should extend this class to define custom callbacks outside of the prompt package,
    avoiding the need to spread LangChain dependencies across the codebase.

    Example:
        class MyCustomCallback(BasePromptCallbackHandler):
            async def on_before_llm_call(self, operation_type=None):
                # Custom logic before LLM call
                print("About to call LLM")

        # Register with a prompt
        prompt.register_internal_callbacks([MyCustomCallback()])
    """

    async def on_before_llm_call(
        self, operation_type: Optional[LLMOperationType] = None
    ):
        """Called before an LLM request is made.

        Override this method to implement custom logic that should execute before the LLM is invoked (e.g., logging,
        metrics, billing tracking). `operation_type` is the per-call tag passed to `ainvoke`, if any.
        """


ANTHROPIC_ONLY_MODEL_KWARGS = ("context_management", "thinking", "output_config")

# The Google GenAI client is created for a fixed Vertex location and rejects these kwargs.
_GOOGLE_GENAI_UNSUPPORTED_MODEL_KWARGS = ("vertex_location",)


class Prompt(RunnableBinding[Any, BaseMessage]):
    name: str
    model_provider: str
    model_vendor: Optional[str] = None
    model: Model
    unit_primitive: GitLabUnitPrimitive
    operation_type: LLMOperationType = LLMOperationType.STANDARD
    prompt_tpl: Runnable[Any, PromptValue]
    # The tail: renders each batch of messages the component claims once, into that component's history. `None`
    # means the prompt is in the old format, so the component renders the messages itself, as it does today.
    message_tpl: Optional[Runnable[Any, PromptValue]] = None
    internal_event_client: Optional[InternalEventsClient] = None
    limits: Optional[ModelLimits] = None
    internal_event_extra: dict[str, Any] = {}
    internal_callbacks: list[BasePromptCallbackHandler] = []
    requested_model: Optional[str] = None
    metrics_prompt_name: Optional[str] = None
    """Overrides ``name`` as the ``prompt_name`` metric label.

    Set it for prompts whose name is client-supplied (inline flow prompts), to keep the label's cardinality bounded.
    """
    binds_web_search: bool = False
    """Whether binding gave the model a web search route (native or the fallback tool)."""

    def __init__(
        self,
        model_provider: ModelClassProvider,
        model_factory: TypeModelFactory,
        config: PromptConfig,
        model_metadata: Optional[TypeModelMetadata] = None,
        prompt_template_factory: Optional[TypePromptTemplateFactory] = None,
        disable_streaming: bool = False,
        custom_models_extra_headers: Optional[dict[str, str]] = None,
        tools: Optional[List[BaseTool]] = None,
        tool_choice: Optional[str] = None,
        bind_tools_cache: Optional[BindToolsCacheProtocol] = None,
        bind_tools_params: Optional[dict[str, Any]] = None,
        max_tokens_override: Optional[int] = None,
        **kwargs: Any,
    ):
        llm_definition = model_metadata.llm_definition if model_metadata else None

        prompt_tpl: Runnable[Any, PromptValue]
        # The tail. `None` means the prompt is in the old format; a `template` prompt always has one.
        message_tpl: Optional[Runnable[Any, PromptValue]] = None
        # The default cache breakpoint goes on the last message every session shares. That is the static security
        # policy when it is a separate message. Merged system prompts and factory-built templates, which lay out
        # their own messages, keep it on the first message.
        system_prefix_index = 0
        if prompt_template_factory:
            prompt_tpl = prompt_template_factory(model_provider, config)
        else:
            # One resolution for both blocks, so a model variable renders the same in either.
            resolved = self._resolve(config, tools)
            prompt_tpl = bind_model_variables(
                ChatPromptTemplate.from_messages(
                    resolved.prefix, template_format="jinja2"
                ),
                model_provider,
                model_metadata,
            )
            if resolved.tail is not None:
                message_tpl = bind_model_variables(
                    ChatPromptTemplate.from_messages(
                        [resolved.tail], template_format="jinja2"
                    ),
                    model_provider,
                    model_metadata,
                )
            security_block_index = resolved.security_block_index
            if security_block_index is not None and not merges_system_messages(
                model_provider, llm_definition
            ):
                system_prefix_index = security_block_index

        model_kwargs = self._build_model_kwargs(
            config.params,
            model_metadata,
            config.prompt_format.renders_prompt,
            model_provider,
            system_prefix_index,
        )

        check_model_metadata(model_metadata, requested=config.model.params.model)
        # Default-deny for restricted models, on every name the model can be reached
        # by: the resolved definition, a custom-provider identifier, a raw model string, or a fallback.
        model_names = {
            "identifiers": [
                llm_definition.gitlab_identifier if llm_definition else None,
                getattr(model_metadata, "name", None),
            ],
            "models": [
                model_kwargs.get("model"),
                model_kwargs.get("model_id"),
                config.model.params.model,
                llm_definition.params.model if llm_definition else None,
                *fallback_models(llm_definition.params if llm_definition else None),
            ],
        }
        ensure_restricted_model_access(**model_names)
        ensure_paid_credits_model_access(**model_names)

        if not self._is_anthropic_provider(model_provider, config.model.params):
            for key in ANTHROPIC_ONLY_MODEL_KWARGS:
                model_kwargs.pop(key, None)

        if model_provider == ModelClassProvider.GOOGLE_GENAI:
            for key in _GOOGLE_GENAI_UNSUPPORTED_MODEL_KWARGS:
                model_kwargs.pop(key, None)

        model = self._build_model(
            model_factory,
            config.model,
            model_metadata,
            disable_streaming,
            max_tokens_override,
            custom_models_extra_headers,
            model_provider=model_provider,
        )

        # Capture before tool binding below possibly wraps `model` in a
        # RunnableBinding, which would hide the attribute. Providers name this
        # attribute differently; see _MODEL_REQUEST_TIMEOUT_ATTRS.
        factory_timeout = _model_request_timeout(model)
        base_model = model

        # Decided here because only the binding knows the model: a `web_search` tool becomes the
        # provider's own search for models that run it, and stays a local tool otherwise.
        bound_tools: list[BaseTool] = list(tools or [])
        binds_web_search = False
        if bound_tools:
            # Imported here: `ai_gateway.models.v2` imports the prompts package while it loads.
            from ai_gateway.models.v2.web_search_support import (  # pylint: disable=import-outside-toplevel
                WEB_SEARCH_TOOL_NAME,
                bind_web_search,
            )

            bound_tools, bind_tools_params = bind_web_search(
                bound_tools, llm_definition, bind_tools_params
            )
            binds_web_search = "web_search_options" in (bind_tools_params or {}) or any(
                getattr(tool, "name", None) == WEB_SEARCH_TOOL_NAME
                for tool in bound_tools
            )

        if tools and isinstance(model, BaseChatModel):
            if bind_tools_cache:
                # Use cached bind_tools to avoid expensive repeated operations
                # For custom models, config.model.params.model is None; derive the
                # real identifier from model_metadata when available so that the
                # cache key and logs reflect the actual model being used.
                effective_model = (
                    model_metadata.to_params().get("model") if model_metadata else None
                ) or config.model.params.model
                model_id = f"{model_provider}:{effective_model}"
                model = bind_tools_cache.get_or_bind(  # type: ignore[assignment]
                    model=model,
                    model_id=model_id,
                    tools=bound_tools,
                    tool_choice=tool_choice,
                    model_provider=model_provider,
                    **(bind_tools_params or {}),
                )
            else:
                model = model.bind_tools(  # type: ignore[assignment]
                    bound_tools,
                    tool_choice=tool_choice,
                    **(bind_tools_params or {}),
                )

        # A decision template returns the `{"input", "questions"}` request, not chat messages, so it has none to merge.
        if (
            config.operation_type != LLMOperationType.DECISION
            and merges_system_messages(model_provider, llm_definition)
        ):
            prompt_tpl = prompt_tpl | RunnableLambda(merge_leading_system_messages)

        prompt = self._chain_cache_control_injection_points_converter(
            model_kwargs, prompt_tpl, model_provider
        )

        # A timeout bound via model_kwargs (prompt-definition `params: timeout:`
        # or a model's `prompt_params.timeout`) outranks the model factory's
        # `request_timeout` (AIGW_DUO_CHAT__MODEL_REQUEST_TIMEOUT); when neither
        # is set, the HTTP client default applies. Note that on the litellm
        # aiohttp path this value acts as an idle (inter-byte) timeout, not a
        # cap on total request duration. Both channels are logged as raw
        # observations; the resolution is intentionally not re-derived here, so
        # the log cannot drift out of sync with the actual binding behavior.
        bound_timeout = model_kwargs.get("timeout")

        log.info(
            "Binding model kwargs to LLM",
            prompt_name=config.name,
            model_kwargs_keys=list(model_kwargs.keys()),
            model_provider=model_provider,
            bound_timeout=bound_timeout,
            model_factory_request_timeout=factory_timeout.value,
            model_factory_timeout_attr=factory_timeout.attr_name,
            effort=model_kwargs.get("reasoning_effort"),
        )

        validate_endpoint_kwargs = getattr(base_model, "validate_endpoint_kwargs", None)
        if callable(validate_endpoint_kwargs):
            validate_endpoint_kwargs(model_kwargs)

        chain = cast(
            Runnable[Any, BaseMessage],
            prompt
            | model.bind(**model_kwargs).with_config(
                callbacks=[PromptLoggingHandler()]
            ),
        )

        # Only LiteLLM clients name the vendor (e.g. fireworks_ai); other clients
        # (anthropic, openai, ...) are their own vendor.
        custom_llm_provider = getattr(base_model, "custom_llm_provider", None)
        model_vendor = (
            custom_llm_provider
            if isinstance(custom_llm_provider, str) and custom_llm_provider
            else model_provider
        )

        super().__init__(
            name=config.name,
            model_provider=model_provider,
            model_vendor=model_vendor,
            model=model,
            unit_primitive=config.unit_primitive,
            operation_type=config.operation_type,
            bound=chain,
            prompt_tpl=prompt_tpl,
            message_tpl=message_tpl,
            requested_model=(
                model_kwargs.get("model")
                if model_metadata and model_metadata.is_custom_model
                else None
            ),
            binds_web_search=binds_web_search,
            **kwargs,
        )  # type: ignore[call-arg]
        record_served_model(model_metadata)

    def _chain_cache_control_injection_points_converter(
        self,
        model_kwargs: MutableMapping[str, Any],
        prompt: Runnable,
        model_provider: ModelClassProvider,
    ) -> Runnable[Any, PromptValue]:
        """Convert `cache_control_injection_points` LiteLLM param for non-LiteLLM model clients.

        https://docs.litellm.ai/docs/tutorials/prompt_caching
        """

        if (
            CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs
            or model_provider == ModelClassProvider.LITE_LLM
        ):
            return prompt

        chain = prompt | CacheControlInjectionPointsConverter().bind(
            model_class_provider=model_provider,
            cache_control_injection_points=model_kwargs.pop(
                CACHE_CONTROL_INJECTION_POINTS_KEY
            ),
        )

        return chain

    @staticmethod
    def _is_anthropic_provider(
        model_provider: ModelClassProvider, model_params: BaseModelParams
    ) -> bool:
        if model_provider == ModelClassProvider.ANTHROPIC:
            return True
        if model_provider == ModelClassProvider.LITE_LLM:
            return getattr(model_params, "custom_llm_provider", None) == "anthropic"
        return False

    @staticmethod
    def _build_model_kwargs(
        params: PromptParams | None,
        model_metadata: Optional[TypeModelMetadata],
        has_prompt: bool = False,
        model_class_provider: str | None = None,
        system_prefix_index: int = 0,
    ) -> MutableMapping[str, Any]:
        model_kwargs = {
            **(params.model_dump(exclude_none=True) if params else {}),
            **(model_metadata.to_params() if model_metadata else {}),
        }

        llm_definition = model_metadata.llm_definition if model_metadata else None

        if (
            CACHE_CONTROL_INJECTION_POINTS_KEY not in model_kwargs
            and has_prompt
            and should_inject_default_cache_control(model_class_provider, model_kwargs)
        ):
            model_kwargs[CACHE_CONTROL_INJECTION_POINTS_KEY] = (
                default_cache_control_injection_points(
                    system_prefix_index,
                    cache_history=caches_conversation_history(llm_definition),
                )
            )

        filter_cache_control_injection_points(model_kwargs, llm_definition)

        return model_kwargs

    def _build_model(
        self,
        model_factory: TypeModelFactory,
        config: ModelConfig,
        model_metadata: Optional[TypeModelMetadata],
        disable_streaming: bool,
        max_tokens_override: Optional[int] = None,
        custom_models_extra_headers: Optional[dict[str, str]] = None,
        *,
        model_provider: ModelClassProvider,
    ) -> Model:
        # The params in the prompt file have higher precedence than the ones in the model definition
        llm_params = (
            model_metadata.llm_definition.params.model_dump(exclude_none=True)
            if model_metadata
            else {}
        )

        # Extract custom_llm_provider from identifier parsing (e.g., from identifiers like
        # "mistral/codestral-latest"). This param needs to be set at model instantiation
        # time for provider-specific behavior to work correctly (e.g., Mistral AI prefix).
        # We only extract custom_llm_provider here; other params from to_params() are
        # passed at invocation time via _build_model_kwargs.
        dynamic_params = {}
        if model_metadata:
            all_params = model_metadata.to_params()
            if "custom_llm_provider" in all_params:
                dynamic_params["custom_llm_provider"] = all_params[
                    "custom_llm_provider"
                ]

        provider_overrides: dict[str, Any] = {}
        if config.provider_params:
            # ModelClassProvider is a StrEnum, so members work as attribute names
            block = getattr(config.provider_params, model_provider, None)
            if block is None:
                log.debug(
                    "provider_params set but no block matches the resolved provider",
                    provider=str(model_provider),
                )
            else:
                provider_overrides = block.model_dump(exclude_none=True, by_alias=True)

        # Precedence (highest wins): provider_params > config.params > dynamic_params > llm_params.
        # max_tokens_override and the extra_headers merge below apply after this spread.
        model_factory_args = {
            "disable_streaming": disable_streaming,
            **llm_params,
            **dynamic_params,
            **config.params.model_dump(
                exclude={"model_class_provider"}, exclude_none=True, by_alias=True
            ),
            **provider_overrides,
        }

        if max_tokens_override is not None:
            model_factory_args["max_tokens"] = max_tokens_override

        # Merge extra_headers from env config (lowest precedence) with any from YAML
        if custom_models_extra_headers:
            yaml_headers = model_factory_args.get("extra_headers") or {}

            # Warn when YAML headers override environment variable headers
            overridden_keys = set(custom_models_extra_headers) & set(yaml_headers)
            if overridden_keys:
                log.warning(
                    "YAML extra_headers overriding AIGW_CUSTOM_MODELS__EXTRA_HEADERS values",
                    overridden_keys=sorted(overridden_keys),
                )

            model_factory_args["extra_headers"] = {
                **custom_models_extra_headers,
                **yaml_headers,
            }

        operator_allowed_headers = (custom_models_extra_headers or {}).keys()
        for header_field in ("extra_headers", "default_headers"):
            if header_field in model_factory_args:
                validate_client_headers(
                    model_factory_args[header_field],
                    additional_allowed=operator_allowed_headers,
                )

        factory_models = [
            model_factory_args.get("model"),
            model_factory_args.get("model_id"),
        ]
        ensure_restricted_model_access(models=factory_models)
        ensure_paid_credits_model_access(models=factory_models)

        return model_factory(**model_factory_args)

    @property
    def model_name(self) -> str:
        return self.model._identifying_params["model"]

    @property
    def reported_model_name(self) -> str:
        """Name to report in logs and metrics: the requested model for custom models, else the instance model."""
        return self.requested_model or self.model_name

    @property
    def instrumentator(self) -> ModelRequestInstrumentator:
        return ModelRequestInstrumentator(
            model_engine=self.model._llm_type,
            model_name=self.reported_model_name,
            limits=self.limits,
            model_provider=self.model_provider,
            model_vendor=self.model_vendor or "",
        )

    def set_limits(self, model_limits: ConfigModelLimits):
        self.limits = model_limits.for_model(
            engine=self.model._llm_type, name=self.model_name
        )

    @staticmethod
    def _with_chunk_callback(
        config: RunnableConfig,
        watcher: ModelRequestInstrumentator.WatchContainer,
    ) -> RunnableConfig:
        """Add a callback that gives the watcher the time of the first model chunk.

        The callback goes in the config so that it also sees the chunks of a call through ``ainvoke`` that streams.
        """
        return merge_configs(
            config, {"callbacks": [_ModelChunkCallbackHandler(watcher)]}
        )

    @staticmethod
    def _make_usage_callback(
        config: Optional[RunnableConfig],
    ) -> tuple[UsageMetadataCallbackHandler, RunnableConfig]:
        """Create a usage-metadata callback and merge it into *config*.

        We instantiate :class:`~langchain_core.callbacks.usage.UsageMetadataCallbackHandler`
        directly and inject it via :func:`~langchain_core.runnables.config.merge_configs`
        rather than using ``get_usage_metadata_callback()``.

        ``get_usage_metadata_callback()`` is a context-manager that calls
        ``ContextVar.reset(token)`` in its ``finally`` block.  That call fails
        with a ``ValueError`` when the cleanup runs in a *different* async
        context than where the context-manager was entered — which is exactly
        what happens when ``langchain-core >= 1.5.5`` runs the async generator
        inside ``_atransform_stream_with_config`` via ``coro_with_context``.
        Passing the handler through the ``callbacks`` config key sidesteps the
        ``ContextVar`` machinery entirely.

        Returns:
            A ``(usage_cb, merged_config)`` tuple ready for use in
            ``ainvoke``, ``astream``, and ``atransform``.
        """
        usage_cb = UsageMetadataCallbackHandler()
        merged = merge_configs(config, {"callbacks": [usage_cb]})
        return usage_cb, merged

    @override
    async def ainvoke(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        operation_type: Optional[LLMOperationType] = None,
        **kwargs: Optional[Any],
    ) -> BaseMessage:
        usage_cb, config = self._make_usage_callback(config)
        with self.instrumentator.watch(
            stream=False,
            unit_primitive=self.unit_primitive,
            internal_event_client=self.internal_event_client,
            prompt_name=self.metrics_prompt_name or self.name,
        ) as watcher:
            config = self._with_chunk_callback(config, watcher)
            await asyncio.gather(
                *[
                    cb.on_before_llm_call(operation_type)
                    for cb in self.internal_callbacks
                ]
            )

            async def invoke() -> BaseMessage:
                # super() cannot be used inside a closure; call RunnableBinding.ainvoke directly
                return await RunnableBinding.ainvoke(self, input, config, **kwargs)

            # A decision fails fast so its caller can fall back (see `ConfigDecision`), so it skips this retry too.
            if self.operation_type == LLMOperationType.DECISION:
                result = await invoke()
            else:
                result = await _ainvoke_with_retry(invoke)

            watcher.register_message(result)
            self.handle_usage_metadata(
                watcher, usage_cb.usage_metadata, operation_type=operation_type
            )

            return result

    @override
    async def astream(
        self,
        input: Any,
        config: Optional[RunnableConfig] = None,
        **kwargs: Optional[Any],
    ) -> AsyncIterator[BaseMessage]:
        # pylint: disable=contextmanager-generator-missing-cleanup,line-too-long
        # To properly address this pylint issue, the upstream function would need to be altered to ensure proper cleanup.
        # See https://pylint.readthedocs.io/en/latest/user_guide/messages/warning/contextmanager-generator-missing-cleanup.html
        usage_cb, config = self._make_usage_callback(config)
        with self.instrumentator.watch(
            stream=True,
            unit_primitive=self.unit_primitive,
            internal_event_client=self.internal_event_client,
            prompt_name=self.metrics_prompt_name or self.name,
        ) as watcher:
            config = self._with_chunk_callback(config, watcher)
            # The usage metadata callback only totals the usage at the `on_llm_end` event, so we need to be able to
            # yield the last stream item _after_ that event. Otherwise we'd need to yield an extra event just for the
            # usage metadata. To do this, we yield with a 1-item offset.
            previous_item: BaseMessage | None = None

            await asyncio.gather(
                *[cb.on_before_llm_call() for cb in self.internal_callbacks]
            )

            try:
                async for item in super().astream(
                    input,
                    config,
                    **kwargs,
                ):
                    watcher.register_message(item)

                    if previous_item:
                        yield previous_item
                    previous_item = item
            except asyncio.CancelledError:
                self._handle_early_exit_usage(watcher, usage_cb.usage_metadata)
                raise

            self.handle_usage_metadata(watcher, usage_cb.usage_metadata)

            # Now the usage metadata is available
            if previous_item:
                yield previous_item

            await watcher.afinish()
        # pylint: enable=contextmanager-generator-missing-cleanup,line-too-long

    @override
    async def atransform(
        self,
        input: AsyncIterator[Any],
        config: Optional[RunnableConfig] = None,
        **kwargs: Optional[Any],
    ) -> AsyncIterator[BaseMessage]:
        # See note in `astream` about the cleanup pylint suppression.
        usage_cb, config = self._make_usage_callback(config)
        with self.instrumentator.watch(  # pylint: disable=contextmanager-generator-missing-cleanup
            stream=True,
            unit_primitive=self.unit_primitive,
            internal_event_client=self.internal_event_client,
            prompt_name=self.metrics_prompt_name or self.name,
        ) as watcher:
            config = self._with_chunk_callback(config, watcher)
            # See `astream` comments for why we yield off by one
            previous_item: BaseMessage | None = None

            try:
                async for item in super().atransform(input, config, **kwargs):
                    watcher.register_message(item)

                    if previous_item:
                        yield previous_item
                    previous_item = item
            except asyncio.CancelledError:
                self._handle_early_exit_usage(watcher, usage_cb.usage_metadata)
                raise

            self.handle_usage_metadata(watcher, usage_cb.usage_metadata)

            if previous_item:
                yield previous_item

            await watcher.afinish()

    def _handle_early_exit_usage(
        self,
        watcher: ModelRequestInstrumentator.WatchContainer,
        usage_metadata: dict[str, UsageMetadata],
    ) -> None:
        """Register usage for a stream whose task was cancelled, for example when the client disconnects.

        The provider reports usage once, when the stream ends. If the provider already did, register it as for a
        completed call. If not, the consumer would find no operation and could not bill the request, so register an
        operation with zero tokens for billing only. The call did not finish, so no event, log or counter is sent for
        it.

        Only `CancelledError` is handled. `GeneratorExit` also fires when an abandoned generator is garbage-collected,
        possibly in the context of an unrelated request, and must not register usage there.

        This relies on Starlette cancelling the task on client disconnect. Starlette does that only when the server
        reports ASGI ``spec_version`` below 2.4 (uvicorn reports 2.3 today). See
        https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/3551
        """
        if usage_metadata:
            self.handle_usage_metadata(watcher, usage_metadata)
            return

        watcher.register_llm_operation(
            self.reported_model_name,
            UsageMetadata(input_tokens=0, output_tokens=0, total_tokens=0),
            {**self.internal_event_extra, "operation_type": self.operation_type},
        )

    def handle_usage_metadata(
        self,
        watcher: ModelRequestInstrumentator.WatchContainer,
        usage_metadata: dict[str, UsageMetadata],
        operation_type: Optional[LLMOperationType] = None,
    ) -> None:
        for model, usage in usage_metadata.items():
            # A per-call operation_type wins; otherwise the prompt YAML value overrides
            # any caller-supplied value in internal_event_extra.
            watcher.register_token_usage(
                model,
                usage,
                {
                    **self.internal_event_extra,
                    "operation_type": operation_type or self.operation_type,
                },
            )

    @classmethod
    def _resolve(
        cls, config: PromptConfig, tools: Optional[List[BaseTool]] = None
    ) -> ResolvedPromptTemplate:
        """Resolve the prompt's declared format once, into what it renders."""
        return config.prompt_format.resolve(
            tool_output_security=config.tool_output_security or bool(tools)
        )

    async def render_message(self, variables: Mapping[str, Any]) -> HumanMessage:
        """Render the tail once, into the one user message a component stores in its history per claimed batch.

        Args:
            variables: The same variables the prefix gets, plus `inbound_messages`.

        Returns:
            The user message to append to the component's history.

        Raises:
            ValueError: When the prompt is not in the `template` format, so it has no tail, or when the render has no
                text at all, which a model either rejects or answers with nothing. The second is a backstop, not the
                check that a batch has something to say: an author's framing around a batch with no text still renders
                text. The component decides from the messages, before calling this, whether there is anything to
                render.
        """
        if self.message_tpl is None:
            raise ValueError(
                f"Prompt '{self.name}' has no 'message' block to render: it is not in the 'template' format"
            )

        # The tail is one user message by construction (`ResolvedPromptTemplate.tail`), so exactly one comes out.
        (rendered,) = (await self.message_tpl.ainvoke(variables)).to_messages()
        if not rendered.text.strip():
            raise ValueError(
                f"Prompt '{self.name}' rendered an empty message: nothing in it has text"
            )

        return cast(HumanMessage, rendered)


class BasePromptRegistry(ABC):
    internal_event_client: InternalEventsClient
    model_limits: ConfigModelLimits
    validations: set[str] | None = None

    def __init__(
        self,
        internal_event_client: InternalEventsClient,
        model_limits: ConfigModelLimits,
    ):
        self.internal_event_client = internal_event_client
        self.model_limits = model_limits

    @abstractmethod
    def get(
        self,
        prompt_id: str,
        prompt_version: str | None,
        model_metadata: Optional[TypeModelMetadata] = None,
        tools: Optional[List[BaseTool]] = None,
        tool_choice: Optional[str] = None,
        is_graph_node: bool = False,
        **kwargs: Any,
    ) -> Prompt:
        pass

    @abstractmethod
    def get_required_variables(
        self,
        prompt_id: str,
        prompt_version: Optional[str],
    ) -> set[str]:
        """Return the set of Jinja2 variable names required by a prompt template.

        The returned set already accounts for all ``{% include %}`` directives
        resolved transitively — callers receive a flat set of variable names
        with no further template parsing needed.

        Args:
            prompt_id: Identifier of the prompt to inspect.
            prompt_version: Semantic version constraint (e.g. ``"^1.0.0"``) for
                file-based prompts, or ``None`` for inline prompts.

        Returns:
            Flat set of required variable names.

        Raises:
            TemplateNotFoundError: When the prompt cannot be resolved (e.g.
                ``prompt_version`` is absent and the prompt is not registered
                inline). Callers that want to skip validation should catch this
                exception explicitly.
        """

    def models_from(
        self,
        prompt_id: str,
        prompt_version: Optional[str],
        model_metadata: Optional[TypeModelMetadata] = None,
    ) -> Optional[str]:
        """Return the ``models_from`` of the prompt version that ``get`` resolves for this model.

        When the folder of the model's family has no matching version, or its version declares no ``models_from``, the
        version in the ``base`` folder applies.

        Args:
            prompt_id: Identifier of the prompt.
            prompt_version: Version constraint of the request, or ``None`` for the default version.
            model_metadata: The model the prompt runs on. Its family selects the prompt definition.

        Returns:
            The feature setting that lists the models of the version, or ``None`` when the version does not declare
            one or the registry cannot resolve it.
        """
        return None

    def get_on_behalf(
        self,
        # TODO: We should allow only `CloudConnectorUser` in the future.
        # https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/issues/1224
        user: StarletteUser | CloudConnectorUser,
        prompt_id: str,
        prompt_version: Optional[str] = None,
        model_metadata: Optional[TypeModelMetadata] = None,
        internal_event_category=__name__,
        tools: Optional[List[BaseTool]] = None,
        is_graph_node: bool = False,
        unit_primitive: Optional[GitLabUnitPrimitive] = None,
        track_event: bool = True,
        disallowed_issuers: Optional[list[str]] = None,
        **kwargs: Any,
    ) -> Prompt:
        if not model_metadata:
            model_metadata = current_model_metadata_context.get()

        if model_metadata and isinstance(user, StarletteUser):
            model_metadata.add_user(user)

        prompt = self.get(
            prompt_id,
            prompt_version,
            model_metadata,
            tools,
            is_graph_node=is_graph_node,
            **kwargs,
        )
        prompt.set_limits(self.model_limits)

        # Callers may authorize against a different unit primitive than the prompt's declared
        # one (e.g. the Duo Core code-review carve-out re-authorizes the shared chat/react
        # prompt against duo_chat instead of duo_classic_chat).
        authorized_unit_primitive = unit_primitive or prompt.unit_primitive

        if not user.can(
            authorized_unit_primitive, disallowed_issuers=disallowed_issuers
        ):
            raise WrongUnitPrimitives

        # Only record internal events once we know the user has access to the Unit Primitive
        if track_event:
            self.track_request(authorized_unit_primitive, internal_event_category)

        return prompt

    def track_request(
        self, unit_primitive: GitLabUnitPrimitive | str, internal_event_category: str
    ) -> None:
        """Record the internal event of a request for ``unit_primitive``.

        ``get_on_behalf`` records it unless the caller passes ``track_event=False``. A caller that can still refuse the
        request after ``get_on_behalf`` passes ``track_event=False``, and records the request once it serves it.

        Args:
            unit_primitive: The unit primitive that the request was authorized for.
            internal_event_category: The category of the internal event.
        """
        self.internal_event_client.track_event(
            f"request_{unit_primitive}", category=internal_event_category
        )

    @classmethod
    def _required_variables(cls, prompt_format: PromptTemplateFormat) -> set[str]:
        """The variables an author must provide for a prompt, whichever format it declares.

        Every source's variables, minus the ones the engine passes to that source's block. The format marks those on
        the source itself, so this reads no block names.

        Args:
            prompt_format: The prompt's declared format.

        Returns:
            Flat set of variable names, ``{% include %}`` directives followed recursively.
        """
        variables: set[str] = set()
        for source in prompt_format.sources():
            variables.update(
                cls._collect_jinja2_variables(source.text) - source.provided_by_engine
            )

        return variables

    @staticmethod
    def _collect_jinja2_variables(template: str) -> set[str]:
        """Recursively extract all undeclared Jinja2 variables from *template*.

        Follows ``{% include %}`` directives transitively, tracking visited
        template names to avoid infinite loops. Use this instead of the
        module-level ``_get_jinja2_variables_from_template`` when you need
        full recursive resolution across nested partials.

        Args:
            template: A Jinja2 template string.

        Returns:
            Flat set of all variable names referenced in *template* and any
            templates it includes transitively.
        """
        return _cached_variables(
            template,
            _jinja2_variables_recursive_cache,
            _parse_jinja2_variables_recursively,
        )

    async def validate_model(self, model: str):

        llm_def = ModelSelectionConfig.instance().get_model(model)

        if llm_def.model_class_provider == ModelClassProvider.LITE_LLM_EMBEDDING:
            log.info("Skipping validation for embedding model", model=model)
            if self.validations is not None:
                self.validations.add(model)
            return

        log.info("Validating default model", model=model)

        config = get_config()
        model_metadata = resolve_provider_aware_metadata(
            llm_def,
            provider_keys=config.model_keys.model_dump(),
            fireworks_api_base_url=config.fireworks_api_base_url,
            mock_model_responses=config.mock_model_responses,
        )

        prompt = self.get(
            "model_configuration/check",
            None,
            model_metadata=model_metadata,
        )

        await prompt.ainvoke({})

        if self.validations is not None:
            # Persist validations so we don't incur in multiple 3rd party LLM calls from multiple invocations
            self.validations.add(model)

    async def validate_default_models(
        self, unit_primitive: GitLabUnitPrimitive | None = None
    ) -> bool:
        model_selection_config = ModelSelectionConfig.instance()

        if self.validations is None:
            self.validations = set()

        # Collect invocations to execute them in parallel
        tasks = []
        models_visited = set()

        for unit_primitive_config in model_selection_config.get_unit_primitive_config():
            for model in unit_primitive_config.default_model_identifiers:
                if model in models_visited:
                    continue

                models_visited.add(model)

                if model in self.validations or (
                    unit_primitive
                    and unit_primitive not in unit_primitive_config.unit_primitives
                ):
                    continue

                tasks.append(self.validate_model(model))

        with tracing_context(enabled=False):
            await asyncio.gather(*tasks)

        return True
