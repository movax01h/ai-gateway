import json
from typing import Optional

from langchain_core.tools import ToolException

from ai_gateway.model_selection.errors import ModelBoundaryRefusal

GENERIC_WORKFLOW_ERROR_MESSAGE = (
    "There was an error processing your request in the"
    " Duo Agent Platform, please contact support if"
    " the issue persists."
)


BOUNDARY_TOKEN_EXPIRED_MESSAGE = (
    "This run stopped because its session expired. Start it again to continue"
    " under your organization's current Model governance settings."
)
BOUNDARY_TOKEN_EXPIRED_DETAILS = json.dumps(
    {
        "error": "model_boundary_session_expired",
        "message": BOUNDARY_TOKEN_EXPIRED_MESSAGE,
    },
    separators=(",", ":"),
)


class NotifiableException(Exception):
    pass


class UnrecoverableWorkflowException(NotifiableException):
    """Raised when a session can never be executed again, whatever the client does.

    Unlike a generic failure this is a *rejection*: the session is already in a terminal-by-nature condition (e.g. its
    checkpoints have passed the retention window), so the run never starts. Callers must therefore track it as
    ``WORKFLOW_REJECT`` and must not drive a ``drop`` status event — there is no execution to fail.

    It is a ``NotifiableException`` because the message explains to the user what to do next and is safe to display
    verbatim.
    """


class NamespaceLevelWorkflowNotSupportedException(NotifiableException):
    """Raised when a workflow doesn't support namespace-level execution."""

    def __init__(self):
        super().__init__(
            "This feature is only available at the project level. Please try again from within a specific project."
        )


class TierAccessDeniedException(ToolException):
    """User's GitLab tier is insufficient for the requested feature."""

    def __init__(
        self,
        required_plan: str | None,
        feature: str,
        message: str | None = None,
    ):
        self.required_plan = required_plan
        self.feature = feature
        plan_display = required_plan.capitalize() if required_plan else "higher"
        super().__init__(
            message or f"This feature requires a {plan_display} GitLab subscription."
        )


class WorkflowTokenRejectedError(Exception):
    """The token does not authorize the requested workflow, so the run is rejected before any work.

    Raised as the ``__cause__`` of a ``NotifiableException`` so the user sees a safe message while the server maps
    this class to ``PERMISSION_DENIED`` with ``details``. Unlike ``UnrecoverableWorkflowException`` the session is
    dropped: Rails still holds it as runnable, and a silent exit is what made the rejection look like a normal end.

    Attributes:
        details: The gRPC status detail, fixed text written by the server.
        drop_reason: The reason recorded on the Rails row when it is dropped.
        user_message: The safe text shown to the user, raised as the ``NotifiableException`` message. A subclass for
            a different rejection overrides it while reusing the same reject-and-drop path.
    """

    drop_reason = "token_rejected"
    user_message = (
        "This session was blocked because its token does not belong to it."
        " Start a new session."
    )

    def __init__(self, details: str) -> None:
        super().__init__(details)
        self.details = details


class ModelBoundaryRejectedError(WorkflowTokenRejectedError):
    """The model boundary refuses a model the run would use, so the run is rejected before any work.

    The person sees the refusal's sentence, and the gRPC details carry the refusal body as JSON.
    """

    drop_reason = "api_reported"

    def __init__(self, refusal: ModelBoundaryRefusal) -> None:
        super().__init__(json.dumps(refusal.body(), separators=(",", ":")))
        self.refusal = refusal
        self.user_message = refusal.message

    def __repr__(self) -> str:
        # Only the rule: the body names the level that refused (a group or project path) and the model, and a repr can
        # reach product analytics. The body stays the exception's text, for the gRPC details.
        return f"{type(self).__name__}(rule={self.refusal.rule!r})"


def find_model_boundary_refusal(
    error: Optional[BaseException],
) -> Optional[ModelBoundaryRefusal]:
    """Return the first ModelBoundaryRefusal in the error's explicit cause chain, if any.

    A run rejected before it starts carries its refusal on the ModelBoundaryRejectedError rather than as a cause.
    """
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        if isinstance(error, ModelBoundaryRefusal):
            return error
        if isinstance(error, ModelBoundaryRejectedError):
            return error.refusal
        seen.add(id(error))
        error = error.__cause__
    return None


class InvalidWorkflowIdException(Exception):
    """Raised when a workflow ID is invalid or not found."""


class CheckpointFetchError(Exception):
    """Raised when fetching a checkpoint from the Rails API fails.

    A distinct type lets callers tell a checkpoint-fetch failure apart from other runtime errors.
    """


class CheckpointSaveError(Exception):
    """Raised when the Rails API rejects a checkpoint POST, or the executor got no response for it.

    A distinct type lets callers tell a checkpoint-save failure apart from other runtime errors.
    """


class CheckpointAccessDeniedError(CheckpointSaveError):
    """Raised when GitLab refuses a checkpoint POST with 401 or 403.

    The session lost access, for example because GitLab Duo was turned off for its namespace, so no later checkpoint can
    save either.
    """


class CheckpointRefusedError(CheckpointSaveError):
    """Raised when GitLab answers 409 to a checkpoint POST that names mailbox messages.

    A message was handed back because the session was stopped, so the saver stops the run as a stop request does.
    """


class RunNotAdmittedError(Exception):
    """Raised when a run that the flow never admitted tries to write to the session.

    With ``dap_send_entry_status_on_admission``, Rails hears an entry only once the flow admits its run
    (``GitLabWorkflow.admit``). A write before then would move the checkpoint tip while Rails kept its status, and the
    next entry would be classified from a tip that Rails doesn't know about, so ``GitLabWorkflow`` refuses it.

    Only ``persist_error_to_ui_chat_log`` expects this error, for the failure of a run that ended before it was
    admitted. Anywhere else it is a bug, and it must fail loudly.
    """


class EnvelopeVersionMismatchException(Exception):
    """Raised when an additional context envelope version does not satisfy the flow's constraint.

    This exception is raised during flow initialisation when the version field
    carried by an incoming envelope does not satisfy the semver constraint declared
    in the flow YAML configuration.  It is mapped to a ``FAILED_PRECONDITION``
    gRPC status so that callers receive a clear, actionable error rather than a
    generic ``INTERNAL`` failure.
    """


class WorkflowAlreadyFinishedException(Exception):
    """Raised when a run is requested for a session Rails already reports as ``finished``.

    Rails' state machine has no transition out of ``finished``, so the ``retry``
    event that any non-``created`` session would otherwise send is rejected with
    an HTTP 400 (``BadStatusEvent``) and surfaces to the caller as an
    ``INTERNAL`` gRPC error.  There is nothing left to execute, so this is not a
    failure: no status event is sent, the graph never starts, the Rails state is
    left untouched, and the RPC ends with ``OK``.
    """


class InvalidRequestException(Exception):
    """Raised when a workflow request contains invalid input and cannot be processed.

    Unlike most workflow errors, this exception must NOT transition the workflow
    to ``FAILED`` in Rails — the workflow state should remain unchanged so the
    user can correct their input and retry.  The gRPC call is terminated with
    ``INVALID_ARGUMENT`` so the caller receives a clear, actionable signal that
    the request was rejected due to bad input, without needing to inspect the
    session state further.

    The distinction from ``FAILED_PRECONDITION`` is intentional: the problem is
    the *input itself* (e.g. an empty goal on resume), not the state of the
    system.  ``INVALID_ARGUMENT`` is the correct gRPC status for arguments that
    are problematic regardless of system state.

    The ``message`` argument should describe the specific reason the request was
    rejected, as it is surfaced directly to the caller via the gRPC status detail.
    """


class NotifiableAgentException(Exception):
    """Exception raised in the agent platform whose safe, user-facing message is surfaced in the UI.

    Use this exception when you need to communicate a safe, human-readable error to the end user
    while keeping sensitive debugging context (tokens, internal hostnames, stack traces, tool
    outputs) strictly server-side.

    Args:
        ui_message: A static or templated string that is safe to display to end users.
            Must **not** contain interpolated values from network responses, tool outputs,
            secrets, or LLM responses.
        internal_detail: Optional additional context logged server-side only.
            This value is never sent to the UI.
    """

    def __init__(self, ui_message: str, internal_detail: str | None = None) -> None:
        super().__init__(ui_message)
        self.ui_message = ui_message
        self.internal_detail = internal_detail


TOOL_BLOCKED_BY_ADMINISTRATOR_RESULT = (
    "An administrator blocked the {tool_name} tool, so it cannot be used. "
    "Tell the user it is blocked and continue without it."
)


class ToolBlockedByAdministratorError(NotifiableAgentException):
    """Raised when the agent calls a tool that governance deny rules removed from its toolset.

    Halts the flow with a static UI message. The denied tool names stay server-side.

    Args:
        tool_names: Names of the denied tools the agent called. Logged server-side only.
    """

    UI_MESSAGE = (
        "This flow stopped because an administrator blocked a tool it tried to use."
    )
    INTERNAL_DETAIL_LABEL = "Denied tools called"

    def __init__(self, tool_names: list[str]) -> None:
        super().__init__(
            self.UI_MESSAGE,
            internal_detail=f"{self.INTERNAL_DETAIL_LABEL}: {', '.join(tool_names)}",
        )
        self.tool_names = tool_names


class RequiredToolBlockedByAdministratorError(ToolBlockedByAdministratorError):
    """Raised when governance deny rules removed a tool that a flow step cannot run without.

    Unlike its parent, no call was attempted: the flow stops while it is built, because the step has no other tool to
    fall back on.
    """

    UI_MESSAGE = "This flow stopped because an administrator blocked a tool it needs."
    INTERNAL_DETAIL_LABEL = "Denied tools required by a step"


class ToolApprovalUnavailableError(NotifiableAgentException):
    """Raised when a tool needs approval in a session that cannot prompt a human.

    A non-interactive flow has no one to answer an approval request, so rather than parking on
    ``interrupt()`` forever the flow halts with a static UI message. The tool names stay server-side.

    Args:
        tool_names: Names of the tools that needed approval. Logged server-side only.
    """

    UI_MESSAGE = (
        "This flow stopped because a tool it tried to use needs approval, "
        "and no one is available to approve it here."
    )

    def __init__(self, tool_names: list[str]) -> None:
        super().__init__(
            self.UI_MESSAGE,
            internal_detail=f"Tools needing approval with no approver: {', '.join(tool_names)}",
        )
        self.tool_names = tool_names


class ModelRefusalError(NotifiableAgentException):
    """Raised when the model ends its turn with a refusal (``stop_reason: "refusal"``).

    A refused turn carries no answer, so treating it as the final answer reports an empty success. The content that
    triggered the refusal stays in the conversation history, so a reply in the same session is refused again: the flow
    halts with a static UI message instead.

    Args:
        internal_detail: Where the refusal happened and its category, if the provider sent one. Logged server-side
            only.
    """

    UI_MESSAGE = (
        "The model declined to continue this conversation, so this session stopped. "
        "Start a new session, and leave out the content that may have caused the refusal."
    )

    def __init__(self, internal_detail: str) -> None:
        super().__init__(self.UI_MESSAGE, internal_detail=internal_detail)
