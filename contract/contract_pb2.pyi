from google.protobuf import struct_pb2 as _struct_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class AgentMode(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    AGENT_MODE_UNSPECIFIED: _ClassVar[AgentMode]
    AGENT_MODE_BUILD: _ClassVar[AgentMode]
    AGENT_MODE_PLAN: _ClassVar[AgentMode]
    AGENT_MODE_AUTO: _ClassVar[AgentMode]
AGENT_MODE_UNSPECIFIED: AgentMode
AGENT_MODE_BUILD: AgentMode
AGENT_MODE_PLAN: AgentMode
AGENT_MODE_AUTO: AgentMode

class ClientEvent(_message.Message):
    __slots__ = ("startRequest", "actionResponse", "heartbeat", "stopWorkflow")
    STARTREQUEST_FIELD_NUMBER: _ClassVar[int]
    ACTIONRESPONSE_FIELD_NUMBER: _ClassVar[int]
    HEARTBEAT_FIELD_NUMBER: _ClassVar[int]
    STOPWORKFLOW_FIELD_NUMBER: _ClassVar[int]
    startRequest: StartWorkflowRequest
    actionResponse: ActionResponse
    heartbeat: HeartbeatRequest
    stopWorkflow: StopWorkflowRequest
    def __init__(self, startRequest: _Optional[_Union[StartWorkflowRequest, _Mapping]] = ..., actionResponse: _Optional[_Union[ActionResponse, _Mapping]] = ..., heartbeat: _Optional[_Union[HeartbeatRequest, _Mapping]] = ..., stopWorkflow: _Optional[_Union[StopWorkflowRequest, _Mapping]] = ...) -> None: ...

class StartWorkflowRequest(_message.Message):
    __slots__ = ("clientVersion", "workflowID", "workflowDefinition", "goal", "workflowMetadata", "clientCapabilities", "mcpTools", "additional_context", "approval", "flowConfig", "flowConfigSchemaVersion", "preapproved_tools", "flowConfigId", "flowVersion", "streaming", "resume_checkpoint_ts", "catalog_items", "fetch_flow_config", "agent_mode")
    CLIENTVERSION_FIELD_NUMBER: _ClassVar[int]
    WORKFLOWID_FIELD_NUMBER: _ClassVar[int]
    WORKFLOWDEFINITION_FIELD_NUMBER: _ClassVar[int]
    GOAL_FIELD_NUMBER: _ClassVar[int]
    WORKFLOWMETADATA_FIELD_NUMBER: _ClassVar[int]
    CLIENTCAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    MCPTOOLS_FIELD_NUMBER: _ClassVar[int]
    ADDITIONAL_CONTEXT_FIELD_NUMBER: _ClassVar[int]
    APPROVAL_FIELD_NUMBER: _ClassVar[int]
    FLOWCONFIG_FIELD_NUMBER: _ClassVar[int]
    FLOWCONFIGSCHEMAVERSION_FIELD_NUMBER: _ClassVar[int]
    PREAPPROVED_TOOLS_FIELD_NUMBER: _ClassVar[int]
    FLOWCONFIGID_FIELD_NUMBER: _ClassVar[int]
    FLOWVERSION_FIELD_NUMBER: _ClassVar[int]
    STREAMING_FIELD_NUMBER: _ClassVar[int]
    RESUME_CHECKPOINT_TS_FIELD_NUMBER: _ClassVar[int]
    CATALOG_ITEMS_FIELD_NUMBER: _ClassVar[int]
    FETCH_FLOW_CONFIG_FIELD_NUMBER: _ClassVar[int]
    AGENT_MODE_FIELD_NUMBER: _ClassVar[int]
    clientVersion: str
    workflowID: str
    workflowDefinition: str
    goal: str
    workflowMetadata: str
    clientCapabilities: _containers.RepeatedScalarFieldContainer[str]
    mcpTools: _containers.RepeatedCompositeFieldContainer[McpTool]
    additional_context: _containers.RepeatedCompositeFieldContainer[AdditionalContext]
    approval: Approval
    flowConfig: _struct_pb2.Struct
    flowConfigSchemaVersion: str
    preapproved_tools: _containers.RepeatedScalarFieldContainer[str]
    flowConfigId: str
    flowVersion: str
    streaming: bool
    resume_checkpoint_ts: str
    catalog_items: CatalogItems
    fetch_flow_config: bool
    agent_mode: AgentMode
    def __init__(self, clientVersion: _Optional[str] = ..., workflowID: _Optional[str] = ..., workflowDefinition: _Optional[str] = ..., goal: _Optional[str] = ..., workflowMetadata: _Optional[str] = ..., clientCapabilities: _Optional[_Iterable[str]] = ..., mcpTools: _Optional[_Iterable[_Union[McpTool, _Mapping]]] = ..., additional_context: _Optional[_Iterable[_Union[AdditionalContext, _Mapping]]] = ..., approval: _Optional[_Union[Approval, _Mapping]] = ..., flowConfig: _Optional[_Union[_struct_pb2.Struct, _Mapping]] = ..., flowConfigSchemaVersion: _Optional[str] = ..., preapproved_tools: _Optional[_Iterable[str]] = ..., flowConfigId: _Optional[str] = ..., flowVersion: _Optional[str] = ..., streaming: bool = ..., resume_checkpoint_ts: _Optional[str] = ..., catalog_items: _Optional[_Union[CatalogItems, _Mapping]] = ..., fetch_flow_config: bool = ..., agent_mode: _Optional[_Union[AgentMode, str]] = ...) -> None: ...

class CatalogItems(_message.Message):
    __slots__ = ("catalog_items_v1",)
    CATALOG_ITEMS_V1_FIELD_NUMBER: _ClassVar[int]
    catalog_items_v1: CatalogItemsV1
    def __init__(self, catalog_items_v1: _Optional[_Union[CatalogItemsV1, _Mapping]] = ...) -> None: ...

class CatalogItemsV1(_message.Message):
    __slots__ = ("workspace_agents",)
    WORKSPACE_AGENTS_FIELD_NUMBER: _ClassVar[int]
    workspace_agents: _containers.RepeatedCompositeFieldContainer[WorkspaceAgent]
    def __init__(self, workspace_agents: _Optional[_Iterable[_Union[WorkspaceAgent, _Mapping]]] = ...) -> None: ...

class WorkspaceAgent(_message.Message):
    __slots__ = ("name", "description", "toolset", "prompt")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    TOOLSET_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    name: str
    description: str
    toolset: _containers.RepeatedScalarFieldContainer[str]
    prompt: str
    def __init__(self, name: _Optional[str] = ..., description: _Optional[str] = ..., toolset: _Optional[_Iterable[str]] = ..., prompt: _Optional[str] = ...) -> None: ...

class PullAiCatalogItems(_message.Message):
    __slots__ = ("workspace_agents",)
    WORKSPACE_AGENTS_FIELD_NUMBER: _ClassVar[int]
    workspace_agents: bool
    def __init__(self, workspace_agents: bool = ...) -> None: ...

class AiCatalogItems(_message.Message):
    __slots__ = ("status_code", "error", "skipped_reason", "ai_catalog_agents", "workspace_agents")
    STATUS_CODE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    SKIPPED_REASON_FIELD_NUMBER: _ClassVar[int]
    AI_CATALOG_AGENTS_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_AGENTS_FIELD_NUMBER: _ClassVar[int]
    status_code: int
    error: str
    skipped_reason: str
    ai_catalog_agents: _containers.RepeatedCompositeFieldContainer[AiCatalogAgent]
    workspace_agents: _containers.RepeatedCompositeFieldContainer[WorkspaceAgent]
    def __init__(self, status_code: _Optional[int] = ..., error: _Optional[str] = ..., skipped_reason: _Optional[str] = ..., ai_catalog_agents: _Optional[_Iterable[_Union[AiCatalogAgent, _Mapping]]] = ..., workspace_agents: _Optional[_Iterable[_Union[WorkspaceAgent, _Mapping]]] = ...) -> None: ...

class AiCatalogAgent(_message.Message):
    __slots__ = ("item_id", "version", "name", "description", "prompt", "toolset", "error")
    ITEM_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    NAME_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    PROMPT_FIELD_NUMBER: _ClassVar[int]
    TOOLSET_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    item_id: str
    version: str
    name: str
    description: str
    prompt: str
    toolset: _containers.RepeatedScalarFieldContainer[str]
    error: str
    def __init__(self, item_id: _Optional[str] = ..., version: _Optional[str] = ..., name: _Optional[str] = ..., description: _Optional[str] = ..., prompt: _Optional[str] = ..., toolset: _Optional[_Iterable[str]] = ..., error: _Optional[str] = ...) -> None: ...

class ActionResponse(_message.Message):
    __slots__ = ("requestID", "plainTextResponse", "httpResponse", "scheduleNotificationResponse", "imageResponse", "aiCatalogItems")
    REQUESTID_FIELD_NUMBER: _ClassVar[int]
    PLAINTEXTRESPONSE_FIELD_NUMBER: _ClassVar[int]
    HTTPRESPONSE_FIELD_NUMBER: _ClassVar[int]
    SCHEDULENOTIFICATIONRESPONSE_FIELD_NUMBER: _ClassVar[int]
    IMAGERESPONSE_FIELD_NUMBER: _ClassVar[int]
    AICATALOGITEMS_FIELD_NUMBER: _ClassVar[int]
    requestID: str
    plainTextResponse: PlainTextResponse
    httpResponse: HttpResponse
    scheduleNotificationResponse: ScheduleNotificationResponse
    imageResponse: ImageResponse
    aiCatalogItems: AiCatalogItems
    def __init__(self, requestID: _Optional[str] = ..., plainTextResponse: _Optional[_Union[PlainTextResponse, _Mapping]] = ..., httpResponse: _Optional[_Union[HttpResponse, _Mapping]] = ..., scheduleNotificationResponse: _Optional[_Union[ScheduleNotificationResponse, _Mapping]] = ..., imageResponse: _Optional[_Union[ImageResponse, _Mapping]] = ..., aiCatalogItems: _Optional[_Union[AiCatalogItems, _Mapping]] = ...) -> None: ...

class HeartbeatRequest(_message.Message):
    __slots__ = ("timestamp",)
    TIMESTAMP_FIELD_NUMBER: _ClassVar[int]
    timestamp: int
    def __init__(self, timestamp: _Optional[int] = ...) -> None: ...

class StopWorkflowRequest(_message.Message):
    __slots__ = ("reason",)
    REASON_FIELD_NUMBER: _ClassVar[int]
    reason: str
    def __init__(self, reason: _Optional[str] = ...) -> None: ...

class PlainTextResponse(_message.Message):
    __slots__ = ("response", "error")
    RESPONSE_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    response: str
    error: str
    def __init__(self, response: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...

class HttpResponse(_message.Message):
    __slots__ = ("headers", "statusCode", "body", "error")
    class HeadersEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: str
        def __init__(self, key: _Optional[str] = ..., value: _Optional[str] = ...) -> None: ...
    HEADERS_FIELD_NUMBER: _ClassVar[int]
    STATUSCODE_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    ERROR_FIELD_NUMBER: _ClassVar[int]
    headers: _containers.ScalarMap[str, str]
    statusCode: int
    body: str
    error: str
    def __init__(self, headers: _Optional[_Mapping[str, str]] = ..., statusCode: _Optional[int] = ..., body: _Optional[str] = ..., error: _Optional[str] = ...) -> None: ...

class ScheduleNotificationResponse(_message.Message):
    __slots__ = ("accepted", "reason", "fires_at")
    ACCEPTED_FIELD_NUMBER: _ClassVar[int]
    REASON_FIELD_NUMBER: _ClassVar[int]
    FIRES_AT_FIELD_NUMBER: _ClassVar[int]
    accepted: bool
    reason: str
    fires_at: str
    def __init__(self, accepted: bool = ..., reason: _Optional[str] = ..., fires_at: _Optional[str] = ...) -> None: ...

class ImageResponse(_message.Message):
    __slots__ = ("mime_type", "data")
    MIME_TYPE_FIELD_NUMBER: _ClassVar[int]
    DATA_FIELD_NUMBER: _ClassVar[int]
    mime_type: str
    data: bytes
    def __init__(self, mime_type: _Optional[str] = ..., data: _Optional[bytes] = ...) -> None: ...

class Action(_message.Message):
    __slots__ = ("requestID", "runCommand", "runHTTPRequest", "runReadFile", "runWriteFile", "runGitCommand", "runEditFile", "newCheckpoint", "listDirectory", "grep", "findFiles", "runMCPTool", "mkdir", "runReadFiles", "runShellCommand", "trackLlmCallForSelfHosted", "scheduleNotification", "pullAiCatalogItems")
    REQUESTID_FIELD_NUMBER: _ClassVar[int]
    RUNCOMMAND_FIELD_NUMBER: _ClassVar[int]
    RUNHTTPREQUEST_FIELD_NUMBER: _ClassVar[int]
    RUNREADFILE_FIELD_NUMBER: _ClassVar[int]
    RUNWRITEFILE_FIELD_NUMBER: _ClassVar[int]
    RUNGITCOMMAND_FIELD_NUMBER: _ClassVar[int]
    RUNEDITFILE_FIELD_NUMBER: _ClassVar[int]
    NEWCHECKPOINT_FIELD_NUMBER: _ClassVar[int]
    LISTDIRECTORY_FIELD_NUMBER: _ClassVar[int]
    GREP_FIELD_NUMBER: _ClassVar[int]
    FINDFILES_FIELD_NUMBER: _ClassVar[int]
    RUNMCPTOOL_FIELD_NUMBER: _ClassVar[int]
    MKDIR_FIELD_NUMBER: _ClassVar[int]
    RUNREADFILES_FIELD_NUMBER: _ClassVar[int]
    RUNSHELLCOMMAND_FIELD_NUMBER: _ClassVar[int]
    TRACKLLMCALLFORSELFHOSTED_FIELD_NUMBER: _ClassVar[int]
    SCHEDULENOTIFICATION_FIELD_NUMBER: _ClassVar[int]
    PULLAICATALOGITEMS_FIELD_NUMBER: _ClassVar[int]
    requestID: str
    runCommand: RunCommandAction
    runHTTPRequest: RunHTTPRequest
    runReadFile: ReadFile
    runWriteFile: WriteFile
    runGitCommand: RunGitCommand
    runEditFile: EditFile
    newCheckpoint: NewCheckpoint
    listDirectory: ListDirectory
    grep: Grep
    findFiles: FindFiles
    runMCPTool: RunMCPTool
    mkdir: Mkdir
    runReadFiles: ReadFiles
    runShellCommand: RunShellCommand
    trackLlmCallForSelfHosted: TrackLlmCallForSelfHosted
    scheduleNotification: ScheduleNotification
    pullAiCatalogItems: PullAiCatalogItems
    def __init__(self, requestID: _Optional[str] = ..., runCommand: _Optional[_Union[RunCommandAction, _Mapping]] = ..., runHTTPRequest: _Optional[_Union[RunHTTPRequest, _Mapping]] = ..., runReadFile: _Optional[_Union[ReadFile, _Mapping]] = ..., runWriteFile: _Optional[_Union[WriteFile, _Mapping]] = ..., runGitCommand: _Optional[_Union[RunGitCommand, _Mapping]] = ..., runEditFile: _Optional[_Union[EditFile, _Mapping]] = ..., newCheckpoint: _Optional[_Union[NewCheckpoint, _Mapping]] = ..., listDirectory: _Optional[_Union[ListDirectory, _Mapping]] = ..., grep: _Optional[_Union[Grep, _Mapping]] = ..., findFiles: _Optional[_Union[FindFiles, _Mapping]] = ..., runMCPTool: _Optional[_Union[RunMCPTool, _Mapping]] = ..., mkdir: _Optional[_Union[Mkdir, _Mapping]] = ..., runReadFiles: _Optional[_Union[ReadFiles, _Mapping]] = ..., runShellCommand: _Optional[_Union[RunShellCommand, _Mapping]] = ..., trackLlmCallForSelfHosted: _Optional[_Union[TrackLlmCallForSelfHosted, _Mapping]] = ..., scheduleNotification: _Optional[_Union[ScheduleNotification, _Mapping]] = ..., pullAiCatalogItems: _Optional[_Union[PullAiCatalogItems, _Mapping]] = ...) -> None: ...

class ScheduleNotification(_message.Message):
    __slots__ = ("task_id", "condition", "message")
    TASK_ID_FIELD_NUMBER: _ClassVar[int]
    CONDITION_FIELD_NUMBER: _ClassVar[int]
    MESSAGE_FIELD_NUMBER: _ClassVar[int]
    task_id: str
    condition: str
    message: str
    def __init__(self, task_id: _Optional[str] = ..., condition: _Optional[str] = ..., message: _Optional[str] = ...) -> None: ...

class TrackLlmCallForSelfHosted(_message.Message):
    __slots__ = ("workflowID", "featureQualifiedName", "featureAiCatalogItem", "sourceType")
    WORKFLOWID_FIELD_NUMBER: _ClassVar[int]
    FEATUREQUALIFIEDNAME_FIELD_NUMBER: _ClassVar[int]
    FEATUREAICATALOGITEM_FIELD_NUMBER: _ClassVar[int]
    SOURCETYPE_FIELD_NUMBER: _ClassVar[int]
    workflowID: str
    featureQualifiedName: str
    featureAiCatalogItem: bool
    sourceType: str
    def __init__(self, workflowID: _Optional[str] = ..., featureQualifiedName: _Optional[str] = ..., featureAiCatalogItem: bool = ..., sourceType: _Optional[str] = ...) -> None: ...

class RunShellCommand(_message.Message):
    __slots__ = ("command", "timeout")
    COMMAND_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_FIELD_NUMBER: _ClassVar[int]
    command: str
    timeout: int
    def __init__(self, command: _Optional[str] = ..., timeout: _Optional[int] = ...) -> None: ...

class RunCommandAction(_message.Message):
    __slots__ = ("program", "arguments", "flags", "timeout")
    PROGRAM_FIELD_NUMBER: _ClassVar[int]
    ARGUMENTS_FIELD_NUMBER: _ClassVar[int]
    FLAGS_FIELD_NUMBER: _ClassVar[int]
    TIMEOUT_FIELD_NUMBER: _ClassVar[int]
    program: str
    arguments: _containers.RepeatedScalarFieldContainer[str]
    flags: _containers.RepeatedScalarFieldContainer[str]
    timeout: int
    def __init__(self, program: _Optional[str] = ..., arguments: _Optional[_Iterable[str]] = ..., flags: _Optional[_Iterable[str]] = ..., timeout: _Optional[int] = ...) -> None: ...

class ReadFile(_message.Message):
    __slots__ = ("filepath", "limit", "offset")
    FILEPATH_FIELD_NUMBER: _ClassVar[int]
    LIMIT_FIELD_NUMBER: _ClassVar[int]
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    filepath: str
    limit: int
    offset: int
    def __init__(self, filepath: _Optional[str] = ..., limit: _Optional[int] = ..., offset: _Optional[int] = ...) -> None: ...

class ReadFiles(_message.Message):
    __slots__ = ("filepaths",)
    FILEPATHS_FIELD_NUMBER: _ClassVar[int]
    filepaths: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, filepaths: _Optional[_Iterable[str]] = ...) -> None: ...

class WriteFile(_message.Message):
    __slots__ = ("filepath", "contents")
    FILEPATH_FIELD_NUMBER: _ClassVar[int]
    CONTENTS_FIELD_NUMBER: _ClassVar[int]
    filepath: str
    contents: str
    def __init__(self, filepath: _Optional[str] = ..., contents: _Optional[str] = ...) -> None: ...

class EditFile(_message.Message):
    __slots__ = ("filepath", "oldString", "newString")
    FILEPATH_FIELD_NUMBER: _ClassVar[int]
    OLDSTRING_FIELD_NUMBER: _ClassVar[int]
    NEWSTRING_FIELD_NUMBER: _ClassVar[int]
    filepath: str
    oldString: str
    newString: str
    def __init__(self, filepath: _Optional[str] = ..., oldString: _Optional[str] = ..., newString: _Optional[str] = ...) -> None: ...

class RunHTTPRequest(_message.Message):
    __slots__ = ("method", "path", "body")
    METHOD_FIELD_NUMBER: _ClassVar[int]
    PATH_FIELD_NUMBER: _ClassVar[int]
    BODY_FIELD_NUMBER: _ClassVar[int]
    method: str
    path: str
    body: str
    def __init__(self, method: _Optional[str] = ..., path: _Optional[str] = ..., body: _Optional[str] = ...) -> None: ...

class RunGitCommand(_message.Message):
    __slots__ = ("command", "arguments", "repository_url")
    COMMAND_FIELD_NUMBER: _ClassVar[int]
    ARGUMENTS_FIELD_NUMBER: _ClassVar[int]
    REPOSITORY_URL_FIELD_NUMBER: _ClassVar[int]
    command: str
    arguments: str
    repository_url: str
    def __init__(self, command: _Optional[str] = ..., arguments: _Optional[str] = ..., repository_url: _Optional[str] = ...) -> None: ...

class GenerateTokenRequest(_message.Message):
    __slots__ = ("workflowDefinition", "flow_config_id", "flow_config", "workflowID", "flow_version", "flow_config_schema_version")
    WORKFLOWDEFINITION_FIELD_NUMBER: _ClassVar[int]
    FLOW_CONFIG_ID_FIELD_NUMBER: _ClassVar[int]
    FLOW_CONFIG_FIELD_NUMBER: _ClassVar[int]
    WORKFLOWID_FIELD_NUMBER: _ClassVar[int]
    FLOW_VERSION_FIELD_NUMBER: _ClassVar[int]
    FLOW_CONFIG_SCHEMA_VERSION_FIELD_NUMBER: _ClassVar[int]
    workflowDefinition: str
    flow_config_id: str
    flow_config: _struct_pb2.Struct
    workflowID: str
    flow_version: str
    flow_config_schema_version: str
    def __init__(self, workflowDefinition: _Optional[str] = ..., flow_config_id: _Optional[str] = ..., flow_config: _Optional[_Union[_struct_pb2.Struct, _Mapping]] = ..., workflowID: _Optional[str] = ..., flow_version: _Optional[str] = ..., flow_config_schema_version: _Optional[str] = ...) -> None: ...

class GenerateTokenResponse(_message.Message):
    __slots__ = ("token", "expiresAt", "server_capabilities")
    TOKEN_FIELD_NUMBER: _ClassVar[int]
    EXPIRESAT_FIELD_NUMBER: _ClassVar[int]
    SERVER_CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    token: str
    expiresAt: int
    server_capabilities: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, token: _Optional[str] = ..., expiresAt: _Optional[int] = ..., server_capabilities: _Optional[_Iterable[str]] = ...) -> None: ...

class Capability(_message.Message):
    __slots__ = ("name", "metadata")
    NAME_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    name: str
    metadata: str
    def __init__(self, name: _Optional[str] = ..., metadata: _Optional[str] = ...) -> None: ...

class ListCapabilitiesRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ListCapabilitiesResponse(_message.Message):
    __slots__ = ("capabilities",)
    CAPABILITIES_FIELD_NUMBER: _ClassVar[int]
    capabilities: _containers.RepeatedCompositeFieldContainer[Capability]
    def __init__(self, capabilities: _Optional[_Iterable[_Union[Capability, _Mapping]]] = ...) -> None: ...

class ListToolsRequest(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class ListToolsResponse(_message.Message):
    __slots__ = ("tools", "eval_dataset")
    TOOLS_FIELD_NUMBER: _ClassVar[int]
    EVAL_DATASET_FIELD_NUMBER: _ClassVar[int]
    tools: _containers.RepeatedCompositeFieldContainer[_struct_pb2.Struct]
    eval_dataset: _containers.RepeatedCompositeFieldContainer[_struct_pb2.Struct]
    def __init__(self, tools: _Optional[_Iterable[_Union[_struct_pb2.Struct, _Mapping]]] = ..., eval_dataset: _Optional[_Iterable[_Union[_struct_pb2.Struct, _Mapping]]] = ...) -> None: ...

class ListFlowsRequest(_message.Message):
    __slots__ = ("filters",)
    FILTERS_FIELD_NUMBER: _ClassVar[int]
    filters: ListFlowsRequestFilter
    def __init__(self, filters: _Optional[_Union[ListFlowsRequestFilter, _Mapping]] = ...) -> None: ...

class ListFlowsRequestFilter(_message.Message):
    __slots__ = ("flow_identifier", "environment", "version")
    FLOW_IDENTIFIER_FIELD_NUMBER: _ClassVar[int]
    ENVIRONMENT_FIELD_NUMBER: _ClassVar[int]
    VERSION_FIELD_NUMBER: _ClassVar[int]
    flow_identifier: _containers.RepeatedScalarFieldContainer[str]
    environment: _containers.RepeatedScalarFieldContainer[str]
    version: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, flow_identifier: _Optional[_Iterable[str]] = ..., environment: _Optional[_Iterable[str]] = ..., version: _Optional[_Iterable[str]] = ...) -> None: ...

class ListFlowsResponse(_message.Message):
    __slots__ = ("configs",)
    CONFIGS_FIELD_NUMBER: _ClassVar[int]
    configs: _containers.RepeatedCompositeFieldContainer[_struct_pb2.Struct]
    def __init__(self, configs: _Optional[_Iterable[_Union[_struct_pb2.Struct, _Mapping]]] = ...) -> None: ...

class TokenBreakdown(_message.Message):
    __slots__ = ("total_tokens", "max_tokens")
    TOTAL_TOKENS_FIELD_NUMBER: _ClassVar[int]
    MAX_TOKENS_FIELD_NUMBER: _ClassVar[int]
    total_tokens: int
    max_tokens: int
    def __init__(self, total_tokens: _Optional[int] = ..., max_tokens: _Optional[int] = ...) -> None: ...

class NewCheckpoint(_message.Message):
    __slots__ = ("status", "checkpoint", "goal", "errors", "agent_context_usage")
    class AgentContextUsageEntry(_message.Message):
        __slots__ = ("key", "value")
        KEY_FIELD_NUMBER: _ClassVar[int]
        VALUE_FIELD_NUMBER: _ClassVar[int]
        key: str
        value: TokenBreakdown
        def __init__(self, key: _Optional[str] = ..., value: _Optional[_Union[TokenBreakdown, _Mapping]] = ...) -> None: ...
    STATUS_FIELD_NUMBER: _ClassVar[int]
    CHECKPOINT_FIELD_NUMBER: _ClassVar[int]
    GOAL_FIELD_NUMBER: _ClassVar[int]
    ERRORS_FIELD_NUMBER: _ClassVar[int]
    AGENT_CONTEXT_USAGE_FIELD_NUMBER: _ClassVar[int]
    status: str
    checkpoint: str
    goal: str
    errors: _containers.RepeatedScalarFieldContainer[str]
    agent_context_usage: _containers.MessageMap[str, TokenBreakdown]
    def __init__(self, status: _Optional[str] = ..., checkpoint: _Optional[str] = ..., goal: _Optional[str] = ..., errors: _Optional[_Iterable[str]] = ..., agent_context_usage: _Optional[_Mapping[str, TokenBreakdown]] = ...) -> None: ...

class ListDirectory(_message.Message):
    __slots__ = ("directory",)
    DIRECTORY_FIELD_NUMBER: _ClassVar[int]
    directory: str
    def __init__(self, directory: _Optional[str] = ...) -> None: ...

class Grep(_message.Message):
    __slots__ = ("search_directory", "pattern", "case_insensitive")
    SEARCH_DIRECTORY_FIELD_NUMBER: _ClassVar[int]
    PATTERN_FIELD_NUMBER: _ClassVar[int]
    CASE_INSENSITIVE_FIELD_NUMBER: _ClassVar[int]
    search_directory: str
    pattern: str
    case_insensitive: bool
    def __init__(self, search_directory: _Optional[str] = ..., pattern: _Optional[str] = ..., case_insensitive: bool = ...) -> None: ...

class FindFiles(_message.Message):
    __slots__ = ("name_pattern",)
    NAME_PATTERN_FIELD_NUMBER: _ClassVar[int]
    name_pattern: str
    def __init__(self, name_pattern: _Optional[str] = ...) -> None: ...

class Icon(_message.Message):
    __slots__ = ("url", "mime_type", "sizes", "theme")
    URL_FIELD_NUMBER: _ClassVar[int]
    MIME_TYPE_FIELD_NUMBER: _ClassVar[int]
    SIZES_FIELD_NUMBER: _ClassVar[int]
    THEME_FIELD_NUMBER: _ClassVar[int]
    url: str
    mime_type: str
    sizes: _containers.RepeatedScalarFieldContainer[str]
    theme: str
    def __init__(self, url: _Optional[str] = ..., mime_type: _Optional[str] = ..., sizes: _Optional[_Iterable[str]] = ..., theme: _Optional[str] = ...) -> None: ...

class ToolAnnotations(_message.Message):
    __slots__ = ("title", "read_only_hint", "destructive_hint", "idempotent_hint", "open_world_hint")
    TITLE_FIELD_NUMBER: _ClassVar[int]
    READ_ONLY_HINT_FIELD_NUMBER: _ClassVar[int]
    DESTRUCTIVE_HINT_FIELD_NUMBER: _ClassVar[int]
    IDEMPOTENT_HINT_FIELD_NUMBER: _ClassVar[int]
    OPEN_WORLD_HINT_FIELD_NUMBER: _ClassVar[int]
    title: str
    read_only_hint: bool
    destructive_hint: bool
    idempotent_hint: bool
    open_world_hint: bool
    def __init__(self, title: _Optional[str] = ..., read_only_hint: bool = ..., destructive_hint: bool = ..., idempotent_hint: bool = ..., open_world_hint: bool = ...) -> None: ...

class McpTool(_message.Message):
    __slots__ = ("name", "description", "inputSchema", "icons", "annotations", "trusted", "client_injected")
    NAME_FIELD_NUMBER: _ClassVar[int]
    DESCRIPTION_FIELD_NUMBER: _ClassVar[int]
    INPUTSCHEMA_FIELD_NUMBER: _ClassVar[int]
    ICONS_FIELD_NUMBER: _ClassVar[int]
    ANNOTATIONS_FIELD_NUMBER: _ClassVar[int]
    TRUSTED_FIELD_NUMBER: _ClassVar[int]
    CLIENT_INJECTED_FIELD_NUMBER: _ClassVar[int]
    name: str
    description: str
    inputSchema: str
    icons: Icons
    annotations: ToolAnnotations
    trusted: bool
    client_injected: bool
    def __init__(self, name: _Optional[str] = ..., description: _Optional[str] = ..., inputSchema: _Optional[str] = ..., icons: _Optional[_Union[Icons, _Mapping]] = ..., annotations: _Optional[_Union[ToolAnnotations, _Mapping]] = ..., trusted: bool = ..., client_injected: bool = ...) -> None: ...

class Icons(_message.Message):
    __slots__ = ("items",)
    ITEMS_FIELD_NUMBER: _ClassVar[int]
    items: _containers.RepeatedCompositeFieldContainer[Icon]
    def __init__(self, items: _Optional[_Iterable[_Union[Icon, _Mapping]]] = ...) -> None: ...

class RunMCPTool(_message.Message):
    __slots__ = ("name", "args")
    NAME_FIELD_NUMBER: _ClassVar[int]
    ARGS_FIELD_NUMBER: _ClassVar[int]
    name: str
    args: str
    def __init__(self, name: _Optional[str] = ..., args: _Optional[str] = ...) -> None: ...

class AdditionalContext(_message.Message):
    __slots__ = ("category", "id", "content", "metadata")
    CATEGORY_FIELD_NUMBER: _ClassVar[int]
    ID_FIELD_NUMBER: _ClassVar[int]
    CONTENT_FIELD_NUMBER: _ClassVar[int]
    METADATA_FIELD_NUMBER: _ClassVar[int]
    category: str
    id: str
    content: str
    metadata: str
    def __init__(self, category: _Optional[str] = ..., id: _Optional[str] = ..., content: _Optional[str] = ..., metadata: _Optional[str] = ...) -> None: ...

class Approval(_message.Message):
    __slots__ = ("approval", "rejection")
    class ApprovalSource(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
        __slots__ = ()
        APPROVAL_SOURCE_UNSPECIFIED: _ClassVar[Approval.ApprovalSource]
        APPROVAL_SOURCE_USER_EXPLICIT: _ClassVar[Approval.ApprovalSource]
        APPROVAL_SOURCE_PRETOOLUSE_HOOK: _ClassVar[Approval.ApprovalSource]
        APPROVAL_SOURCE_AUTO_MODE: _ClassVar[Approval.ApprovalSource]
        APPROVAL_SOURCE_PREAPPROVED_CONFIG: _ClassVar[Approval.ApprovalSource]
        APPROVAL_SOURCE_SESSION_APPROVAL: _ClassVar[Approval.ApprovalSource]
    APPROVAL_SOURCE_UNSPECIFIED: Approval.ApprovalSource
    APPROVAL_SOURCE_USER_EXPLICIT: Approval.ApprovalSource
    APPROVAL_SOURCE_PRETOOLUSE_HOOK: Approval.ApprovalSource
    APPROVAL_SOURCE_AUTO_MODE: Approval.ApprovalSource
    APPROVAL_SOURCE_PREAPPROVED_CONFIG: Approval.ApprovalSource
    APPROVAL_SOURCE_SESSION_APPROVAL: Approval.ApprovalSource
    class PolicyRef(_message.Message):
        __slots__ = ("origin", "file", "hash", "version")
        ORIGIN_FIELD_NUMBER: _ClassVar[int]
        FILE_FIELD_NUMBER: _ClassVar[int]
        HASH_FIELD_NUMBER: _ClassVar[int]
        VERSION_FIELD_NUMBER: _ClassVar[int]
        origin: str
        file: str
        hash: str
        version: str
        def __init__(self, origin: _Optional[str] = ..., file: _Optional[str] = ..., hash: _Optional[str] = ..., version: _Optional[str] = ...) -> None: ...
    class Approved(_message.Message):
        __slots__ = ("remember_approval", "tool_name", "tool_args_json", "approval_source", "policy_ref")
        REMEMBER_APPROVAL_FIELD_NUMBER: _ClassVar[int]
        TOOL_NAME_FIELD_NUMBER: _ClassVar[int]
        TOOL_ARGS_JSON_FIELD_NUMBER: _ClassVar[int]
        APPROVAL_SOURCE_FIELD_NUMBER: _ClassVar[int]
        POLICY_REF_FIELD_NUMBER: _ClassVar[int]
        remember_approval: bool
        tool_name: str
        tool_args_json: str
        approval_source: Approval.ApprovalSource
        policy_ref: Approval.PolicyRef
        def __init__(self, remember_approval: bool = ..., tool_name: _Optional[str] = ..., tool_args_json: _Optional[str] = ..., approval_source: _Optional[_Union[Approval.ApprovalSource, str]] = ..., policy_ref: _Optional[_Union[Approval.PolicyRef, _Mapping]] = ...) -> None: ...
    class Rejected(_message.Message):
        __slots__ = ("message",)
        MESSAGE_FIELD_NUMBER: _ClassVar[int]
        message: str
        def __init__(self, message: _Optional[str] = ...) -> None: ...
    APPROVAL_FIELD_NUMBER: _ClassVar[int]
    REJECTION_FIELD_NUMBER: _ClassVar[int]
    approval: Approval.Approved
    rejection: Approval.Rejected
    def __init__(self, approval: _Optional[_Union[Approval.Approved, _Mapping]] = ..., rejection: _Optional[_Union[Approval.Rejected, _Mapping]] = ...) -> None: ...

class Mkdir(_message.Message):
    __slots__ = ("directory_path",)
    DIRECTORY_PATH_FIELD_NUMBER: _ClassVar[int]
    directory_path: str
    def __init__(self, directory_path: _Optional[str] = ...) -> None: ...

class OsInformationContext(_message.Message):
    __slots__ = ("platform", "architecture")
    PLATFORM_FIELD_NUMBER: _ClassVar[int]
    ARCHITECTURE_FIELD_NUMBER: _ClassVar[int]
    platform: str
    architecture: str
    def __init__(self, platform: _Optional[str] = ..., architecture: _Optional[str] = ...) -> None: ...

class ShellInformationContext(_message.Message):
    __slots__ = ("shell_name", "shell_type", "shell_variant", "shell_environment", "ssh_session", "cwd")
    SHELL_NAME_FIELD_NUMBER: _ClassVar[int]
    SHELL_TYPE_FIELD_NUMBER: _ClassVar[int]
    SHELL_VARIANT_FIELD_NUMBER: _ClassVar[int]
    SHELL_ENVIRONMENT_FIELD_NUMBER: _ClassVar[int]
    SSH_SESSION_FIELD_NUMBER: _ClassVar[int]
    CWD_FIELD_NUMBER: _ClassVar[int]
    shell_name: str
    shell_type: str
    shell_variant: str
    shell_environment: str
    ssh_session: bool
    cwd: str
    def __init__(self, shell_name: _Optional[str] = ..., shell_type: _Optional[str] = ..., shell_variant: _Optional[str] = ..., shell_environment: _Optional[str] = ..., ssh_session: bool = ..., cwd: _Optional[str] = ...) -> None: ...

class TrackSelfHostedClientEvent(_message.Message):
    __slots__ = ("requestID", "workflowID", "featureQualifiedName", "featureAiCatalogItem", "sourceType")
    REQUESTID_FIELD_NUMBER: _ClassVar[int]
    WORKFLOWID_FIELD_NUMBER: _ClassVar[int]
    FEATUREQUALIFIEDNAME_FIELD_NUMBER: _ClassVar[int]
    FEATUREAICATALOGITEM_FIELD_NUMBER: _ClassVar[int]
    SOURCETYPE_FIELD_NUMBER: _ClassVar[int]
    requestID: str
    workflowID: str
    featureQualifiedName: str
    featureAiCatalogItem: bool
    sourceType: str
    def __init__(self, requestID: _Optional[str] = ..., workflowID: _Optional[str] = ..., featureQualifiedName: _Optional[str] = ..., featureAiCatalogItem: bool = ..., sourceType: _Optional[str] = ...) -> None: ...

class TrackSelfHostedAction(_message.Message):
    __slots__ = ("requestID",)
    REQUESTID_FIELD_NUMBER: _ClassVar[int]
    requestID: str
    def __init__(self, requestID: _Optional[str] = ...) -> None: ...

class ValidateFlowConfigRequest(_message.Message):
    __slots__ = ("flow_config",)
    FLOW_CONFIG_FIELD_NUMBER: _ClassVar[int]
    flow_config: _struct_pb2.Struct
    def __init__(self, flow_config: _Optional[_Union[_struct_pb2.Struct, _Mapping]] = ...) -> None: ...

class ValidateFlowConfigResponse(_message.Message):
    __slots__ = ("valid", "errors")
    VALID_FIELD_NUMBER: _ClassVar[int]
    ERRORS_FIELD_NUMBER: _ClassVar[int]
    valid: bool
    errors: _containers.RepeatedScalarFieldContainer[str]
    def __init__(self, valid: bool = ..., errors: _Optional[_Iterable[str]] = ...) -> None: ...
