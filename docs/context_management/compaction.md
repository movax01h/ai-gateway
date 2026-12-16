# Conversation Compaction

This document explains conversation compaction - what it is, why it's needed, and how to configure it across different workflow types.

[[_TOC_]]

## What is Conversation Compaction?

Conversation compaction is a feature that automatically summarizes older parts of conversation history when it grows too large. This helps maintain context within LLM token limits while preserving important information from earlier in the conversation.

When enabled, compaction:

1. Monitors the conversation history token count
1. When the threshold is exceeded, summarizes older messages into a concise summary
1. Keeps recent messages intact for immediate context
1. Replaces the conversation history with: summary + recent messages

## Why Use Compaction?

**Problem**: LLMs have finite context windows. Long-running agent conversations can exceed these limits, causing:

- Truncated context (losing important early information)
- API errors from exceeding token limits
- Degraded agent performance due to missing context

**Solution**: Compaction intelligently summarizes older conversation turns, preserving key information while staying within token budgets.

**When to Enable Compaction**:

- Multi-turn agent conversations that may run for many iterations
- Agents that accumulate significant tool call history
- Flows where early context (user requirements, decisions made) must persist

**When NOT to Enable Compaction**:

- Single-turn or few-turn interactions
- Simple tool executions with minimal history
- When you need exact conversation history preserved

## Supported Workflow Types

Compaction is being integrated incrementally across workflow implementations:

| Workflow Type | Support | Configuration Method |
|---------------|---------|---------------------|
| Legacy Chat Workflow | Yes | Enabled by default via `create_agent()` factory |
| Legacy Software Development Workflow | Yes | Enabled via `CompactionConfig` in workflow setup |
| Flow Registry Experimental (AgentComponent) | Yes | Enabled by default; YAML configuration |
| Flow Registry Experimental (OneOffComponent) | Yes | Enabled by default; YAML configuration |
| Flow Registry v1 (AgentComponent) | Yes | Enabled by default; YAML configuration |
| Flow Registry v1 (OneOffComponent) | Yes | Enabled by default; YAML configuration |
| Flow Registry (DeterministicStepComponent) | No | No conversation history |

## Configuration

### Legacy Chat Workflow

Compaction is **enabled by default** for the legacy chat workflow. The `create_agent()` factory function in `chat_agent_factory.py` creates a `ConversationCompactor` when `compaction=True` (the default in the chat workflow).

To customize compaction behavior, pass a `CompactionConfig` to the `compaction` parameter:

```python
# In workflow setup
from duo_workflow_service.agents.chat_agent_factory import create_agent
from duo_workflow_service.conversation.compaction import CompactionConfig

agent = create_agent(
    user=user,
    tools_registry=tools_registry,
    # ... other params ...
    compaction=CompactionConfig(
        max_recent_messages=20,
        trim_threshold=0.8,
    ),
)
```

To disable compaction, pass `False`:

```python
agent = create_agent(
    # ... other params ...
    compaction=False,  # Disabled
)
```

### Legacy Software Development Workflow

Compaction is **enabled by default** for all agents in the software development workflow (context_builder, planner, executor). The `build_agent()` factory function in `agent.py` creates a `ConversationCompactor` when a `CompactionConfig` is provided.

To customize compaction behavior, pass a `CompactionConfig` when setting up workflow components:

```python
# In workflow setup
from duo_workflow_service.conversation.compaction import CompactionConfig

# For PlannerComponent
planner_component = PlannerComponent(
    # ... other params ...
    compaction=CompactionConfig(
        max_recent_messages=20,
        trim_threshold=0.8,
    ),
)

# For ExecutorComponent
executor_component = ExecutorComponent(
    # ... other params ...
    compaction=CompactionConfig(
        max_recent_messages=20,
        trim_threshold=0.8,
    ),
)
```

To disable compaction, omit the `compaction` parameter or pass `None`:

```python
planner_component = PlannerComponent(
    # ... other params ...
    # compaction not specified = disabled
)
```

### Flow Registry (Experimental & v1)

For flows built with Flow Registry (both Experimental and v1 versions), compaction is **enabled by default** with default settings for `AgentComponent` and `OneOffComponent`. Customize or disable it in the YAML flow configuration. The configuration is identical for both versions.

The `compaction` field accepts either a boolean (`true`/`false`) or a `CompactionConfig` object.

#### Basic Configuration (AgentComponent)

No configuration is needed: omitting the `compaction` field uses the default settings. Setting `compaction: true` explicitly is equivalent:

```yaml
components:
  - name: "my_agent"
    type: AgentComponent
    prompt_id: "my_prompt"
    toolset: ["read_file", "edit_file"]
    compaction: true
```

#### Custom Configuration (AgentComponent)

Fine-tune compaction behavior by providing config parameters directly:

```yaml
components:
  - name: "my_agent"
    type: AgentComponent
    prompt_id: "my_prompt"
    toolset: ["read_file", "edit_file"]
    compaction:
      max_recent_messages: 20
      recent_messages_token_budget: 20000
      trim_threshold: 0.8
```

#### OneOffComponent Configuration

```yaml
components:
  - name: "file_processor"
    type: OneOffComponent
    prompt_id: "process_files"
    toolset: ["read_file", "edit_file"]
    compaction: true
    max_correction_attempts: 3
```

#### Disabling Compaction

Explicitly set `compaction: false`:

```yaml
components:
  - name: "another_agent"
    type: AgentComponent
    prompt_id: "another_prompt"
    toolset: ["read_file"]
    compaction: false  # Explicitly disabled
```

## Configuration Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `max_recent_messages` | int | 10 | Maximum number of recent messages to keep uncompacted |
| `recent_messages_token_budget` | int | 40000 | Token budget for the recent messages section when determining which messages to keep |
| `trim_threshold` | float | 0.7 | Ratio of model's max context limit that triggers compaction (0.0-1.0) |

In YAML, compaction is enabled with these defaults unless you set `compaction: false`; provide a config object to customize parameters. In Python code, pass `CompactionConfig()` to customize or `False` to disable.

## How It Works

1. **Token Estimation**: Before each LLM call, the system estimates the total token count of the conversation history
1. **Threshold Check**: Compaction triggers when both conditions are met:
   - Message count exceeds `max_recent_messages`, AND
   - Total history tokens exceed `trim_threshold * model_max_context_limit`
1. **Message Slicing**: Messages are split into three parts:
   - **Leading context**: First consecutive HumanMessages (initial user context/instructions)
   - **Messages to summarize**: Older conversation turns between leading context and recent messages
   - **Recent messages to keep**: Complete turns from the end, respecting both `max_recent_messages` count and `recent_messages_token_budget` token limits
1. **Summarization**: An LLM call generates a summary of the messages to be compacted
1. **Replacement**: The conversation history is replaced with: leading context + summary message + recent messages

When compaction runs, a **compaction tool card** is emitted to the user-facing chat UI so the user can see that their conversation history was summarized. This card appears in the session view (for example, `/-/automate/agent-sessions/<id>`) and in the Duo CLI. The card is surfaced by:

- **Legacy Chat Workflow** (`ChatAgent`): via `_append_optimizer_ui_logs`, which appends the `CompactionResult.ui_chat_logs` entries after the agent's response entries.
- **Flow Registry flows** (`AgentNode`): via the `compaction_result.ui_chat_logs` entries returned by `maybe_compact_history`, which are appended to the `ui_chat_log` state key after any existing entries (reasoning logs, etc.).

Under incremental-only checkpoints, a step that rewrote the history (compaction or the legacy token trim) returns `ui_chat_log` as an `Overwrite` with only the step's new entries, plus the summary card when compaction ran, instead of appending to the full history. This keeps the group-start snapshot blob under the size cap on long sessions. The full message history still exists in the write-path deltas. The Rails `duoMessages` history read folds those deltas across compaction groups, using `message_id` to skip entries already present in a trimmed snapshot; checkpoint state reconstruction stays group-bounded.

Subagent graphs compiled with `compile_as_subagent` don't trim, because the dispatch node appends their final `ui_chat_log` to the parent's. Instances without the capability keep appending the full list, so their behavior doesn't change.

### State Management

Compaction integrates with state management differently depending on the workflow type:

**Legacy Chat Workflow**: The compacted history is written directly back to the state's `conversation_history` before the LLM call. The state is mutated in place within the `ChatAgent.run()` method.

**Legacy Software Development Workflow**: The compacted history is written directly back to the state's `conversation_history` before the LLM call in the `Agent.run()` method, similar to the Chat workflow.

**Flow Registry (Experimental & v1)**: Compaction happens before the LLM invocation in `AgentNode.run()`. The compacted history is used for the prompt, and the complete history (compacted + new completion) is returned via the component's output. The reducer handles updating the conversation history in the flow state.

## Best Practices

1. **Start with defaults**: The default configuration works well for most use cases
1. **Increase `max_recent_messages` for complex tasks**: If recent context is critical, keep more messages
1. **Lower `trim_threshold` for aggressive compaction**: If you're hitting token limits, trigger compaction earlier
1. **Monitor compaction frequency**: If compaction happens every turn, consider increasing the token budget

## Billing

Compaction makes an LLM call to summarize older messages. These calls are tagged with `operation_type="compaction_auto"` in the `LLMOperation` metadata, which affects billing differently depending on the deployment type:

- **Cloud-hosted**: Compaction LLM calls are emitted in the billing event with `operation_type="compaction_auto"`. CustomersDot uses this field to decide whether to exclude compaction operations from credit calculation.
- **Self-hosted**: Compaction LLM calls are excluded from billing entirely. The `PromptRegistrySelfHostedBillingSupport` wrapper in `duo_workflow_service/interceptors/route/usage_billing.py` skips registering the billing callback when `prompt.operation_type == "compaction_auto"`, so the `TrackLlmCallForSelfHosted` gRPC action is never invoked for compaction calls.

The `operation_type` value is sourced from the prompt's YAML definition (`operation_type: compaction_auto` in `ai_gateway/prompts/definitions/conversation_compaction/base/1.0.0.yml`) and surfaced as the typed `Prompt.operation_type` attribute. The self-hosted billing wrapper reads it directly from that attribute. For token-usage instrumentation, `Prompt.handle_usage_metadata` merges `Prompt.operation_type` into `internal_event_extra` before invoking `register_token_usage`, so the value reaches both the `LLMOperation` billing record and the Snowplow `token_usage_*` event payload. Adding a new compaction variant only requires declaring `operation_type` in a new prompt YAML — no caller changes are needed.

## Enabling Compaction

For Flow Registry components (`AgentComponent`, `OneOffComponent`), compaction
is enabled by default: a `ConversationCompactor` is constructed and passed to
`maybe_compact_history()` unless the component sets `compaction: false`.
Other workflow types run compaction whenever they declare a `compaction` block
in their configuration. Workflows with compaction disabled continue to fall
back to legacy token-based trimming and emit the
`duo_workflow_legacy_trim_executed` internal event when trimming actually
alters the history.

## Legacy Token-Based Trim as a Terminal Safety Net

Regardless of whether compaction is enabled, **`LegacyTrimOptimizer` always
runs as the final stage** of the optimizer pipeline. When compaction is
disabled it is the only stage that shortens the history; when compaction is
enabled it follows `CompactionOptimizer` as a self-guarded safety net.

This terminal trim stage catches two failure modes that compaction alone cannot
handle:

1. **Histories below the compaction message-count gate**: `should_compact()`
   returns `False` when the message count is at or below `max_recent_messages`
   (default: 10), even if the total token count is over budget. In this case
   compaction is a no-op and the terminal trim provides the only overflow
   protection.

1. **Compaction failures**: `compact()` catches all exceptions and returns the
   history unchanged (`was_modified=False`). Without the terminal trim, a
   failed compaction would leave an over-budget history with no fallback.

`apply_token_based_trim` is self-guarded (it short-circuits when the history
is already within the token budget), so the terminal trim stage adds no
overhead after a successful compaction.

## Native Web Results Stored Before Conversion

`NativeWebHistoryOptimizer` always runs as the first stage of the optimizer
pipeline, so compaction and trimming never see raw provider-run web results. It
only changes messages that weren't stored through
`native_web_history.to_history`, such as checkpoints written before that
function existed.

The result is more reduced than what `to_history` stores, because nothing is
scanned at this stage: every provider server tool call and result is replaced,
including fetch results and OpenAI `web_search_call` items that `to_history`
keeps, and the notes carry no titles, URLs or quotes.

Manual `/compact` runs outside the pipeline, so it applies the same conversion
(`drop_unsecured_native_blocks`) to the history before summarizing it.
