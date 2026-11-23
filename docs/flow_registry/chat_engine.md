# Chat engine: the conversational boundary for chat-partial flows

Chat-partial flows run today on `chat.Workflow`, a separate executor with its own graph, state, and turn handling.
The chat engine replaces that executor with the Flow Registry's own. `Flow` and `FlowGraphBuilder` run the turn,
and a thin flow class, `ChatFlow`, owns the conversational boundary and nothing else.

This page is normative. It describes what the chat engine does and does not do once complete. It is revised by
merge request as decisions change.
Sequencing and rollout status live in
[ai-assist#2780](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2780).
The design record is
[ai-assist#2693](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2693).

[[_TOC_]]

## Model

The chat engine is a boundary policy over the shared executor, not a second engine.

- Every component is shared. `AgentComponent`, the tool nodes, approvals, compaction, and streaming are the same
  classes ambient flows use, unchanged.
- The graph is built by `FlowGraphBuilder` and run by `Flow`. `ChatFlow` subclasses `Flow` and overrides three seams.
- Nothing in the engine assumes a component count or a topology. Every mechanism on this page reads the declared
  graph and works on any shape. The chat-partial environment keeps its existing rule of one root `AgentComponent`.
  That rule belongs to the environment, not to the engine.

| Seam | `ChatFlow` decides |
|------|--------------------|
| `_graph_builder`: a builder subclass that seeds the terminal component and rejects graphs that cannot reach it | Where a turn ends |
| `_resolve_graph_invocation`: classifies each entry from the checkpoint tip and the client event, then starts, continues or rejects it | Where a turn begins |
| Entry delivery: `_enter_with` makes the turn's message and puts it in the run's inbox, where the agent claims and renders it | What crosses the line inbound |

Streaming is the shared mechanism end to end. The client's `startRequest.streaming` flag reaches `ChatFlow` through
`Flow` and decides whether the notifier forwards model chunks. `AgentComponent` streams tokens only when its
`ui_log_events` declare both `on_agent_final_answer` and `on_agent_reasoning`, because a chunk cannot be told apart as
one or the other while it is produced. The defaults in [Configuration](#configuration) declare both, so an engine-owned
config streams the way legacy chat does. A declared subset that drops either one turns token streaming off for that
component.

## Invariants

1. **A turn is one invocation.** A message that starts a turn enters through the run's inbox, the turn runs to `END`, and
   the session is at rest between turns.
1. **The terminal component commits the boundary.** The seeded terminal writes `IDLE` as the last state
   update of the turn. A turn that stops or fails before the terminal runs leaves the tip mid-turn, and the next
   message starts a turn from there (see [Recovery](#recovery)).
1. **Mid-turn pauses are interrupts.** Tool approvals pause the turn with `interrupt()` and never end it.
   Clarifying-input gates, when they arrive, are elicitation
   ([epic &55](https://gitlab.com/groups/gitlab-org/modelops/applied-ml/code-suggestions/-/work_items/55)) under the
   same rule.
1. **Documented grain only.** Plain input starts turns and `Command(resume=)` answers interrupts. Nothing else is
   graph input.

One live turn per thread is a client contract, not an engine invariant. Nothing fences concurrent entry today, and
clients disable send while a turn runs. Admission, fencing, and zombie termination are out of scope for the chat
engine and are tracked in
[ai-assist#2877](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2877).

## Where a turn ends

The builder seeds terminal components for every flow. Authors never declare them. `ChatFlow`'s builder seeds `end`
as a terminal that writes `IDLE` instead of `COMPLETED`: done for now, taking a next message. `abort` is unchanged.
A deliberate ask inside a turn keeps `INPUT_REQUIRED`. Consumers that predate `IDLE` see `INPUT_REQUIRED`, decided in
`duo_workflow_service/status_projection.py` from the `idle_status_event` server capability and the `idle_status`
client capability. See
[ADR-001](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7419).

A turn ends when it reaches `end`. Declared routers, including conditional ones, attach exactly as they do in ambient,
and the builder adds none of its own. Every component reachable from the entry must be able to reach `end` through
those routes. The builder rejects a graph that breaks this when the session's graph is built, with an error that names
the components that cannot. That covers a graph with no route to `end`, a component with no outgoing router, and a
loop with no way out. A component consumed as a subagent is part of its supervisor and is not in the built graph.

The chat-partial environment rejects declared routers and completes the config instead: its one component is the
entry point and routes to `end`.

The status write is the terminal's own node update. No component's node is wrapped or altered.

```mermaid
flowchart LR
    input([turn input]) --> agent
    agent --> tools
    tools --> agent
    agent --> final_response
    final_response --> boundary["end (IDLE)"]
    boundary --> fin([END])
```

## Where a turn begins

`ChatFlow` classifies every entry in `_resolve_graph_invocation`, after the checkpointer has sent the entry's status
event. From the checkpoint the entry continues from, it reads the nodes LangGraph would run next, the raw channel names
the checkpoint stores, and whether it is LangGraph's pre-run input checkpoint. From Rails it takes two signals. One is
whether the entry arrived as a RESUME, which Rails sends only from a status that waits on the user. The other is a
`stopped` or `failed` status, which says the turn at the tip is over: the tip alone can't tell such a turn from one
that still runs. A tip with nodes to run next is a turn in progress. When the entry arrived as a RESUME, the turn
waits on the user at a gate or a tool approval, which is what the table's pending `__interrupt__` writes stand for.
When Rails reports the session stopped or failed, the turn ended there. Otherwise it is running. The pre-run input
checkpoint at the tip reads the same way, and never as waiting. Dispatch doesn't read the writes themselves, because
they aren't a reliable signal: the checkpoint an entry decodes from GraphQL carries none, and a crash or an
out-of-band state update can leave none. Beyond those two signals, the Rails status is a projection of the tip,
reconciled toward it.

| Tip | Event | Mode | Mechanism |
|-----|-------|------|-----------|
| No checkpoints | message | START | New invocation, the message through the run's inbox |
| Boundary: `END` reached, `IDLE`, nothing pending | message | TURN | New invocation from the tip, the message through the run's inbox |
| Pending `__interrupt__` writes | approval or rejection | RESUME | `Command(resume=)` |
| Stopped or failed mid-turn | message | TURN | New invocation from the tip, the message through the run's inbox. See [Recovery](#recovery) |
| Stopped or failed mid-turn | approval or rejection | REJECT | Stale event, structured error. A stop ends what the turn waited for, and a failure leaves nothing paused to answer |
| Stopped mid-turn | reconnect, no message | REJECT | An error that says the session waits for the next message |
| Mid-turn, running | message, approval or rejection | REJECT | An error that asks the user to retry first. No message is dropped, and a decision has nothing paused to answer |
| Pending `__interrupt__` writes | message | RESUME | `Command(resume=)`: the message answers the wait, see [What crosses the line inbound](#what-crosses-the-line-inbound) |
| Mid-turn at rest, waiting, running or failed | reconnect, no message | RETRY | Replay from the tip, unchanged. A client can offer it as `/retry` |
| Any checkpoint pinned by `resume_checkpoint_ts` | message | TURN | New invocation from the pinned checkpoint, the message through the run's inbox. LangGraph writes the fork checkpoint |
| Any checkpoint pinned by `resume_checkpoint_ts` | approval, rejection or reconnect | REJECT | Nothing waits on a pinned checkpoint, so it takes a new message only |
| Boundary, nothing pending | approval or rejection | REJECT | Stale event, structured error |
| Boundary, nothing pending | reconnect, no message | REJECT | An error that says the session waits for the next message. Replaying an idle thread would leave nothing to run |
| Legacy: a channel only `chat.Workflow` declares, pinned or not | any | REJECT | An error that asks the user to start a new chat. See [Sessions in flight](#sessions-in-flight) |

Dispatch doesn't change the wire event. Every flow, `ChatFlow` included, keeps the checkpointer's
`rails_status_dispatch`, which sends the event Rails accepts from its current status. TURN and RESUME project to the
same wire event, so clients need no change. A REJECT raises an `InvalidRequestException`, so `GitLabWorkflow` skips
the `drop` and reconciles Rails back to the status the tip declares.

## What crosses the line inbound

Every user message crosses the same way, the first message and the fortieth alike. `ChatFlow` shapes the request's
`goal` into one typed message with an ID of its own
([ADR-002](decisions/adr-002-the-engine-shapes-user-input-into-typed-messages.md)), and rejects one that can't be
delivered, such as a blank one, before anything else reads it. The engine delivers and never renders: it doesn't write
the message into `conversation_history`. The message then crosses at one of two sites.

**Plain input** (START and TURN) enters through the run's inbox
([ADR-003](decisions/adr-003-user-input-reaches-agents-through-a-run-inbox.md)). `Flow` hands each run on the
`template` format an inbox as runtime context, outside state, and `ChatFlow` puts the turn's message in it. The agent
claims the message and renders it once through its prompt's `message` block, into its own history
([ADR-004](decisions/adr-004-prompts-declare-a-prefix-and-a-tail.md)). The graph input carries what needs the graph,
and of the message only its transcript entry:

- START is `Flow`'s initial state, with the message's USER UI log entry in place of the "Starting Flow" entry.
- TURN sets the status to `EXECUTION`, writes the USER UI log entry, and refreshes the envelope inputs into
  `context.inputs`, which is flow-scoped, through `Flow._process_additional_context`, so schema and version
  validation run with the refresh.

An agent that claims a message from the user starts its cycle budget again. The reset is the agent's own, at its own
count key, so it reaches a subagent too. A message a component wrote, such as a supervisor's delegation, doesn't
reset it.

A message after a stop or a failure is plain input too: the turn is over where it ended, so nothing waits for an
answer (see [Recovery](#recovery)).

**A message that answers a wait**, at a gate or a tool approval, is a resume value. LangGraph hands it straight to the
node that waits, so `ChatFlow` hands the entry to `Flow`'s resume, which already refreshes the envelope inputs, and
the run's inbox stays empty. The waiting component writes the USER UI log entry itself. What the wait does with the
message stays the waiting component's.

The message in the inbox isn't kept in state, so it lasts only as long as its run. A run that ends before the agent
renders it loses it, and a retry replays the turn without it.

Two things don't cross yet. Attachments and the rest of the message's `additional_context` aren't rendered into the
message. A platform directive such as `/compact` is typed as a directive, and no component runs it yet.

The engine also issues directives of its own, which no client can send
([ADR-002](decisions/adr-002-the-engine-shapes-user-input-into-typed-messages.md) §1). An internal directive goes into
the run's inbox beside a message, a component acts on it, and no model reads it. The first is a recovery. It tells a
parallel supervisor's dispatch node that the message beside it recovers a turn that stopped or failed, because that
node runs on the state its `Send` carried and can't read the flow's `recovery` status. The node starts no subagent
while one waits. Nothing issues it yet, because a message after a stop rolls the session back (see
[Recovery](#recovery)).

Rendering commands are templated by the client. The IDE webviews template the four flagship commands before the
cutover. The directive invocation surface belongs to the commands track.

## Recovery

A session rolls forward. A turn that stopped or failed is over where it ended, and the next message starts a turn from
the tip. Nothing walks back through the checkpoints, no checkpoint is pinned, and nothing leaves the transcript. Legacy
`chat.Workflow` recovers the same way. `chat` and ambient flows keep `Flow`'s stop recovery, which rolls back to the
newest `INPUT_REQUIRED` or `IDLE` checkpoint.

`ChatFlow` overrides `Flow`'s stop recovery to leave the session at the tip. A message on a session Rails reports
`stopped` or `failed` enters as a TURN: plain input through the run's inbox, like a message at the boundary. LangGraph
drops what the tip still had to run and starts the turn at the entry point, with the state the tip holds. What the
model reads depends on where the turn ended:

- **With a tool call unanswered**, because the tool was running or its approval was waiting. `AgentNode` closes the
  call when it reads its history, with a result that says the execution was interrupted and no result is available.
  The new message follows it. A stop ends the wait: the message is not the approval's answer, and a decision that
  arrives after the stop is rejected as stale.
- **Before the agent rendered the turn's message.** The message lived in the run's inbox, so it never reached the
  model's history, and the new turn doesn't replay it. Its USER entry stays in the transcript when the turn's first
  step was saved. Delivering it again is tracked for Rails turns in GitLab
  [issue 639606](https://gitlab.com/gitlab-org/gitlab/-/work_items/639606).
- **In the session's first turn.** The same rules apply, and the goal stays the first message's. When the turn ended
  before its first step was saved, the tip holds no turn, so the message starts the session as a first message does.

No recovery undoes a tool call that ran before the turn ended. The model reads the call as interrupted, with its
result unknown. That includes a tool that finished first, because the tool node saves its results once all of them
are in. Saving each result as it finishes is tracked with cancellation.

A stopped session takes a message only. A failed session also takes a reconnect with no message, which replays the
failed step through `Flow`'s retry. A client can offer it as `/retry`, and the engine adds no directive for it. A
message while Rails still reports the turn running is rejected with an error that asks the user to retry first, so no
message is dropped silently.

A client-requested fork is not recovery. Manual retry pins an earlier checkpoint through `resume_checkpoint_ts`, and
the message enters as a TURN from there. A TURN is plain graph input, so LangGraph treats the pinned checkpoint as
[time travel](https://docs.langchain.com/oss/python/langgraph/use-time-travel#fork) and writes the fork checkpoint
before the first node runs.

## Selection and rollout

The prompt format selects the engine ([ADR-004](decisions/adr-004-prompts-declare-a-prefix-and-a-tail.md) §5). In
`flow_factory`, a chat-partial version whose prompts declare `template` builds `ChatFlow`, and every other
chat-partial version builds `chat.Workflow`. No shipped version declares `template` yet, so existing configs are
unchanged by construction. An owner moves a flow to the engine by shipping a new config version whose prompts use
`template`. Rails pins a session's version, so a session never switches engine mid-life.

Two limits apply for now, both in `opts_into_chat_engine`: the version ships in this repository (a flow from the AI
Catalog can't use `template` yet), and its prompts are declared inline in the config. A prompt file can't declare
`template` yet, because a flow that references one can't be routed by its format before the prompt is loaded.

`agentic_chat/2.0.0` is planned as an early version on the engine. It references the file-based `chat/agent` prompt,
so it needs that prompt in the new format and the registry support for file-based `template` prompts first. It is
reachable by explicit pin, on `chat.Workflow` until then:

```shell
duo --flow-config-id agentic_chat --flow-version 2.0.0 --flow-config-schema-version v1
```

The single flagged change is routing definition `chat` to `agentic_chat/2.0.0` under
`engine_owned_chat_environment` (GitLab Rails [!250286](https://gitlab.com/gitlab-org/gitlab/-/merge_requests/250286)).
It requires per-session pinning, described under [Sessions in flight](#sessions-in-flight), and the IDE webviews
templating the four flagship commands.

## Configuration

Authors write the v1 config they write today. The engine adds no fields and removes none. Defaults the chat surface
guarantees are `AgentComponent`'s own, keyed on the `chat-partial` environment and filled when the builder constructs
the component, so one layer owns them and a renamed field cannot leave a dead default behind. At load time,
`PartialFlowConfig.to_config()` fills in only what the builder requires and the environment lets authors omit:
`routers` and `flow.entry_point`.

| Field | When absent | When declared |
|-------|-------------|---------------|
| `ui_log_events` | `on_agent_final_answer`, `on_agent_reasoning`, `on_tool_execution_success`, `on_tool_execution_failed` | Declared values win. Legacy `chat.Workflow` ignores this field, so a declared subset restricts output on the engine, and a subset without both LLM output events turns token streaming off (see [Model](#model)). Owners see this change at their version swap. |
| `require_tool_approval` | `true` | Declared value |
| `pre_approved_tools` | Not applied | Not applied. Deprecated in [ai-assist#2744](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2744). |
| `compaction` | Engine defaults | Declared values |
| `max_cycles` | Engine default, reset when the agent claims a message from the user | Declared value, reset when the agent claims a message from the user |

File-based prompt references are a registry capability. A `prompts:` entry with `prompt_id` and a semver `version`
resolves the existing registry prompt with every model-family variant.

`agentic_chat/2.0.0`, abbreviated:

```yaml
version: "v1"
environment: chat-partial
name: "Agentic Chat"
description: "GitLab Duo Agentic Chat"
product_group: "agent_foundations"

components:
  - name: chat_agent
    type: AgentComponent
    prompt_id: chat_agent_prompt
    toolset:
      - get_project
      - gitlab_issue_search
      - read_file
      - create_merge_request
      # The full toolset is in the config file.

prompts:
  - name: chat_agent_prompt
    prompt_id: "chat/agent"
    version: "^1.0.0"
    unit_primitives: [duo_chat]
```

## Sessions in flight

A session created on `chat.Workflow` and resumed on the engine would classify as TURN and read its history under the
wrong key. Three layers prevent that, in order:

1. **Guard.** `ChatFlow` rejects a tip that holds a channel only legacy `chat.Workflow` declares, with a user-facing
   error to start a new chat. It tells a legacy session from an engine one, not one engine version from another,
   which is the pin's job. Ships with the engine.
1. **Pin.** Rails stores the resolved `config_id` and `version` at session creation and sends them on every resume. The
   gateway routes by the pin. In-flight legacy sessions finish on legacy. This is a precondition for the cutover, and
   the decision is owed by Rails.
1. **Converter.** Rewrite a legacy tip at a clean boundary into an engine boundary checkpoint. Built only if the
   legacy executor cannot be retired behind a read-only cutoff for old threads. The decision is owed by product.

## Out of scope

- Turn admission, fencing, and zombie termination.
- Other environments. Every mechanism on this page is graph-agnostic. Activating any of it for `chat` or `ambient`
  is a separate decision, and those environments are unchanged by this work.
- Client protocol changes.
- The alternatives UI over forked branches. Rails groups them by `parent_ts` today, and the engine changes nothing
  there.
- New config fields, including any `commands:` block or a flattened schema.

## Open items

- Directive invocation surface: slash text, client affordance, or protocol event. Owned by the commands track.
- Directives sent while something waits. Stage 2 ends a directive's turn at the boundary, which a waiting turn cannot
  reach without abandoning the wait.
- `gitlab-lsp`: template `/explain`, `/fix`, `/refactor` and `/tests` in both IDE webviews before the cutover.
- Pin at session creation and the read-only cutoff for old threads.
- Per-owner acceptance of the `ui_log_events` change at version swap.
- Cancellation, tracked in
  [ai-assist#2998](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2998): a
  tool that finished before its turn stopped reads as interrupted until each tool result is saved as it finishes.
  Approached for chat and chat-partial together.
