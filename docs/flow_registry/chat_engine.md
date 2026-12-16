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
| Entry delivery: `_enter_with` makes the turn's message and puts it in the run's inbox, where the agent claims and renders it. Where GitLab keeps the session's messages as mailbox rows, the inbox takes the queued rows instead | What crosses the line inbound |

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
1. **Documented grain only.** Plain input starts turns, and a resume with no value wakes the gates that wait. An
   answer reaches its gate through the run's inbox. Nothing else is graph input.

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

`ChatFlow` classifies every entry in `_resolve_graph_invocation`. With the `dap_send_entry_status_on_admission`
feature flag, the checkpointer sends the entry's status event after that, once the run is admitted. Without the flag, it
has already sent the event on entry. To classify, `ChatFlow` reads the checkpoint the entry continues from first, and
takes a signal from Rails only where the checkpoint says nothing. A status Rails reports can be stale, so it is the last
resort. In order:

1. **No checkpoint** starts the session.
1. **A channel only `chat.Workflow` declares** is a legacy session.
1. **No nodes to run next**, outside LangGraph's pre-run input checkpoint, is the boundary.
1. **A `recovery` status** in the checkpoint's channel values is a recovery that ended before an agent claimed its
   message (see [Recovery](#recovery)). Rails reports such a session running.
1. **A `stopped` or `failed` status from Rails** says the turn at the tip is over. Rails is the only signal here,
   because none of these leaves a mark on the tip:
   - A user stops a session that is at rest with a question pending, at a gate or a tool approval. No run is live,
     so the stop writes no checkpoint, and the tip is the one a session still waiting for the answer has.
   - A user stops a running turn. A cancelled run writes no checkpoint and no state, so the tip still has nodes to run,
     as a running turn's does.
   - A turn fails. The failure handler adds an error entry to `ui_chat_log` and writes no status.
1. **LangGraph's pre-run input checkpoint** at the tip is a running turn. Nothing in it can be waiting yet.
1. **A question pending at a gate or a tool approval** means the turn waits. The tip's pending `__interrupt__` writes
   are the authoritative record of it: a gate's question is stored with the paused step (ADR-003 §6). The tip an entry
   decodes from GraphQL carries no writes yet, so until [Addressing](https://gitlab.com/groups/gitlab-org/-/work_items/24616) has the engine read the paused questions on every
   entry, dispatch takes an entry that arrived as a RESUME, which Rails sends only from a status that waits on the
   user, in their place.
1. **Anything else** is a running turn.

Dispatch reads the status from the channel values a checkpoint stores, not from a snapshot: a status update that is
still a pending write is lost on `GitLabWorkflow`, which keeps only interrupt writes. Beyond these signals, the Rails
status is a projection of the tip, reconciled toward it.

Dispatch doesn't ask whether a run is live. Workhorse takes a lock on the session when a run starts and releases it once
the stream to DWS closes, so an entry while a run streams is refused before it reaches dispatch (`409`, or the
WebSocket close `1013`, `Failed to acquire lock on workflow`). That is why a tip that holds `recovery` takes a message
whatever Rails reports, and why a message on a turn Rails reports `running` recovers it: a run that died with its
connection, a killed pod or Workhorse going away, leaves Rails `running`, and following Rails would hold the session
until the stuck-session cleanup fails it
([ai-assist#4227](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4227)). The lock isn't a
guarantee. It fails open when Redis errors, it isn't taken when locking isn't configured, and a run whose stop isn't
acknowledged can outlive it. Then two runs can share the session, as a reconnect on a `running` session already can.
Fencing that is tracked in
[ai-assist#2877](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/2877).

| Tip | Event | Mode | Mechanism |
|-----|-------|------|-----------|
| No checkpoints | message | START | New invocation, the message through the run's inbox |
| Boundary: `END` reached, `IDLE`, nothing pending | message | TURN | New invocation from the tip, the message through the run's inbox |
| Pending `__interrupt__` writes | approval or rejection | RESUME | A resume with no value, the decision through the run's inbox as an answer |
| Stopped, failed or running mid-turn | message | RECOVER_TURN | Continue the tip: what it still had to run runs again, with the message in the run's inbox and the engine's recovery beside it. See [Recovery](#recovery). A running turn's run is gone, because the Workhorse lock keeps an entry out while a run streams. From LangGraph's pre-run input checkpoint the message starts the turn, because that run ran nothing |
| Stopped, failed or running mid-turn | approval or rejection | REJECT | Stale event, structured error. A stop ends what the turn waited for, and a failure or a run that is gone leaves nothing paused to answer |
| Stopped mid-turn | reconnect, no message | REJECT | An error that says the session waits for the next message |
| Recovery under way: `recovery` in the checkpoint, whatever Rails reports | message | RECOVER_TURN | Continue the tip, as after a stop. See [Recovery](#recovery) |
| Recovery under way | approval or rejection | REJECT | Stale event, structured error. The recovery ended what the turn waited for |
| Recovery under way | reconnect, no message | REJECT | An error that says the session waits for the next message. The message the recovery was for lived only in its run's inbox, so a replay would recover the turn without it. Becomes RECOVER_TURN once the Rails mailbox delivers, because the message is then still waiting |
| Pending `__interrupt__` writes | message | RESUME | A resume with no value, the message through the run's inbox as an answer. See [What crosses the line inbound](#what-crosses-the-line-inbound) |
| Mid-turn at rest, waiting, running or failed | reconnect, no message | RETRY | Replay from the tip, unchanged. A client can offer it as `/retry` |
| The first turn's input checkpoint, left at the tip by a first turn that ended before its first step was saved | message or reconnect, running or failed | START | New invocation, as for no checkpoints. Replaying the checkpoint would run nothing, because LangGraph doesn't replay the input it queues. A reconnect delivers the queued mailbox rows, and without the mailbox it has no message and is rejected |
| Any checkpoint pinned by `resume_checkpoint_ts` | message | TURN | New invocation from the pinned checkpoint, the message through the run's inbox. LangGraph writes the fork checkpoint |
| Any checkpoint pinned by `resume_checkpoint_ts` | approval, rejection or reconnect | REJECT | Nothing waits on a pinned checkpoint, so it takes a new message only |
| Boundary, nothing pending | approval or rejection | REJECT | Stale event, structured error |
| Boundary, nothing pending | reconnect, no message | REJECT | An error that says the session waits for the next message. Replaying an idle thread would leave nothing to run |
| Legacy: a channel only `chat.Workflow` declares, pinned or not | any | REJECT | An error that asks the user to start a new chat. See [Sessions in flight](#sessions-in-flight) |

Dispatch doesn't change the wire event. Every flow, `ChatFlow` included, keeps the checkpointer's
`rails_status_dispatch`, which sends the event Rails accepts from its current status. TURN, RECOVER_TURN and RESUME
project to the same wire events as before, so clients need no change. With the `dap_send_entry_status_on_admission`
feature flag, the checkpointer sends that event only once dispatch admits the run, right before the graph runs
(`GitLabWorkflow.admit`). A REJECT raises an `InvalidRequestException` before then, so Rails never hears the entry and
stays at the status it had: a stopped session stays `stopped`, and its next message still reads as a turn that is over.
Without the flag, the event is sent on entry, and a REJECT makes `GitLabWorkflow` skip the `drop` and reconcile Rails
back to the status the tip declares.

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

**A recovery** crosses at the same site, through the inbox, but doesn't start a turn at the entry point: it continues
the tip. The graph input is a `Command` whose update refreshes `context.inputs` the same way, adds the USER UI log
entry, and sets the status to `recovery`, which is what the nodes that yield read (see [Recovery](#recovery)). The
engine puts a recovery directive beside the message, so a run that can't read the status can still tell.

An agent that claims a message from the user starts its cycle budget again. The reset is the agent's own, at its own
count key, so it reaches a subagent too. A message a component wrote, such as a supervisor's delegation, doesn't
reset it.

A message after a stop or a failure rolls forward: the turn is over where it ended, so nothing waits for an answer
(see [Recovery](#recovery)).

**A message that answers a wait**, at a gate or a tool approval, enters through the run's inbox too, and so does an
approval or a rejection. `ChatFlow` hands the entry to `Flow`'s resume, which already refreshes the envelope inputs.
The resume resolves what the client sent to the questions that wait and puts the answers in the inbox. The graph gets
no resume value: the resume wakes the gates that wait, and each claims the answer to its own question. A gate that
finds none pauses again. A reply that answers no waiting question is refused, and the turn stays paused. The waiting
component writes the USER UI log entry itself. What the wait does with the message stays the waiting component's.

A session can wait at a gate with no question recorded. That happens when the gate paused before gates asked
questions, or when the run was cut off after the gate's step was scheduled and before its pause was saved. A reply
can't be resolved to a question then, so it answers nothing. The resume retries the run to its pauses, as it does for
a reconnect, and the gate records its question and asks again. The reply is answered when it's sent again.

The message in the inbox isn't kept in state, so it lasts only as long as its run. A run that ends before the agent
renders it loses it, and a retry replays the turn without it.

**Documents attached to the message** are parts of it. `ChatFlow` turns each `file` and `snippet` item into a
`text-plain` part, LangChain's standard `PlainTextContentBlock` with the path as its `title`, so they never enter
`context.inputs`. The path is the item's `metadata.relativePath` when the client sends one, because `gitlab-lsp` gives
an `@` file its absolute URI as ID and an editor selection a random one. An editor selection is a `file` item with the
`snippet` subtype, and reads as a selection like a `snippet` item. A selection from an output channel has no path, so
its channel name is its title. The agent that renders the message adds each document after the rendered text, as a
text block framed in `<attached_document title="…">`, so every model client sends it and a template places only text.
The content stays as the client sent it, as `read_file` returns a file. The transcript keeps only what the user wrote.
A directive is text only, so `/compact` sent with a document is a message. On [the mailbox](#the-mailbox) the
documents are dropped for now.

**A notice** tells the agent something nobody typed, such as where the user mentioned it and how to answer
([ADR-002](decisions/adr-002-the-engine-shapes-user-input-into-typed-messages.md) §1). It has no sender and gets no
USER entry, so the session page shows only what people wrote. It goes into the inbox in arrival order: before the
message it came with, and on a session that takes its messages from [the mailbox](#the-mailbox), after the rows, which
were queued before the request. It's addressed where that message or those rows go, so the agent claims them together,
and it reaches the model in the same user message, below the cache breakpoint. Its position differs between the two
paths, so a client writes context text that doesn't rely on it: "the conversation", not "the conversation below".
`inbound_messages.text` frames each notice in `<context>`, so a `message` block that renders `.text` gets the notices
too, and a block that iterates reads each one's `type`.

A client will send a notice as a row in the session's mailbox
([ADR-003](decisions/adr-003-user-input-reaches-agents-through-a-run-inbox.md)), as it will send its messages. Until
clients do, a client sends one the way it can today: as the text of the platform's `agent_platform_client_context`
envelope, which the engine turns into a notice. Each request that carries one brings a notice, and a request without
one brings none, so a client sends the context that is true for that request, and nothing else
(`chat_engine/client_context.py`). The engine checks the envelope like one a flow declares, against the version
constraint and schema in that file. One that matches no version or can't be read fails the turn. A flow that declares
the envelope reads it itself and gets no notice.

The client escapes what users wrote in it, such as a title or a comment, as Rails does for a mention
(`CGI.escapeHTML`), so that text can't close the frame a template puts around the notice. A request that answers a
waiting approval or question brings no notice yet: it resumes the run without entering through a message, and the
gate, not the agent, claims the answer.

### The mailbox

GitLab can keep a user message as a mailbox row of the session
([ADR-003](decisions/adr-003-user-input-reaches-agents-through-a-run-inbox.md) §2 and §4). It declares the `mailbox`
capability for such a session. A run then takes its messages from the queued rows and from nowhere else:

- **Every run start lists the queued rows**, with one call to
  `GET /api/v4/ai/duo_workflows/workflows/:id/events?event_type=mailbox_message`, and puts them in the run's inbox,
  oldest first. A row's `correlation_id` is the ID of its message. START and TURN list them, and so do a resume and a
  reconnect, which bring no message of their own. A run takes at most 100 rows, which is what one checkpoint save can
  name, and the rest stay queued for the next run.
- **`goal` only decides the kind of entry.** `ChatFlow` neither checks it nor delivers it, so a blank one is not
  rejected. The model reads the rows. The USER UI log entries are written from the rows that are
  delivered, so the transcript shows what the model reads. `context.goal` is still the request's `goal`.
- **A row is consumed with the first checkpoint that holds its render.** The first loop save after the claiming task
  finishes names the row in `consumed_message_ids`, and GitLab consumes it in that save's transaction (ADR-003 §4).
- **A run that ends before that save finds the row again.** A reconnect after a gateway that died lists the same row,
  and the agent renders it once. A row that is consumed is not listed again, so no message is delivered twice.
- **A row carries text only, so documents attached to the message are dropped.** `ChatFlow` logs how many. It can't
  put the request's documents on a row instead, because GitLab sends a resumed run the envelopes of the run before,
  and a document would come back with every reply.

Three entries are rejected with an `InvalidRequestException`, so no run starts and nothing is marked failed:

| Entry | Why |
|-------|-----|
| A message, and no row is queued | The message was delivered already, or GitLab handed it back. To deliver `goal` would deliver it again, for example when a CI job runs again after its turn |
| The list call fails, or its answer can't be used | Without the list the engine can't tell what the user sent. The rows stay queued for the next entry. This holds for every kind of entry, a decision included |
| A queued row can't be delivered, such as a blank one | The row stays queued, so GitLab must not write such a row |

A typed reply to a wait is not such a message. It is an answer to the wait, and goes into the inbox beside the queued
rows, which the agent takes at its next step.

A stop of the session hands its queued rows back, and GitLab answers 409 to a save that names one of them. The run
then ends as a stop request ends it: the node in flight is cancelled at once, nothing more is stored, and the `stop` it
sends GitLab answers as already stopped.

A run takes rows only when its saver can report them as consumed. Offline mode runs on LangGraph's memory saver,
which can't, so it takes `goal` as a session without the capability does.

Without the capability nothing changes: no list call, the message made from `goal` in the inbox, and no
`consumed_message_ids` on any save.

Limits:

- It covers a gateway that dies and a connection that drops. A failed run is covered when its error entry is stored
  on top of the run's own checkpoints, which a run pinned to a checkpoint doesn't do yet
  ([ai-assist#4185](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4185)).
- A queued row that can't be delivered stops every entry of the session until GitLab removes it. The gateway logs the
  row's ID, without its text.
- A recovery turn whose run ends before the agent claims its row leaves the tip at RECOVERING. A reconnect there still
  asks for a new message, so the row stays queued and goes with the next message. On the mailbox that dispatch row
  could become RECOVER_TURN, as the comment on it in `dispatch.py` says, which isn't done yet.
- The capability is read for each request. A run without it delivers `goal` and leaves the row queued, and the next
  run with it delivers the row. GitLab must derive the capability from the session, so that it doesn't change in
  the life of a session.
- Nothing fences two live runs of one session (see [Invariants](#invariants)). The second run can render a row that
  the first one is about to consume.
- A row that a reconnect or a decision is the first to deliver gets no USER UI log entry, because neither is graph input.
  This matters once GitLab queues a row outside a message entry, such as a message that is sent while a run is going.

Two things don't cross yet. Images and the rest of the message's `additional_context` aren't rendered into the
message. A platform directive such as `/compact` is typed as a directive, and no component runs it yet.

The engine also issues directives of its own, which no client can send
([ADR-002](decisions/adr-002-the-engine-shapes-user-input-into-typed-messages.md) §1). An internal directive goes into
the run's inbox beside a message, a component acts on it, and no model reads it. The first is a recovery. It tells a
parallel supervisor's dispatch node that the message beside it recovers a turn that stopped, failed or lost its run,
because that node runs on the state its `Send` carried and can't read the flow's `recovery` status. The node starts no
subagent while one waits. The engine issues it with a recovery (see [Recovery](#recovery)).

Rendering commands are templated by the client. The IDE webviews template the four flagship commands before the
cutover. The directive invocation surface belongs to the commands track.

## Recovery

Rolling forward is the only recovery strategy the chat engine supports. A turn that stopped, failed or lost its run is
over where it ended, and the next message recovers it from the tip. Nothing walks back through the checkpoints, no
checkpoint is pinned, and nothing leaves the transcript, so there is no cancelled turn to tell the model about, and the
engine writes no `cancelled_turn`. Legacy `chat.Workflow` recovers the same way.

`ChatFlow` overrides `Flow`'s stop recovery to leave the session at the tip. A message on a session Rails reports
`stopped`, `failed` or `running` mid-turn enters as a RECOVER_TURN. The graph input is a `Command`, so LangGraph keeps what the tip still
had to run and runs it again, in the component the turn was in. A TURN would drop those tasks and start at the entry
point. That is the right place only for a graph with one agent: in a flow of several agents it restarts at
the first one, and a stop in the reviewer would run the architect again.

What runs again doesn't act on what the user interrupted. The entry sets the status to `recovery`, which is an engine
status of its own: Rails and the client see a running session, because the checkpointer maps it to the same checkpoint
status as `Execution`. Writing `Execution` instead would send the approval's router past an approval nobody gave.

The `recovery` status is part of the flow's state. The entry's `Command` writes it before any node runs, as a pending
write on the tip: LangGraph saves no checkpoint for a `Command` input. The write reaches a checkpoint's stored state
with the next checkpoint, the one saved after the recovering run's first step, and every checkpoint from there on
carries `recovery` until the agent that claims the message sets `Execution` again. So the checkpoint says a recovery is
under way, which Rails can't: it reports the session running. Entry dispatch reads it first, from the stored state and
not from the pending write, which `GitLabWorkflow` doesn't keep because it stores only interrupt writes.

When a recovering run is cut off before an agent claimed the message, after a stop, a failure or a dropped connection,
the next entry finds `recovery` at the tip, whatever Rails reports. A message recovers the turn again. A reconnect is
rejected and asks for a new message, because the message the recovery was for lived only in its run's inbox. A recovery
cut off before its first step finished has `recovery` only in the pending write, so dispatch falls back on Rails, as for
the turn it recovers.

Every node of an agent component steps aside while the status is `recovery`, except the one that can end it. They share
a base class, `BaseAgentComponentNode`, which decides when a node steps aside in one place, and each node says what
stepping aside means for it. A message from the user that arrives any other way, such as a steer, leaves the status
alone and these nodes running: whether a steer cancels work is a decision of its own.

- **The tool node** runs none of the calls, and settles each call's card as skipped. Tool execution is all or nothing:
  one node runs the whole batch and the checkpointer saves only interrupt writes, so a stop can't keep the result of one
  call.
- **The approval request node** asks for nothing, and its router sends the flow to the agent. **The approval fetch
  node** doesn't pause for a decision. A stop ends what the turn waited for: the message is not the approval's answer,
  and a decision that arrives later is rejected as stale. The fetch node takes the reject route to the agent, without
  writing a rejection result, and leaves the status alone.
- **The final response node** writes nothing, and the component's router, which wraps the outgoing one, sends a
  top-level agent back to its agent node. A turn stopped right before its end has an agent that already answered, so
  finishing would end the turn with the message that recovers it unread.
- **The agent node** is the one that ends the recovery. It claims the message, as in any turn, sets `Execution`
  again, and `AgentNode` closes each open tool call as interrupted when it renders its history. The new message follows
  it. The result is made when the history is rendered and isn't stored. So the status lasts exactly as long as the
  recovery.

A **subagent** takes only what is addressed to its own run, so the message that recovers the turn is its supervisor's.
The component tells the subagent's nodes that it runs for a supervisor, once, when the supervisor binds or compiles it.
That is the one thing that differs for a subagent: its agent node doesn't end the recovery, so it steps aside like the
rest, its router sends it to the end of its run, and `FinalResponseNode` writes no answer. The supervisor reads the
delegation as one that ended without an answer, then claims the message. That is the path a failed subagent already
takes, on the sequential supervisor.

The parallel supervisor has a dispatch node, and a subagent there is a graph of its own that the node starts. A resumed
supervisor runs that node again, and the nested graph starts only if the node starts it. The node doesn't: it can't read
the status, because it receives the state its `Send` seeded before the stop, so it asks the inbox. While a message that
recovers the turn waits there, the node records the call as an error and starts nothing. The supervisor reads the
delegation as one that was interrupted, then claims the message. The nested run's checkpoint stays where it was and
nothing resumes it, and a later delegation is dispatched with a new ID, so it starts clean.

What the model reads depends on where the turn ended:

- **With a tool call unanswered**, because the tool was running or its approval was waiting. The call reads as
  interrupted, and the new message follows it.
- **Before the agent rendered the turn's message.** The message lived in the run's inbox, so it never reached the
  model's history, and the new turn doesn't replay it. Its USER entry stays in the transcript when the turn's first
  step was saved. Delivering it again is tracked for Rails turns in GitLab
  [issue 639606](https://gitlab.com/gitlab-org/gitlab/-/work_items/639606).
- **In the session's first turn.** The same rules apply, and the goal stays the first message's. When the turn ended
  before its first step was saved, the tip holds no turn, so the message starts the session as a first message does.

No recovery undoes a tool call that ran before the turn ended. The model reads the call as interrupted, with its
result unknown. That includes a tool that finished first, because the tool node saves its results once all of them
are in. That is the design and not a gap: every call of a stopped batch is closed together, with its result in the
model's window and a note that it was interrupted.

A stopped session takes a message only. A failed session also takes a reconnect with no message, which replays the
failed step through `Flow`'s retry. A client can offer it as `/retry`, and the engine adds no directive for it. A
message while Rails still reports the turn running recovers it as well. The Workhorse lock keeps an entry out while a
run streams (see [Where a turn begins](#where-a-turn-begins)), so a turn that reads as running lost its run without
telling Rails, for example when its connection dropped. A decision there is stale, and a reconnect replays the turn
through `Flow`'s retry, as it does after a failure.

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
  tool that finished before its turn stopped reads as interrupted, and the roll forward skips the calls the stop
  interrupted. Approached for chat and chat-partial together.
