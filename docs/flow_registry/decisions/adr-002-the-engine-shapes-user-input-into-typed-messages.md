# ADR-002: The engine shapes every user input into a typed message, and never renders it

- Status: proposed
- Date: 2026-10-29
- Deciders: `john-slaughter`, `mikolaj_wawrzyniak` (chat engine)
- Consulted:
  - `thomas-schmidt` (continued sessions, [epic 24022](https://gitlab.com/groups/gitlab-org/-/work_items/24022));
  - `rathid` (the server-side queue and steering, [epic 23954](https://gitlab.com/groups/gitlab-org/-/work_items/23954)).
- Replaces: the draft ADR-002 in
  [!7578](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7578), never
  accepted, together with ADR-003 and ADR-004
- Related: [ADR-003](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7748) delivers the message,
  [ADR-004](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7749) renders it

## Context

[`chat_engine.md`](../chat_engine.md) has the engine shape every user message with the same pure stages before the
graph runs, and the ingestion prototype
([!7467](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7467)) built
them:

1. claim attachments into content blocks;
1. tell a platform directive from a message;
1. render the message once.

Rendering in the engine means the engine has to know receivers, prompt templates and node names, which that
prototype showed. ADR-003 moves delivery into a per-run inbox, and ADR-004 moves rendering into the receiving
component's prompt.

Input comes from several places: a turn-start message, a steer mid-run, a directive, a gate answer, a rejection with
feedback, and a supervisor's delegation. The component that renders it needs one shape to read, and a type to branch
on. Today `goal` doubles as the message, so templates can't tell the session's purpose from the message being
answered.

Constraints:

- v1 is a stable public API. New behavior is additive and opt-in.
- Checkpoints resume across deploys and rollbacks in both directions.
- State is checkpointed, as snapshots or deltas, and mailbox rows live in Rails, so media can't travel as bytes.

## Decision

### 1. One shape for every message

Every input is one of four kinds, and each kind carries only the fields it uses:

| Field | Meaning | `message` | `directive` | `answer` | `notice` |
|---|---|---|---|---|---|
| `type` | The kind, as templates see it | `message` | `directive` | `answer` | `notice` |
| `id` | Unique per input, set by its writer (§2) | required | required | required | required |
| `content` | Typed parts, such as text | required | none | required, except with a `decision`: none for an approval, optional feedback for a rejection | required |
| `text` | The text parts joined with newlines | computed | as the user typed it | computed | computed |
| `sender` | Who wrote it: the user, or a named component | required | the user: only the user runs a directive | the user: only the user answers | none: nobody typed it |
| `recipient` | The addressee: stamped by the client, or set by a supervisor (ADR-003 §5, §7) | optional | optional | ignored: a reply is found by `in_reply_to` | optional |
| `in_reply_to` | The approval or question it answers (ADR-003 §6) | none | none | required | none |
| `decision` | A decision on an approval: `choice`, `approval_source` and `policy_ref` | none | none | optional | none |
| `command`, `argument` | The directive and its instruction, such as `compact` and `keep the plan` | none | parsed from `text` | none | none |

- A part is an object with a `type`, such as `{type: text, text: ...}`, and maps one to one to a LangChain content
  block. It holds only JSON values. A media part holds a reference, never bytes (§6), and a part type the gateway
  doesn't read is refused (§8).
- A message's fields can't be reassigned once it's built, and its parts are copies of what the writer sent. Nested
  values aren't frozen, so a component treats what it claims as read-only, and a retry reads what the writer sent.
- The type can't contradict the fields: only the user's text can be a `directive`, an `answer` always has an
  `in_reply_to`, and nothing an input holds can be one of the engine's directives below.
- `sender` is the user for an input that came through the user's own channel, even when the engine or a gate builds
  the message, and whether or not a human typed it. Every other writer names itself as a component, as a supervisor
  does. Only a `message` can come from a component: a `directive` and an `answer` are always the user's, and a saved
  one that names anyone else doesn't load. So a component's input never acts with the user's authority. A component
  without a name, or a blank `recipient`, is invalid.
- A `notice` tells the agent something nobody typed, such as where the user mentioned it or that a pipeline passed.
  It is an input like the others: it can come with a message or on its own, and whatever an agent claims together
  renders as one user message (ADR-004 §6). It has no `sender`, so it carries no one's authority and doesn't start the
  cycle budget again (ADR-003 §3). The session page never shows it as something people wrote. A notice that comes with
  a message carries that message's `recipient`, so both reach the same agent.
- A `decision`'s choice is approve or reject and nothing else, because a gate can't guess what an unknown choice means
  for consent. `in_reply_to` stays outside the `decision`, because an input gate's answer has one without a decision.
- A decision carries its approval attribution, so the gate still records it for each tool call. It's the same
  attribution the request carries today: `approval_source`, which DWS resolves with `ApprovalSource.from_approval`,
  and `policy_ref`, the client's provenance. No writer can claim a session approval: the engine reads one as
  `user_explicit`, as `from_approval` does. Who resolves the rest of `approval_source` for a row is an open question
  below.
- The Python representation lives in `duo_workflow_service/agent_platform/core/inbox/message.py`, and the code is
  authoritative for how it enforces these rules.

A `directive` is the user's kind of a wider family: a signal for the system, which the component that claims it acts
on instead of rendering. The engine issues the other kind, an internal directive, for a component to act on. What each
kind validates follows from who can make it:

| | User directive | Internal directive |
|---|---|---|
| `type` | `directive` | its own, such as `recovery` |
| Made by | The engine, from the user's text (§2) | The engine, on its own |
| `text`, `command`, `argument` | The user's text, and the command parsed from it | none: nothing typed can be one |
| `sender` | the user | none: it is no one's input, so it carries no one's authority |
| `recipient` | optional | optional |
| Loads from a row or a checkpoint | yes | never |
| Reaches a template | yes | never |

An internal directive isn't an input. No client sends one, and it lives only in the run's inbox (ADR-003), which is
never stored, so it is never a mailbox row. What a client sends or a checkpoint holds loads only as one of the four
kinds of input above, so no data can become one. The view a template reads leaves it out (ADR-004 §6).

The first is `recovery`. The engine puts it beside the user's message when that message recovers a turn that stopped,
failed or lost its run. The flow's `recovery` status says the same to every node that reads state, but a parallel
supervisor's dispatched run reads the state its `Send` carried, saved before the turn ended or lost its run. Its
dispatch node reads the inbox instead, and starts no subagent while a `recovery` waits there. The agent that claims
the message claims the `recovery` with it, so it is pending exactly as long as the recovery.

In code, `Directive` is the family and is never built itself. `UserDirective` is the user's kind, and
`InternalDirective` the engine's, with `Recovery` the first of its kinds.

### 2. The type follows from the fields

| Input | Type | Built by |
|---|---|---|
| A message at the turn boundary, or a steer mid-run | `message` | The engine, from the mailbox row |
| A platform directive, such as `/compact` | `directive` | The engine, from the mailbox row (stage 2) |
| An input or external gate answer, or an approval decision with or without feedback | `answer` | The engine, or the gate when the feedback rides the resume (ADR-003 §8) |
| A delegation from a supervisor to its subagent | `message` | The supervisor, inside the graph, as its `sender`. It isn't a mailbox row (ADR-003 §7) |
| What the client says about the situation of a request | `notice` | The engine, from the request's `agent_platform_client_context` envelope (§5). Later, a client's mailbox row |

The type follows from the fields, whoever builds the message:

- A row from the user with no `in_reply_to` that the engine identifies as a platform directive (stage 2) is a
  `directive`. A reply is always an `answer`, even when its text is a directive. Only the user runs platform
  directives, so a component's message never is one.
- Any other row with neither an `in_reply_to` nor a `decision` is a `message`.
- A row with a `decision` is an `answer`, with or without feedback. Its readers tell a rejection from an approval by
  the `decision`.
- A row with an `in_reply_to`, text and no `decision` is an `answer`, as an input gate's answer is.
- When the user types instead of choosing at a tool approval, the client stamps a reject `decision`. Only the client
  knows it showed an approval card, and the engine doesn't read gate kinds (ADR-003 §1). Stamping it is part of the
  client capability (ADR-003 §8).
- A supervisor's delegation is a `message` to its subagent, with the supervisor as `sender`.

`id` comes from the writer. For a mailbox row it's the row's `correlation_id`, a UUID the client creates, so a message
sent twice maps to the row that already exists. For a delegation it's the `delegate_task` call ID. An input that arrives
without a row, through the bridge or on a resume (ADR-003 §8), gets its ID from the engine.

### 3. Input is validated where it enters DWS

The engine validates each row when it reads it into the inbox, never inside a component. A row must have an ID, at
least one part unless it's a decision, and an `in_reply_to` when it carries a decision. A row with an approve decision
has no parts, because an approval carries nothing but the decision. A row must also follow the field rules in §1 and
§6, such as a known `choice`, no blank `recipient` and no bytes in a part.

A row that fails validation never reaches the inbox. When it's the input that would start or resume a run, such as a
message at the turn boundary or a gate's answer, the run doesn't start: the session stays `IDLE` or `INPUT_REQUIRED`, and the client gets an error that says what to fix, so the user
can send it again. A steer that fails goes back to the user as unsent, and the run in flight carries on. Rows only exist where GitLab declares the mailbox (ADR-003 §8), and a legacy client's decisions still ride the resume,
so validation never sees what older clients and older GitLab send.

### 4. The engine shapes, and renders nothing

`chat_engine.md`'s stages 1 and 2 stay: attachments are claimed into content parts, and platform directives are told
from messages. Stage 3 changes from "render the user message once" to "build the typed message". The receiving
component renders it (ADR-004), by default through `inbound_messages.text`, which a template can replace by iterating
the items.

The engine doesn't run a directive either. It delivers it as a `directive` message, and the component that claims it
runs it, because running `/compact` needs the component's internals.

### 5. Envelopes stay in `context:inputs`

Additional context, such as page context, is flow-scoped. It stays in `context:inputs`, refreshed at the
start of every run that carries input, a turn-start message or a resume (stage 4). A steer can't write state mid-run,
so it doesn't refresh them. The message has no context field.

The exception is `agent_platform_client_context`, the text a client writes about the situation of one request. A
client will send that as a `notice` row in the mailbox (ADR-003). Until clients do, the envelope is the way to send a
notice: it belongs to that request, not to the flow, so the engine turns it into a `notice` beside the request's
message (§1) instead of keeping it in `context:inputs`, where a later request would still read it. The engine reads it
for the agent, so the engine declares its version constraint and schema, and checks it like any other envelope. A
request without one brings no notice. A flow that declares the envelope reads it from `context:inputs` itself, as
before. A request that answers a waiting approval or question brings no notice yet, because the gate claims the answer
and no message enters with it.

### 6. Media parts hold references, never bytes

A media part carries a reference, such as an upload ID. Each kind of media is its own part type, such as a
`FileReferencePart`, so the `inputs` follow-up can read parts the way it reads text.

The prompt registry turns a reference into bytes when it builds the model call, close to the model clients, so the
engine never couples to them. Bytes never sit in a row or in state.

A plain-text document the user attached, such as an @-file, is the exception: it's text, not bytes, and it arrives with
its content. It's a `text-plain` part, LangChain's standard `PlainTextContentBlock`, with the path as its `title`. A
part type that maps to a LangChain standard block uses that block's type and keys.

### 7. A stopped turn stays in history, so the engine writes no `cancelled_turn`

Rolling forward is the only recovery strategy the engine supports. A turn that stopped, failed or lost its run is over
where it ended, and the next message recovers it from the tip (see [Recovery](../chat_engine.md#recovery)). Nothing
the turn did is discarded: its messages and its renders stay in history, and the model reads an unfinished tool call as
interrupted. So there is no cancelled transcript to carry, and the engine writes nothing to
`context:inputs.cancelled_turn`.

### 8. Fields are additive only

Fields and part types can be added, never removed or renamed. A consumer ignores fields it doesn't know. A tail that
doesn't branch on a message's `type` renders it like any other message (ADR-004).

A part type is different, because nothing in a gateway can render one it doesn't read: a media part's reference only
turns into bytes in that gateway's prompt registry (§6). So the engine refuses an input with a part type it doesn't
read, and logs the type. The client gets an error that names the type and says to upgrade the AI Gateway or send the
input without it (§3), rather than a model that silently never sees the part. A gateway supports a part type before a
client sends it, which is the usual deploy order: the Duo Workflow Service first, then GitLab. A new kind, such as
`notice`, follows the same order, because an older gateway can't load a row of a kind it doesn't know.

## Consequences

- **`chat_engine.md`.** Stage 2 still tells a directive from a message, but delivers it instead of running it. Stage 3
  is rewritten, and stage 5's budget reset moves to the agent that renders (ADR-003). Recovery's "cleared once read"
  goes too: the engine binds the envelope to one input, and only the render that includes that input carries it
  (ADR-004 §6).
- **The resume no longer needs a rendered-content field on `FlowEvent`.** `chat_engine.md` planned one, but decisions
  now arrive as rows (ADR-003 §6). On the bridge they stay text, as today.
- **Legacy `chat.Workflow` consumes the same stages today, and renders at read time.** It needs stage 3's render step
  kept as a function it calls itself.
- **New v1 surface.** The message shape becomes readable by templates through ADR-004, and later by flow config
  through the `inputs` follow-up.

## Open questions

These come from !7578:

- When do per-message envelopes leave `context:inputs`, for example an @-file becoming a `FileReferencePart`? That
  includes a steer's @-file, which can't reach `context:inputs` mid-run. The chat engine's `file` and `snippet` items
  have left: they're `text-plain` parts of the message (§6). Other categories, such as `issue` or `merge_request`, are
  still open.
  ([thread](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7578#note_4052592432))
- How does the prompt registry cache media bytes?
  ([thread](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7578#note_4052593050))
- Can flow authors read the message, or is it framework-only until there's a consumer? The `inputs` follow-up takes
  this one.
  ([thread](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7578#note_4052590267))

New here:

- Who resolves `approval_source` for a row: whoever writes the row, or DWS from the raw approval fields, as it does
  from the request today? The answer decides whom the field trusts.
- What else does a `sender` change, besides ruling out directives and answers: the USER log entry, the budget
  reset (ADR-003 §3) and how a template frames the message? The first MR that puts a delegation in an inbox answers
  it (ADR-003 §7).
  ([thread](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7747#note_4140175504))
- Can an `answer` come from a component, such as a supervisor answering its subagent's question? Today an answer's
  `sender` is always the user. Allowing a component later is additive (§8): a gateway that doesn't allow it refuses a
  saved component's answer instead of reading it as the user's.
  ([thread](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7881#note_4176072804))

## Alternatives considered

1. **The engine renders each message at ingestion,** stage 3 as `chat_engine.md` plans it. It works, but the engine
   has to know receivers, prompt templates and node names.
1. **The engine runs directives itself,** as `chat_engine.md` plans for `/compact`. Running one needs a component's
   internals.
1. **The engine appends a raw `HumanMessage`.** The author's `user` template can't frame later messages, and the
   engine writes component state.
1. **Per-component markers** (`context:<name>.last_inbound_id`) instead of one shape. They depend on two keys changing
   together, and a dropped message leaves no trace.
1. **The message under `context`.** `context` is deep-merged, so a new message mixes with an unconsumed one, and it's
   copied into every dispatched subagent.
1. **A `recovers_turn` flag on the message that recovers a turn,** instead of an internal directive. It puts a signal
   for the system inside content for a model, and needs rules of its own: only the user's message may carry it, and a
   text that reads as a directive has to stay a message when it's set.
1. **An internal directive spelled as text, such as `/recover`,** parsed like the user's. The engine then has to keep
   the user from typing it, with a list of commands only the engine may build. A directive without text can't collide
   with anything typed.
1. **A string message with side fields for attachments.** Every new part type needs another field.
1. **A `feedback` type for a rejection with text, and a `task` type for a delegation.** No reader of feedback needs
   its own type: the gate branches on the `decision`, and the agent finds it by `in_reply_to`. A delegation differs
   from a message only in who sent it, which `sender` says for any writer.
1. **`from` and `to`.** `from` is a Python keyword, so the field would need an alias with a different name in Python.
   `sender` and `recipient` pair without one.
1. **`recipient` with a reply flag instead of `in_reply_to`.** A flag says a row is a reply, not which question it
   answers. The gate binds a decision to the exact `AIMessage` the user saw, and finds it by that ID on a retry
   (ADR-003 §6).
