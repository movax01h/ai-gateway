# ADR-004: Prompts declare a prefix and a tail

- Status: proposed
- Date: 2026-10-29
- Deciders: `john-slaughter`, `mikolaj_wawrzyniak` (chat engine)
- Consulted: AI Gateway prompt registry maintainers, AI Catalog (`.luke`, `Imjaydip`: the validator),
  `thomas-schmidt` (Duo Developer)
- Related: [ADR-002](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7747) shapes the message the tail
  renders, and [ADR-003](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7748) delivers it

## Context

A user message reaches the model differently depending on the path:

- Legacy `chat.Workflow` stores each message raw and renders the platform's `user` partial around it on every call.
- `Flow` renders an agent's `user` role at the head of every call from `context.goal`, the session's first message.
- The chat engine design has the engine render each message and append it to the entry component's history
  (`chat_engine.md`, stage 3). Nothing on `main` does that yet.

Today's format can't express what an inbox needs. `prompt_template` maps each role to a string or a list of strings,
`user` included, so:

1. **`user` can't hold parts.** Attachments (images, video, audio, files) have nowhere to go.
1. **Whether `user` renders on every call or once per message is decided by the flow, not declared by the prompt.**
   The draft in !7578 inferred it from role layout (`Split`, `NoTail`, `Unsplittable`), which only works while the
   layout is unambiguous.

The rest of what goes wrong comes from elsewhere:

- `goal` doubles as the message being answered. ADR-003 delivers the message on its own.
- Legacy chat renders at read time, so a template change rewrites old messages.
- A per-turn variable rendered on every call changes the prompt prefix and breaks caching. It belongs in what renders
  once.

Constraints:

- Prompts are versioned, and shipped versions don't change. v1 is a stable public API, and flow configs define
  prompts inline too.
- Most flow configs pin prompts by caret range (`^1.0.0`).
- `chat` and chat-partial behave the same, with legacy `chat.Workflow` as the parity reference.
- Each message is rendered once into immutable history.

## Decision

### 1. Prefix and tail are defined by when they render

| Block | Key | Rendered | Stored |
|---|---|---|---|
| Prefix | `system` | On every model call | No |
| Tail | `message` | Once per claim, over the messages its component claims together (ADR-003) | Yes, appended to the component's history |

A model call sends the prefix, then history, and rendered tails are part of history. Nothing renders after history,
so a prefill can't be written. Both blocks come from one resolution and render through the same pipeline, so model
variables render the same in either.

### 2. The keys fix the roles

- **`system`** is one system message at the top of the call. Its parts, if it has several, are content blocks of
  that message, in order. Anthropic, for one, takes system content only at the top, and this keeps it there.
- **`message`** is one template string that renders one user message per claim, so it fits right after history and
  never leaves an assistant message for the next call to continue.
- **Never the prefix alone.** The run that starts a version which opts in delivers the session's first message, and
  refuses to start without one, so the component's first call follows a rendered tail. Every later call follows a
  tool result or a new tail, because the agent loop calls the model again only after one of them.

Neither block holds an assistant turn, so there's no few-shot exchange or prefill. The schema enforces the first two
rules, and the run enforces the third.

### 3. The format is declared, never inferred

- A new-format prompt uses a top-level `template` key instead of `prompt_template`. A prompt that has both is
  rejected. The key is the marker, so there's no `format` or `version` field, and nothing is inferred from which roles
  appear.
- `template` holds `system` and an optional `message`. There's no history placeholder.
- **The default is what every provider supports.** Every provider takes one system prompt, so the format exposes
  that, and anything only some providers offer needs the advanced form. `system` comes in two forms:

  ```yaml
  # Simple: one string.
  template:
    system: "You are a helpful agent."

  # Advanced: the system prompt in parts.
  template:
    system:
      type: system_message
      parts:
        - text: "You are a helpful agent."        # stable instructions
        - text: "The project is {{ project }}."   # per-session context
  ```

  - `type` is required in the advanced form, so a later kind of system content joins with a name of its own and
    nothing has to be inferred. A list under `system` is refused for the same reason.
  - A part is its `text`. Options on a part, such as where caching ends, can be added later: unknown keys are
    refused today, so adding one breaks no config.
- **`system` is one system message, and its parts are content blocks, in order.** Each model gets them as it gets a
  `prompt_template.system` list today:
  - Claude receives them as separate blocks, with the cache breakpoint on the static security block right behind
    the first, so the stable instructions and the security block are cached and the per-session part behind them isn't.
  - Other models get the parts joined into one system prompt (`merges_system_messages`).

  So moving a prompt to the new format doesn't change what any model receives, and the caching from
  [!7793](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7793)
  needs no new code. Caching the first part is today's behavior and the default for now; the default can change to
  fit most prompts, and explicit control can join as an option on a part once there's a case for it.
- `message` is one template string for now. A structured form can follow later, the way `system` has one
  (`{type: ..., parts: [...]}`), for example for attachments or other content types. A string stays valid then, so
  adding it breaks no config. Media hold references, which turn into bytes only when the model call is built
  (ADR-002 §6).
- The platform appends the claimed messages' attachments after the rendered `message`, in the same user message, as
  `assemble_user_message` does today. Not yet on the engine path: there the first message carries only its text, and
  a follow-up adds attachments.
- Every model-family variant of a prompt version declares the same format.
- Only agent-flow consumers read `template`. Other consumers of the shared `PromptConfig` keep reading
  `prompt_template`, and refuse a `template` prompt instead of sending an empty one.
- Only prompts declared inline in a flow may use `template` for now. The prompt registry refuses a prompt file that
  declares it: a flow that references a prompt file can't be routed by its format before the prompt is loaded.
- The new format renders through the same `Prompt` path as the old one, so one place decides the layout. The
  tool-output security block follows `system`'s parts, and each model gets it as it does today: Claude as another
  block, other models joined into the one system prompt (`merges_system_messages`)
  ([!7709](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/7709)).
- Author system content renders before anything per-session, and nothing per-turn renders before history.
  Per-session author content goes in a later part of `system`, so the first part stays the same across sessions.
- A breakpoint on the whole system prompt would cache the per-session parts too, so the breakpoint sits on the static
  security block behind the first part. As an implementation note: `Prompt` builds one LangChain system message per
  part, as it does for a `prompt_template.system` list, and `default_cache_control_injection_points` puts the
  breakpoint on the security block's message. A test renders two sessions and compares the bytes through that message.

The agreed shape, on a generic prompt with the default `message`. The `chat/agent` migration renders its legacy
parity partials in `message` instead (§5):

```yaml
name: Example Agent
model:
  params:
    max_tokens: 32_768
unit_primitive: duo_chat
template:
  system:
    type: system_message
    parts:
      - text: |
          {% include 'chat/agent/partials/system_static/1.0.0.jinja' %}
      - text: |
          {% include 'chat/agent/partials/system_dynamic/1.0.0.jinja' %}
  message: "{{ inbound_messages.text }}"
```

### 4. One prompt object serves both formats

A prompt config exposes the format it declares as one object, whichever key it was written under, and `Prompt`
resolves that object once into what it renders: a per-call render, and a tail render or none. The same object lists
the strings it renders, block by block, which is what the variable check and the security scan read. Callers don't
branch on format:

- **New format:** the per-call render is `system`, and `message` renders once per claim.
- **Old format:** the per-call render is today's whole template, with `user` and history wherever it puts them, and
  there's no tail. Existing flows run byte for byte as today.

### 5. A version opts in by using the new format

- A flow version opts into the inbox (ADR-003 §8) by using new-format prompts. The config is the signal, and nothing
  translates an old-format prompt.
- A version is all new format or all old. One that mixes them refuses to build.
- An old-format version keeps today's delivery path for its whole life. Old-format chat-partial configs keep running
  on the legacy Agentic Chat engine, as they do today. So the inbox never handles an old-format prompt.
- **The format is what routes a chat-partial version to the chat engine**, and there is no second list of versions
  to keep in step with it. Legacy `chat.Workflow` reads `prompt_template` only and has nowhere to put what
  `message` renders, so the declared format already says which engine can run a version. Shipping a config that
  declares `template` is a code change and a deploy, exactly as adding a version to a table was. GitLab decides which
  sessions get that version, through per-session version resolution behind a feature flag.
- A new-format prompt with no `message` gets the platform default, `{{ inbound_messages.text }}`, followed by the
  attachments, as one user message. The cancelled-turn block is added by §6.
- The default isn't legacy chat's `user` partial. A flow that needs legacy parity, such as the engine-owned chat
  configs, ships a `message` that renders the additional-context and slash-command partials as new-format partials
  (§7).
- A prompt that needs a prefill or a few-shot exchange stays on the old format, so its flow can't opt in. No shipped
  flow prompt uses either today.

### 6. The tail renders the messages, and `goal` stays the session's purpose

- The tail gets every variable the prefix gets, plus `inbound_messages` and `cancelled_turn`. `inbound_messages` holds
  the messages claimed together, each with the same keys whatever its kind (`type`, `text`, `content` and
  `decision`), and `inbound_messages.text` joins their text.
- Per-turn values, such as plan mode, stay out of the prefix, so it stays stable. A tail can render them as user-role
  content, frozen when the message renders, or the client can send a change once, as its own message.
- ADR-002 defines the message, and ADR-003 delivers it. The `inputs` follow-up decides how authors reference it. The
  tail's `inbound_messages` should be whatever that input resolves to, under the same name.
- The engine writes `cancelled_turn` with the input it belongs to (ADR-002 §7). The standard `<cancelled-turn>` block
  goes on the render that includes that input, and no other. It's skipped when the tail places it itself, which means
  the template references `cancelled_turn`, or when the author points the input elsewhere. Only a flow that rolls
  back has one: on the chat engine `cancelled_turn` is always empty, and the block never renders.
- `goal` is the session's purpose, and `inbound_messages` are the messages being answered. A tail that renders `goal`
  repeats the first message every turn. That's the author's call, and the docs spell out the difference.
- A `directive` isn't rendered: the component that claims it runs it (ADR-002 §4), so it's never in
  `inbound_messages`.

### 7. Flows move by new versions, in a rolling migration

- Shipped prompts and flow versions don't change. `developer/4.0.0` isn't released before the new pipeline ships, so
  it moves to the new format in place (ADR-003 §8).
- New-format prompts ship as a new major version. A minor version would reach flows that pin by caret range and
  haven't opted in.
- A flow moves when it ships a new version that references new-format prompts, one flow at a time.
- A session never switches format mid-life: Rails pins its flow version, and the flow version pins a prompt major.
  Every version in a major keeps one format, which the validator checks. The one exception is a `developer/4.0.0`
  session started behind its feature flag before the move, which isn't protected (ADR-003 §8).
- Text partials work unchanged inside `system`. Wrappers written for the `user` role, such as the one legacy chat
  renders around each message, move into `message`, around `inbound_messages.text`.

### 8. A dry-run validator marks every flow

A validator loads every flow config, resolves its prompts, and reports for each flow:

- whether it can opt in as it is;
- whether it needs new-format prompts;
- if it can't, the blocker: a prefill, a few-shot exchange or a factory-built prompt.

It also checks the `template` schema, §5's one format per version, §6's tail variables, and that every variant of a
version declares one format. It runs in CI for every flow and prompt in this repository, and behind DWS's
`ValidateFlowConfig`, which the AI Catalog uses to validate customer flows, so customer flows join the rolling
migration too. Components refuse at build time as a backstop.

The rollout is staged, and all three limits are conditions in one place, `opts_into_chat_engine`, so the runtime
and the validator can't disagree:

- **Chat-partial only.** A version that declares `template` anywhere else refuses to build, in the runtime and
  behind `ValidateFlowConfig`. The chat engine is what puts a turn's message in the run's inbox, and no other
  engine delivers one yet.
- **Flows that ship in this repository only.** A config carries a registry identity only when the registry loader
  read it from this repository, and a flow authored in the AI Catalog never does, so it is refused when it is
  saved. Lifting this one is deleting the condition, once customer flows have docs, validation and Rails support
  for building `template` prompts for custom agents.
- **Prompts declared inline only.** A prompt referenced by `prompt_id` and `prompt_version` is loaded after this check
  runs, so its format can't be read here, and the prompt registry refuses a prompt file that declares `template`.
  Lifting this one means resolving referenced prompts in the check, which `agentic_chat` needs for its `chat/agent`
  prompt.

`ValidateFlowConfig` still skips the component dry run for chat-partial flows, so a chat-partial version's prompt
variables are only checked when a session builds the flow. Running the dry run for versions that opt in, so CI
catches a broken prompt, is a follow-up that `developer/4.0.0` waits on.

Classifying old-format layouts lives here, as a migration aid, not in the runtime.

## Consequences

- **The prompt registry API changes.** It returns the typed prompt object from one resolution, and validates the new
  format. The prompt registry maintainers own that part, in its own MR.
- **Two formats live in the registry for a long time.** Old prompts, inline ones in customer flows included, keep
  working as long as v1 does.
- **The docs describe the new format only.** The old format moves out of the Flow Registry docs into its own
  document, marked deprecated, which opens with how to migrate.
- **Shipped chat-partial configs need new versions to opt in,** because opting in means new-format prompts.
- **Old-format chat-partial configs keep running on the legacy Agentic Chat engine,** not the new pipeline, so the
  inbox has no old-format path (ADR-003 §8).
- **Factory-built prompts need new-format equivalents.** `agentic_chat/2.0.0` can't opt in on `chat/agent`, and the
  same goes for `workflow/*`.
- **Authors learn a second format.** The validator's messages and the docs have to make that cheap.
- **Caching.** The prefix stays stable across calls as long as per-turn values stay out of it, and a template change
  never rewrites stored messages. The breakpoint sits on the static security block behind `system`'s first part
  (§3), so it covers the author's first part and the policy, and nothing per-session.
- **One user message per claim.** Messages claimed together render into one user message, so two quick steers don't
  produce consecutive user messages.
- **A prefix that renders `goal` repeats the first message once,** in the system prompt and in the first tail. Chat
  prompts should reference `goal` in the prefix only when they need the session's purpose on every call.
- **Failure moves to validation time.** A new-format prompt is valid by construction, or the validator rejects it, in
  CI or in the AI Catalog.

## Open questions

- Whether attachments get a place of their own in a structured `message`, so the author places them, instead of the platform
  appending them.

- How a batch orders a pending directive, such as `/compact`, against the messages around it.
- How providers treat a user message right after tool results, which some send as a user turn. Batching makes it one
  user message per claim, and a self-hosted smoke test settles the rest before steering ships.
- Something clearer than a non-list input for excluding the cancelled-turn transcript.

## Alternatives considered

1. **Classify role layouts** (`Split`, `NoTail`, `Unsplittable`, the draft in !7578). It needs no new format, but the
   structure is guessed after the fact, and a prefix with a few-shot exchange reads as unsplittable.
1. **General prefix and tail lists** (`format: 2` with `prefix:` and `tail:` lists of role messages, an earlier draft
   of this ADR). They allow few-shot exchanges in the prefix and assistant turns in a tail, but no flow prompt uses
   either, and it's more format to learn. A key can be added if a case comes up.
1. **An explicit `format` or `version` field.** The Flow Registry's `version` keyword already confused authors, and a
   distinct top-level key says the same thing.
1. **Make the existing `user` key an object in new versions.** It fixes attachments, but whether `user` renders on
   every call or once still depends on the flow.
1. **Messages rendered one at a time,** each as its own user message, merged per model at the `Prompt` level. It hides
   the merge from the author. A batch lets the template decide how several messages read.
1. **A closed variable set for the tail** (`inbound_messages` and `cancelled_turn` only). Per-turn values like plan
   mode would have to live in the prefix and break the cache, and declared inputs couldn't reach the tail.
1. **Render at read time,** as legacy chat does. A template change re-renders old messages on deploy, which silently
   rewrites history and breaks the cache.
1. **Keep `user` a string and add a separate attachments key.** It fixes media but not extensibility, and every new
   part type needs another key.
1. **Accept old-format system-only prompts under opt-in, with the default tail** (an earlier draft of this ADR). It
   needs a translation rule from the old format to the new, which adds upkeep and new failure modes, and the config no
   longer says which delivery path a version takes.
1. **A validator ban on `goal` in a tail.** The tail is the author's to write, and documenting how `goal` and
   `inbound_messages` differ is enough.
1. **A boolean mode on each component, or a config field.** Either puts the structure in the flow instead of the
   prompt.
