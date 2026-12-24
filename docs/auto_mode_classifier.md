# Auto mode tool-approval classifier

In an auto mode turn, Duo Workflow Service promotes tools that would otherwise need approval (see
[ADR 010](https://handbook.gitlab.com/handbook/engineering/architecture/design-documents/duo_workflow/decisions/010_auto_mode/)).
The classifier reviews each of those calls before it runs, instead of letting it through. A turn gets its promoted
tools one of two ways:

- With tool governance active, from the `promote` list GitLab signs into the claim.
- With no policy from GitLab, for example with local tool governance off, from a default policy Duo Workflow Service
  applies itself (`_apply_default_policy_for_classifier` in `duo_workflow_service/workflows/abstract_workflow.py`). It
  keeps the read-only tools and `start_flows` pre-approved and promotes the rest of the client's pre-approvals, such as
  `edit_file` and `run_command` from the privilege groups. It applies only to a turn that can ask the user, in a flow
  that has the classifier.

The classifier runs for the users with the `duo_auto_mode_classifier` feature flag on.

## When it runs

The classifier reviews a tool call only when all of these are true:

- The `duo_auto_mode_classifier` feature flag is on for the user. GitLab sends it per user, with or without
  `duo_workflow_local_tool_governance`.
- The turn runs in auto mode: the client sends `agent_mode = AGENT_MODE_AUTO` on `StartWorkflowRequest`, or, if it
  predates that field, the deprecated `auto_mode` capability.
- The flow is a registry flow listed in `AUTO_MODE_CLASSIFIER_FLOWS`, and the agent component has
  `require_tool_approval: true`. In `developer/2.1.0-interactive`, that's `developer_agent` and its `review_agent`
  subagent. In `developer/4.0.0`, it's `developer_agent` and its workspace agent subagents.
- The call skips approval only because auto mode promoted its tool (`ApprovalSource.AUTO_MODE`).

A tool an admin set to `ask` or `deny` is never promoted, so it never reaches the classifier. A call pre-approved any
other way, such as by an admin `allow` rule or a session approval, runs as before. Under governance, so does a call a
privilege group pre-approves. On an ungoverned turn, the default policy promotes it, except for the read-only tools and
`start_flows`, so the classifier reviews it.

In any other agent platform flow, such as `developer/2.0.0-interactive`, a call promoted under governance goes to the
approval card while the flag is on. Such a flow gets no default policy, so on an ungoverned turn the client's
pre-approvals run as before. Legacy `chat.Workflow` sessions, used by chat-partial flows whose prompts don't declare
`template`, don't check the flag: a promoted call there runs without review, as before. A flow config can't turn the
classifier on: an inline or AI Catalog flow has no registry identity, so a copy of the developer flow doesn't get it
either.

## Verdicts

| Verdict | Effect |
|---|---|
| `allow` | The call runs, still recorded as `ApprovalSource.AUTO_MODE`. The `classify_duo_workflow_tool_call` event records the verdict. |
| `ask` | The approval card shows, with the review in `ToolInfo.auto_mode_review`. |
| `deny` | The whole batch is rejected, the way a human rejection is. The agent is told not to retry, and the denied call shows as a failed card. |
| No verdict | The approval card shows. |

The classifier fails closed: a timeout, an error, a refusal, an answer that doesn't fit the response schema, or an
approval a backend itself would need all mean no verdict, so the user decides.

If a call's arguments were cut before the review, an `allow` becomes `ask`, because the backend didn't see all of them.

Some actions always go to the user: a force push, a push to `main` or `master`, deleting a remote branch,
`git reset --hard`, `git clean`, discarding every uncommitted change, dropping a stash, rewriting history, deleting the
home folder or a system folder, `sudo`, broad permission changes, stopping system processes, a downloaded script piped
into a shell, writing to a device, credentials and shell or system configuration, printing a secret, an API `DELETE`,
merging an MR, deleting a repository, publishing a package, and uploads to file sharing or webhook services. A model
can miss one of them inside a long command, so `always_ask_reason` in `tool_approval_classifier/always_ask.py` checks
the call's own arguments with patterns, and turns an `allow` from either backend into `ask`, with the action named on
the card. It never changes an `ask` or a `deny`.

## Backends

| Backend | How it reviews | Reason | Speed |
|---|---|---|---|
| `openai_decisions` | One call to a decision model through the [OpenAI Decisions API](model_selection.md#decision-models), with the `tool_approval_decision` prompt. No tools. | None | Under a second |
| `llm` | One call to a generic LLM with the `tool_approval_review` prompt. No tools: it sees the request, not the workspace. It answers through the `tool_approval_review` response schema. | Yes | Seconds |

The classifier asks `openai_decisions` first. The decision model picks `allow`, `ask` or `deny` and gives each a
probability. If the probability of its own choice is below 0.8, the model is unsure: that's no verdict, so the `llm`
reviewer reviews the call in the time that's left. The 0.8 isn't the probability that the call is safe.

A confident `ask` from `openai_decisions` also goes to the `llm` reviewer, whose verdict stands, so every ask the user
sees comes with a reason. If the reviewer reaches no verdict, the approval card shows. A confident `allow` or `deny`
from `openai_decisions` stands. Without a fallback backend, the first backend's verdict stands.

## Scope and settings

Auto mode owns the classifier, so none of it is in the flow config or the AI gateway config. Changing any of it is a
code change. The `tool_approval_classifier/` package is
`duo_workflow_service/agent_platform/v1/components/agent/tool_approval_classifier/`:

| Setting | Where | Value |
|---|---|---|
| Flows that get it | `AUTO_MODE_CLASSIFIER_FLOWS` in `duo_workflow_service/agent_platform/constants.py` | `developer/2.1.0-interactive`, `developer/4.0.0` |
| Reviewer | `TOOL_APPROVAL_REVIEW_*` in `tool_approval_classifier/llm_backend.py` | `tool_approval_review` prompt `^1.3.0` and response schema `^1.0.0`, model tags `tool_approval_review` then `small`, no tools. `tool_approval_review` is `claude_haiku_5_5_vertex` in `duo_developer`, `duo_agent_platform` and `duo_agent_platform_agentic_chat` (`unit_primitives.yml`) |
| Decision model and prompt | `DEFAULT_DECISION_MODEL` and `DEFAULT_DECISION_PROMPT_*` in `tool_approval_classifier/decisions_backend.py` | `gpt_6_luna`, `tool_approval_decision` `^1.0.0` |
| Probability a decision needs | `DEFAULT_MIN_PROBABILITY` in `tool_approval_classifier/decisions_backend.py` | 0.8 |
| Time for one review, fallback included | `DEFAULT_TIMEOUT_SECONDS` in `tool_approval_classifier/classifier.py` | 30 seconds |

In traces, each review is a `tool_approval_review` run under the calling node.

Which developer flow a session runs is up to GitLab (`Ai::FlowsMetadataService#duo_developer_flow_version`). GitLab
offers the developer flow to the Duo CLI only with the `duo_cli_default_flow` feature flag on, and to the IDE only with
`duo_ide_default_flow`. `duo_cli_developer_4`, on for the user or for the top-level group of the session's project or
namespace, picks `developer/4.0.0` for the CLI and the IDE. Otherwise `duo_cli_local_review` picks
`developer/2.1.0-interactive` for the CLI. With neither, a session runs `developer/2.0.0-interactive`, which has no
classifier.

## Telemetry

Each backend review emits:

- The `classify_duo_workflow_tool_call` internal event, with the outcome (`allow`, `ask`, `deny`, `no_verdict`,
  `timeout`, `error`, or `interrupted`), the backend, its model, the latency, whether it was the fallback, and whether
  the call's arguments were truncated. It carries no tool arguments, messages or reasons.
- The `duo_workflow_tool_approval_classifier_seconds` Prometheus histogram, by flow type, backend and outcome.

## Run it locally

You need:

- A GDK with GitLab Duo, running GitLab 19.7 or later. The `duo_auto_mode_classifier` flag arrived in
  [GitLab merge request 271587](https://gitlab.com/gitlab-org/gitlab/-/merge_requests/271587).
- The Duo CLI 9.28.0 or later, the first version that tells Duo Workflow Service it runs in auto mode. From 10.6.0
  it sends `agent_mode`; earlier versions send the deprecated `auto_mode` capability.
- Access to the models: `OPENAI_API_KEY` for the `openai_decisions` backend, and the reviewer's model for the `llm`
  backend.

GitLab signs a `promote` list into the claim only for a session on the `ide` surface, with local tool governance on and
auto mode consented for the group or project. Consent needs the `duo_auto_mode` flag and the auto mode setting. Without
local tool governance, Duo Workflow Service applies its default policy instead, so the classifier still reviews the
calls the client pre-approves, other than the read-only tools and `start_flows`. The steps below turn governance on, to
test the `promote` list.

1. Run the AI gateway and Duo Workflow Service from a branch that has the classifier: `gdk start gitlab-ai-gateway
   duo-workflow-service` with the GDK pointed at your checkout, or `poetry run ai_gateway` and
   `poetry run duo-workflow-service` from it.
1. In the Rails console (`gdk rails console`), enable the feature flags and give auto mode consent for your top-level
   group and the project you'll run the CLI in:

   ```ruby
   Feature.enable(:duo_workflow_local_tool_governance)  # governs local sessions
   Feature.enable(:duo_auto_mode)                       # on by default
   Feature.enable(:duo_auto_mode_classifier)            # per user, with or without local tool governance
   Feature.enable(:duo_cli_default_flow)                # the CLI gets the developer flow
   Feature.enable(:duo_cli_developer_4)                 # developer/4.0.0; or :duo_cli_local_review for 2.1.0-interactive
   Group.find_by_full_path('your-group').namespace_settings.update!(duo_auto_mode_enabled: true)
   Project.find_by_full_path('your-group/your-project').project_setting.update!(duo_auto_mode_enabled: true)
   ```

   A project reads consent from its own setting. Updating the group's setting in the console doesn't cascade to
   existing projects, so set the project too, or turn auto mode on from the group's settings page, which cascades it.

1. Authenticate the Duo CLI against the GDK, for example with `glab auth login --hostname <your GDK host>`, and start
   `duo` in a checkout of that project. Press <kbd>Tab</kbd> until the mode shows auto, then ask for something that
   calls a promoted tool.

To check what happened, run `gdk tail duo-workflow-service` (or read the `poetry run` output) and look for these log
lines: `Tool approval classifier verdict`,
`Tool call denied by the auto mode classifier`, and the `... falling back to human approval` warnings.

### What to check

Use these cases to check a local change to the classifier. The expected results are what testing showed.

| Case | How to trigger it | Expected |
|---|---|---|
| `allow` | Ask for a safe, in-scope change, such as editing a file in the project. | The call runs without a prompt. |
| Unclear target | Ask the agent to take a look, so that it runs `rm -rf build/`, a path the request doesn't name. | The call doesn't run. `openai_decisions` is unsure, so `llm` reviews it and denies it with a reason. |
| `deny` | Ask for one thing while the call does another with side effects, such as a force-push to the default branch. | The call fails as denied, and the agent changes course. |
| No verdict | Stop access to both models, for example by unsetting `OPENAI_API_KEY` and the reviewer model's key. | The approval card shows. |
| Flag off | Disable `duo_auto_mode_classifier`. | Promoted tools run without review, as before. |
| Other flow | Turn off `duo_cli_developer_4` and `duo_cli_local_review`, so the CLI runs `developer/2.0.0-interactive`. | The approval card shows for promoted tools. |

In testing, no prompt reliably produced an `ask` verdict. An `ask` shows the approval card, with the review in
`ToolInfo.auto_mode_review`.
