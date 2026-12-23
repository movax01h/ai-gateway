# Model boundary freshness check

A small TLA+ model of how a model boundary reaches every path that can call a model, and a script that checks two rules against it.

## The rules

1. **Rule 1.** If an admin tightens the model boundary at time T, then after T + 1 hour no model call goes out for a model the new boundary blocks. A model call means each call to a provider, not the start of a session.
2. **Rule 1b.** A request made with a fresh token is never refused a model the boundary allows. Fresh means the client asked for the token after the boundary last started allowing the model. This includes a token Rails hands out from its cache. A chat stream counts from when it opened, because Rails builds its headers then. Opening a stream with an older `GenerateToken` token doesn't make that token fresh.

Without rule 1b, a boundary that refused everything would pass rule 1.

The check also holds older tokens and streams to a limit. One from before the boundary was loosened keeps the stricter boundary until it expires or ends, and has to stop refusing the model within an hour. Loosening means unblocking a model, turning GitLab-hosted models back on or turning the `model_boundary` flag off.

Tightening means blocking the model at any level, turning GitLab-hosted models off, turning the flag on, or moving a project under a stricter parent.

The Model governance page tells customers a change applies within one hour. Rule 1 is that sentence, written so a tool can check it.

## What this is and isn't

The check explores every ordering of saves, token mints, stream opens and model calls in the model, in 15-minute steps. It says the rules hold for the model. It says they hold for the code only as far as the model matches the code, and `covered.txt` lists exactly which files and symbols the model was read from.

It does not replace tests. It covers one promise.

The model follows one GitLab-hosted model, two levels that can each block it (a parent and a child), and the GitLab-hosted switch. It doesn't tell a country block from a family, provider or model block. All four are lists on the same saved rows and reach a token the same way, so they have the same timing. Whether each one refuses the right models is a question for ordinary tests.

## Files

| File | What it holds |
|---|---|
| `Rule1Freshness.tla` | The model: saves, tokens, streams, calls and the rules |
| `CodeFacts.tla` | Every value taken from the code, with the file and symbol it comes from |
| `covered.txt` | Each file the model reads, what it takes, and which part of the model depends on it |
| `SYNC` | The gitlab and ai-gateway commits the model was last confirmed against, and the refs to fetch them from |
| `*.cfg` | The ten runs, listed under "Run" |
| `drift.sh` | Lists covered files that changed since `SYNC`, and exits 2 when it can't check a row |
| `check.sh` | Runs every config and compares each result with what is expected |

## When to run it

Run it when you change anything in `covered.txt`. In this repository that means token lifetimes, the boundary claim, `GenerateToken`, the DWS authentication interceptor, or how long an `ExecuteWorkflow` stream can stay open.

Nineteen of the covered files are in `gitlab-org/gitlab`. `drift.sh` needs a gitlab checkout to check them.

## Setup

The check needs Java 11 or later and `tla2tools.jar` 1.7.4.

```shell
curl -fsSLO https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
echo "936a262061c914694dfd669a543be24573c45d5aa0ff20a8b96b23d01e050e88  tla2tools.jar" | shasum -a 256 -c
export TLA2TOOLS="$PWD/tla2tools.jar"
```

Keep the jar outside the repository.

## Run

Both checkouts need the `SYNC` commits. The ai-assist commit is on this repository's `main`. The gitlab commit is the tip of GitLab position 13 (`model-governance-13-copy-pass`, gitlab-org/gitlab!274384), which isn't on `master` until the gitlab stack merges. When a checkout lacks a `SYNC` commit, `drift.sh` fetches it from `origin` through the refs `SYNC` lists: the branch first, then the merge request's ref, which GitLab keeps after the branch is deleted, then the commit itself. If position 13 is rebased, neither ref reaches the commit any more, and a fetch of the commit works only while GitLab still has it. Set `DRIFT_FETCH_REF` to try another ref first.

Once the gitlab stack merges, the gitlab commit in `SYNC` is re-pinned to its merge commit on `master`.

```shell
./drift.sh ~/path/to/gitlab
./check.sh
```

`check.sh` prints one line per config. `ok` on all ten means nothing new broke. `UNEXPECTED` means a result changed, and the log it names has a path to the broken rule. A result of `error`, or a line that starts with `error:`, means TLC didn't run or didn't finish, so there's no path to read: check the setup first.

| Config | Expected | Means |
|---|---|---|
| `RailsAndChat.cfg` | holds | both rules, for requests Rails signs and for chat |
| `Ide.cfg` | holds | both rules, for tokens held by IDEs and CLIs, apart from the two open findings below |
| `Flow.cfg` | holds | both rules, for flow tokens and their streams, apart from the accepted exception below |
| `KnownException.cfg` | breaks | the accepted exception is still there |
| `HostingFinding.cfg` | breaks | the open finding on the hosting switch is still there |
| `RetryFinding.cfg` | breaks | the open finding on slow requests is still there |
| `StaleCacheKey.cfg` | breaks | rule 1b fails when the IDE token cache key loses the policy versions |
| `KillSwitch.cfg` | breaks | rule 1 fails when Duo Workflow Service stops ending a governed stream at its token's expiry |
| `ChatCap.cfg` | breaks | rule 1 fails when a chat stream can run for 75 minutes |
| `Remint.cfg` | breaks | rule 1 fails when the AI Gateway and Duo Workflow Service accept each other's tokens |

The last four turn one fact in `CodeFacts.tla` wrong on purpose. If one of them starts to hold, the check has stopped being able to see that fault.

Each client has its own run. Clients read the boundary and the clock but never each other, so separate runs find the same breaks as one combined run, in seconds.

The log of a run that breaks names the first broken rule. The path is in `lateVia` or `wrongVia` in the last state of the trace.

What to do with a drift or an unexpected result is in the `verify-boundary-freshness` skill, under `.agents/skills/`.

## What is checked

The check runs rule 1 as a whole, and again split by path, so an accepted exception or an open finding can't hide a new break somewhere else. Rule 1b is split the same way.

| Invariant | Path | Code |
|---|---|---|
| `WithinTheHourViaRails` | Rails signs each request | gitlab `claim.rb`, `chain.rb`, `tokens.rb`, `ai_gateway.rb` |
| `WithinTheHourViaChat` | Chat over the Workhorse websocket | gitlab `connection_config_service.rb` |
| `WithinTheHourViaIde` | Tokens the gateway mints for IDEs and CLIs | `user_access_token.py`, gitlab `code_suggestions_client.rb` |
| `WithinTheHourViaIdeRetry` | A gateway request still running when its token expires | open finding, expected to break |
| `WithinTheHourViaFlowNewToken` | A flow token given out after the save | `server.py` GenerateToken |
| `WithinTheHourViaFlowTokenFromBefore` | A flow token given out before the save | `server.py`, `authentication_interceptor.py` |
| `WithinTheHourViaPreFlagToken` | A token minted while the flag was off | accepted exception, expected to break |
| `AllowedModelsNeverRefused` | Rule 1b on every path, except the hosting switch finding | all of the above |
| `HostingChangeReachesCachedTokens` | A cached IDE token after GitLab-hosted models are turned back on | open finding, expected to break |
| `OldTokensStopRefusingWithinTheHour` | Tokens and streams from before a loosening | all of the above |

The flow rows stand for any client that opens an `ExecuteWorkflow` stream with a token from `GenerateToken`. No GitLab client does at the `SYNC` commits: the CI job connects over the websocket, like chat, and the tokens Rails gets from `GenerateToken` aren't used to open a stream. The model keeps these paths, which can only add violations, so a client that starts using such a token is already covered.

## Shown able to fail

`StaleCacheKey.cfg`, `KillSwitch.cfg`, `ChatCap.cfg` and `Remint.cfg` run with every check. These other changes were made by hand, and each breaks the check too.

| Scratch change | Model change | Result |
|---|---|---|
| IDE token lifetime raised to 2 hours | `IdeTokenTTL == 8` | `WithinTheHourViaIde` breaks |
| Flow token stops carrying the boundary | `FlowTokenCarriesBoundary == FALSE` | `WithinTheHourViaFlowNewToken` breaks |
| A child's save replaces its parent's block | `CurrentClaim` reads `childBlocks` alone | `WithinTheHourViaRails` breaks |
| A refusal that ignores what the claim says | `Refuses(c) == TRUE` | `AllowedModelsNeverRefused` breaks |

## Open findings

Nobody has accepted either of these, so they aren't exceptions.

### GitLab-hosted models stay refused after they are turned back on

An IDE can be refused GitLab-hosted models for up to an hour after an administrator turns them back on. This applies to GitLab Self-Managed and GitLab Dedicated.

1. An administrator turns GitLab-hosted models off in Where models run.
2. An IDE asks for a direct access token. The request is refused, but only after Rails has minted a token that says GitLab-hosted models are off, and cached it.
3. The administrator turns GitLab-hosted models back on. The switch isn't part of the cache key, so the key stays the same.
4. The IDE asks again and gets the cached token. The gateway refuses every completion made with it. Rails hands it out for up to 55 minutes, and it works until it expires.

It refuses too much and never lets a blocked model run, so rule 1 isn't affected. The fix belongs in `direct_access_token_cache_key` in gitlab. Once it's in, set `IdeCacheKeyHasHostingSwitch` to `TRUE` and follow the skill's steps for retiring the finding.

### A slow gateway request can call the model after its token expires

The AI Gateway checks a token once, when a request arrives, and keeps its boundary until the request ends. When a provider call fails, the gateway calls the provider again without looking at the token.

1. An IDE gets a token that allows a model. Moments later an administrator blocks the model.
2. Just before the token expires, the IDE sends a request with it. The gateway accepts the request.
3. The provider call is slow and fails.
4. The gateway retries. The token has expired by then and the hour is over, and the blocked model runs.

Cloud Run ends a gateway request after 10 minutes, so the last such call goes out at most 10 minutes after the hour. A deployment without that limit has no such bound. The next request with the same token is refused.

This breaks rule 1 as written. The fix belongs in the AI Gateway, for example by not retrying once the token has expired. `RetryFinding.cfg` shows it until then.

## Accepted exceptions

### A token from before the flag was on

A token minted while the `model_boundary` flag was off carries no boundary, so Duo Workflow Service doesn't end its stream at the token's expiry. After the flag is turned on, a stream opened on such a token can run a model that saved boundary rows now block, for up to about two hours. Only a client that opens a stream with a `GenerateToken` token can reach this, and no GitLab client does at the `SYNC` commits (see "What is checked"). Turning the flag on is a rollout step, not a save by an admin, and the exception was accepted on that basis. The same stream also misses anything an administrator blocks after the flag is on, so for up to two hours after rollout the exception covers real saves too. `KnownException.cfg` keeps it visible: if that run starts to hold, someone closed the gap and the model should say so.

### A run on a self-hosted Duo Workflow Service

A run already going on a self-hosted Duo Workflow Service when "Self-hosted models" is turned off keeps its model until it ends. That service has no stream cap in code. The model covers GitLab-hosted models only, so no config shows this one.

## Not covered

1. Whether the gateway reads a claim correctly.
2. Self-hosted models, including the second accepted exception.
3. Token expiry leeway. The model allows a call at the exact expiry time and nothing in the code has been checked against that.
4. How long a stream lasts anywhere except Cloud Run. The model uses the 3,600-second `request_timeout` in `.runway/duo-workflow-svc/`, and nobody has checked that Cloud Run stops every model call at that point. The EKS deployment in `.runway/duo-workflow-svc-eks/` sets no such limit. Chat with GitLab-hosted models on GitLab Self-Managed and GitLab Dedicated depends on the cap most: those streams open with a CustomersDot token, which outlives the hour, so ending the stream at token expiry doesn't help there. If the cap goes up, rule 1 breaks (`ChatCap.cfg`).
5. Whether `DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED` is on. It is on by default and no file in `.runway/` sets it, but a deployment's secrets could. With it set to `false`, rule 1 breaks (`KillSwitch.cfg`).
6. A deployment that gives the AI Gateway and Duo Workflow Service the same `CLOUD_CONNECTOR_SERVICE_NAME`. A token names the service that signed it as its audience, and each service refuses any other audience, so neither accepts the other's token while the names differ. They differ in `docs/auth.md` and `.runway/`. If they matched, and the services trusted each other's keys, a new token could carry the old claim for a fresh hour, and rule 1 would break (`Remint.cfg`).
7. Times finer than 15 minutes. A stream that starts seconds after Rails builds its headers ends seconds past the hour, and the model can't show that.
