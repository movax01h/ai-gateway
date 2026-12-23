---
name: verify-boundary-freshness
description: Check that a tighter model boundary still reaches every path within 1 hour (rule 1) and that a fresh token is never refused an allowed model (rule 1b), using the TLA+ model in duo_workflow_service/verification/boundary_freshness. Use before merging any change that touches token lifetimes, the model boundary claim or header, GenerateToken, the DWS authentication interceptor or ExecuteWorkflow stream limits, or when asked whether the 1-hour freshness promise still holds.
license: MIT
metadata:
  slash-command: enabled
---

# Verify boundary freshness

Everything this skill uses is in `duo_workflow_service/verification/boundary_freshness/`. Read its `README.md` first for the rules, what is checked, the setup, the accepted exceptions and the open findings. This skill is what to do with a result.

## Run it

Run `./drift.sh <gitlab-checkout>`, then `./check.sh`, as the README's Setup and Run sections describe. A `drift.sh` exit of 2 means some rows weren't checked: don't treat it as clean. The results assume `DUO_WORKFLOW_BOUNDARY_TOKEN_EXPIRY_ENABLED` isn't `false` where Duo Workflow Service runs; with it `false`, rule 1 doesn't hold.

## When drift.sh lists a change

For each changed file, read the diff from the `SYNC` commit and decide which of these it is.

1. **No effect.** Copy, comments, formatting, or code the model doesn't describe. Check this against `CodeFacts.tla` and the actions in `Rule1Freshness.tla`, not against the commit message.
2. **The model no longer describes the code.** A lifetime changed, a check moved, one step became two, or a new path reaches a token or a stream. Update `CodeFacts.tla`, or the action in `Rule1Freshness.tla`, from the code. Cite the file and the symbol, not a line number, then update `covered.txt`.
3. **The promise changed on purpose.** Changing rule 1 or 1b is a product decision. Stop and ask the product manager for model governance.

Then run `./check.sh`.

## When check.sh says error

A result of `error`, or a line that starts with `error:`, means TLC didn't run or didn't finish, so there is no trace to replay. Check `TLA2TOOLS` and Java against the README's Setup section, read the log `check.sh` names, and run it again.

## When a result is UNEXPECTED

Open the log `check.sh` names. TLC prints a sequence of steps that breaks the rule. Replay that sequence against the real code, one step per action, and cite the file and line for each step.

1. If any step can't happen in the code, the model is wrong. Fix the model and say what was wrong.
2. If every step can happen, it is a bug. Name the commit that introduced it and state the harm in one sentence.

Never weaken an invariant, shrink `MaxTime` or `Grace`, or change product code just to make the check pass.

When you report a broken rule to a person, give the path as numbered steps in plain words with a timeline. Don't paste TLA+.

## If KnownException, HostingFinding or RetryFinding starts to hold

Someone closed the gap. Confirm it in the code, then retire the config:

1. Move its invariant into the config that checks the same client: `WithinTheHourViaPreFlagToken` into `Flow.cfg`, or `HostingChangeReachesCachedTokens` or `WithinTheHourViaIdeRetry` into `Ide.cfg`.
2. Take its path out of `AcceptedExceptions` or `OpenFindings` in `Rule1Freshness.tla`. For `RetryFinding`, take it out of `BlockedModelStopsWithinTheHour` too.
3. Delete the config, and remove it from the loop and the header comment in `check.sh`. The check fails on a missing config.
4. Update the README: the config table, "What is checked", and the section on the exception or finding.

`HostingFinding` holds only once `IdeCacheKeyHasHostingSwitch` in `CodeFacts.tla` is `TRUE`. Set it when `direct_access_token_cache_key` in gitlab includes the hosting switches. `RetryFinding` holds only once `IdeRequestRetries` in `Rule1Freshness.tla` stops at the token's expiry. Change it when the gateway does.

## If StaleCacheKey, KillSwitch, ChatCap or Remint starts to hold

These break one fact on purpose. If one holds, the model can no longer see that fault, so a pass from the other configs means less. Find the change to `Rule1Freshness.tla` that hid it and fix that. Don't change the expected result.

## Moving SYNC

Move `SYNC` forward only after `drift.sh` is clean against the new commits, or every listed change has been classified and the model updated, and `check.sh` passes. `SYNC` pins a commit on this repository's `main` and the tip of GitLab position 13 (`model-governance-13-copy-pass`, gitlab-org/gitlab!274384), and lists the refs `drift.sh` fetches them from. After that branch is deleted, `drift.sh` still finds the commit through the merge request's ref. Once the gitlab stack merges, re-pin the gitlab commit to its merge commit on gitlab's `master`: run `drift.sh` against `master`, classify what it lists as above, run `check.sh`, then set `GITLAB_SYNC` and `GITLAB_SYNC_FETCH=master`. When `drift.sh` says the pin needs moving, this is the step it means. If position 13 was rebased and the old commit can't be fetched, there is nothing to compare with: read every gitlab file in `covered.txt` at the new tip against `CodeFacts.tla` and `Rule1Freshness.tla`, then pin that tip. Uncommitted work never moves `SYNC`.
