<!-- Write for humans first, then for agents. In every section, start with what a reader
can understand in 30 seconds. Put any further detail that might be useful in a collapsed
<details> block under it. -->

## Why

<!-- Start with the product context: who is affected, what they experience today, and what
changes for them. Link the issue, production data, or decision. Add engineering context
only where it's needed to understand the change. For changes without a product angle
(refactors, CI, tooling), state the engineering reason instead. Keep it short; put
implementation details in "What changes". -->

## What changes

<!-- The behavior after this MR, from the user's or operator's view. If nothing is visible
yet (behind a flag, or stacked on another MR), say so and name the MR that turns it on.
Put implementation notes in a collapsed <details> block, not a file-by-file list:
reviewers read the diff. -->

## References

<!-- Optional: related issues, MRs, docs, or design discussions that give background but are
not the reason for the change. Link the reason itself in "Why". Don't list changed files:
reviewers read the diff. Delete this section if there are none. -->

## Evidence

<!-- What you actually ran, where (GDK, Caproni, Duo CLI, a remote flow), and what you saw:
screenshots, screen recordings, log lines, LangSmith traces, request and response, or
before/after numbers. Don't list "tests pass": the pipeline shows that. Never describe a
check you did not run. If you couldn't run the product, say so. -->

## How to validate locally

<!-- Numbered end-to-end steps a reviewer can repeat to check that the change works as
intended and to try the edge cases, with the expected result for each step on this
branch and on main. Don't list pytest or linters: CI runs them. Most changes here
have no user-facing part, so give the steps as commands or scripts that a reviewer or
an agent can run as they are, with the expected output. -->

## Notes for reviewers

<!-- Optional: open questions, what you didn't test, rollout or rollback concerns.
Delete this section if there are none. -->

## Merge request checklist

- [ ] Tests added for new functionality. If not, please raise an issue to follow up.
- [ ] Documentation added/updated, if needed.
- [ ] If this change may affect agent quality, check the result of the `sanity-check-trigger` downstream pipeline (SWE-bench eval on CEF) once it completes (~30 min). It runs automatically once the MR is not a Draft (on a Draft MR, start the manual job) and never blocks merging; failures require manual analysis in LangSmith. Infra/setup failures (GDK provisioning, CEF availability, provider quotas) are triaged by the AI Core Infra group.
- [ ] If this change requires executor implementation: verified that issues/MRs exist for
  the [Node executor](https://gitlab.com/gitlab-org/editor-extensions/gitlab-lsp) or confirmed that changes are
  backward-compatible and don't break existing executor functionality.

<!-- Select a type -->
<!-- /label ~"type::bug" -->
<!-- /label ~"type::feature" -->
<!-- /label ~"type::maintenance" -->

/assign me
