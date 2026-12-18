# Auto routing changelog

This page records every change to the Auto routing pool for Duo Developer: the models that Auto can pick
from in each tier. The pool is set under `models_for_tags` for `duo_developer` in
[`unit_primitives.yml`](../../ai_gateway/model_selection/unit_primitives.yml).

## Adding an entry

Add an entry when a merge request does any of these:

- Adds or removes a tier.
- Adds a model to a tier, removes one, or moves one between tiers.
- Changes how a tier's sessions are split between its models.
- Changes the classifier model.

Follow these rules:

1. Add the entry in the same merge request as the change, first under [Entries](#entries).
1. Copy the template below and keep its parts in the same order. Leave out **Notes** if there are none.
1. Write the heading as the day you write the entry and the kind of change, such as
   "2026-12-17: model added to medium".
1. In the summary line, say what changed in each tier. Give each model's `name` and `gitlab_identifier`
   from `models.yml`.
1. In **Why**, link the eval, data or discussion that informed the change.
1. Keep each part to three sentences or fewer, and link to issues or runs instead of repeating the
   information.

Template:

```markdown
### YYYY-MM-DD: kind of change and tiers

<details>
<summary>Short summary of the change. Name the models and tiers the change affects.</summary>

Issue: [project#123](full URL)

Merge request: [project!456](full URL) (its merge date is the date of the change)

**Why:** the reason for the change, with a link to what informed it.

**Notes:** anything else a reader of the results needs to know.

</details>
```

## Entries

The date in each heading is the day the entry was written. The date of the change is the day its merge
request merged, which the linked merge request shows.

### 2026-12-17: models added to medium and small tiers

<details>
<summary>Medium adds GPT-6.2 Sol (<code>gpt_6_2_sol</code>). Small adds Gemini 4 Hydrogen (<code>gemini_4_hydrogen_vertex</code>).</summary>

Issue: [ai-assist#4563](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4563)

Merge request: [ai-assist!8881](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/merge_requests/8881)

**Why:** a tier with one model has nothing to compare that model with. Medium on Sonnet 5.5 alone also
costs the same as the default model, so it cannot save anything. The new models are judged on production
sessions against the
[stop rule in the issue](https://gitlab.com/gitlab-org/modelops/applied-ml/code-suggestions/ai-assist/-/work_items/4563#note_4498167126).

**Notes:** GPT-6.2 Sol requires paid credits. When the paid credits gate is enforced, a trial without
purchased credits always gets Sonnet 5.5 in `medium`. Leave those sessions out if comparing the two medium
models.

</details>
