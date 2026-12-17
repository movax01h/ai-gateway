import pytest
from langchain_core.tools import ToolException

from ai.features.plan.workplan.components.workplan_readiness import (
    WorkplanReadinessVerdict,
    WorkplanReadinessVerdictInput,
    has_revised_plan,
)
from duo_workflow_service.policies.target_tool_governance import governs

EVIDENCE = "`app/models/user.rb` has no `archived_at` column"
DEFECT = {
    "defect_class": "wrong-target",
    "defect": "The plan fixes the importer, not the exporter.",
    "falsification": "Export one project and compare the file.",
}
UNDESCRIBED = "1. **blocking** The review found a defect of class `wrong-target` and did not describe it."
URL = "https://gitlab.com/namespace/project/-/work_items/42"
NO_DEFECT = {"defect_class": "none", "defect": "", "falsification": ""}
BLOCKING = {"text": "Add the test.", "blocking": True, "evidence": EVIDENCE}
# A plan with no Assumptions section.
PLAN = "## Why\n\nThe reason."


def _dimensions(each=20, **overrides):
    names = ("coverage", "groundedness", "specificity", "feasibility", "completeness")
    return {**dict.fromkeys(names, each), **overrides}


def _scorer(dimensions=None, claim=None, items=None):
    return {
        "dimensions": dimensions or _dimensions(),
        "claim": claim or {"ruling": "none"},
        "items": items or [],
    }


async def _run(
    scorer, falsifier=None, plan=PLAN, announcement=None, url=None, **second_round
):
    # Through `_arun`, as a deterministic step calls it: the result must still be a dict a router can read.
    return await WorkplanReadinessVerdict(metadata={})._arun(
        scorer=scorer,
        falsifier=falsifier,
        plan=plan,
        announcement=announcement,
        work_item_url=url,
        **second_round,
    )


class TestScore:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("dimensions", "items", "score", "verdict", "level"),
        [
            (_dimensions(), [], 100, "plan is ready", "High"),
            (_dimensions(15, coverage=20), [], 80, "plan is ready", "High"),
            # Below 80 with a blocking point, or with a dimension rated below 10. Otherwise the score does not go below the
            # ready band.
            (_dimensions(15), [BLOCKING], 75, "needs refinement", "Medium"),
            (_dimensions(10, coverage=0), [BLOCKING], 40, "needs refinement", "Medium"),
            (_dimensions(5, coverage=15), [BLOCKING], 35, "incomplete", "Low"),
            (_dimensions(0), [BLOCKING], 0, "incomplete", "Low"),
        ],
    )
    async def test_score_is_the_sum_of_the_dimensions(
        self, dimensions, items, score, verdict, level
    ):
        result = await _run(_scorer(dimensions, items=items), NO_DEFECT, PLAN, "@dev")

        assert (result["score"], result["verdict"]) == (score, verdict)
        # The comment names the level of the verdict, never the score.
        assert result["announcement"].startswith(
            f"@dev\n\n**Readiness: {level} ({verdict}).**"
        )
        assert f" {score} " not in result["announcement"]

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("dimensions", "items", "score", "text"),
        [
            pytest.param(
                _dimensions(15),
                [],
                80,
                "The ratings add up to 75, raised to 80 because no point blocks.",
                id="no_points",
            ),
            pytest.param(
                _dimensions(10, coverage=20),
                [{"text": f"Item {number}."} for number in range(5)],
                80,
                "The ratings add up to 60, raised to 80 because no point blocks.",
                id="only_non_blocking_points",
            ),
        ],
    )
    async def test_no_blocking_point_keeps_the_plan_ready(
        self, dimensions, items, score, text
    ):
        result = await _run(_scorer(dimensions, items=items), NO_DEFECT, PLAN, "@dev")

        assert (result["score"], result["verdict"]) == (score, "plan is ready")
        assert (result["capped"], result["next_step"]) == (False, "publish")
        assert result["text"].endswith(text)
        assert result["announcement"].startswith(
            "@dev\n\n**Readiness: High (plan is ready).**"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("dimensions", "items", "score", "verdict"),
        [
            pytest.param(_dimensions(0), [], 0, "incomplete", id="no_ratings"),
            pytest.param(
                _dimensions(15, coverage=5),
                [],
                65,
                "needs refinement",
                id="one_dimension_mostly_failing",
            ),
            pytest.param(
                _dimensions(15, completeness=0),
                [{"text": "Add the tests."}],
                60,
                "needs refinement",
                id="one_dimension_absent_with_a_non_blocking_point",
            ),
        ],
    )
    async def test_a_dimension_rated_below_10_gets_no_floor(
        self, dimensions, items, score, verdict
    ):
        # The rubric calls a rating of 5 mostly failing and 0 absent, so the plan keeps the sum of its ratings.
        result = await _run(_scorer(dimensions, items=items), NO_DEFECT, PLAN, "@dev")

        assert (result["score"], result["verdict"]) == (score, verdict)
        assert result["text"].endswith(
            f"The ratings add up to {score}; no cap applied."
        )

    @pytest.mark.asyncio
    async def test_the_result_of_a_scored_plan(self):
        result = await _run(
            _scorer(items=[{"text": "Name the file."}]), NO_DEFECT, PLAN, "@dev ready"
        )

        assert result == {
            "text": "Readiness score: 95 of 100 (plan is ready). "
            "The ratings add up to 100, capped by 1 non-blocking point.",
            "score": 95,
            "uncapped_score": 100,
            "capped": True,
            "verdict": "plan is ready",
            "blocking_items": 0,
            "next_step": "publish",
            "unscored": None,
            "revision_feedback": "",
            "feedback": "1. **non-blocking** Name the file.",
            "announcement": "@dev ready\n\n**Readiness: High (plan is ready).** "
            "The review has 1 non-blocking point. "
            "To read them, open the readiness details panel.",
        }

    @pytest.mark.asyncio
    async def test_fields_it_does_not_read_are_ignored(self):
        scorer = {**_scorer(), "rationale": "Solid plan."}

        result = await _run(scorer, {**NO_DEFECT, "confidence": 0})

        assert result["score"] == 100


class TestCap:
    """What caps the score, and what the session line says capped it.

    `capped_by` is None when the ratings already add up to the cap or less.
    """

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("claim", "falsifier", "items", "dimensions", "score", "capped_by"),
        [
            # The falsifier's defect.
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                DEFECT,
                [],
                _dimensions(),
                20,
                "a confirmed defect",
                id="confirmed_with_no_known_fix",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE, "resolution": "Fix it."},
                DEFECT,
                [],
                _dimensions(),
                50,
                "a confirmed defect",
                id="confirmed_with_a_known_fix",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                {**DEFECT, "defect": ""},
                [],
                _dimensions(),
                20,
                "a confirmed defect",
                id="confirmed_with_no_description",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                DEFECT,
                [],
                _dimensions(0, coverage=10),
                10,
                None,
                id="confirmed_below_the_cap",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": "  "},
                DEFECT,
                [],
                _dimensions(),
                95,
                "1 non-blocking point",
                id="confirmed_without_evidence_does_not_block",
            ),
            pytest.param(
                {"ruling": "plausible", "evidence": EVIDENCE},
                DEFECT,
                [],
                _dimensions(),
                75,
                "1 blocking point",
                id="plausible_with_evidence",
            ),
            pytest.param(
                {"ruling": "plausible", "evidence": EVIDENCE},
                DEFECT,
                [],
                _dimensions(10),
                50,
                None,
                id="plausible_below_the_cap",
            ),
            pytest.param(
                {"ruling": "plausible"},
                DEFECT,
                [],
                _dimensions(),
                95,
                "1 non-blocking point",
                id="plausible_without_evidence_does_not_block",
            ),
            pytest.param(
                {"ruling": "none"},
                DEFECT,
                [],
                _dimensions(),
                95,
                "1 non-blocking point",
                id="no_ruling_on_a_reported_defect_does_not_block",
            ),
            pytest.param(
                {"ruling": "none", "evidence": EVIDENCE},
                DEFECT,
                [],
                _dimensions(),
                75,
                "1 blocking point",
                id="no_ruling_with_evidence_on_a_reported_defect",
            ),
            pytest.param(
                {"ruling": "refuted", "evidence": EVIDENCE},
                DEFECT,
                [],
                _dimensions(),
                100,
                None,
                id="refuted",
            ),
            pytest.param(
                {"ruling": "refuted", "evidence": " "},
                DEFECT,
                [],
                _dimensions(),
                95,
                "1 non-blocking point",
                id="refuted_without_evidence_does_not_block",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                NO_DEFECT,
                [],
                _dimensions(),
                100,
                None,
                id="ruling_on_no_defect",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                None,
                [],
                _dimensions(),
                100,
                None,
                id="no_falsifier_result",
            ),
            # The scorer's items.
            pytest.param(
                {"ruling": "none"},
                NO_DEFECT,
                [BLOCKING],
                _dimensions(),
                75,
                "1 blocking point",
                id="blocking_with_evidence",
            ),
            pytest.param(
                {"ruling": "refuted", "evidence": EVIDENCE},
                DEFECT,
                [BLOCKING],
                _dimensions(10),
                50,
                None,
                id="blocking_below_the_cap",
            ),
            pytest.param(
                {"ruling": "none"},
                NO_DEFECT,
                [{"text": "Add the test.", "blocking": True}],
                _dimensions(),
                95,
                "1 non-blocking point",
                id="blocking_without_evidence_counts_as_non_blocking",
            ),
            pytest.param(
                {"ruling": "none"},
                NO_DEFECT,
                [{"text": "Name the file."}, {"text": "Name the test."}],
                _dimensions(),
                90,
                "2 non-blocking points",
                id="two_non_blocking",
            ),
            pytest.param(
                {"ruling": "none"},
                NO_DEFECT,
                [{"text": f"Item {number}."} for number in range(4)],
                _dimensions(),
                85,
                "4 non-blocking points",
                id="more_than_three_non_blocking",
            ),
            pytest.param(
                {"ruling": "none"},
                NO_DEFECT,
                [{"text": "Name the file."}, {"text": "  "}],
                _dimensions(15, coverage=20),
                80,
                None,
                id="non_blocking_below_the_cap",
            ),
            # Both.
            pytest.param(
                {"ruling": "plausible", "evidence": EVIDENCE},
                DEFECT,
                [BLOCKING],
                _dimensions(),
                75,
                "2 blocking points",
                id="unsettled_defect_and_a_blocking_item",
            ),
            pytest.param(
                {"ruling": "plausible"},
                DEFECT,
                [BLOCKING],
                _dimensions(),
                75,
                "1 blocking point",
                id="unsettled_defect_without_evidence_and_a_blocking_item",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                DEFECT,
                [BLOCKING],
                _dimensions(),
                20,
                "a confirmed defect",
                id="a_confirmed_defect_caps_lower_than_a_blocking_item",
            ),
        ],
    )
    async def test_what_caps_the_score(
        self, claim, falsifier, items, dimensions, score, capped_by
    ):
        result = await _run(_scorer(dimensions, claim, items), falsifier)

        ratings = sum(dimensions.values())
        assert (result["score"], result["uncapped_score"]) == (score, ratings)
        assert result["capped"] == (capped_by is not None)
        assert result["text"].endswith(
            f"The ratings add up to {ratings}, capped by {capped_by}."
            if capped_by
            else f"The ratings add up to {ratings}; no cap applied."
        )


class TestFeedback:
    PROBLEM = "1. **blocking** The plan fixes the importer, not the exporter."
    NOT_BLOCKING = "1. **non-blocking** The plan fixes the importer, not the exporter."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("claim", "falsifier", "feedback", "blocking_items"),
        [
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                DEFECT,
                [PROBLEM, f"    - **Evidence:** {EVIDENCE}"],
                1,
                id="confirmed_with_no_known_fix",
            ),
            pytest.param(
                {
                    "ruling": "confirmed",
                    "evidence": f" {EVIDENCE} ",
                    "resolution": " Change the exporter instead. ",
                },
                DEFECT,
                [
                    PROBLEM,
                    "    - **Fix:** Change the exporter instead.",
                    f"    - **Evidence:** {EVIDENCE}",
                ],
                1,
                id="confirmed_with_a_known_fix",
            ),
            pytest.param(
                {"ruling": "plausible", "evidence": f" {EVIDENCE} "},
                DEFECT,
                [
                    PROBLEM,
                    "    - **Verify first:** Export one project and compare the file.",
                    f"    - **Evidence:** {EVIDENCE}",
                ],
                1,
                id="plausible_with_evidence",
            ),
            pytest.param(
                {"ruling": "plausible"},
                DEFECT,
                [
                    NOT_BLOCKING,
                    "    - **Verify first:** Export one project and compare the file.",
                ],
                0,
                id="plausible_without_evidence_does_not_block",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": ""},
                DEFECT,
                [
                    NOT_BLOCKING,
                    "    - **Verify first:** Export one project and compare the file.",
                ],
                0,
                id="confirmed_without_evidence_does_not_block",
            ),
            pytest.param(
                {"ruling": "none"},
                DEFECT,
                [
                    NOT_BLOCKING,
                    "    - **Verify first:** Export one project and compare the file.",
                ],
                0,
                id="no_ruling_on_a_reported_defect_does_not_block",
            ),
            pytest.param(
                {"ruling": "plausible"},
                {**DEFECT, "falsification": " "},
                [NOT_BLOCKING],
                0,
                id="no_experiment",
            ),
            pytest.param(
                {"ruling": "plausible", "evidence": EVIDENCE},
                {**DEFECT, "falsification": " "},
                [
                    PROBLEM,
                    "    - **Verify first:** The review named no experiment. "
                    "Check whether the evidence shows the defect.",
                    f"    - **Evidence:** {EVIDENCE}",
                ],
                1,
                id="no_experiment_with_evidence_is_still_to_verify",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE},
                {**DEFECT, "defect": " "},
                [UNDESCRIBED, f"    - **Evidence:** {EVIDENCE}"],
                1,
                id="a_confirmed_defect_with_no_description_names_its_class",
            ),
            pytest.param(
                {"ruling": "plausible", "evidence": EVIDENCE},
                {**DEFECT, "defect": " "},
                [
                    UNDESCRIBED,
                    "    - **Verify first:** Export one project and compare the file.",
                    f"    - **Evidence:** {EVIDENCE}",
                ],
                1,
                id="an_unsettled_defect_with_no_description_names_its_class",
            ),
            pytest.param(
                {"ruling": "plausible"},
                {**DEFECT, "defect": " ", "falsification": " "},
                [],
                0,
                id="a_defect_with_a_class_and_nothing_else_is_no_point",
            ),
            pytest.param(
                {"ruling": "refuted"},
                DEFECT,
                [
                    NOT_BLOCKING,
                    "    - **Verify first:** Export one project and compare the file.",
                ],
                0,
                id="refuted_without_evidence_does_not_block",
            ),
            pytest.param(
                {"ruling": "refuted", "evidence": EVIDENCE}, DEFECT, [], 0, id="refuted"
            ),
        ],
    )
    async def test_the_claim_is_the_first_point(
        self, claim, falsifier, feedback, blocking_items
    ):
        result = await _run(_scorer(claim=claim), falsifier)

        assert result["feedback"].splitlines() == feedback
        assert result["blocking_items"] == blocking_items

    @pytest.mark.asyncio
    async def test_each_text_of_a_point_is_put_on_one_line(self):
        # A blank line inside a point would end the Markdown list.
        items = [
            {
                "text": "Name the migration.\n\nAdd it to  step 2.",
                "blocking": True,
                "evidence": "db/migrate/ has no file\nfor the column",
            },
            {"text": "Name the test."},
        ]

        result = await _run(_scorer(items=items), NO_DEFECT)

        assert result["feedback"].splitlines() == [
            "1. **blocking** Name the migration. Add it to step 2.",
            "    - **Evidence:** db/migrate/ has no file for the column",
            "2. **non-blocking** Name the test.",
        ]

    @pytest.mark.asyncio
    async def test_blocking_points_come_first_and_the_list_stops_at_three(self):
        items = [
            {"text": "Name the migration file."},
            {"text": "Add the missing test.", "blocking": True, "evidence": EVIDENCE},
            {"text": "  "},
            {"text": "No evidence for this one.", "blocking": True},
            {"text": "Dropped: the fourth item."},
        ]

        result = await _run(_scorer(items=items), NO_DEFECT)

        assert result["feedback"].splitlines() == [
            "1. **blocking** Add the missing test.",
            f"    - **Evidence:** {EVIDENCE}",
            "2. **non-blocking** Name the migration file.",
            # Blocking needs evidence, so this one is listed as non-blocking.
            "3. **non-blocking** No evidence for this one.",
        ]
        assert result["blocking_items"] == 1

    @pytest.mark.asyncio
    async def test_every_blocking_point_is_listed_and_the_others_only_fill_up_to_three(
        self,
    ):
        blocking = [{**BLOCKING, "text": f"Blocker {number}."} for number in range(4)]
        items = [{"text": "Name the file."}, *blocking, {"text": "Name the test."}]

        result = await _run(_scorer(items=items), NO_DEFECT, PLAN, "@dev ready")

        assert result["feedback"].splitlines()[::2] == [
            "1. **blocking** Blocker 0.",
            "2. **blocking** Blocker 1.",
            "3. **blocking** Blocker 2.",
            "4. **blocking** Blocker 3.",
        ]
        assert "**non-blocking**" not in result["feedback"]
        assert result["blocking_items"] == 4
        assert result["announcement"].endswith(
            "The review found 4 blocking points to resolve before an implementer "
            "starts. To read them, open the readiness details panel."
        )

    @pytest.mark.asyncio
    async def test_two_blocking_points_leave_room_for_one_other(self):
        items = [
            {"text": "Name the file."},
            BLOCKING,
            {"text": "Name the test."},
            {**BLOCKING, "text": "Add the migration."},
        ]

        result = await _run(_scorer(items=items), NO_DEFECT)

        assert result["feedback"].splitlines()[::2][:2] == [
            "1. **blocking** Add the test.",
            "2. **blocking** Add the migration.",
        ]
        assert (
            result["feedback"].splitlines()[-1] == "3. **non-blocking** Name the file."
        )
        # The reviser also gets the point that the feedback has no room for.
        assert result["revision_feedback"].splitlines()[-2:] == [
            "3. **non-blocking** Name the file.",
            "4. **non-blocking** Name the test.",
        ]


class TestNextStep:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("claim", "falsifier", "items", "next_step", "revision_feedback"),
        [
            pytest.param(None, NO_DEFECT, [], "publish", "", id="no_points"),
            pytest.param(
                None,
                NO_DEFECT,
                [{"text": "Name the file.", "blocking": False, "evidence": ""}],
                "publish",
                "",
                id="only_a_non_blocking_point",
            ),
            pytest.param(
                None,
                NO_DEFECT,
                [{"text": "Add the test.", "blocking": True, "evidence": ""}],
                "publish",
                "",
                id="a_blocking_item_without_evidence_does_not_block",
            ),
            pytest.param(
                None,
                NO_DEFECT,
                [
                    {"text": "Name the file.", "blocking": False, "evidence": ""},
                    BLOCKING,
                ],
                "revise",
                # Blocking points first, then every point that does not block.
                f"1. **blocking** Add the test.\n    - **Evidence:** {EVIDENCE}\n"
                "2. **non-blocking** Name the file.",
                id="a_blocking_item",
            ),
            pytest.param(
                {"ruling": "plausible", "evidence": EVIDENCE},
                DEFECT,
                [],
                "revise",
                "1. **blocking** The plan fixes the importer, not the exporter.\n"
                "    - **Verify first:** Export one project and compare the file.\n"
                f"    - **Evidence:** {EVIDENCE}",
                id="an_unsettled_defect_with_evidence",
            ),
            pytest.param(
                {"ruling": "plausible"},
                DEFECT,
                [],
                "publish",
                "",
                id="an_unsettled_defect_without_evidence",
            ),
            pytest.param(
                {"ruling": "confirmed", "evidence": EVIDENCE, "resolution": "Fix it."},
                DEFECT,
                [],
                "revise",
                "1. **blocking** The plan fixes the importer, not the exporter.\n"
                f"    - **Fix:** Fix it.\n    - **Evidence:** {EVIDENCE}",
                id="a_confirmed_defect",
            ),
            pytest.param(
                {"ruling": "refuted", "evidence": EVIDENCE},
                DEFECT,
                [],
                "publish",
                "",
                id="a_refuted_defect",
            ),
        ],
    )
    async def test_a_blocking_point_asks_for_a_revision(
        self, claim, falsifier, items, next_step, revision_feedback
    ):
        result = await _run(
            _scorer(claim=claim, items=items),
            falsifier,
            "## Why\n\nThe reason.\n\n## Assumptions\n\n- One.",
        )

        assert result["next_step"] == next_step
        # Every point when one blocks, and never the plan's assumptions.
        assert result["revision_feedback"] == revision_feedback


class TestRevision:
    """The second run of a flow that revises the plan once."""

    REVISION = {
        "decision": "plan_ready",
        "plan": "## Why\n\nRevised.\n\n## Assumptions\n\n- Revised.",
        "announcement": "@dev revised",
        "tracks": [{"key": "api", "workplan": "## Why"}],
    }

    @pytest.mark.asyncio
    @pytest.mark.parametrize("revision", [None, REVISION])
    async def test_the_result_never_carries_the_plan_or_its_tracks(self, revision):
        # A tool result is sanitised: the steps that publish read the plan from the agents.
        result = await _run(_scorer(items=[BLOCKING]), NO_DEFECT, revision=revision)

        assert "plan" not in result
        assert "tracks" not in result

    @pytest.mark.parametrize(
        ("revised_plan", "expected"),
        [("## Why", True), (None, False), ("", False), (" \n", False), (1, False)],
    )
    def test_a_revised_plan_replaces_the_first_one_when_it_has_text(
        self, revised_plan, expected
    ):
        assert has_revised_plan(revised_plan) is expected

    @pytest.mark.asyncio
    async def test_the_revised_plan_is_scored_with_its_own_review(self):
        result = await _run(
            _scorer(items=[BLOCKING]),
            DEFECT,
            announcement="@dev draft",
            revision=self.REVISION,
            revised_scorer=_scorer(_dimensions(15)),
            revised_falsifier=NO_DEFECT,
        )

        # The revised review has no blocking point, so its ratings of 75 are raised to the floor.
        assert result["score"] == 80
        # The assumptions of the plan that was scored.
        assert result["feedback"] == "**Assumptions**\n\n- Revised."
        assert result["announcement"] == (
            "@dev revised\n\n**Readiness: High (plan is ready).** "
            "The review lists the plan's assumptions. "
            "To read them, open the readiness details panel."
        )
        assert result["next_step"] == "publish_revised"

    @pytest.mark.asyncio
    async def test_a_revised_plan_that_is_still_blocked_is_not_revised_again(self):
        result = await _run(
            _scorer(),
            NO_DEFECT,
            revision=self.REVISION,
            revised_scorer=_scorer(items=[BLOCKING]),
            revised_falsifier=NO_DEFECT,
        )

        assert result["blocking_items"] == 1
        assert result["score"] == 75
        # Not "revise" again: there is one revision.
        assert result["next_step"] == "publish_revised"

    @pytest.mark.asyncio
    async def test_a_revised_plan_without_a_review_is_returned_unscored(self):
        first = await _run(_scorer(items=[BLOCKING]), NO_DEFECT)
        result = await _run(
            _scorer(items=[BLOCKING]), NO_DEFECT, revision=self.REVISION
        )

        assert result["announcement"] == "@dev revised"
        assert result["next_step"] == "publish_revised"
        assert result["unscored"] == "The plan was not reviewed."
        # Nothing of the first result is left when flow state merges this one into it.
        assert first | result == result
        assert result["score"] is None
        assert result["feedback"] is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "revision",
        [
            {"decision": "plan_ready"},
            {"decision": "plan_ready", "plan": None},
            {"decision": "plan_ready", "plan": " \n", "announcement": "@dev new"},
            "not an answer",
        ],
    )
    async def test_a_revision_without_a_plan_keeps_the_first_plan_and_its_review(
        self, revision
    ):
        first = await _run(_scorer(items=[BLOCKING]), NO_DEFECT, PLAN, "@dev draft")
        result = await _run(
            _scorer(items=[BLOCKING]),
            NO_DEFECT,
            PLAN,
            "@dev draft",
            revision=revision,
            # The review of a plan that does not exist.
            revised_scorer=_scorer(),
            revised_falsifier=NO_DEFECT,
        )

        # Not "revise" again: the flow would route back to the reviser. And the write step of the first plan.
        assert result == first | {"next_step": "publish"}


class TestAsk:
    """The run of a flow whose reviser can ask, after the reviser answered."""

    ASKED = {"decision": "ask_question"}
    PAUSED = {
        "next_step": "ask",
        "text": "The reviser asked about a point of the review. The run waits for the answers, "
        "and nothing is written yet.",
    }

    async def _second_run(self, revision, **inputs):
        return await _run(
            _scorer(items=[BLOCKING]),
            NO_DEFECT,
            PLAN,
            "@dev draft",
            revision=revision,
            **inputs,
        )

    @pytest.mark.asyncio
    async def test_a_question_without_a_plan_pauses_the_run(self):
        first = await _run(_scorer(items=[BLOCKING]), NO_DEFECT, PLAN, "@dev draft")
        result = await self._second_run(self.ASKED, reviser_can_ask=True)

        # The first plan's result, so the same fields: flow state merges this run into the first.
        assert result == first | self.PAUSED

    @pytest.mark.asyncio
    async def test_an_unscored_first_plan_pauses_too(self):
        result = await _run(None, plan=PLAN, revision=self.ASKED, reviser_can_ask=True)

        assert result["score"] is None
        assert (result["next_step"], result["text"]) == tuple(self.PAUSED.values())

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("revision", "inputs", "next_step"),
        [
            # A flow without the gate has no route for "ask".
            pytest.param(ASKED, {}, "publish", id="a_flow_that_can_not_pause"),
            pytest.param(
                ASKED, {"reviser_can_ask": False}, "publish", id="not_allowed_to_ask"
            ),
            pytest.param(
                {"decision": "plan_ready"},
                {"reviser_can_ask": True},
                "publish",
                id="no_plan_and_no_question",
            ),
            pytest.param(
                "not an answer",
                {"reviser_can_ask": True},
                "publish",
                id="not_an_answer",
            ),
            # The plan wins: it is reviewed and published, whatever the decision says.
            pytest.param(
                {"decision": "ask_question", "plan": "## Why"},
                {"reviser_can_ask": True},
                "publish_revised",
                id="a_question_with_a_plan",
            ),
        ],
    )
    async def test_any_other_answer_is_published(self, revision, inputs, next_step):
        result = await self._second_run(revision, **inputs)

        assert result["next_step"] == next_step
        assert result["text"] != self.PAUSED["text"]

    @pytest.mark.asyncio
    async def test_the_run_after_the_answers_replaces_the_paused_result(self):
        paused = await self._second_run(self.ASKED, reviser_can_ask=True)
        result = await self._second_run(
            TestRevision.REVISION,
            revised_scorer=_scorer(),
            revised_falsifier=NO_DEFECT,
            reviser_can_ask=True,
        )

        assert result["next_step"] == "publish_revised"
        # Nothing of the paused result is left when flow state merges this one into it.
        assert paused | result == result


class TestAssumptions:
    ASSUMPTIONS = "- **Port:** 8000.\n- **Tests:** none."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("plan", "items", "feedback"),
        [
            pytest.param(
                f"## How\n\nSteps.\n\n## Assumptions\n\n{ASSUMPTIONS}\n",
                [{"text": "Name the file."}],
                f"1. **non-blocking** Name the file.\n\n**Assumptions**\n\n{ASSUMPTIONS}",
                id="after_the_items",
            ),
            pytest.param(
                f"## Assumptions\n{ASSUMPTIONS}\n\n### Detail\n\nMore.\n\n## Next\n\nNo.",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}\n\n### Detail\n\nMore.",
                id="alone_and_up_to_the_next_heading_of_its_level",
            ),
            pytest.param(
                f"### **assumptions**\n\n{ASSUMPTIONS}",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}",
                id="any_heading_level_and_case",
            ),
            pytest.param(
                "## Why\n\nAssumptions are listed nowhere.",
                [{"text": "Name the file."}],
                "1. **non-blocking** Name the file.",
                id="no_section",
            ),
            pytest.param("## Assumptions\n\n## Next", [], "", id="empty_section"),
            pytest.param(
                f"## 6. Assumptions:\n\n{ASSUMPTIONS}\n\n## 7. Next\n\nNo.",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}",
                id="numbered_heading_with_a_colon",
            ),
            pytest.param(
                f"**Why**\n\nText.\n\n**Assumptions:**\n\n{ASSUMPTIONS}\n\n**Next**\n\nNo.",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}",
                id="bold_line_up_to_the_next_bold_line",
            ),
            pytest.param(
                f"**Assumptions**\n{ASSUMPTIONS}\n\n### Next\n\nNo.",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}",
                id="bold_line_up_to_the_next_heading",
            ),
            pytest.param(
                f"## Assumptions\n\n{ASSUMPTIONS}\n\n```shell\n# Not a heading.\ngo run .\n```\n\n## Next",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}\n\n```shell\n# Not a heading.\ngo run .\n```",
                id="a_comment_in_a_code_block_does_not_end_it",
            ),
            pytest.param(
                f"```markdown\n## Assumptions\n\nAn example.\n```\n\n## Assumptions\n\n{ASSUMPTIONS}",
                [],
                f"**Assumptions**\n\n{ASSUMPTIONS}",
                id="a_heading_in_a_code_block_does_not_open_it",
            ),
            pytest.param(
                "## Assumptions\n\n- A\n~~~\n```\n## In the block\n~~~\n\n## Risks\n\n- R",
                [],
                "**Assumptions**\n\n- A\n~~~\n```\n## In the block\n~~~",
                id="a_code_block_closes_on_the_marker_that_opened_it",
            ),
            pytest.param(
                "## Assumptions\n\n- A\n````markdown\n```python\n## In the block\n```\n`````\n- B\n\n## Risks",
                [],
                "**Assumptions**\n\n- A\n````markdown\n```python\n## In the block\n```\n`````\n- B",
                id="a_shorter_marker_or_one_with_a_language_does_not_close_a_code_block",
            ),
            pytest.param(
                f"Assumptions\n\n{ASSUMPTIONS}", [], "", id="a_plain_line_is_no_heading"
            ),
        ],
    )
    async def test_the_assumptions_of_the_plan_end_the_feedback(
        self, plan, items, feedback
    ):
        result = await _run(_scorer(items=items), NO_DEFECT, plan)

        assert result["feedback"] == feedback

    @pytest.mark.asyncio
    async def test_the_assumptions_do_not_change_the_score(self):
        plan = f"## Assumptions\n\n{self.ASSUMPTIONS}"

        result = await _run(_scorer(), NO_DEFECT, plan)

        assert (result["score"], result["capped"]) == (100, False)
        assert result["blocking_items"] == 0


class TestAnnouncement:
    READ = "To read them, open the readiness details panel."
    ASSUMING = "## Assumptions\n\n- **Port:** 8000."

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("items", "plan", "note"),
        [
            pytest.param(
                [BLOCKING, {"text": "Name the file."}, {"text": "Name the test."}],
                ASSUMING,
                "**Readiness: Medium (needs refinement).** The review found "
                "1 blocking point to resolve before an implementer starts, plus "
                f"2 non-blocking points and the plan's assumptions. {READ}",
                id="blocking_and_non_blocking_points_and_assumptions",
            ),
            pytest.param(
                [BLOCKING, BLOCKING],
                ASSUMING,
                "**Readiness: Medium (needs refinement).** The review found "
                "2 blocking points to resolve before an implementer starts, plus "
                f"the plan's assumptions. {READ}",
                id="blocking_points_with_assumptions",
            ),
            pytest.param(
                [BLOCKING],
                PLAN,
                "**Readiness: Medium (needs refinement).** The review found "
                f"1 blocking point to resolve before an implementer starts. {READ}",
                id="blocking_point_only",
            ),
            pytest.param(
                [{"text": "Name the file."}],
                ASSUMING,
                "**Readiness: High (plan is ready).** The review has "
                f"1 non-blocking point and lists the plan's assumptions. {READ}",
                id="non_blocking_point_and_assumptions",
            ),
            pytest.param(
                [{"text": "Name the file."}, {"text": "Name the test."}],
                PLAN,
                "**Readiness: High (plan is ready).** The review has "
                f"2 non-blocking points. {READ}",
                id="non_blocking_points_only",
            ),
            pytest.param(
                [],
                ASSUMING,
                "**Readiness: High (plan is ready).** The review lists "
                f"the plan's assumptions. {READ}",
                id="assumptions_only",
            ),
            pytest.param(
                [],
                PLAN,
                "**Readiness: High (plan is ready).**",
                id="empty_feedback",
            ),
        ],
    )
    async def test_the_score_follows_the_comment_of_the_planner(
        self, items, plan, note
    ):
        result = await _run(
            _scorer(items=items), NO_DEFECT, plan, " @dev The plan is ready.\n"
        )

        assert result["announcement"] == f"@dev The plan is ready.\n\n{note}"

    @pytest.mark.asyncio
    async def test_it_counts_the_points_that_the_feedback_shows(self):
        items = [{"text": f"Item {number}."} for number in range(5)]

        result = await _run(_scorer(items=items), NO_DEFECT, PLAN, "@dev ready")

        assert result["announcement"] == (
            "@dev ready\n\n**Readiness: High (plan is ready).** The review "
            f"has 3 non-blocking points. {self.READ}"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("url", "link"),
        [
            pytest.param(URL, f"{URL}?show=readiness", id="plain"),
            pytest.param(f" {URL}\n", f"{URL}?show=readiness", id="padded"),
            pytest.param(f"{URL}?a=1", f"{URL}?a=1&show=readiness", id="with_a_query"),
            pytest.param(
                f"{URL}#note_1", f"{URL}?show=readiness#note_1", id="with_a_fragment"
            ),
        ],
    )
    async def test_it_links_to_the_readiness_details_panel(self, url, link):
        result = await _run(_scorer(items=[BLOCKING]), NO_DEFECT, PLAN, "@dev", url)

        assert result["announcement"].endswith(
            f"To read them, open the [readiness details panel]({link})."
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("url", [None, "", " "])
    async def test_without_a_url_it_names_the_panel_without_a_link(self, url):
        result = await _run(_scorer(items=[BLOCKING]), NO_DEFECT, PLAN, "@dev", url)

        assert result["announcement"].endswith(self.READ)

    @pytest.mark.asyncio
    async def test_a_score_with_nothing_listed_has_no_link(self):
        result = await _run(_scorer(), NO_DEFECT, PLAN, "@dev", URL)

        assert result["announcement"] == (
            "@dev\n\n**Readiness: High (plan is ready).**"
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("announcement", [None, "", " \n"])
    @pytest.mark.parametrize(
        ("scorer", "expected"),
        [
            pytest.param(
                _scorer(),
                "The Workplan is drafted.\n\n**Readiness: High (plan is ready).**",
                id="scored",
            ),
            pytest.param(None, "The Workplan is drafted.", id="unscored"),
        ],
    )
    async def test_a_fixed_line_stands_in_for_a_missing_comment(
        self, scorer, expected, announcement
    ):
        result = await _run(scorer, NO_DEFECT, PLAN, announcement)

        assert result["announcement"] == expected


class TestUnscored:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("scorer", "reason"),
        [
            pytest.param(
                {},
                "The review can't be scored. Invalid fields: dimensions",
                id="no_dimensions",
            ),
            pytest.param(None, "The plan was not reviewed.", id="no_scorer_result"),
            pytest.param(
                _scorer(_dimensions(coverage=18)),
                "The review can't be scored. Invalid fields: dimensions.coverage",
                id="rating_between_two_anchors",
            ),
            pytest.param(
                _scorer(claim={"ruling": "maybe"}),
                "The review can't be scored. Invalid fields: claim.ruling",
                id="unknown_ruling",
            ),
        ],
    )
    async def test_it_returns_the_comment_unchanged_and_the_reason(
        self, scorer, reason
    ):
        result = await _run(scorer, DEFECT, "## Assumptions\n\n- One.", "@dev ready")

        # A score and feedback of None: the write step sends neither to GitLab. The fields are the ones of a scored
        # plan, so that an unscored second run leaves nothing of the first in flow state.
        assert result == {
            "text": f"The Workplan is not scored. {reason}",
            "announcement": "@dev ready",
            "unscored": reason,
            "next_step": "publish",
            "score": None,
            "uncapped_score": None,
            "capped": None,
            "verdict": None,
            "blocking_items": None,
            "revision_feedback": None,
            "feedback": None,
        }
        assert result.keys() == (await _run(_scorer(), NO_DEFECT)).keys()


class TestNoPlan:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("plan", [None, "", " \n"])
    @pytest.mark.parametrize("scorer", [_scorer(), None], ids=["scored", "unscored"])
    async def test_it_fails(self, scorer, plan):
        with pytest.raises(ToolException) as error:
            await _run(scorer, NO_DEFECT, plan, "@dev ready")

        assert str(error.value) == (
            "The planner returned no plan, so there is nothing to score, write or "
            "announce."
        )


def test_target_tool_governance_does_not_check_the_tool():
    # The tool writes nothing, so a call must not wait on GitLab or fail with it.
    assert not governs(WorkplanReadinessVerdict(metadata={}))


class TestDisplayMessage:
    @pytest.mark.parametrize(
        ("tool_response", "message"),
        [
            (
                {"score": 72, "verdict": "needs refinement"},
                "Readiness score of the Workplan: 72 (needs refinement)",
            ),
            (
                {"score": None, "unscored": "The plan was not reviewed."},
                "The Workplan is not scored. The plan was not reviewed.",
            ),
            (None, "Compute the readiness score of the Workplan"),
            (
                {"score": 75, "verdict": "needs refinement", "next_step": "ask"},
                "Wait for the answers to the questions about the Workplan",
            ),
        ],
    )
    def test_it_reports_the_score_once_there_is_one(self, tool_response, message):
        tool = WorkplanReadinessVerdict(metadata={})
        args = WorkplanReadinessVerdictInput(scorer=_scorer())

        assert tool.format_display_message(args, tool_response) == message
