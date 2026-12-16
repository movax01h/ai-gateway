"""Guards for the Security Review reply system prompt's identity paragraph.

The reply once took the ``GitLabDuo`` account's approvals and review sessions as its own. The prompt now opens with a
paragraph naming its own username and saying ``GitLabDuo`` is a different account. These tests pin that paragraph and
that the `<role>` section still follows it.
"""

import re
from pathlib import Path

import jinja2
import pytest

REPO_ROOT = Path(__file__).resolve().parents[5]
TEMPLATE_PATH = (
    "ai/features/security/security_review_respond/prompts/system/1.0.0.jinja"
)

# The original template body, before the identity paragraph was prepended. Kept as a literal so the test does not
# depend on git history being available.
ORIGINAL_BODY_HEAD = "<role>\nYou are the GitLab Duo Security Review reviewer, responding to a developer who has\n"

RENDER_VARS = {"project_id": 1, "merge_request_iid": "2"}


def _render(username) -> str:
    env = jinja2.Environment(undefined=jinja2.StrictUndefined)
    source = (REPO_ROOT / TEMPLATE_PATH).read_text()
    return env.from_string(source).render(service_account_name=username, **RENDER_VARS)


def _split(rendered: str) -> tuple[str, str]:
    head, sep, tail = rendered.partition("\n\n" + ORIGINAL_BODY_HEAD)
    assert sep, (
        "identity paragraph must be followed by a blank line and the original body"
    )
    return head, ORIGINAL_BODY_HEAD + tail


@pytest.mark.parametrize("username", ["review-bot", "", None])
class TestIdentityParagraph:
    def test_is_one_paragraph_before_the_original_body(self, username):
        paragraph, _ = _split(_render(username))
        assert "\n" not in paragraph

    def test_says_gitlabduo_is_a_different_account(self, username):
        paragraph, _ = _split(_render(username))
        assert (
            "`GitLabDuo` is a different account, the general GitLab Duo code reviewer."
            in paragraph
        )
        assert (
            "Its notes, review sessions and approvals are not yours, "
            "even if the name sounds similar."
        ) in paragraph

    def test_explains_event_lines_and_denies_approval_tool(self, username):
        paragraph, _ = _split(_render(username))
        assert (
            'A note whose body is an event line, such as "approved this merge request", '
            "was written by GitLab under the account that acted, which is its `author`."
        ) in paragraph
        assert paragraph.endswith("You have no approval tool.")

    def test_has_no_template_leftovers(self, username):
        rendered = _render(username)
        assert "{{" not in rendered
        assert "{%" not in rendered
        # A hand edit most often leaves a single-brace or angle-bracket placeholder behind.
        assert not re.search(r"\{[A-Za-z_][A-Za-z0-9_]*\}", rendered)
        assert "<username>" not in rendered
        assert "service_account_name" not in rendered


class TestUsernameBranch:
    def test_username_appears_in_backticks_with_equality_rule(self):
        paragraph, _ = _split(_render("review-bot"))
        assert paragraph.startswith(
            "Your username is `review-bot`. A note is yours only when its `author` equals that username. "
        )
        assert "do not know your own username" not in paragraph

    @pytest.mark.parametrize("username", ["", None])
    def test_unknown_username_forbids_claiming_approvals_and_names_its_own_notes(
        self, username
    ):
        paragraph, _ = _split(_render(username))
        assert paragraph.startswith("You do not know your own username. ")
        assert (
            "You cannot approve a merge request, so never say that you approved this one, "
            "and never describe an approval note or a review session as yours "
            "unless it names your own account."
        ) in paragraph
        assert (
            'You wrote the note titled "Security Review Summary" and the finding '
            "threads that go with it; other accounts' notes, review sessions and "
            "approvals are not yours. `GitLabDuo` is a different account"
        ) in paragraph
        assert "Your username is" not in paragraph

    def test_production_environment_treats_an_omitted_username_as_unknown(self):
        from ai_gateway.prompts.base import PromptSandboxedEnvironment

        source = (REPO_ROOT / TEMPLATE_PATH).read_text()
        env = PromptSandboxedEnvironment()
        omitted = env.from_string(source).render(**RENDER_VARS)
        assert _split(omitted)[0] == _split(_render(None))[0]


@pytest.mark.parametrize("username", ["review-bot", "", None])
class TestStepOneSeesEveryThread:
    def test_tells_the_model_to_see_every_thread_unfiltered(self, username):
        text = " ".join(_render(username).split())
        assert (
            "to see every thread, other reviewers' included; "
            "`author` tells you which are yours."
        ) in text
        assert "Do not pass only_from_author." in text
        assert (
            "Do not set only_resolvable (you want both finding threads and your summary)."
        ) in text

    def test_does_not_tell_the_model_to_filter_by_its_own_username(self, username):
        assert "only_from_author=" not in _render(username)


def test_the_unknown_name_anchor_title_is_still_what_the_review_posts():
    # The reply tells itself it wrote the note titled "Security Review Summary".
    # The flow pins ^1.0.0, which resolves to the highest stable version, so read every version.
    prompts = REPO_ROOT / "ai/features/security/security_review_validate/prompts/system"
    paths = sorted(prompts.glob("*.jinja"))
    assert paths
    for path in paths:
        assert "**Security Review Summary**" in path.read_text(), path.name


@pytest.mark.parametrize("username", ["review-bot", "", None])
class TestStepOneKeepsPinnedDiffReads:
    def test_asks_for_diff_links_in_the_first_call(self, username):
        text = " ".join(_render(username).split())
        assert (
            "build_review_merge_request_context FIRST with include_diff_links=true"
        ) in text

    def test_reads_changed_files_through_the_pinned_diff_links_url(self, username):
        text = " ".join(_render(username).split())
        assert "use the blob URL from the <diff_links>" in text
        assert "never ref=HEAD" in text

    def test_gets_the_summary_note_from_list_mr_discussions(self, username):
        text = " ".join(_render(username).split())
        assert (
            "it loads the current diff and MR data, not notes. "
            "Your top-level summary note is non-resolvable; "
            "you get it from list_mr_discussions below."
        ) in text
