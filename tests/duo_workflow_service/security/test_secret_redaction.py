# pylint: disable=import-outside-toplevel
"""Tests for the secret_redaction module."""

import json
from unittest.mock import patch

import pytest
from detect_secrets.plugins.keyword import (
    PRECEDED_BY_EQUAL_COMPARISON_SIGNS_QUOTES_REQUIRED_REGEX,
    QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP,
)
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from duo_workflow_service.entities.image_blocks import image_content_block
from duo_workflow_service.security.secret_redaction import (
    _ASSIGNMENT_OPENERS,
    REDACTED_PLACEHOLDER,
    redact_cut_comparison,
    redact_secrets,
    redact_secrets_for_ui,
    redact_unclosed_assignment,
)


class TestRedactSecretsStrings:
    """Tests for string inputs to redact_secrets."""

    @pytest.fixture
    def jwt_token(self):
        return (
            "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            ".eyJzdWIiOiIxMjM0NTY3ODkwIiwibmFtZSI6IkpvaG4gRG9lIiwiYWRtaW4iOnRydWUsImlhdCI6MTUxNjIzOTAyMn0"
            ".KMUFsIDTnFmyG3nMiGM6H9FNFUROf3wh7SmqJp-QV30"
        )

    def test_plain_text_unchanged(self):
        """Normal text with no secrets must pass through unmodified."""
        assert (
            redact_secrets("the project has 3 issues", tool_name="test")
            == "the project has 3 issues"
        )

    def test_plain_text_with_numbers_unchanged(self):
        assert redact_secrets("processed 5 records successfully", tool_name="test") == (
            "processed 5 records successfully"
        )

    def test_gitlab_personal_access_token_redacted(self):
        # GitLab PAT: "glpat-" followed by 20-50 alphanumeric/dash/underscore chars
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"
        text = f"token: {token}"
        result = redact_secrets(text, tool_name="test")
        assert token not in result
        assert REDACTED_PLACEHOLDER in result

    def test_gitlab_deploy_token_redacted(self):
        # Deploy token: "gldt-" followed by 20+ chars
        token = "gldt-AAAAABBBBCCCCDDDDEEEE"
        text = f"{token} rest of text"
        result = redact_secrets(text, tool_name="test")
        assert token not in result
        assert REDACTED_PLACEHOLDER in result

    def test_gitlab_runner_token_redacted(self):
        text = "runner_token=GR1348941ABCDEFGHIJKLMNOPQRSTUVXa"
        result = redact_secrets(text, tool_name="test")
        assert "GR1348941ABCDEFGHIJKLMNOPQRSTUVXa" not in result
        assert REDACTED_PLACEHOLDER in result

    def test_jwt_token_redacted(self, jwt_token):
        text = f"Authorization: Bearer {jwt_token}"
        result = redact_secrets(text, tool_name="test")
        assert jwt_token not in result
        assert REDACTED_PLACEHOLDER in result

    def test_jwt_job_token_redacted(self, jwt_token):
        text = f"glcbt-{jwt_token}"
        result = redact_secrets(text, tool_name="test")
        assert jwt_token not in result
        assert REDACTED_PLACEHOLDER in result

    def test_aws_access_key_redacted(self):
        text = "api_key: AKIAIOSFODNN7EXAMPLE"
        result = redact_secrets(text, tool_name="test")
        assert "AKIAIOSFODNN7EXAMPLE" not in result
        assert REDACTED_PLACEHOLDER in result

    def test_slack_token_redacted(self):
        text = "slack_token=xoxb-123456789-abcdefghijklmnop"
        result = redact_secrets(text, tool_name="test")
        assert "xoxb-123456789-abcdefghijklmnop" not in result
        assert REDACTED_PLACEHOLDER in result

    def test_private_key_header_redacted(self):
        text = "-----BEGIN RSA PRIVATE KEY-----"
        result = redact_secrets(text, tool_name="test")
        assert "BEGIN RSA PRIVATE KEY" not in result
        assert REDACTED_PLACEHOLDER in result

    def test_stripe_secret_key_redacted(self):
        text = "stripe_key=sk_live_abcdefghijklmnopqrstuvwx"
        result = redact_secrets(text, tool_name="test")
        assert "sk_live_abcdefghijklmnopqrstuvwx" not in result
        assert REDACTED_PLACEHOLDER in result

    def test_basic_auth_url_redacted(self):
        text = "http://user:p4ssw0rd@example.com/api"
        result = redact_secrets(text, tool_name="test")
        assert "p4ssw0rd" not in result
        assert REDACTED_PLACEHOLDER in result

    def test_git_clone_url_with_oauth_token_redacted(self):
        """OAuth token embedded in a git clone URL must be redacted.

        Example: a repository URL of the form
        https://oauth:<token>@gitlab.com/group/project.git that can appear in
        tool output when git operations expose the remote URL.
        """
        token = "a24afa37cd88bcf3241cda777a2acd36b4abe4672859814eac0f1d515f78g14c"
        text = f"https://oauth:{token}@gitlab.com/.git"
        result = redact_secrets(text, tool_name="test")
        assert token not in result
        assert REDACTED_PLACEHOLDER in result

    def test_empty_string_unchanged(self):
        assert redact_secrets("", tool_name="test") == ""

    def test_non_secret_bearer_token_word_unchanged(self):
        """'Bearer token authentication' should not be modified (no actual token)."""
        text = "Bearer token authentication"
        assert redact_secrets(text, tool_name="test") == text


class TestKeywordAssignmentRedaction:
    """Tests for ``KeywordDetector`` matches (``password = "..."`` and friends).

    These are redacted in place rather than by replacing the detected value everywhere it appears in the string.
    Replacing globally corrupted unrelated text that happened to share the value, and only ever caught the first
    assignment per pattern.
    """

    def test_keyword_assigned_value_redacted(self):
        text = 'password = "hunter2correcthorse"'
        result = redact_secrets(text, tool_name="test")
        assert "hunter2correcthorse" not in result
        assert REDACTED_PLACEHOLDER in result

    @pytest.mark.parametrize("name", ["acme", "acme-platform-team"])
    def test_matching_substring_elsewhere_preserved(self, name):
        """A value assigned to a secret-named key must not be redacted elsewhere.

        Reproduces the bug where a keyword assignment in an MR diff rewrote every occurrence of the value in the whole
        tool response, including file paths, which then caused downstream tools to request paths containing '[REDACTED]'
        and fail with 404. Parametrized over a longer name because a first attempt at this fix gated the wider rewrite
        on length and entropy, which still corrupted the path once the name grew.
        """
        text = (
            f'<file_diff filename="terraform/modules/aws-lambda-{name}/main.tf">\n'
            f'+  SECRET_NAME = "{name}"\n'
            f"+  role_arn = aws_iam_role.{name}_lambda.arn\n"
            "</file_diff>"
        )
        result = redact_secrets(text, tool_name="test")

        assert f'filename="terraform/modules/aws-lambda-{name}/main.tf"' in result
        assert f"aws_iam_role.{name}_lambda.arn" in result
        assert 'SECRET_NAME = "[REDACTED]"' in result

    def test_every_assignment_in_string_redacted(self):
        """All keyword assignments must be redacted, not only the first.

        ``KeywordDetector.analyze_string`` stops at the first match per
        pattern, so driving redaction from its yielded values left later
        secrets in the same string exposed.
        """
        text = (
            '+  api_key = "aaa_first_secret"\n'
            "+  unrelated = compute()\n"
            '+  password = "bbb_second_secret"\n'
            '+  db_pass = "ccc_third_secret"\n'
        )
        result = redact_secrets(text, tool_name="test")

        assert "aaa_first_secret" not in result
        assert "bbb_second_secret" not in result
        assert "ccc_third_secret" not in result
        assert result.count(REDACTED_PLACEHOLDER) == 3

    def test_keyword_without_assignment_unchanged(self):
        """Prose mentioning a denylist keyword must not be redacted."""
        text = "The password policy requires 12 characters."
        assert redact_secrets(text, tool_name="test") == text

    @pytest.mark.parametrize(
        "payload,expected",
        [
            (
                {
                    "description": "- `deploy`: high for production and secrets.\n"
                    "- `api`: the proto and the client.\n"
                    "- `examples/`; high for release rules."
                },
                None,
            ),
            (
                {"description": "a\nb", "password": "hunter2\n"},
                {"description": "a\nb", "password": REDACTED_PLACEHOLDER},
            ),
            (
                {"sql": "ALTER ROLE app_secret\nPASSWORD 'hunter2';"},
                {"sql": f"ALTER ROLE app_secret\nPASSWORD '{REDACTED_PLACEHOLDER}';"},
            ),
            (
                {"sql": "ALTER USER app WITH PASSWORD\n  'hunter2';"},
                {"sql": f"ALTER USER app WITH PASSWORD\n  '{REDACTED_PLACEHOLDER}';"},
            ),
            (
                {"sql": "ALTER USER app WITH PASSWORD\r\n\t'hunter2';"},
                {"sql": f"ALTER USER app WITH PASSWORD\r\n\t'{REDACTED_PLACEHOLDER}';"},
            ),
            ({"c": "secret.\n---\n  `x`;"}, None),
            (
                {"sql": "secret\n= 'hunter2';"},
                {"sql": f"secret\n= '{REDACTED_PLACEHOLDER}';"},
            ),
            ({"c": "secret.\n= `x`;"}, None),
            (
                {"cfg": "secrets.password\n= 'hunter2';"},
                {"cfg": f"secrets.password\n= '{REDACTED_PLACEHOLDER}';"},
            ),
            (
                {"sql": "ALTER USER app WITH PASSWORD\n\f\u00a0'hunter2';"},
                {
                    "sql": "ALTER USER app WITH PASSWORD\n\f\u00a0"
                    f"'{REDACTED_PLACEHOLDER}';"
                },
            ),
            (
                {"cmd": "set secret=C:\\new 'hunter2';"},
                {"cmd": f"set secret=C:\\new '{REDACTED_PLACEHOLDER}';"},
            ),
            (
                {"c": "the secret.\n- `cfg` and secret.\nPASSWORD `hunter2`;"},
                {
                    "c": "the secret.\n- `cfg` and secret.\n"
                    f"PASSWORD `{REDACTED_PLACEHOLDER}`;"
                },
            ),
        ],
    )
    def test_escaped_line_break_in_json_text(self, payload, expected):
        """A keyword must not pair with a value on a later line; an assignment on that line is still redacted."""
        result = redact_secrets(json.dumps(payload), tool_name="test")
        assert json.loads(result) == (expected or payload)

    def test_escaped_double_quote_after_escaped_line_break_redacted(self):
        """The backslash that escapes the opening quote is not text between the break and the value.

        The value group takes the backslash before the closing quote with it, as on ``main``, so the result is not
        parsed as JSON here.
        """
        result = redact_secrets(
            json.dumps({"c": 'password=\n"hunter2";'}), tool_name="test"
        )
        assert "hunter2" not in result

    def test_text_after_escaped_line_break_that_does_not_decode_is_not_whitespace(
        self,
    ):
        """``\\x`` is no JSON escape, so the keyword is left alone as it is before any other text."""
        text = "the secret.\\n\\x `api`; high"
        assert redact_secrets(text, tool_name="test") == text

    def test_nested_matches_across_escaped_line_breaks_do_not_recurse(self):
        """Each level's value holds the next keyword and an escaped line break."""
        text = "x"
        for _ in range(2000):
            text = "secret\\n- `" + text + "`;"
        assert redact_secrets(text, tool_name="test") == text

    def test_structured_secret_in_path_still_redacted(self):
        """Regex detectors still redact real tokens wherever they appear.

        Guards the coverage that the removed global replace was incidentally providing for secrets embedded in file
        paths.

        The sample tokens are assembled at runtime so the literals do not trip secret push protection.
        """
        gitlab_pat = "glpat" + "-" + "ABCD1234efgh5678IJKL"
        aws_key_id = "AKIA" + "IOSFODNN7EXAMPLE"

        for secret in (gitlab_pat, aws_key_id):
            text = f'<file_diff filename="backup/{secret}/main.tf">'
            result = redact_secrets(text, tool_name="test")
            assert secret not in result
            assert REDACTED_PLACEHOLDER in result

    def test_keyword_denylist_patterns_available(self):
        """Guard the ``detect_secrets`` internals the in-place fix depends on.

        ``KeywordDetector`` exposes no position information through its public
        API, so the denylist patterns are used directly.  If a library upgrade
        moves or reshapes them, fail here rather than silently losing keyword
        redaction.
        """
        from detect_secrets.plugins.keyword import (
            QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP,
        )

        assert QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP
        for pattern, group_number in QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP.items():
            assert hasattr(pattern, "finditer")
            assert group_number <= pattern.groups

    def test_keyword_denylist_groups_always_capture(self):
        """Every target group must participate whenever its pattern matches.

        A group that can match without capturing leaves a detected assignment whose value cannot be located, which
        `_redact_keyword_assignments` treats as unredactable and raises on. That branch is unreachable on the pinned
        version; this fails if an upgrade makes it reachable, rather than letting it surface in production.
        """
        from detect_secrets.plugins.keyword import (
            DENYLIST,
            QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP,
        )

        corpus = [
            template.format(key=keyword.replace("_?", "_"))
            for keyword in DENYLIST
            for template in (
                '{key} = "v"',
                "{key} = 'v'",
                '{key}="longer_value_here"',
                "{key}: 'yaml'",
                '{key} := "go"',
                '{key} => "ruby"',
                'self.{key} = "attr"',
                '{key} = ""',
                '{key} = "a b c"',
            )
        ]

        examined = 0
        for pattern, group_number in QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP.items():
            for line in corpus:
                for match in pattern.finditer(line):
                    examined += 1
                    start, end = match.span(group_number)
                    assert start != -1 and end > start, (pattern.pattern, line)

        assert examined, "corpus matched nothing; the patterns likely changed shape"


class TestKeywordRedactionCoverage:
    """Guards against the in-place fix redacting *less* than a global replace did.

    In-place substitution deliberately stops rewriting a detected value at every offset in the response. These tests pin
    down what that costs and what it must not cost.
    """

    def test_every_denylist_keyword_redacted(self):
        """An assignment of every keyword in the detect-secrets denylist must be redacted.

        A coverage matrix rather than a spot check, so a library upgrade or a regex-handling mistake that drops
        individual keywords fails here.
        """
        from detect_secrets.plugins.keyword import DENYLIST

        secret = "realsecretvalue123"
        missed = []

        for keyword in sorted(DENYLIST):
            # Denylist entries embed an optional underscore, e.g. 'api_?key'.
            key = keyword.replace("_?", "_")
            result = redact_secrets(f'{key} = "{secret}"', tool_name="test")
            if secret in result:
                missed.append(key)

        assert not missed, f"keywords no longer redacted: {missed}"

    @pytest.mark.parametrize("value", ["summer", "prod-payments-db-credentials"])
    def test_assigned_value_never_redacted_outside_its_assignment(self, value):
        """No assigned value is rewritten elsewhere, whatever its length or entropy.

        A value assigned to a secret-named key is as often the secret's name as the secret, and the two cannot be told
        apart from the value alone. Gating a wider rewrite on length and entropy still corrupted realistic Terraform,
        where `secret_name` values are long, descriptive, and reused as directory names.
        """
        text = f'password = "{value}"\nlog: deploy to {value}-cluster complete\n'

        result = redact_secrets(text, tool_name="test")

        assert 'password = "[REDACTED]"' in result
        assert f"deploy to {value}-cluster complete" in result

    def test_bare_echo_of_assigned_secret_is_a_known_gap(self):
        """Document that a bare repeat of an assigned secret is left in place.

        This is the accepted cost of never rewriting outside an assignment. Scrubbing the value everywhere is what
        corrupted file paths, and no property of the value distinguishes a secret from a secret's name, so precision
        is worth the recall here. Structured detectors still match real tokens wherever they appear.

        The entropy detectors do not compensate on the UI path: they only scan quoted strings, so an unquoted repeat
        is invisible to them too. Both paths are asserted so the gap is recorded where someone would look for it.

        Asserted rather than left implicit so that reintroducing a global scrub is a deliberate decision that has to
        change this test.
        """
        password = "Xq7bZ2mK9pR4tW8vY1nL6sD3fG5hJ0aC"
        text = f'password = "{password}"\nRUN echo {password} > /tmp/p\n'

        for redact in (redact_secrets, redact_secrets_for_ui):
            result = redact(text, tool_name="test")

            assert 'password = "[REDACTED]"' in result
            assert f"RUN echo {password}" in result

    def test_long_secret_name_does_not_corrupt_matching_path(self):
        """A long descriptive secret name must not be rewritten in the file path.

        Reported against this branch: the original incident reproduced with a longer project name, because the
        length and entropy gate admitted it. Terraform `secret_name` values are normally long and descriptive.
        """
        text = (
            '<file_diff filename="terraform/modules/prod-payments-db-credentials/main.tf">\n'
            'resource "aws_secretsmanager_secret" "db" {\n'
            "  secret_name = 'prod-payments-db-credentials'\n"
            "}\n"
            "</file_diff>"
        )

        result = redact_secrets(text, tool_name="test")

        assert (
            'filename="terraform/modules/prod-payments-db-credentials/main.tf"'
            in result
        )
        assert "secret_name = '[REDACTED]'" in result

    def test_keyword_exclude_skips_only_its_own_line(self):
        """``keyword_exclude`` must suppress the matching line, not the whole response.

        ``analyze_line`` hands one line at a time to ``analyze_string``, so a line is the library's scope for this
        setting. Checking the whole blob would let an exclude hit on any unrelated line suppress redaction of every
        assignment in an aggregated response. The detectors in ``_STRUCTURED_DETECTORS`` are built without the setting,
        so the helper is exercised directly.
        """
        from detect_secrets.plugins.keyword import KeywordDetector

        from duo_workflow_service.security.secret_redaction import (
            _redact_keyword_assignments,
        )

        detector = KeywordDetector(keyword_exclude="allowlisted")

        # Same line as the assignment: suppressed.  No trailing newline, so the
        # line also runs to the end of the text.
        same_line = 'password = "excluded_value" # allowlisted'
        assert _redact_keyword_assignments(detector, same_line) == same_line

        # Exclude pattern on an unrelated line: the real secret is still redacted.
        other_line = 'password = "realsecretvalue"\n# allowlisted\n'
        result = _redact_keyword_assignments(detector, other_line)
        assert "realsecretvalue" not in result
        assert "# allowlisted" in result

    @pytest.mark.parametrize("keyword_exclude", [None, "example|allowlisted"])
    def test_one_sub_pass_matches_the_per_match_rewrite_it_replaced(
        self, keyword_exclude
    ):
        """One ``Pattern.sub`` pass per pattern gives what rewriting the text once per match gave.

        The per-match rewrite is quadratic in the number of matches, which stalled the event loop on a multi-megabyte
        log. The reference below is that implementation. Random texts join one to six assignments with varied operators,
        quotes (some unclosed or mismatched), values and separators, so
        adjacent and unterminated assignments occur, with and without ``keyword_exclude``.
        """
        import random

        from detect_secrets.plugins.keyword import (
            QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP,
            KeywordDetector,
        )

        from duo_workflow_service.security.exceptions import SecurityException
        from duo_workflow_service.security.secret_redaction import (
            _line_excluded,
            _redact_keyword_assignments,
        )

        def per_match_rewrite(detector, text):
            for (
                pattern,
                group_number,
            ) in QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP.items():
                for match in reversed(list(pattern.finditer(text))):
                    start, end = match.span(group_number)
                    if start == -1 or end <= start:
                        raise SecurityException("did not capture")
                    if _line_excluded(detector, text, start, end):
                        continue
                    text = text[:start] + REDACTED_PLACEHOLDER + text[end:]
            return text

        def outcome(function, detector, text):
            try:
                return function(detector, text)
            except SecurityException:
                return SecurityException

        keywords = ["password", "api_key", "secret", "passwd", "token"]
        operators = ["=", " = ", ": ", "==", " != "]
        values = ["value1", "abc123 example", "x" * 30, "allowlisted", "", "[REDACTED]"]

        def assignment(rng):
            quote = rng.choice(["'", '"', "`", ""])
            closing = rng.choice([quote, quote, "", rng.choice("'\"")])
            return (
                rng.choice(keywords)
                + rng.choice(operators)
                + quote
                + rng.choice(values)
                + closing
            )

        detector = KeywordDetector(keyword_exclude=keyword_exclude)
        rng = random.Random(3381)

        for _ in range(300):
            separator = rng.choice(["\n", " ", "; ", " # allowlisted\n", " ... "])
            text = separator.join(assignment(rng) for _ in range(rng.randint(1, 6)))
            assert outcome(_redact_keyword_assignments, detector, text) == outcome(
                per_match_rewrite, detector, text
            ), repr(text)

    def test_non_capturing_group_raises_rather_than_passing_value_through(self):
        """A denylist group that fails to capture must fail closed.

        The value is known to be a secret but its position is not, so it cannot be redacted. Returning the text would
        pass it to the model. Unreachable with the pinned patterns, whose groups are all required, so the pattern dict
        is swapped for one with an optional group.
        """
        import re

        from detect_secrets.plugins.keyword import KeywordDetector

        from duo_workflow_service.security import secret_redaction
        from duo_workflow_service.security.exceptions import SecurityException

        optional_group = re.compile(r"(?:(never_matches))?password")

        with patch.object(
            secret_redaction,
            "QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP",
            {optional_group: 1},
        ):
            with pytest.raises(SecurityException) as excinfo:
                secret_redaction._redact_keyword_assignments(
                    KeywordDetector(), 'password = "realsecretvalue"'
                )

        # The message reaches the model as a ToolException, so it must not echo the value.
        assert "realsecretvalue" not in str(excinfo.value)

    def test_unknown_detector_type_warns_on_global_replace_fallback(self):
        """An unrecognized detector reaching the global-replace branch must be observable.

        That branch still rewrites every occurrence of the value, which is the path-corruption pattern this module was
        fixed for. It is unreachable with the configured detectors, so a detector type that matches no earlier branch is
        supplied directly.
        """
        from detect_secrets.plugins.base import BasePlugin

        from duo_workflow_service.security import secret_redaction

        class _UnknownDetector(BasePlugin):
            secret_type = "Unknown"

            def analyze_string(self, string, *args, **kwargs):
                yield "sharedvalue"

        with patch.object(secret_redaction.log, "warning") as warning:
            result = secret_redaction._redact_string(
                "sharedvalue appears twice: sharedvalue", [_UnknownDetector()]
            )

        assert result == "[REDACTED] appears twice: [REDACTED]"
        warning.assert_called_once()
        assert warning.call_args.kwargs["detector_type"] == "_UnknownDetector"

    def test_detection_parity_with_analyze_string(self):
        """The helper must detect exactly what ``KeywordDetector.analyze_string`` detects.

        Applying the denylist patterns directly replaces a call to ``analyze_string``, so the two must agree on what
        counts as a keyword assignment. Unquoted forms are included because ``analyze_string`` defaults to the
        quotes-required patterns only and never matched them; if a library upgrade widens that default, this fails.
        """
        from detect_secrets.plugins.keyword import KeywordDetector

        from duo_workflow_service.security.secret_redaction import (
            _redact_keyword_assignments,
        )

        detector = KeywordDetector()
        corpus = [
            'password = "quoted_secret_aaa"',
            "password = 'single_quoted_bbb'",
            'api_key = "quoted_fff"',
            'secret: "yaml_quoted_hhh"',
            "password=unquoted_ccc",
            "password: unquoted_yaml_ddd",
            "PASSWORD=env_style_eee",
            "ENV api_key=dockerfile_iii",
        ]

        for line in corpus:
            detected = any(value for value in detector.analyze_string(line))
            redacted = _redact_keyword_assignments(detector, line) != line

            assert redacted == detected, line

    def test_repeated_assignments_of_same_value_all_redacted(self):
        """The same value assigned twice must be redacted at both assignments."""
        text = 'password = "sharedvalue"\npasswd = "sharedvalue"\n'

        result = redact_secrets(text, tool_name="test")

        assert "sharedvalue" not in result
        assert result.count(REDACTED_PLACEHOLDER) == 2


class TestUnclosedAssignment:
    """Tests for ``redact_unclosed_assignment``, a keyword assignment whose closing quote lies past a cut."""

    @pytest.mark.parametrize(
        "text, kept, expected",
        [
            ("a password = 'hunter2 rest", 1000, "a password = '[REDACTED]"),
            ('a password: "hunter2 rest', 1000, 'a password: "[REDACTED]'),
            ("a password = `hunter2 rest", 1000, "a password = `[REDACTED]"),
            ("a secret => 'hunter2 rest", 1000, "a secret => '[REDACTED]"),
            ("a password 'hunter2 rest", 1000, "a password '[REDACTED]"),
            # A backtick does not end a ' value.
            ("a password = 'hunter2 `x` rest", 1000, "a password = '[REDACTED]"),
            # The whitespace before the quote has no limit.
            (
                "password =" + " " * 10_000 + "'hunter2",
                20_000,
                "password =" + " " * 10_000 + "'[REDACTED]",
            ),
            # Only a value that starts before ``kept`` is shown. This one starts at index 14.
            ("a password = 'hunter2 rest", 15, "a password = '[REDACTED]"),
            ("a password = 'hunter2 rest", 14, None),
            ("a password = 'hunter2 rest", 0, None),
            ("a password = 'hunter2' rest", 1000, None),
            ("a password = `hunter2` rest", 1000, None),
            # A ' value cannot hold a ", so it is not closed by a quote past the cut.
            ("a password = 'hunter2 \"rest", 1000, None),
            ("a password = `hunter2 'rest", 1000, None),
            # The value of a redacted assignment starts with the placeholder.
            ("a password = '[REDACTED]' rest", 1000, None),
            ("password = x rest", 1000, None),
            ("an apostrophe isn't an assignment", 1000, None),
        ],
    )
    def test_masks_from_the_value_to_the_end_or_leaves_the_text(
        self, text, kept, expected
    ):
        assert redact_unclosed_assignment(text, kept) == expected

    @pytest.mark.parametrize(
        "index, sample",
        enumerate(
            [
                "password: 'hunter2'",
                "password = 'hunter2'",
                "password 'hunter2';",
                "password => 'hunter2'",
            ]
        ),
    )
    def test_opener_ends_where_the_pattern_captures_the_value(self, index, sample):
        patterns = [
            (pattern, value_group)
            for pattern, value_group in QUOTES_REQUIRED_DENYLIST_REGEX_TO_GROUP.items()
            if pattern is not PRECEDED_BY_EQUAL_COMPARISON_SIGNS_QUOTES_REQUIRED_REGEX
        ]
        assert len(patterns) == len(_ASSIGNMENT_OPENERS)
        (pattern, value_group), (opener, quote_group) = (
            patterns[index],
            _ASSIGNMENT_OPENERS[index],
        )

        assert opener.search(sample).end() == pattern.search(sample).start(value_group)
        assert opener.search(sample).group(quote_group) == "'"


class TestCutComparison:
    """Tests for ``redact_cut_comparison``, a comparison whose keyword may lie past a cut."""

    @pytest.mark.parametrize(
        "text, kept, expected",
        [
            ('if "hunter2"   ', 1000, 'if "[REDACTED]'),
            ("if `hunter2` ==", 1000, "if `[REDACTED]"),
            ("if 'hunter2' != ", 1000, "if '[REDACTED]"),
            ("if 'hunter2'\n\n=== my_", 1000, "if '[REDACTED]"),
            # The padding before the keyword has no limit.
            ("if 'hunter2'" + " " * 10_000, 20_000, "if '[REDACTED]"),
            ("if 'hunter2' == " + "a" * 10_000, 20_000, "if '[REDACTED]"),
            # Only a value that starts before ``kept`` is shown. This one starts at index 4.
            ("if 'hunter2' ==", 5, "if '[REDACTED]"),
            ("if 'hunter2' ==", 4, None),
            ("if 'hunter2' ==", 0, None),
            ("plain text", 1000, None),
            ("if 'hunter2', rest", 1000, None),
            ("if 'hunter2' and x", 1000, None),
            ("if 'hunter2'abc", 1000, None),
            ("if 'hunter2' == password: rest", 1000, None),
            ("it's fine", 1000, None),
            ("'", 1000, None),
        ],
    )
    def test_masks_from_the_value_to_the_end_or_leaves_the_text(
        self, text, kept, expected
    ):
        assert redact_cut_comparison(text, kept) == expected

    def test_every_cut_between_the_quote_and_the_keyword_masks_the_value(self):
        text = "if 'hunter2'  \n == my_password"

        assert PRECEDED_BY_EQUAL_COMPARISON_SIGNS_QUOTES_REQUIRED_REGEX.search(text)
        for cut in range(text.index("'", 5) + 1, len(text) + 1):
            assert redact_cut_comparison(text[:cut], 1000) == "if '[REDACTED]"


class TestRedactSecretsDictAndList:
    """Tests for dict and list inputs to redact_secrets."""

    def test_dict_with_secret_value_redacted(self):
        data = {"message": "token: glpat-xxxxxxxxxxxxxxxxxxxx", "count": 5}
        result = redact_secrets(data, tool_name="test")
        assert isinstance(result, dict)
        assert "glpat-xxxxxxxxxxxxxxxxxxxx" not in result["message"]
        assert REDACTED_PLACEHOLDER in result["message"]
        # Non-string values are untouched
        assert result["count"] == 5

    def test_dict_with_no_secrets_unchanged(self):
        data = {"message": "everything is fine", "count": 3}
        result = redact_secrets(data, tool_name="test")
        assert result == data

    def test_list_with_secret_entry_redacted(self):
        data = ["normal text", "token: glpat-xxxxxxxxxxxxxxxxxxxx", "more text"]
        result = redact_secrets(data, tool_name="test")
        assert isinstance(result, list)
        assert result[0] == "normal text"
        assert "glpat-xxxxxxxxxxxxxxxxxxxx" not in result[1]
        assert REDACTED_PLACEHOLDER in result[1]
        assert result[2] == "more text"

    def test_nested_structure_redacted(self):
        data = {
            "notes": [
                {"body": "see glpat-xxxxxxxxxxxxxxxxxxxx for access"},
                {"body": "no secrets here"},
            ]
        }
        result = redact_secrets(data, tool_name="test")
        assert "glpat-xxxxxxxxxxxxxxxxxxxx" not in result["notes"][0]["body"]
        assert REDACTED_PLACEHOLDER in result["notes"][0]["body"]
        assert result["notes"][1]["body"] == "no secrets here"

    def test_scalar_types_returned_unchanged(self):
        assert redact_secrets(42, tool_name="test") == 42
        assert redact_secrets(3.14, tool_name="test") == 3.14
        assert redact_secrets(True, tool_name="test") is True
        assert redact_secrets(None, tool_name="test") is None

    def test_empty_dict_unchanged(self):
        assert redact_secrets({}, tool_name="test") == {}

    def test_empty_list_unchanged(self):
        assert redact_secrets([], tool_name="test") == []


class TestFalsePositives:
    """Verify that legitimate tool output values are never redacted.

    Entropy-based detectors (``Base64HighEntropyString``, ``HexHighEntropyString``) are
    intentionally excluded from the detector list because they produce an unacceptable
    rate of false positives on ordinary GitLab API payloads (JSON keys, git SHAs, UUIDs,
    base64 file content, etc.).  These tests act as a regression guard to prevent those
    detectors from being re-added.
    """

    def test_gitlab_issue_json_keys_unchanged(self):
        """JSON keys from a GitLab issue response must not be redacted.

        Reproduces the bug where Base64HighEntropyString matched short common words like 'id', 'status', 'count' inside
        a serialised JSON string, producing output like '\"[REDACTED]\": null' and '\"i[REDACTED]\": 1'.
        """
        import json

        issue = {
            "id": None,
            "iid": 1,
            "status": "open",
            "confidential": False,
            "discussion_locked": None,
            "task_completion_status": {"count": 0, "completed_count": 0},
            "blocking_issues_count": 0,
            "task_status": "0 of 0 checklist items completed",
            "moved_to_id": None,
            "duplicated_to": "open",
            "duplicated_iid": 1,
            "health_status": None,
        }
        # Tools often return JSON as a string; make sure none of the keys are touched.
        text = json.dumps(issue)
        assert redact_secrets(text, tool_name="test") == text

    def test_git_commit_sha_unchanged(self):
        """40-char git SHAs appear constantly in tool output and must not be redacted."""
        text = "commit 511c3bcec4034598b3f0fb234b80cdc81d06f5c\nAuthor: Dev"
        assert redact_secrets(text, tool_name="test") == text

    def test_short_git_sha_unchanged(self):
        """Abbreviated SHAs (7–12 chars) used in log summaries must not be redacted."""
        text = "de7d233b0 Merge branch 'main'"
        assert redact_secrets(text, tool_name="test") == text

    def test_sha256_digest_unchanged(self):
        """SHA-256 digests appear in checksums / integrity fields and must not be redacted."""
        digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        text = f"sha256:{digest}"
        assert redact_secrets(text, tool_name="test") == text

    def test_md5_hash_unchanged(self):
        """MD5 hashes in file metadata or API responses must not be redacted."""
        text = "Content-MD5: d41d8cd98f00b204e9800998ecf8427e"
        assert redact_secrets(text, tool_name="test") == text

    def test_hex_color_codes_unchanged(self):
        """CSS / design-system color values must not be redacted."""
        text = "background-color: #1a2b3c; color: #ff6600;"
        assert redact_secrets(text, tool_name="test") == text

    def test_base64_encoded_file_content_unchanged(self):
        """Base64 file blobs returned by GitLab API content endpoints must not be redacted."""
        b64 = "SGVsbG8sIFdvcmxkIQo="
        text = f'{{"content": "{b64}", "encoding": "base64"}}'
        assert redact_secrets(text, tool_name="test") == text

    def test_longer_base64_blob_unchanged(self):
        """Longer base64 content (e.g. small file returned by read_file tool) must not be redacted."""
        b64 = "dGhpcyBpcyBub3QgYSBzZWNyZXQsIGp1c3QgYSBub3JtYWwgZmlsZSBib2R5Cg=="
        text = f"file contents (base64): {b64}"
        assert redact_secrets(text, tool_name="test") == text

    def test_uuid_unchanged(self):
        """UUIDs are high-entropy hex strings used as identifiers and must not be redacted."""
        text = "request_id=550e8400-e29b-41d4-a716-446655440000"
        assert redact_secrets(text, tool_name="test") == text

    def test_docker_image_digest_unchanged(self):
        """Docker image digests (sha256:...) in CI/CD output must not be redacted."""
        digest = (
            "sha256:a948904f2f0f479b8f936065f3aa7b9a516558c7d948065ae59acc2a5e0e9fbc"
        )
        text = f"Digest: {digest}"
        assert redact_secrets(text, tool_name="test") == text

    def test_diff_patch_line_unchanged(self):
        """Patch index lines in git diff output contain hex object ids and must not be redacted."""
        text = "index 83db48f..f735c75 100644"
        assert redact_secrets(text, tool_name="test") == text


class TestRedactSecretsForUi:
    """Tests for redact_secrets_for_ui – the UI / UiChatLog path.

    This function adds entropy-based detectors (Base64 limit=4.0, Hex limit=3.7)
    on top of the structured detectors.  Tests here focus on the *differences*
    from ``redact_secrets``: what extra secrets the entropy detectors catch, and
    what benign high-entropy values must still pass through unredacted.
    """

    # --- Extra coverage from entropy detectors ---

    def test_azure_storage_key_redacted(self):
        """High-entropy Base64 string matching an Azure storage key format must be redacted."""
        key = "lJzRc1YdsnuBA9nfdAJe2dgA+jfJpe7S8BpSCzM5s0ME="
        text = f'"AccountKey={key}"'
        result = redact_secrets_for_ui(text, tool_name="test")
        assert key not in result
        assert REDACTED_PLACEHOLDER in result

    def test_generic_high_entropy_base64_blob_redacted(self):
        """A quoted high-entropy base64 string (e.g. a generic API secret) must be redacted."""
        # entropy > 4.0 for Base64 charset
        blob = "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXo="
        text = f'secret: "{blob}"'
        result = redact_secrets_for_ui(text, tool_name="test")
        assert blob not in result
        assert REDACTED_PLACEHOLDER in result

    # --- Structured secrets still caught ---

    def test_gitlab_token_still_redacted(self):
        """Structured secrets must still be redacted by redact_secrets_for_ui."""
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"
        result = redact_secrets_for_ui(f"token: {token}", tool_name="test")
        assert token not in result
        assert REDACTED_PLACEHOLDER in result

    # --- Entropy false-positive guard: values that must NOT be redacted ---

    def test_gitlab_issue_json_keys_unchanged(self):
        """GitLab API JSON field names must not be redacted even by the UI path."""
        import json

        issue = {
            "id": None,
            "iid": 1,
            "status": "open",
            "confidential": False,
            "discussion_locked": None,
            "task_completion_status": {"count": 0, "completed_count": 0},
            "blocking_issues_count": 0,
            "task_status": "0 of 0 checklist items completed",
            "moved_to_id": None,
            "blocking_discussions_resolved": True,
        }
        text = json.dumps(issue)
        assert redact_secrets_for_ui(text, tool_name="test") == text

    def test_git_sha_unchanged(self):
        """40-char git SHAs (hex entropy ≤ 3.61) must not be redacted."""
        text = '"511c3bcec4034598b3f0fb234b80cdc81d06f5c"'
        assert redact_secrets_for_ui(text, tool_name="test") == text

    def test_sha256_digest_unchanged(self):
        """SHA-256 digests (hex entropy ≤ 3.67) must not be redacted."""
        digest = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        text = f'"sha256:{digest}"'
        assert redact_secrets_for_ui(text, tool_name="test") == text

    def test_uuid_unchanged(self):
        """UUIDs must not be redacted by the UI path."""
        text = '"550e8400-e29b-41d4-a716-446655440000"'
        assert redact_secrets_for_ui(text, tool_name="test") == text

    # --- Verify the two functions handle the same scalars / structures ---

    def test_scalar_unchanged(self):
        assert redact_secrets_for_ui(42, tool_name="test") == 42
        assert redact_secrets_for_ui(None, tool_name="test") is None

    def test_dict_values_redacted(self):
        token = "glpat-AAAAABBBBCCCCDDDDEEEE"
        result = redact_secrets_for_ui({"body": f"see {token}"}, tool_name="test")
        assert token not in result["body"]
        assert REDACTED_PLACEHOLDER in result["body"]

    # --- Known false positives: values that ARE redacted on the UI path
    #     but must NOT be redacted on the LLM path (redact_secrets).
    #
    #     These tests document an intentional design trade-off:
    #
    #     The UI path uses entropy detectors (Base64 ≥ 4.0, Hex ≥ 3.7) to catch
    #     high-entropy blobs that have no structured prefix (e.g. Azure storage
    #     keys, generic API tokens). The same detectors have a Shannon-entropy
    #     overlap with certain legitimate engineering artefacts – specifically
    #     40-char commit SHAs quoted as JSON string values (entropy 3.86) and
    #     npm/yarn integrity hashes (entropy > 4.0).
    #
    #     Applying entropy detectors to the LLM context path (redact_secrets)
    #     would silently corrupt the data the LLM reasons over:
    #       - A workflow that reads a source file and updates a pinned commit SHA
    #         would see [REDACTED] instead of the SHA and produce a broken patch.
    #       - A workflow that audits package-lock.json integrity hashes would be
    #         unable to read or reproduce them, defeating the security audit.
    #
    #     The UI path accepts this trade-off because humans reading a chat log do
    #     not need to act on the literal value – they only need to know a tool ran.
    # ---

    def test_hardcoded_commit_sha_in_source_file_is_redacted_for_ui(self):
        """A commit SHA assigned as a quoted string constant in source code is redacted on the UI path by
        HexHighEntropyString (entropy 3.86 > threshold 3.7).

        This is a known false positive.  The same input is intentionally left
        unchanged by redact_secrets (the LLM path) so that a workflow reading
        this file can still extract and act on the SHA value.

        Example source line:
            DEPLOY_SHA = "6104942438c14ec7bd21c6cd5bd995272b3faff6"
        """
        sha = "6104942438c14ec7bd21c6cd5bd995272b3faff6"
        source_line = f'DEPLOY_SHA = "{sha}"'

        # UI path: entropy detector fires → SHA is redacted
        ui_result = redact_secrets_for_ui(source_line, tool_name="test")
        assert sha not in ui_result
        assert REDACTED_PLACEHOLDER in ui_result

        # LLM path: structured detectors only → SHA is preserved
        llm_result = redact_secrets(source_line, tool_name="test")
        assert llm_result == source_line

    def test_npm_integrity_hash_in_package_lock_is_redacted_for_ui(self):
        """An npm/yarn integrity hash (sha512, base64-encoded) is redacted on the UI path by Base64HighEntropyString
        (entropy > 4.0).

        This is a known false positive.  The same input is intentionally left
        unchanged by redact_secrets (the LLM path) so that a workflow auditing
        dependency integrity or reproducing a lockfile can read the values.

        Example package-lock.json field:
            "integrity": "sha512-oZhbN9cA..."
        """
        integrity = (
            "sha512-v2kDEe57lecTulaDIuNTPy3Ry4gLGJ6Z1O3vE1krgXZNrsQ"
            "+LFTGHVxVjcXPs17LhbZkGAtkkfnF/8FGMN3xw=="
        )
        package_lock_entry = f'"integrity": "{integrity}"'

        # UI path: entropy detector fires → hash is redacted
        ui_result = redact_secrets_for_ui(package_lock_entry, tool_name="test")
        assert integrity not in ui_result
        assert REDACTED_PLACEHOLDER in ui_result

        # LLM path: structured detectors only → hash is preserved
        llm_result = redact_secrets(package_lock_entry, tool_name="test")
        assert llm_result == package_lock_entry


class TestObjectsWithContentAttribute:
    """Tests for duck-typed handling of objects that carry a ``content`` attribute.

    The redactor must work with any object that exposes ``content`` -- not just
    ``ToolMessage`` -- so that callers never need to unwrap the object before
    passing it in.  Pydantic models are copied via ``model_copy``; plain objects
    via ``copy.copy`` + attribute assignment.
    """

    # --- ToolMessage (Pydantic model) ---

    def test_tool_message_with_clean_content_returned_unchanged(self):
        """A ToolMessage whose content contains no secrets must be returned as-is."""
        tm = ToolMessage(content="no secrets here", tool_call_id="x", name="t")
        result = redact_secrets(tm, tool_name="test")
        assert result is tm

    def test_tool_message_secret_in_content_is_redacted(self):
        """A secret inside ToolMessage.content must be replaced with REDACTED_PLACEHOLDER."""
        tm = ToolMessage(
            content="Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            ".eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            tool_call_id="x",
            name="t",
        )
        result = redact_secrets(tm, tool_name="test")

        assert isinstance(result, ToolMessage)
        assert result is not tm
        assert REDACTED_PLACEHOLDER in result.content
        # Non-content fields must be preserved
        assert result.tool_call_id == tm.tool_call_id
        assert result.name == tm.name

    def test_tool_message_clean_content_unchanged(self):
        """When content has no secrets the ToolMessage content must be unchanged."""
        tm = ToolMessage(content="plain text", tool_call_id="x", name="t")
        result = redact_secrets(tm, tool_name="test")
        assert result.content == "plain text"

    # --- Plain object (non-Pydantic, duck-typed) ---

    def test_plain_object_with_content_attr_is_redacted(self):
        """A plain object with a ``content`` attribute must be handled via copy.copy."""

        class SimpleResponse:
            def __init__(self, content: str) -> None:
                self.content = content

        obj = SimpleResponse(
            "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            ".eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
        )
        result = redact_secrets(obj, tool_name="test")

        assert result is not obj
        assert REDACTED_PLACEHOLDER in result.content
        assert obj.content != result.content  # original untouched

    def test_plain_object_clean_content_unchanged(self):
        """A plain object whose content has no secrets must have content unchanged."""

        class SimpleResponse:
            def __init__(self, content: str) -> None:
                self.content = content

        obj = SimpleResponse("nothing sensitive")
        result = redact_secrets(obj, tool_name="test")
        assert result.content == "nothing sensitive"

    # --- Interaction with existing types ---

    def test_tool_message_inside_list_is_redacted(self):
        """A ToolMessage nested inside a list must be redacted."""
        tm = ToolMessage(
            content="Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            ".eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            tool_call_id="x",
            name="t",
        )
        result = redact_secrets([tm, "plain"], tool_name="test")

        assert isinstance(result[0], ToolMessage)
        assert REDACTED_PLACEHOLDER in result[0].content
        assert result[1] == "plain"

    def test_tool_message_inside_dict_value_is_redacted(self):
        """A ToolMessage stored as a dict value must be redacted."""
        tm = ToolMessage(
            content="Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
            ".eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U",
            tool_call_id="x",
            name="t",
        )
        result = redact_secrets({"msg": tm}, tool_name="test")

        assert isinstance(result["msg"], ToolMessage)
        assert REDACTED_PLACEHOLDER in result["msg"].content


class TestDataclassInstances:
    """Tests for duck-typed handling of dataclass instances such as ``langgraph.types.Command``.

    ``Command`` carries tool results inside ``update`` as a nested dict of lists of
    ``ToolMessage`` objects.  The redactor must recurse through the dataclass fields
    and return a new instance via ``dataclasses.replace`` when any field changed.
    """

    JWT = (
        "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"
        ".eyJzdWIiOiIxMjM0NTY3ODkwIn0"
        ".dozjgNryP4J3jVmNHl0w5N_XgL0n3I9PlFUP0THsR8U"
    )

    def _tool_message(self, content: str) -> ToolMessage:
        return ToolMessage(content=content, tool_call_id="x", name="t")

    def test_command_with_clean_update_content_unchanged(self):
        """A Command whose nested ToolMessages contain no secrets must have content unchanged."""
        cmd = Command(
            update={
                "conversation_history": {
                    "planner": [self._tool_message("no secrets here")]
                }
            }
        )
        result = redact_secrets(cmd, tool_name="test")
        assert (
            result.update["conversation_history"]["planner"][0].content
            == "no secrets here"
        )

    def test_command_with_secret_in_tool_message_is_redacted(self):
        """A secret inside a ToolMessage nested in Command.update must be redacted."""
        cmd = Command(
            update={
                "conversation_history": {
                    "planner": [self._tool_message(f"Authorization: Bearer {self.JWT}")]
                }
            }
        )
        result = redact_secrets(cmd, tool_name="test")

        assert result is not cmd
        assert isinstance(result, Command)
        redacted_tm = result.update["conversation_history"]["planner"][0]
        assert isinstance(redacted_tm, ToolMessage)
        assert self.JWT not in redacted_tm.content
        assert REDACTED_PLACEHOLDER in redacted_tm.content

    def test_command_non_update_fields_preserved(self):
        """Fields other than ``update`` must be preserved unchanged after redaction."""
        cmd = Command(
            update={
                "conversation_history": {
                    "planner": [self._tool_message(f"Bearer {self.JWT}")]
                }
            },
            goto="some_node",
        )
        result = redact_secrets(cmd, tool_name="test")

        assert result.goto == cmd.goto
        assert result.graph == cmd.graph
        assert result.resume == cmd.resume

    def test_command_with_multiple_tool_messages_all_redacted(self):
        """All ToolMessages in a Command update list must be redacted."""
        cmd = Command(
            update={
                "conversation_history": {
                    "planner": [
                        self._tool_message(f"token: {self.JWT}"),
                        self._tool_message("clean message"),
                        self._tool_message(f"also secret: {self.JWT}"),
                    ]
                }
            }
        )
        result = redact_secrets(cmd, tool_name="test")

        messages = result.update["conversation_history"]["planner"]
        assert REDACTED_PLACEHOLDER in messages[0].content
        assert messages[1].content == "clean message"
        assert REDACTED_PLACEHOLDER in messages[2].content


class TestImageContentBlockSkip:
    """One value is skipped: the ``base64`` payload of a block this service built, when it is a large string.

    Pattern detectors cannot match inside pixel data and scanning megabytes of it is pure overhead. The test is
    provenance rather than shape, so a secret cannot earn the exemption by wearing a ``base64`` key; everything else,
    including every sibling key of the block itself, a shorter payload and a structured one, is still scanned.

    Every assertion here uses a payload that *contains a detectable token*, because that is the only way to observe
    the skip: a scanned payload with no match comes back as the same object, so identity alone proves nothing.
    """

    TOKEN = "glpat-AAAAABBBBCCCCDDDDEEEE"
    # Long enough to be exempt, and carrying a token so a scan would rewrite it.
    PAYLOAD = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAAB" * 200 + TOKEN
    IMAGE_BLOCK = image_content_block(base64=PAYLOAD, mime_type="image/png")
    LOOKALIKE = {"type": "image", "base64": PAYLOAD, "mime_type": "image/png"}

    def test_a_large_payload_we_built_is_not_scanned(self):
        result = redact_secrets(self.IMAGE_BLOCK, tool_name="read_file")

        assert result["base64"] == self.PAYLOAD
        assert self.TOKEN in result["base64"]

    def test_a_lookalike_block_is_scanned(self):
        """The exemption's whole point: an identical-looking dict we did not build gets no exemption.

        Without this, any value under a ``base64`` key in a dict claiming ``type: image`` skipped scanning, and the
        only thing standing between that and a checkpoint was the stripper running on every path.
        """
        result = redact_secrets(self.LOOKALIKE, tool_name="read_file")

        assert result["base64"] != self.PAYLOAD
        assert self.TOKEN not in result["base64"]
        assert REDACTED_PLACEHOLDER in result["base64"]

    @pytest.mark.parametrize("mime_type", ["image/png", "image/gif", "image/avif", ""])
    def test_the_skip_does_not_depend_on_the_declared_type(self, mime_type):
        """A content check tied to the recogniser table made any type outside it fall back to scanning the whole
        payload: roughly 930 ms for 1 MB on a laptop, against 0.03 ms for this check."""
        block = image_content_block(base64=self.PAYLOAD, mime_type=mime_type)

        result = redact_secrets(block, tool_name="read_file")

        assert self.TOKEN in result["base64"]

    def test_a_short_payload_is_scanned(self):
        """The exemption is for megabytes of pixel data, so a value too small to be an image is scanned."""
        block = image_content_block(base64=self.TOKEN, mime_type="image/png")

        result = redact_secrets(block, tool_name="read_file")

        assert result["base64"] == REDACTED_PLACEHOLDER

    @pytest.mark.parametrize(
        "payload",
        [
            {"nested": f"token {TOKEN}"},
            [f"token {TOKEN}"],
            {"deeper": {"nested": f"token {TOKEN}"}},
        ],
    )
    def test_a_structured_payload_is_scanned(self, payload):
        # Pixel data is a string. Skipping a dict or a list here would leave a
        # whole subtree unscanned, which is not what the exemption is for.
        block = image_content_block(base64=self.PAYLOAD, mime_type="image/png")
        block["base64"] = payload  # mutate, not spread: a spread is a plain dict

        result = redact_secrets(block, tool_name="read_file")

        assert self.TOKEN not in json.dumps(result)

    def test_sibling_keys_of_an_image_block_are_still_redacted(self):
        block = image_content_block(base64=self.PAYLOAD, mime_type="image/png")
        block["caption"] = f"token: {self.TOKEN}"

        result = redact_secrets(block, tool_name="read_file")

        assert REDACTED_PLACEHOLDER in result["caption"]
        assert self.TOKEN not in result["caption"]
        assert result["base64"] == self.PAYLOAD

    def test_sibling_text_in_same_list_still_redacted(self):
        secret_text = {"type": "text", "text": f"token: {self.TOKEN}"}

        result = redact_secrets([secret_text, self.IMAGE_BLOCK], tool_name="read_file")

        assert REDACTED_PLACEHOLDER in result[0]["text"]
        assert self.TOKEN not in result[0]["text"]
        assert result[1]["base64"] == self.PAYLOAD

    def test_ui_redaction_also_skips_image_payloads(self):
        # The UI detector set adds entropy detectors, which is what would
        # rewrite a base64 payload into [REDACTED] on a card.
        result = redact_secrets_for_ui(self.IMAGE_BLOCK, tool_name="read_file")

        assert result["base64"] == self.PAYLOAD
        assert self.TOKEN in result["base64"]

    @pytest.mark.parametrize("extra_keys", [{"type": "text"}, {}])
    def test_base64_key_outside_an_image_block_is_still_scanned(self, extra_keys):
        block = {"base64": self.PAYLOAD, **extra_keys}

        result = redact_secrets(block, tool_name="read_file")

        assert self.TOKEN not in result["base64"]

    def test_non_image_dict_with_base64_like_value_still_scanned(self):
        data = {"type": "config", "value": f"token: {self.TOKEN}"}

        result = redact_secrets(data, tool_name="read_file")

        assert REDACTED_PLACEHOLDER in result["value"]

    def test_a_deserialised_copy_of_our_block_is_scanned(self):
        """Provenance cannot be forged from data.

        The mark is the block's type and JSON has no way to spell one, so a block that arrives as JSON is scanned even
        when it equals ours field for field.
        """
        forged = json.loads(json.dumps(self.IMAGE_BLOCK))
        assert forged == self.IMAGE_BLOCK

        result = redact_secrets(forged, tool_name="read_file")

        assert self.TOKEN not in result["base64"]
        assert REDACTED_PLACEHOLDER in result["base64"]

    def test_the_skip_is_logged(self):
        """The one unscanned value leaves a trace, so it can be told apart from a scanned value that matched nothing."""
        with patch("duo_workflow_service.security.secret_redaction.log") as log:
            redact_secrets(self.IMAGE_BLOCK, tool_name="read_file")

        log.debug.assert_called_once()
        assert log.debug.call_args.kwargs == {
            "tool_name": "read_file",
            "key": "base64",
            "mime_type": "image/png",
            "payload_len": len(self.PAYLOAD),
        }
        log.warning.assert_not_called()

    def test_a_scanned_lookalike_is_not_logged_as_skipped(self):
        with patch("duo_workflow_service.security.secret_redaction.log") as log:
            redact_secrets(self.LOOKALIKE, tool_name="read_file")

        log.debug.assert_not_called()
        log.warning.assert_called_once()  # the token inside it was found and redacted
