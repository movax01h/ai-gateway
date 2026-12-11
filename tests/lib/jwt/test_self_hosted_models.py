import pytest
from pydantic import AnyUrl

from lib.jwt.self_hosted_models import (
    SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM,
    self_hosted_model_fingerprint,
    self_hosted_model_fingerprints_from_claims_extra,
)

# GitLab Rails tests the same values, so a change here breaks the match with Rails.
FINGERPRINT_VECTORS = [
    (
        "llama3",
        "http://litellm:4000/v1",
        "openai/llama3",
        None,
        "ktTm_EwT6572WMstsyejVw",
    ),
    (
        "claude_3",
        None,
        "bedrock/anthropic.claude-3-5-sonnet",
        "arn:aws:iam::123456789012:role/duo",
        "3y_1jk28Zdbkof5QNnXdrg",
    ),
    (None, None, None, None, "KwMVuDTeWCUlcBYL285GLw"),
    (
        "llama3",
        "HTTP://LiteLLM:4000/v1/",
        "openai/llama3",
        None,
        "sZvuGCf3_qG8a17GUIE49g",
    ),
    (
        "llama3",
        "http://user:p@ss@LiteLLM/v1#a#b",
        "openai/llama3",
        None,
        "1LYPgWQaLcG0ZUSCxDeesw",
    ),
    (
        "llama3",
        "HTTP://Bücher.Example/v 1/%zz",
        "openai/llama3",
        None,
        "QSoIcNgdNb54hW8ByUJIfg",
    ),
    ("mistral", "http://litellm:4000/v1", None, None, "kFRbbJrPYtKKx5kSWzBeVA"),
]

MODEL = ("llama3", "http://litellm:4000/v1", "openai/llama3", None)


class TestSelfHostedModelFingerprint:
    @pytest.mark.parametrize(
        ("name", "endpoint", "identifier", "iam_role", "expected"),
        FINGERPRINT_VECTORS,
    )
    def test_matches_the_shared_vector(
        self, name, endpoint, identifier, iam_role, expected
    ):
        assert (
            self_hosted_model_fingerprint(name, endpoint, identifier, iam_role)
            == expected
        )

    def test_reads_empty_strings_as_missing_values(self):
        assert self_hosted_model_fingerprint(
            "", "", "", ""
        ) == self_hosted_model_fingerprint(None, None, None, None)

    @pytest.mark.parametrize(
        "endpoint",
        [
            "http://litellm:4000",
            "http://bücher.example/v1",
            "http://litellm:4000/api/../v1",
            "http://[0:0:0:0:0:0:0:1]:8000/v1",
            "http://litellm:4000/v 1",
        ],
    )
    def test_differs_from_the_endpoint_that_a_url_parser_changed(self, endpoint):
        assert self_hosted_model_fingerprint(
            "llama3", str(AnyUrl(endpoint)), "model", None
        ) != self_hosted_model_fingerprint("llama3", endpoint, "model", None)

    @pytest.mark.parametrize(
        "other",
        [
            ("mistral", "http://litellm:4000/v1", "openai/llama3", None),
            ("llama3", "http://litellm:4000/v1/", "openai/llama3", None),
            ("llama3", "HTTP://litellm:4000/v1", "openai/llama3", None),
            ("llama3", "http://litellm:4001/v1", "openai/llama3", None),
            ("llama3", "http://litellm:4000/v2", "openai/llama3", None),
            ("llama3", "http://litellm:4000/v1", "openai/llama3.1", None),
            (
                "llama3",
                "http://litellm:4000/v1",
                "openai/llama3",
                "arn:aws:iam::1:role/r",
            ),
        ],
    )
    def test_differs_when_a_value_differs(self, other):
        assert self_hosted_model_fingerprint(*other) != self_hosted_model_fingerprint(
            *MODEL
        )


class TestSelfHostedModelFingerprintsFromClaimsExtra:
    @pytest.mark.parametrize("extra", [None, {}, {"other_claim": ["abc"]}])
    def test_returns_none_without_the_claim(self, extra):
        assert self_hosted_model_fingerprints_from_claims_extra(extra) is None

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (["abc", "def"], frozenset({"abc", "def"})),
            ([], frozenset()),
            ("abc", frozenset()),
            (["abc", 1], frozenset()),
            ({"abc": True}, frozenset()),
            (None, frozenset()),
        ],
    )
    def test_reads_the_claim(self, value, expected):
        extra = {SELF_HOSTED_MODEL_FINGERPRINTS_CLAIM: value}

        assert self_hosted_model_fingerprints_from_claims_extra(extra) == expected
