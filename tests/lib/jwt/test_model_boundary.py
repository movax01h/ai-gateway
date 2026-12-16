import json
from types import SimpleNamespace
from typing import Any

import pytest

from lib.jwt.model_boundary import (
    ALLOWED_MODEL_REFS_CLAIM,
    MAX_MODEL_BOUNDARY_BYTES,
    MODEL_BOUNDARY_CLAIM,
    BoundaryLevel,
    allowed_identifiers,
    applied_policy_versions,
    model_boundary_claim_from_header,
    parse_model_boundary,
    read_allowed_model_refs,
    resolve_model_boundary,
)

INSTANCE = "https://gitlab.example.com"
CUSTOMERS_DOT = "https://customers.gitlab.com"
GATEWAY_ISSUER = "gitlab-ai-gateway"

CLAIM = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": False,
    "levels": [
        {
            "set_by": "instance",
            "policy_version": 1505,
            "countries": ["CN"],
            "models": ["claude_opus_5"],
            "reasons": {"claude_opus_5": "cost"},
        },
        {"set_by": "acme", "policy_version": 1452},
        {"set_by": "acme/platform", "policy_version": 2081, "providers": ["Bedrock"]},
    ],
}
OTHER_CLAIM = {
    "v": 1,
    "gitlab_hosted_models_allowed": False,
    "self_hosted_models_allowed": True,
    "levels": [{"set_by": "instance", "policy_version": 9}],
}


@pytest.fixture(autouse=True)
def customers_dot_urls(monkeypatch):
    monkeypatch.setenv("CLOUD_CONNECTOR_SERVICE_NAME", GATEWAY_ISSUER)
    monkeypatch.delenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", raising=False)
    monkeypatch.delenv("AIGW_CUSTOMER_PORTAL_URL", raising=False)


def _claims(issuer, extra=None):
    return SimpleNamespace(issuer=issuer, extra=extra)


def _header(value):
    return json.dumps(
        {MODEL_BOUNDARY_CLAIM: value}, separators=(",", ":"), ensure_ascii=True
    )


def _size(value):
    return len(_header(value).encode())


def _padded_to(size):
    """A valid claim whose measured size is exactly ``size`` bytes."""
    claim = {**OTHER_CLAIM, "levels": [{"set_by": "x", "policy_version": 1}]}
    claim["levels"][0]["set_by"] = "x" * (size - _size(claim) + 1)
    return claim


class TestParse:
    def test_reads_every_field(self):
        boundary = parse_model_boundary(CLAIM)

        assert not boundary.malformed
        assert boundary.gitlab_hosted_models_allowed is True
        assert boundary.self_hosted_models_allowed is False
        assert boundary.levels[0] == BoundaryLevel(
            set_by="instance",
            policy_version=1505,
            countries=frozenset({"CN"}),
            models=frozenset({"claude_opus_5"}),
            reasons={"claude_opus_5": "cost"},
        )
        assert [level.set_by for level in boundary.levels] == [
            "instance",
            "acme",
            "acme/platform",
        ]
        assert boundary.levels[2].providers == frozenset({"Bedrock"})

    @pytest.mark.parametrize(
        "claim",
        [
            pytest.param(OTHER_CLAIM, id="reduced"),
            pytest.param({**OTHER_CLAIM, "levels": []}, id="no-levels"),
        ],
    )
    def test_a_claim_with_no_block_lists_is_valid(self, claim):
        assert not parse_model_boundary(claim).malformed

    @pytest.mark.parametrize(
        "claim",
        [
            pytest.param(None, id="null"),
            pytest.param([CLAIM], id="not-an-object"),
            pytest.param("{}", id="a-string"),
            pytest.param({**CLAIM, "v": 2}, id="unknown-version"),
            pytest.param({**CLAIM, "v": True}, id="boolean-version"),
            pytest.param({k: v for k, v in CLAIM.items() if k != "v"}, id="no-version"),
            pytest.param(
                {k: v for k, v in CLAIM.items() if k != "gitlab_hosted_models_allowed"},
                id="hosting-key-missing",
            ),
            pytest.param(
                {**CLAIM, "self_hosted_models_allowed": "false"},
                id="hosting-key-not-boolean",
            ),
            pytest.param({**CLAIM, "levels": {}}, id="levels-not-a-list"),
            pytest.param({**CLAIM, "levels": ["instance"]}, id="level-not-an-object"),
            pytest.param({**CLAIM, "levels": [{"policy_version": 1}]}, id="no-set-by"),
            pytest.param(
                {**CLAIM, "levels": [{"set_by": 7, "policy_version": 1}]},
                id="set-by-not-a-string",
            ),
            pytest.param(
                {**CLAIM, "levels": [{"set_by": "acme", "policy_version": "1"}]},
                id="policy-version-a-string",
            ),
            pytest.param(
                {**CLAIM, "levels": [{"set_by": "acme", "policy_version": True}]},
                id="policy-version-a-boolean",
            ),
            pytest.param(
                {
                    **CLAIM,
                    "levels": [
                        {"set_by": "acme", "policy_version": 1, "families": [1]}
                    ],
                },
                id="list-holds-a-non-string",
            ),
            pytest.param(
                {
                    **CLAIM,
                    "levels": [
                        {"set_by": "acme", "policy_version": 1, "models": "gpt_5"}
                    ],
                },
                id="list-not-a-list",
            ),
            pytest.param(
                {
                    **CLAIM,
                    "levels": [
                        {
                            "set_by": "acme",
                            "policy_version": 1,
                            "reasons": {"gpt_5": "cheap"},
                        }
                    ],
                },
                id="unknown-reason",
            ),
            pytest.param(
                {
                    **CLAIM,
                    "levels": [
                        {
                            "set_by": "acme",
                            "policy_version": 1,
                            "reasons": {"gpt_5": ["cost"]},
                        }
                    ],
                },
                id="reason-a-list",
            ),
            pytest.param(
                {
                    **CLAIM,
                    "levels": [
                        {
                            "set_by": "acme",
                            "policy_version": 1,
                            "reasons": {"gpt_5": {"why": "cost"}},
                        }
                    ],
                },
                id="reason-an-object",
            ),
        ],
    )
    def test_anything_else_is_malformed(self, claim):
        assert parse_model_boundary(claim).malformed

    def test_size_limit(self):
        at_limit = _padded_to(MAX_MODEL_BOUNDARY_BYTES)
        over_limit = _padded_to(MAX_MODEL_BOUNDARY_BYTES + 1)

        assert _size(at_limit) == MAX_MODEL_BOUNDARY_BYTES
        assert _size(over_limit) == MAX_MODEL_BOUNDARY_BYTES + 1
        assert not parse_model_boundary(at_limit).malformed
        assert parse_model_boundary(over_limit).malformed

    def test_non_ascii_counts_escaped(self):
        claim = _padded_to(MAX_MODEL_BOUNDARY_BYTES - 4)
        claim["levels"][0]["set_by"] = claim["levels"][0]["set_by"][:-1] + "é"

        # "é" is 2 bytes in UTF-8 but 6 escaped (\u00e9), so only the escaped measure is over the limit.
        assert parse_model_boundary(claim).malformed


def _recursion_error(_value):
    # What json.loads raises on a document nested past the interpreter's limit.
    raise RecursionError("maximum recursion depth exceeded while decoding a JSON array")


class TestHeader:
    def test_reads_the_claim_from_the_wrapped_json(self):
        assert model_boundary_claim_from_header(_header(CLAIM)) == CLAIM

    @pytest.mark.parametrize(
        "header",
        [
            pytest.param("", id="empty"),
            pytest.param("not json", id="not-json"),
            pytest.param(json.dumps(CLAIM), id="not-wrapped"),
            pytest.param(
                json.dumps({MODEL_BOUNDARY_CLAIM: CLAIM, "other": 1}), id="extra-key"
            ),
            pytest.param(_header({**CLAIM, "v": 3}), id="malformed-claim"),
            pytest.param(
                _header(_padded_to(MAX_MODEL_BOUNDARY_BYTES + 1)), id="over-the-limit"
            ),
        ],
    )
    def test_anything_else_is_malformed(self, header):
        assert model_boundary_claim_from_header(header) is None

    def test_at_the_limit_it_is_read(self):
        claim = _padded_to(MAX_MODEL_BOUNDARY_BYTES)

        assert model_boundary_claim_from_header(_header(claim)) == claim

    def test_a_header_nested_too_deeply_to_parse_is_malformed(self, monkeypatch):
        monkeypatch.setattr("lib.jwt.model_boundary.json.loads", _recursion_error)

        assert model_boundary_claim_from_header(_header(CLAIM)) is None


# What a field can hold besides its documented shape: every JSON type, the non-standard numbers Python's json reads
# (NaN, Infinity), an integer too large for most JSON readers, an empty string and a non-ASCII one.
UNEXPECTED_VALUES: dict[str, Any] = {
    "list": [],
    "object": {},
    "null": None,
    "bool": True,
    "nan": float("nan"),
    "infinity": float("inf"),
    "large-int": 10**40,
    "empty-string": "",
    "non-ascii": "模型-é",
}

BLOCK_LISTS = ("countries", "families", "providers", "models")


def _set(path):
    """A setter for one field of a copy of CLAIM: a top-level key, or a key of its first level."""

    def put(claim, value):
        target = claim if path[0] == "claim" else claim["levels"][0]
        if path[1] == "entry":
            target[path[2]] = [value]
        elif path[1] == "reason":
            target["reasons"] = {"claude_opus_5": value}
        else:
            target[path[1]] = value

    return put


# Every field of the claim, which the header carries as well.
CLAIM_FIELDS = {
    "v": _set(("claim", "v")),
    "gitlab_hosted_models_allowed": _set(("claim", "gitlab_hosted_models_allowed")),
    "self_hosted_models_allowed": _set(("claim", "self_hosted_models_allowed")),
    "levels": _set(("claim", "levels")),
    "level": lambda claim, value: claim["levels"].__setitem__(0, value),
    "set_by": _set(("level", "set_by")),
    "policy_version": _set(("level", "policy_version")),
    "reasons": _set(("level", "reasons")),
    "reason": _set(("level", "reason")),
    **{key: _set(("level", key)) for key in BLOCK_LISTS},
    **{f"{key} entry": _set(("level", "entry", key)) for key in BLOCK_LISTS},
}

# The unexpected values that a field's documented shape allows (an empty list or object is an empty one). Every other
# pair is malformed.
STILL_VALID = {
    ("levels", "list"),
    ("reasons", "object"),
    *((key, "list") for key in BLOCK_LISTS),
    ("gitlab_hosted_models_allowed", "bool"),
    ("self_hosted_models_allowed", "bool"),
    ("set_by", "non-ascii"),
    ("policy_version", "large-int"),
    *(
        (f"{key} entry", value)
        for key in BLOCK_LISTS
        for value in ("empty-string", "non-ascii")
    ),
}

UNEXPECTED_CASES = [
    pytest.param(field, name, id=f"{field}={name}")
    for field in CLAIM_FIELDS
    for name in UNEXPECTED_VALUES
]


def _claim_with(field, name):
    claim = json.loads(json.dumps(CLAIM))
    CLAIM_FIELDS[field](claim, UNEXPECTED_VALUES[name])
    return claim


class TestUnexpectedValues:
    """A boundary field holding a value its documented shape doesn't expect reads as valid or as malformed, which
    refuses every model.

    It never raises.
    """

    @pytest.mark.parametrize(("field", "name"), UNEXPECTED_CASES)
    def test_the_claim_is_valid_or_malformed(self, field, name):
        boundary = parse_model_boundary(_claim_with(field, name))

        assert boundary.malformed is ((field, name) not in STILL_VALID)


class TestResolve:
    def test_no_token_means_no_boundary(self):
        assert resolve_model_boundary(None, _header(CLAIM)) is None

    @pytest.mark.parametrize("issuer", [INSTANCE, GATEWAY_ISSUER])
    def test_no_claim_means_no_boundary(self, issuer):
        assert resolve_model_boundary(_claims(issuer, {}), None) is None

    @pytest.mark.parametrize(
        "issuer",
        [
            pytest.param(INSTANCE, id="instance-signed"),
            pytest.param(GATEWAY_ISSUER, id="service-issued"),
        ],
    )
    def test_a_signed_claim_decides_and_the_header_is_ignored(self, issuer):
        boundary = resolve_model_boundary(
            _claims(issuer, {MODEL_BOUNDARY_CLAIM: CLAIM}), _header(OTHER_CLAIM)
        )

        assert boundary is not None
        assert boundary.levels[0].policy_version == 1505

    def test_a_client_header_beside_a_service_issued_token_adds_nothing(self):
        assert (
            resolve_model_boundary(_claims(GATEWAY_ISSUER, {}), _header(CLAIM)) is None
        )

    def test_a_customers_dot_token_reads_the_header(self):
        boundary = resolve_model_boundary(_claims(CUSTOMERS_DOT), _header(CLAIM))

        assert boundary is not None
        assert boundary.levels[0].policy_version == 1505

    def test_the_header_decides_over_a_claim_in_a_customers_dot_token(self):
        claims = _claims(CUSTOMERS_DOT, {MODEL_BOUNDARY_CLAIM: CLAIM})

        boundary = resolve_model_boundary(claims, _header(OTHER_CLAIM))
        assert boundary is not None
        assert boundary.levels[0].policy_version == 9
        assert resolve_model_boundary(claims, None) is None

    @pytest.mark.parametrize("header", ["not json", _header({**CLAIM, "v": 0})])
    def test_a_malformed_header_denies_everything(self, header):
        boundary = resolve_model_boundary(_claims(CUSTOMERS_DOT), header)

        assert boundary is not None
        assert boundary.malformed

    def test_a_header_nested_too_deeply_to_parse_denies_everything(self, monkeypatch):
        monkeypatch.setattr("lib.jwt.model_boundary.json.loads", _recursion_error)

        boundary = resolve_model_boundary(_claims(CUSTOMERS_DOT), _header(CLAIM))

        assert boundary is not None
        assert boundary.malformed

    def test_a_malformed_claim_denies_everything(self):
        boundary = resolve_model_boundary(
            _claims(INSTANCE, {MODEL_BOUNDARY_CLAIM: "nope"}), None
        )

        assert boundary is not None
        assert boundary.malformed

    def test_the_trusted_instance_is_never_customers_dot(self, monkeypatch):
        # A development instance points the CustomersDot URL at its own GitLab, whose keys sign the token.
        monkeypatch.setenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", INSTANCE)
        claims = _claims(INSTANCE, {MODEL_BOUNDARY_CLAIM: CLAIM})

        assert resolve_model_boundary(claims, None, instance_url=INSTANCE + "/")
        assert resolve_model_boundary(claims, None) is None

    def test_an_issuer_that_is_both_reads_the_header_when_the_token_has_no_claim(
        self, monkeypatch
    ):
        monkeypatch.setenv("DUO_WORKFLOW_AUTH__OIDC_CUSTOMER_PORTAL_URL", INSTANCE)

        boundary = resolve_model_boundary(
            _claims(INSTANCE, {}), _header(OTHER_CLAIM), instance_url=INSTANCE
        )

        assert boundary is not None
        assert boundary.levels[0].policy_version == 9
        # With a claim, the claim decides and the header is ignored.
        claimed = resolve_model_boundary(
            _claims(INSTANCE, {MODEL_BOUNDARY_CLAIM: CLAIM}),
            _header(OTHER_CLAIM),
            instance_url=INSTANCE,
        )
        assert claimed is not None
        assert claimed.levels[0].policy_version == 1505

    @pytest.mark.parametrize(
        ("refs", "expected"),
        [
            (None, None),
            (["claude_sonnet_5_5"], frozenset({"claude_sonnet_5_5"})),
            ("claude_sonnet_5_5", frozenset()),
        ],
    )
    def test_keeps_the_allowlist_claim_of_the_same_token(self, refs, expected):
        extra = {MODEL_BOUNDARY_CLAIM: CLAIM}
        if refs is not None:
            extra["gitlab_allowed_model_refs"] = refs

        boundary = resolve_model_boundary(_claims(INSTANCE, extra), None)

        assert boundary is not None
        assert boundary.allowed_model_refs == expected


class TestAppliedPolicyVersions:
    def test_lists_every_level_top_first(self):
        assert applied_policy_versions(parse_model_boundary(CLAIM)) == "v1:" + ",".join(
            str(level["policy_version"]) for level in CLAIM["levels"]
        )

    # The same case as "expects a confirmation that is never empty when a hosting switch is off and no level is saved"
    # in gitlab ee/spec/models/ai/model_boundary/claim_spec.rb.
    @pytest.mark.parametrize(
        "switch", ["gitlab_hosted_models_allowed", "self_hosted_models_allowed"]
    )
    def test_a_boundary_with_no_levels_and_a_switch_off_confirms_a_value_that_is_never_empty(
        self, switch
    ):
        boundary = parse_model_boundary({**CLAIM, "levels": [], switch: False})

        assert applied_policy_versions(boundary) == "v1:"

    @pytest.mark.parametrize(
        "boundary",
        [
            pytest.param(None, id="no-boundary"),
            pytest.param(parse_model_boundary({"v": 2}), id="malformed"),
        ],
    )
    def test_nothing_readable_confirms_nothing(self, boundary):
        assert applied_policy_versions(boundary) is None


# The same claim as `.expected_confirmation` in gitlab ee/spec/models/ai/model_boundary/claim_spec.rb (the start
# state). Rails expects, and DWS confirms, the same string, or every run with a boundary would be stopped.
PAIRED_START_STATE_CLAIM = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": True,
    "levels": [
        {
            "set_by": "instance",
            "policy_version": 1505,
            "countries": ["CN"],
            "models": ["claude_opus_5"],
            "reasons": {"claude_opus_5": "cost"},
        },
        {"set_by": "acme", "policy_version": 1452},
        {"set_by": "acme/platform", "policy_version": 2081, "providers": ["Bedrock"]},
        {
            "set_by": "acme/platform/payments-api",
            "policy_version": 2057,
            "models": ["gpt_6_astra"],
            "reasons": {"gpt_6_astra": "no_zdr"},
        },
    ],
}


def test_the_confirmation_matches_what_rails_expects_for_the_paired_claim():
    assert (
        applied_policy_versions(parse_model_boundary(PAIRED_START_STATE_CLAIM))
        == "v1:1505,1452,2081,2057"
    )


class TestModelBoundaryAllowlist:
    """The ``gitlab_allowed_model_refs`` pieces the proxy clients and the boundary's re-route share."""

    class TestReadAllowedModelRefs:
        # The other malformed values are tests/proxy/clients/test_base.py's.
        def test_a_list_that_mixes_in_a_non_string_allows_nothing(self):
            assert (
                read_allowed_model_refs({ALLOWED_MODEL_REFS_CLAIM: ["a", 1]})
                == frozenset()
            )

    class TestAllowedIdentifiers:
        def test_a_ref_covers_its_provider_variants(self):
            assert allowed_identifiers(["claude_opus_5"]) == {
                "claude_opus_5",
                "claude_opus_5_vertex",
                "claude_opus_5_bedrock",
            }

        def test_no_refs_permit_nothing(self):
            assert allowed_identifiers([]) == frozenset()
