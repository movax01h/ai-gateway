from unittest.mock import patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser
from structlog.testing import capture_logs

from ai_gateway.config import get_config
from ai_gateway.model_metadata import (
    build_fallback_code_completions_metadata,
    create_model_metadata,
    resolve_provider_aware_metadata,
)
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    validate_model_selection_config,
)
from ai_gateway.model_selection import boundary as boundary_module
from ai_gateway.model_selection.boundary import (
    BoundaryReroute,
    allows_model,
    check_model,
    check_model_metadata,
    check_proxy_model,
    route_named_model,
    tag_model_refusal,
)
from ai_gateway.model_selection.model_selection_config import (
    DEVELOPER_COUNTRY_NAMES,
    ChatLiteLLMDefinition,
    ModelProvenance,
    ModelRestriction,
)
from lib.context import StarletteUser
from lib.context.model import (
    ModelBoundaryCheck,
    model_boundary_check_ctx,
    model_boundary_ctx,
    model_boundary_reroute_ctx,
    paid_credit_models_allowed_ctx,
)
from lib.jwt.model_boundary import parse_model_boundary

SONNET = "claude_sonnet_5_5"
SONNET_VERTEX = "claude_sonnet_5_5_vertex"
SONNET_BEDROCK = "claude_sonnet_5_5_bedrock"
VERTEX = "Gemini Enterprise Agent Platform"


@pytest.fixture(name="config")
def config_fixture():
    return ModelSelectionConfig(default_models_override={})


@pytest.fixture(autouse=True)
def use_config(config):
    with patch.object(ModelSelectionConfig, "instance", return_value=config):
        yield


@pytest.fixture(name="boundary")
def boundary_fixture(request):
    """Set the request's boundary from a claim; parametrize indirectly with the claim's ``levels``."""
    claim = {
        "v": 1,
        "gitlab_hosted_models_allowed": True,
        "self_hosted_models_allowed": True,
        "levels": [{"set_by": "acme", "policy_version": 7}],
    }
    claim.update(getattr(request, "param", {}))
    token = model_boundary_ctx.set(parse_model_boundary(claim))
    reroute = model_boundary_reroute_ctx.set(None)
    yield claim
    model_boundary_ctx.reset(token)
    model_boundary_reroute_ctx.reset(reroute)


def _levels(*levels):
    return {"levels": list(levels)}


def _refusal(config, identifier, self_hosted=False) -> ModelBoundaryRefusal:
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_model(config.get_model(identifier), identifier, self_hosted=self_hosted)
    return error.value


def _fields(refusal):
    return (refusal.rule, refusal.set_by, refusal.policy_version)


ACME = {"set_by": "acme", "policy_version": 7}
PAYMENTS = {"set_by": "acme/platform/payments-api", "policy_version": 21}
INSTANCE = {"set_by": "instance", "policy_version": 3}


class TestCountryRuleWithoutOriginData:
    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "countries": ["CN"]})], indirect=True
    )
    def test_an_excluded_developer_country_is_refused(self, config, boundary):
        provenance = ModelProvenance(
            developer="Example Lab", developer_country="CN", family="Claude"
        )
        with patch.object(config, "provenance_for", return_value=provenance):
            refusal = _refusal(config, SONNET)

        assert refusal.rule == "boundary.provenance"
        assert "China" in refusal.message

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "countries": ["CN"]})], indirect=True
    )
    def test_a_developer_country_that_is_not_excluded_passes(self, config, boundary):
        provenance = ModelProvenance(
            developer="Anthropic", developer_country="US", family="Claude"
        )
        with patch.object(config, "provenance_for", return_value=provenance):
            check_model(config.get_model(SONNET), SONNET)

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "models": [SONNET]})], indirect=True
    )
    def test_a_models_block_leaves_an_entry_the_catalog_does_not_know_to_the_other_rules(
        self, config, boundary
    ):
        check_model(None, "not_in_the_catalog")


@pytest.mark.parametrize(
    "boundary",
    [{"gitlab_hosted_models_allowed": False, "levels": [INSTANCE]}],
    indirect=True,
)
def test_a_tag_model_refused_by_a_hosting_switch_keeps_the_switchs_sentence(
    config, boundary
):
    definition = config.get_model("claude_haiku_4_5_20251001_vertex")
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_model(definition, definition.gitlab_identifier)

    tagged = tag_model_refusal(
        error.value, definition, "duo_agent_platform_agentic_chat"
    )

    assert tagged.message == (
        "This instance has turned off GitLab-hosted models. Agentic Chat uses Claude Haiku 4.5 for some of its "
        "steps, so it can't run. Ask your administrator to turn them on."
    )


@pytest.mark.parametrize(
    ("rule", "message", "expected"),
    [
        pytest.param(
            "boundary.family",
            "acme doesn't allow Kimi models. Choose a model from another family, or ask whoever manages Model "
            "governance for acme to allow them.",
            "acme doesn't allow Kimi models. Agentic Chat uses kimi_k3 for some of its steps, so it can't run. "
            "Ask whoever manages Model governance for acme to allow them.",
            id="family",
        ),
        pytest.param(
            "boundary.provenance",
            "acme doesn't allow models from developers based in China, so kimi_k3 isn't available. Choose another "
            "model.",
            "acme doesn't allow models from developers based in China, so kimi_k3 isn't available. Agentic Chat "
            "uses kimi_k3 for some of its steps, so it can't run.",
            id="provenance",
        ),
    ],
)
def test_a_tag_model_refused_by_another_rule_keeps_the_rules_sentence_and_ask(
    rule, message, expected
):
    refusal = ModelBoundaryRefusal(
        rule=rule,
        set_by="acme",
        policy_version=3,
        requested_model="kimi_k3",
        message=message,
    )

    assert (
        tag_model_refusal(refusal, None, "duo_agent_platform_agentic_chat").message
        == expected
    )


def test_no_boundary_changes_nothing(config):
    model_boundary_ctx.set(None)

    check_model(config.get_model(SONNET), SONNET)
    assert (
        route_named_model(
            config.get_model(SONNET), "code_completions"
        ).gitlab_identifier
        == SONNET
    )
    assert (
        config.get_model_for_feature("code_completions").gitlab_identifier
        == "codestral_2508_fireworks"
    )


@pytest.mark.parametrize(
    ("boundary", "identifier", "expected"),
    [
        pytest.param(
            _levels({**ACME, "families": ["Claude"]}),
            SONNET_VERTEX,
            (
                "boundary.family",
                "acme",
                7,
            ),
            id="family",
        ),
        pytest.param(
            _levels({**ACME, "families": ["Kimi"]}),
            "kimi_k3_fireworks",
            (
                "boundary.family",
                "acme",
                7,
            ),
            id="another-family",
        ),
        pytest.param(
            _levels({**ACME, "models": [SONNET], "reasons": {SONNET: "cost"}}),
            SONNET_BEDROCK,
            (
                "boundary.model",
                "acme",
                7,
            ),
            id="model-blocks-every-variant",
        ),
        pytest.param(
            _levels({**ACME, "models": [SONNET], "reasons": {SONNET: "no_zdr"}}),
            SONNET,
            (
                "boundary.model",
                "acme",
                7,
            ),
            id="model-no-zdr",
        ),
        pytest.param(
            _levels({**ACME, "countries": ["US"]}),
            SONNET,
            (
                "boundary.provenance",
                "acme",
                7,
            ),
            id="provenance",
        ),
        pytest.param(
            _levels({**ACME, "countries": ["CN"]}),
            "qwen_3_8_27b_fireworks",
            (
                "boundary.provenance",
                "acme",
                7,
            ),
            id="provenance-china",
        ),
        pytest.param(
            _levels({**INSTANCE, "families": ["GPT"]}),
            "gpt_5_6_sol",
            (
                "boundary.family",
                "instance",
                3,
            ),
            id="instance-level",
        ),
    ],
    indirect=["boundary"],
)
def test_a_rule_refuses_and_names_its_level(config, boundary, identifier, expected):
    assert _fields(_refusal(config, identifier)) == expected


@pytest.mark.parametrize(
    "boundary",
    [_levels(ACME, {**PAYMENTS, "providers": ["Anthropic", VERTEX, "Bedrock"]})],
    indirect=True,
)
def test_a_lower_level_names_itself(config, boundary):
    assert _fields(_refusal(config, SONNET)) == (
        "boundary.provider",
        "acme/platform/payments-api",
        21,
    )


@pytest.mark.parametrize(
    "boundary",
    [
        _levels(
            {**ACME, "countries": ["FR"]},
            {"set_by": "acme/platform", "policy_version": 9},
            # A level of the governing root group's chain, after the request's own chain.
            {"set_by": "gov-group", "policy_version": 40, "models": [SONNET]},
        )
    ],
    indirect=True,
)
def test_a_level_from_the_governing_chain_refuses(config, boundary):
    refusal = _refusal(config, SONNET)

    assert (refusal.rule, refusal.set_by, refusal.policy_version) == (
        "boundary.model",
        "gov-group",
        40,
    )
    assert "gov-group" in refusal.message


@pytest.mark.parametrize(
    "boundary",
    [
        _levels(
            {
                **ACME,
                "families": ["Claude"],
                "models": [SONNET],
                "countries": ["US"],
                "providers": ["Anthropic", VERTEX, "Bedrock"],
            }
        )
    ],
    indirect=True,
)
def test_check_order(config, boundary):
    level = boundary["levels"][0]
    rules = []
    for key in ("families", "models", "countries", "providers"):
        model_boundary_ctx.set(parse_model_boundary(boundary))
        rules.append(_refusal(config, SONNET).rule)
        level.pop(key)

    assert rules == [
        "boundary.family",
        "boundary.model",
        "boundary.provenance",
        "boundary.provider",
    ]


@pytest.mark.parametrize(
    "boundary",
    [
        {
            "gitlab_hosted_models_allowed": False,
            "levels": [{**INSTANCE, "families": ["Claude"]}],
        }
    ],
    indirect=True,
)
def test_where_models_run_comes_first(config, boundary):
    assert _fields(_refusal(config, SONNET)) == (
        "boundary.gitlab_hosted",
        "instance",
        3,
    )
    # Blocks cover GitLab-hosted models only, so a self-hosted model is checked against its own switch.
    check_model(None, "custom_openai/mistral", self_hosted=True)


@pytest.mark.parametrize(
    "boundary",
    [{"self_hosted_models_allowed": False, "levels": [ACME]}],
    indirect=True,
)
def test_self_hosted_switch_with_no_instance_level(boundary):
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_model(None, "custom_openai/mistral", self_hosted=True)

    assert _fields(error.value) == (
        "boundary.self_hosted",
        "instance",
        0,
    )


@pytest.mark.parametrize("boundary", [{"v": 9}], indirect=True)
def test_a_malformed_boundary_denies_everything(config, boundary):
    refusal = _refusal(config, SONNET)

    assert (refusal.rule, refusal.set_by, refusal.policy_version) == (
        "boundary.malformed",
        None,
        0,
    )
    with pytest.raises(ModelBoundaryRefusal):
        check_model(None, "custom_openai/mistral", self_hosted=True)
    with pytest.raises(ModelBoundaryRefusal):
        config.get_model_for_feature("code_completions")


UNRECORDED = ChatLiteLLMDefinition(
    name="Mystery Model - Fireworks",
    gitlab_identifier="mystery_model",
    max_context_tokens=1000,
)


@pytest.mark.parametrize(
    ("boundary", "expected"),
    [
        pytest.param(
            _levels(ACME, {**PAYMENTS, "families": ["GPT"]}),
            (
                "boundary.family",
                "acme/platform/payments-api",
                21,
            ),
            id="family",
        ),
        pytest.param(
            _levels({**ACME, "countries": ["CN"]}),
            (
                "boundary.provenance",
                "acme",
                7,
            ),
            id="country",
        ),
        pytest.param(
            _levels({**ACME, "providers": ["Fireworks"]}),
            (
                "boundary.provider",
                "acme",
                7,
            ),
            id="provider",
        ),
    ],
    indirect=["boundary"],
)
def test_fail_closed_on_what_the_catalog_does_not_record(boundary, expected):
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_model(UNRECORDED, "mystery_model")

    assert _fields(error.value) == expected


@pytest.mark.parametrize(
    "boundary", [_levels({**ACME, "families": ["GPT"]})], indirect=True
)
def test_a_model_with_no_entry_fails_closed(boundary):
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_model(None, "claude-3-haiku-20240307")

    assert "acme" in error.value.message
    assert "claude-3-haiku-20240307" in error.value.message


@pytest.fixture(name="check")
def check_fixture():
    """The record the authentication middleware sets for each HTTP request, so the response confirms only a check."""
    check = ModelBoundaryCheck()
    token = model_boundary_check_ctx.set(check)
    yield check
    model_boundary_check_ctx.reset(token)


class TestCheckMark:
    """Each place that checks the boundary marks the request, so its HTTP response confirms the boundary."""

    def test_a_check_that_passes_marks_the_request(self, config, boundary, check):
        check_model(config.get_model(SONNET), SONNET)

        assert check.ran

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "models": [SONNET]})], indirect=True
    )
    def test_a_check_that_refuses_marks_the_request(self, config, boundary, check):
        with pytest.raises(ModelBoundaryRefusal):
            check_model(config.get_model(SONNET), SONNET)

        assert check.ran

    def test_a_named_model_marks_the_request(self, config, boundary, check):
        route_named_model(config.get_model(SONNET), "code_completions")

        assert check.ran

    def test_the_default_pick_marks_the_request(self, config, boundary, check):
        config.get_model_for_feature("code_completions")

        assert check.ran

    def test_resolved_metadata_marks_the_request(self, config, boundary, check):
        check_model_metadata(
            create_model_metadata({"provider": "gitlab", "identifier": SONNET})
        )

        assert check.ran

    def test_listing_the_allowed_models_runs_no_check(self, config, boundary, check):
        allows_model(config.get_model(SONNET))

        assert not check.ran

    def test_no_boundary_runs_no_check(self, config, check):
        model_boundary_ctx.set(None)

        check_model(config.get_model(SONNET), SONNET)
        route_named_model(config.get_model(SONNET), "code_completions")

        assert not check.ran

    def test_a_check_outside_an_http_request_marks_nothing(self, config, boundary):
        model_boundary_check_ctx.set(None)

        check_model(config.get_model(SONNET), SONNET)

        assert model_boundary_check_ctx.get() is None


@pytest.mark.parametrize(
    "boundary",
    [_levels({**ACME, "providers": ["Anthropic", VERTEX]})],
    indirect=True,
)
class TestRerouteEffort:
    """A re-route keeps the person's effort level only where the variant it runs on offers it."""

    # Claude Opus 5 offers max on Anthropic and Vertex; its Bedrock variant stops at xhigh.
    @pytest.mark.parametrize(
        ("effort", "kept"),
        [
            pytest.param("xhigh", "xhigh", id="supported-carries-over"),
            pytest.param("max", None, id="unsupported-dropped"),
            pytest.param(None, None, id="none-stays-none"),
        ],
    )
    def test_the_level_on_the_variant_that_runs(self, boundary, effort, kept):
        metadata = create_model_metadata(
            {"provider": "gitlab", "identifier": "claude_opus_5", "effort": effort}
        )

        assert metadata.llm_definition.gitlab_identifier == "claude_opus_5_bedrock"
        assert metadata.effort == kept

    def test_a_default_pick_drops_a_level_its_variant_does_not_offer(
        self, config, boundary
    ):
        feature = config.get_resolved_unit_primitive_config_map()[
            "duo_agent_platform_agentic_chat"
        ]
        # Pin the fallback, so the test does not depend on which Bedrock model is first in the list.
        with patch.object(feature, "selectable_models", ["claude_opus_5_bedrock"]):
            metadata = create_model_metadata(
                {
                    "provider": "gitlab",
                    "feature_setting": "duo_agent_platform_agentic_chat",
                    "effort": "max",
                }
            )

        ran = metadata.llm_definition
        assert ran.gitlab_identifier == "claude_opus_5_bedrock"
        assert allows_model(ran)
        assert metadata.effort is None


def test_without_a_boundary_a_default_pick_keeps_the_level(config):
    model_boundary_ctx.set(None)

    metadata = create_model_metadata(
        {
            "provider": "gitlab",
            "feature_setting": "duo_agent_platform_agentic_chat",
            "effort": "max",
        }
    )

    assert metadata.effort == "max"


@pytest.mark.parametrize(
    "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
)
class TestReroute:
    def test_runs_the_first_allowed_variant_in_the_feature_list(self, config, boundary):
        served = route_named_model(config.get_model(SONNET), "code_completions")

        # code_completions lists Bedrock before Vertex in selectable_models, unlike catalog order.
        assert served.gitlab_identifier == SONNET_BEDROCK
        assert model_boundary_reroute_ctx.get() == BoundaryReroute(
            requested_model=SONNET,
            served_model=SONNET_BEDROCK,
            set_by="acme",
            policy_version=7,
        )

    def test_logs_the_reroute_as_fields(self, config, boundary):
        with capture_logs() as logs:
            route_named_model(config.get_model(SONNET), "code_completions")

        assert [log for log in logs if log.get("model_boundary_outcome")] == [
            {
                "event": "Model boundary re-routed the request to another provider",
                "log_level": "info",
                "model_boundary_outcome": "rerouted",
                "model_boundary_rule": "boundary.provider",
                "model_boundary_set_by": "acme",
                "model_boundary_policy_version": 7,
                "model_boundary_requested_model": SONNET,
                "model_boundary_served_model": SONNET_BEDROCK,
            }
        ]

    def test_without_a_feature_takes_catalog_order(self, config, boundary):
        assert (
            route_named_model(config.get_model(SONNET), None).gitlab_identifier
            == SONNET_VERTEX
        )

    def test_the_allowed_named_variant_runs_as_named(self, config, boundary):
        assert route_named_model(
            config.get_model(SONNET_BEDROCK), "code_completions"
        ).gitlab_identifier == (SONNET_BEDROCK)
        assert model_boundary_reroute_ctx.get() is None

    def test_never_opens_what_the_allowlist_claim_closes(self, config, boundary):
        boundary_with_allowlist = parse_model_boundary(
            boundary, frozenset({"claude_opus_5"})
        )
        model_boundary_ctx.set(boundary_with_allowlist)

        with pytest.raises(ModelBoundaryRefusal) as error:
            route_named_model(config.get_model(SONNET), "code_completions")

        assert error.value.rule == "boundary.provider"
        assert model_boundary_reroute_ctx.get() is None

    def test_the_allowlist_claim_keeps_variants_of_an_allowed_ref(
        self, config, boundary
    ):
        model_boundary_ctx.set(parse_model_boundary(boundary, frozenset({SONNET})))

        assert (
            route_named_model(
                config.get_model(SONNET), "code_completions"
            ).gitlab_identifier
            == SONNET_BEDROCK
        )

    def test_never_serves_a_restricted_variant(self, config, boundary):
        # The restriction matches the upstream model name, which the Vertex and Bedrock variants share.
        restricted = [
            ModelRestriction(identifier=SONNET_VERTEX, feature_settings=["some_flow"])
        ]
        with patch.object(config, "get_model_restrictions", return_value=restricted):
            with pytest.raises(ModelBoundaryRefusal) as error:
                route_named_model(config.get_model(SONNET), "code_completions")

        assert error.value.rule == "boundary.provider"
        assert model_boundary_reroute_ctx.get() is None

    @pytest.mark.parametrize("mode", ["log", "enforce"])
    def test_never_serves_a_paid_variant_to_a_request_without_paid_credits(
        self, config, boundary, monkeypatch, mode
    ):
        monkeypatch.setattr(
            get_config().model_selection, "paid_credit_models_gate_mode", mode
        )
        token = paid_credit_models_allowed_ctx.set(False)
        try:
            with patch.object(
                config,
                "paid_credit_models_for",
                side_effect=lambda identifiers=(), models=(): [
                    i for i in identifiers if i in (SONNET_VERTEX, SONNET_BEDROCK)
                ],
            ):
                with pytest.raises(ModelBoundaryRefusal) as error:
                    route_named_model(config.get_model(SONNET), "code_completions")
        finally:
            paid_credit_models_allowed_ctx.reset(token)

        assert error.value.rule == "boundary.provider"
        assert model_boundary_reroute_ctx.get() is None

    def test_checks_paid_credits_on_the_config_it_is_given(
        self, config, boundary, monkeypatch
    ):
        # ModelSelectionConfig.instance() is the config fixture, where SONNET_BEDROCK needs no paid credits.
        other = ModelSelectionConfig(default_models_override={})
        target = other.get_model(SONNET_BEDROCK)
        monkeypatch.setattr(
            get_config().model_selection, "paid_credit_models_gate_mode", "enforce"
        )
        token = paid_credit_models_allowed_ctx.set(False)
        try:
            with patch.object(
                other, "paid_credit_models_for", return_value=[SONNET_BEDROCK]
            ):
                on_other = boundary_module._passes_named_checks(
                    other, model_boundary_ctx.get(), target
                )
            on_singleton = boundary_module._passes_named_checks(
                config, model_boundary_ctx.get(), target
            )
        finally:
            paid_credit_models_allowed_ctx.reset(token)

        assert on_other is False
        assert on_singleton is True

    def test_never_switches_to_another_base_model(self, config, boundary):
        model_boundary_ctx.set(
            parse_model_boundary(
                {**boundary, "levels": [{**ACME, "providers": ["OpenAI", "Bedrock"]}]}
            )
        )

        with pytest.raises(ModelBoundaryRefusal) as error:
            route_named_model(config.get_model("gpt_5_6_sol"), "duo_chat")

        assert _fields(error.value) == (
            "boundary.provider",
            "acme",
            7,
        )

    def test_a_variant_the_feature_cannot_serve_is_never_the_target(
        self, config, boundary
    ):
        model_boundary_ctx.set(
            parse_model_boundary(
                {**boundary, "levels": [{**ACME, "providers": ["Anthropic", VERTEX]}]}
            )
        )

        # The Bedrock variant is left, but review_merge_request_dap can't serve it.
        with pytest.raises(ModelBoundaryRefusal) as error:
            route_named_model(config.get_model(SONNET), "review_merge_request_dap")

        assert _fields(error.value) == (
            "boundary.provider",
            "acme",
            7,
        )
        assert model_boundary_reroute_ctx.get() is None

    def test_without_a_feature_any_catalog_variant_can_be_the_target(
        self, config, boundary
    ):
        model_boundary_ctx.set(
            parse_model_boundary(
                {**boundary, "levels": [{**ACME, "providers": ["Anthropic", VERTEX]}]}
            )
        )

        assert (
            route_named_model(config.get_model(SONNET), None).gitlab_identifier
            == SONNET_BEDROCK
        )

    def test_a_block_that_is_not_the_provider_is_never_rerouted(self, config, boundary):
        model_boundary_ctx.set(
            parse_model_boundary(
                {
                    **boundary,
                    "levels": [
                        {**ACME, "providers": ["Anthropic"], "countries": ["US"]}
                    ],
                }
            )
        )

        with pytest.raises(ModelBoundaryRefusal) as error:
            route_named_model(config.get_model(SONNET), "code_completions")

        assert error.value.rule == "boundary.provenance"

    def test_a_model_with_no_base_model_has_no_variant_to_switch_to(
        self, config, boundary
    ):
        definition = config.get_model(SONNET).model_copy(update={"base_model": None})

        with pytest.raises(ModelBoundaryRefusal) as error:
            route_named_model(definition, None)

        assert _fields(error.value) == (
            "boundary.provider",
            "acme",
            7,
        )
        assert model_boundary_reroute_ctx.get() is None


class TestCheckProxyModel:
    def test_no_boundary_changes_nothing(self, config):
        model_boundary_ctx.set(None)

        check_proxy_model(config.get_model(SONNET), SONNET)
        check_proxy_model(None, "no_such_model")

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
    )
    def test_a_provider_block_says_the_route_cannot_use_another_provider(
        self, config, boundary
    ):
        with pytest.raises(ModelBoundaryRefusal) as error:
            check_proxy_model(config.get_model(SONNET), SONNET)

        assert _fields(error.value) == (
            "boundary.provider",
            "acme",
            7,
        )
        assert "can't use another provider" in error.value.message

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "models": ["claude_opus_5"]})], indirect=True
    )
    def test_a_name_outside_the_catalog_gets_the_cannot_check_refusal(
        self, config, boundary
    ):
        with pytest.raises(ModelBoundaryRefusal) as error:
            check_proxy_model(None, "no-such-model")

        assert error.value.rule == "boundary.model"
        assert "GitLab can't check no-such-model on this route" in error.value.message

    @pytest.mark.parametrize(
        ("boundary", "rule"),
        [
            pytest.param(
                {"gitlab_hosted_models_allowed": False, "levels": [ACME]},
                "boundary.gitlab_hosted",
                id="hosting-off",
            ),
            pytest.param({"v": 2}, "boundary.malformed", id="malformed"),
        ],
        indirect=["boundary"],
    )
    def test_a_catalog_name_off_this_route_keeps_a_refusal_that_is_not_a_block(
        self, config, boundary, rule
    ):
        # A block would say GitLab can't check the name on this route.
        with pytest.raises(ModelBoundaryRefusal) as error:
            check_proxy_model(None, "codestral-2501")

        assert error.value.rule == rule
        assert "can't check" not in error.value.message


class TestDefaultPick:
    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Fireworks"]})], indirect=True
    )
    def test_drops_blocked_members_of_the_weighted_pool(self, config, boundary):
        with patch(
            "ai_gateway.model_selection.boundary.random.choices",
            side_effect=lambda ids, **_: ids,
        ) as pick:
            assert (
                config.get_model_for_feature("code_completions").gitlab_identifier
                == "codestral_2508_vertex"
            )

        assert pick.call_args.kwargs["weights"] == [25.0]

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "families": ["Codestral"]})], indirect=True
    )
    def test_a_blocked_family_leaves_the_load_balanced_pool(self, config, boundary):
        # The whole pool is Codestral, so the first allowed model of the feature's selectable list answers.
        assert (
            config.get_model_for_feature("code_completions").gitlab_identifier
            == "claude_sonnet_4_5_20250929_bedrock"
        )

    @pytest.mark.parametrize(
        "boundary",
        [_levels({**ACME, "families": ["Codestral"], "models": ["claude_sonnet_4_5"]})],
        indirect=True,
    )
    def test_picks_a_model_that_is_not_the_default(self, config, boundary):
        assert (
            config.get_model_for_feature("code_completions").gitlab_identifier == SONNET
        )

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "families": ["Codestral"]})], indirect=True
    )
    def test_a_model_outside_the_pool_passes_the_allowlist_claim(
        self, config, boundary
    ):
        model_boundary_ctx.set(parse_model_boundary(boundary, frozenset({SONNET})))

        assert (
            config.get_model_for_feature("code_completions").gitlab_identifier == SONNET
        )

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "families": ["Codestral"]})], indirect=True
    )
    def test_a_model_outside_the_pool_is_never_a_restricted_one(self, config, boundary):
        restricted = [
            ModelRestriction(
                identifier="claude_sonnet_4_5_20250929_bedrock",
                feature_settings=["some_flow"],
            )
        ]
        with patch.object(config, "get_model_restrictions", return_value=restricted):
            served = config.get_model_for_feature("code_completions")

        assert served.gitlab_identifier != "claude_sonnet_4_5_20250929_bedrock"

    @pytest.mark.parametrize(
        "boundary",
        [_levels(ACME, {**PAYMENTS, "families": ["Codestral", "Claude"]})],
        indirect=True,
    )
    def test_nothing_left_refuses_with_the_first_level(self, config, boundary):
        with pytest.raises(ModelBoundaryRefusal) as error:
            config.get_model_for_feature("code_completions")

        assert _fields(error.value) == (
            "boundary.empty",
            "acme",
            7,
        )
        assert error.value.requested_model == "__default__code_completions"

    @pytest.mark.parametrize(
        "boundary", [_levels({**INSTANCE, "families": ["Claude"]})], indirect=True
    )
    def test_names_the_instance_in_the_sentence(self, config, boundary):
        with pytest.raises(ModelBoundaryRefusal) as error:
            config.get_model_for_feature("duo_chat")

        assert error.value.rule == "boundary.empty"
        assert error.value.set_by == "instance"
        assert error.value.requested_model == "claude_sonnet_4_6_vertex"

    @pytest.mark.parametrize(
        "boundary",
        [{"gitlab_hosted_models_allowed": False, "levels": [INSTANCE]}],
        indirect=True,
    )
    def test_gitlab_hosted_off_refuses_before_the_pool(self, config, boundary):
        with pytest.raises(ModelBoundaryRefusal) as error:
            config.get_model_for_feature("code_completions")

        assert error.value.rule == "boundary.gitlab_hosted"


@pytest.mark.parametrize(
    "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
)
def test_allows_model_reports_the_named_variant_alone(config, boundary):
    assert not allows_model(config.get_model(SONNET))
    assert allows_model(config.get_model(SONNET_VERTEX))


class TestCountryNames:
    def test_names_spec_countries(self):
        assert DEVELOPER_COUNTRY_NAMES["CN"] == "China"
        assert DEVELOPER_COUNTRY_NAMES["US"] == "United States"

    def test_every_catalog_country_has_a_name(self):
        validate_model_selection_config()

    def test_a_country_with_no_name_fails_the_config_check(self, config):
        provenance = {
            **config.get_model_provenance(),
            SONNET: ModelProvenance(
                developer="Anthropic", developer_country="ZZ", family="Claude"
            ),
        }
        with patch.object(config, "get_model_provenance", return_value=provenance):
            with pytest.raises(ValueError, match="developer_country 'ZZ' with no name"):
                config.validate()


class TestRateLimitFallback:
    """The code completions fallback after a rate limit draws from the same pool, so it keeps out blocked members."""

    @staticmethod
    def _fallback(config):
        primary = resolve_provider_aware_metadata(
            config.get_model("codestral_2508_vertex"), {}, ""
        )
        user = StarletteUser(CloudConnectorUser(True, global_user_id="user-1"))
        return build_fallback_code_completions_metadata(
            primary,
            "https://fireworks.example.com",
            {},
            user,
            mock_model_responses=True,
        )

    def test_draws_another_pool_member(self, config):
        model_boundary_ctx.set(None)

        assert (
            self._fallback(config).llm_definition.gitlab_identifier
            == "codestral_2508_fireworks"
        )

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Fireworks"]})], indirect=True
    )
    def test_never_draws_a_blocked_member(self, config, boundary):
        assert self._fallback(config) is None
