from types import SimpleNamespace
from unittest.mock import patch

import pytest
from gitlab_cloud_connector import CloudConnectorUser
from structlog.testing import capture_logs

from ai_gateway.config import get_config
from ai_gateway.model_metadata import (
    AmazonQModelMetadata,
    ModelMetadata,
    build_fallback_code_completions_metadata,
    create_model_metadata,
    resolve_provider_aware_metadata,
)
from ai_gateway.model_selection import (
    ModelBoundaryRefusal,
    ModelSelectionConfig,
    ModelSelectionError,
    validate_model_selection_config,
)
from ai_gateway.model_selection import boundary as boundary_module
from ai_gateway.model_selection.boundary import (
    RULE_FAMILY,
    RULE_MODEL,
    BoundaryDefaultSwap,
    BoundaryReroute,
    allows_model,
    boundary_note,
    check_model,
    check_model_metadata,
    check_proxy_model,
    keep_reroute,
    pick_default_model,
    record_served_definition,
    record_served_model,
    record_uncatalogued_model,
    route_named_model,
    served_model_of,
    tag_model_refusal,
)
from ai_gateway.model_selection.model_selection_config import (
    DEVELOPER_COUNTRY_NAMES,
    ChatLiteLLMDefinition,
    ModelProvenance,
    ModelRestriction,
    UnitPrimitiveConfig,
)
from ai_gateway.model_selection.types import DevConfig
from lib.context import StarletteUser
from lib.context.model import (
    ModelBoundaryCheck,
    ServedModel,
    ServedModelRecord,
    model_boundary_check_ctx,
    model_boundary_ctx,
    model_boundary_default_swap_ctx,
    model_boundary_reroute_ctx,
    paid_credit_models_allowed_ctx,
    served_model_record_ctx,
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


@pytest.mark.parametrize(
    "boundary", [_levels({**ACME, "models": [SONNET]})], indirect=True
)
def test_a_models_block_leaves_an_entry_the_catalog_does_not_know_to_the_other_rules(
    config, boundary
):
    """A models block refuses an entry the catalog doesn't know only when the route marks it uncatalogued."""
    check_model(None, "not_in_the_catalog")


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

    def test_amazon_q_runs_no_check(self, config, boundary, check):
        check_model_metadata(
            AmazonQModelMetadata(
                llm_definition=config.get_model("amazon_q"),
                provider="amazon_q",
                name="amazon_q",
                role_arn="arn:aws:iam::123456789012:role/q",
            )
        )

        assert not check.ran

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

    def test_a_variant_only_team_members_can_pick_is_never_the_target(
        self, config, boundary
    ):
        model_boundary_ctx.set(
            parse_model_boundary(
                {**boundary, "levels": [{**ACME, "providers": ["Anthropic", VERTEX]}]}
            )
        )
        features = config.get_resolved_unit_primitive_config_map()
        # The shipped list is pinned, so the Bedrock variant is dev-only whatever the catalog ships for the feature.
        completions = features["code_completions"].model_copy(
            update={
                "selectable_models": [SONNET],
                "dev": DevConfig(selectable_models=[SONNET_BEDROCK]),
            }
        )

        # A dev model runs only for a team member who picks it, so the request is refused, not moved onto it.
        with patch.object(
            config,
            "get_resolved_unit_primitive_config_map",
            return_value={**features, "code_completions": completions},
        ):
            with pytest.raises(ModelBoundaryRefusal) as error:
                route_named_model(config.get_model(SONNET), "code_completions")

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


class TestKeepReroute:
    @staticmethod
    def _metadata(config, identifier=SONNET_VERTEX):
        return SimpleNamespace(llm_definition=config.get_model(identifier))

    @staticmethod
    def _reroute():
        model_boundary_reroute_ctx.set(
            BoundaryReroute(
                requested_model=SONNET,
                served_model=SONNET_VERTEX,
                set_by="acme",
                policy_version=7,
            )
        )

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
    )
    def test_a_boundary_refusal_from_the_check_is_raised_as_it_is(
        self, config, boundary
    ):
        self._reroute()
        refusal = ModelBoundaryRefusal("boundary.model", "acme", 7, SONNET, "no")

        def check(*_args, **_kwargs):
            raise refusal

        with pytest.raises(ModelBoundaryRefusal) as error:
            keep_reroute(check)(None, self._metadata(config))

        assert error.value is refusal
        assert model_boundary_reroute_ctx.get() is not None

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
    )
    def test_an_allowlist_error_is_refused_with_the_provider_block(
        self, config, boundary
    ):
        self._reroute()

        def check(*_args, **_kwargs):
            raise ModelSelectionError("not allowed for this feature")

        with pytest.raises(ModelBoundaryRefusal) as error:
            keep_reroute(check)(None, self._metadata(config))

        assert _fields(error.value) == (
            "boundary.provider",
            "acme",
            7,
        )
        assert "can't use another provider" in error.value.message
        assert "no other allowed provider" not in error.value.message
        assert isinstance(error.value.__cause__, ModelSelectionError)
        assert model_boundary_reroute_ctx.get() is None

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
    )
    def test_a_check_that_swaps_the_variant_is_refused_with_the_provider_block(
        self, config, boundary
    ):
        self._reroute()
        swapped = self._metadata(config, SONNET_BEDROCK)

        with pytest.raises(ModelBoundaryRefusal) as error:
            keep_reroute(lambda *_args, **_kwargs: swapped)(
                None, self._metadata(config)
            )

        assert error.value.rule == "boundary.provider"
        assert "can't use another provider" in error.value.message
        assert model_boundary_reroute_ctx.get() is None

    @pytest.mark.parametrize(
        "boundary", [_levels({**ACME, "providers": ["Anthropic"]})], indirect=True
    )
    def test_a_check_that_keeps_the_variant_returns_its_result(self, config, boundary):
        self._reroute()
        kept = self._metadata(config)

        assert keep_reroute(lambda *_args, **_kwargs: kept)(None, kept) is kept
        assert model_boundary_reroute_ctx.get() is not None

    # Another rule refuses with its own sentence; a boundary that no longer refuses the model stops the request.
    @pytest.mark.parametrize(
        ("boundary", "rule"),
        [
            pytest.param(
                _levels({**ACME, "families": ["Claude"]}),
                "boundary.family",
                id="another-rule",
            ),
            pytest.param(_levels(ACME), "boundary.malformed", id="no-longer-refused"),
        ],
        indirect=["boundary"],
    )
    def test_a_refusal_that_is_not_the_provider_block(self, config, boundary, rule):
        self._reroute()

        def check(*_args, **_kwargs):
            raise ModelSelectionError("not allowed for this feature")

        with pytest.raises(ModelBoundaryRefusal) as error:
            keep_reroute(check)(None, self._metadata(config))

        assert error.value.rule == rule
        assert "can't use another provider" not in error.value.message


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
        "boundary", [_levels({**ACME, "providers": [VERTEX]})], indirect=True
    )
    def test_a_default_the_boundary_does_not_refuse_records_no_swap(
        self, config, boundary
    ):
        # The first default has no weight, so the pool holds only the blocked Vertex model and the list answers.
        chosen = config.get_resolved_unit_primitive_config_map()["code_completions"]
        feature = UnitPrimitiveConfig.model_validate(
            {
                **chosen.model_dump(),
                "default_models": [
                    {"identifier": "codestral_2508_fireworks", "weight": 0},
                    {"identifier": "codestral_2508_vertex", "weight": 25},
                ],
            }
        )
        token = model_boundary_default_swap_ctx.set(None)

        served = pick_default_model(config, feature, model_boundary_ctx.get())

        assert served.gitlab_identifier == "claude_sonnet_4_5_20250929_bedrock"
        assert model_boundary_default_swap_ctx.get() is None
        model_boundary_default_swap_ctx.reset(token)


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


NOTE_ACME = {"set_by": "acme", "policy_version": 7}


NOTE_CHAT = "duo_agent_platform_agentic_chat"


NOTE_VARS = (
    model_boundary_ctx,
    model_boundary_reroute_ctx,
    model_boundary_default_swap_ctx,
    served_model_record_ctx,
)


def _note_boundary(*levels):
    model_boundary_ctx.set(
        parse_model_boundary(
            {
                "v": 1,
                "gitlab_hosted_models_allowed": True,
                "self_hosted_models_allowed": True,
                "levels": list(levels),
            }
        )
    )


def _note_feature(config, default, selectable):
    """A feature shaped like the Rails spec's catalog (``model_boundary_catalog_context.rb``)."""
    chat = config.get_resolved_unit_primitive_config_map()[NOTE_CHAT]
    return UnitPrimitiveConfig.model_validate(
        {
            **chat.model_dump(),
            "default_models": default,
            "selectable_models": selectable,
        }
    )


def _note_block(*models):
    return {**NOTE_ACME, "models": list(models)}


NOTE_SELECTABLE = [
    "claude_opus_5",
    "claude_opus_5_bedrock",
    "gpt_6_astra",
    "kimi_k3_fireworks",
]


# A variant that the catalog records nothing about: no provider, and a base model with no provenance entry.
NOTE_UNRECORDED_VARIANT = ChatLiteLLMDefinition(
    name="Claude Opus 5 - Mystery",
    gitlab_identifier="claude_opus_5_mystery",
    base_model="claude_opus_5",
    max_context_tokens=1000,
)


NOTE_UNRECORDED_MODEL = ChatLiteLLMDefinition(
    name="Mystery Model - Mystery",
    gitlab_identifier="mystery_model",
    base_model="mystery_model",
    max_context_tokens=1000,
)


class TestBoundaryNote:
    """The boundary's record of what ran: the default-swap record, the order of a blocked default's fallback, what the
    record holds for each kind of model, and the fail-closed rule for the models the boundary now picks itself."""

    @pytest.fixture(name="config")
    def config_fixture(self):
        return ModelSelectionConfig(default_models_override={})

    @pytest.fixture(autouse=True)
    def use_config(self, config):
        tokens = [var.set(None) for var in NOTE_VARS]
        with patch.object(ModelSelectionConfig, "instance", return_value=config):
            yield
        for var, token in zip(NOTE_VARS, tokens):
            var.reset(token)

    class TestDefaultOrderMatchesThePicker:
        """The same list and order as ``user_model_selection_set_aside_spec.rb`` in gitlab: the first allowed selectable
        model, in catalog order, answers when the GitLab default is blocked."""

        @pytest.mark.parametrize(
            ("default", "blocked", "expected"),
            [
                (["claude_opus_5"], ["claude_opus_5"], "gpt_6_astra"),
                (
                    ["claude_opus_5"],
                    ["claude_opus_5", "gpt_6_astra"],
                    "kimi_k3_fireworks",
                ),
                (["claude_opus_5"], ["gpt_6_astra"], "claude_opus_5"),
                pytest.param(
                    ["claude_opus_5", "gpt_6_astra"],
                    ["claude_opus_5", "gpt_6_astra"],
                    "kimi_k3_fireworks",
                    id="a-whole-pool",
                ),
            ],
        )
        def test_falls_back_in_list_order(self, config, default, blocked, expected):
            _note_boundary(_note_block(*blocked))
            feature = _note_feature(config, default, NOTE_SELECTABLE)

            assert (
                pick_default_model(
                    config, feature, model_boundary_ctx.get()
                ).gitlab_identifier
                == expected
            )

        def test_a_pool_drops_its_blocked_members_before_the_list(self, config):
            _note_boundary(_note_block("claude_opus_5"))
            feature = _note_feature(
                config, ["claude_opus_5", "gpt_6_astra"], NOTE_SELECTABLE
            )

            assert (
                pick_default_model(
                    config, feature, model_boundary_ctx.get()
                ).gitlab_identifier
                == "gpt_6_astra"
            )
            assert model_boundary_default_swap_ctx.get() is None

    class TestDefaultSwapRecord:
        def test_records_the_default_the_level_refuses_and_what_answers(self, config):
            _note_boundary(
                {"set_by": "instance", "policy_version": 3},
                _note_block("claude_opus_5"),
            )
            feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)

            with capture_logs() as logs:
                pick_default_model(config, feature, model_boundary_ctx.get())

            assert model_boundary_default_swap_ctx.get() == BoundaryDefaultSwap(
                feature_setting=NOTE_CHAT,
                default_model="claude_opus_5",
                served_model="gpt_6_astra",
                set_by="acme",
            )
            swapped = [
                log
                for log in logs
                if log.get("model_boundary_outcome") == "default_swapped"
            ]
            assert swapped == [
                {
                    "event": "Model boundary set the default model aside",
                    "log_level": "info",
                    "model_boundary_outcome": "default_swapped",
                    "model_boundary_rule": "boundary.model",
                    "model_boundary_set_by": "acme",
                    "model_boundary_policy_version": NOTE_ACME["policy_version"],
                    "model_boundary_requested_model": "claude_opus_5",
                    "model_boundary_served_model": "gpt_6_astra",
                    "model_boundary_feature_setting": NOTE_CHAT,
                }
            ]

        def test_an_allowed_default_records_nothing(self, config):
            _note_boundary(_note_block("gpt_6_astra"))
            feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)

            pick_default_model(config, feature, model_boundary_ctx.get())

            assert model_boundary_default_swap_ctx.get() is None

        def test_nothing_left_records_nothing(self, config):
            _note_boundary(
                _note_block(*{config.get_model(i).base_model for i in NOTE_SELECTABLE})
            )
            feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)

            with pytest.raises(ModelBoundaryRefusal):
                pick_default_model(config, feature, model_boundary_ctx.get())

            assert model_boundary_default_swap_ctx.get() is None

        def test_the_note_needs_the_record_to_match_what_ran(self, config):
            _note_boundary(_note_block("claude_opus_5"))
            model_boundary_default_swap_ctx.set(
                BoundaryDefaultSwap(NOTE_CHAT, "claude_opus_5", "gpt_6_astra", "acme")
            )

            note = boundary_note(NOTE_CHAT, config.get_model("gpt_6_astra"))
            for name in ("GPT-6 Astra", "acme", "Claude Opus 5"):
                assert name in note
            assert (
                boundary_note(NOTE_CHAT, config.get_model("kimi_k3_fireworks")) is None
            )
            assert boundary_note("duo_chat", config.get_model("gpt_6_astra")) is None

    class TestFailClosedOnWhatTheBoundaryPicks:
        """Carry-in 3: neither a re-route target nor a blocked default's fallback is a model the catalog can't place,
        while a block of that kind is in force."""

        @pytest.fixture(autouse=True)
        def with_unrecorded(self, config):
            definitions = {
                **config.get_resolved_llm_definitions(),
                NOTE_UNRECORDED_VARIANT.gitlab_identifier: NOTE_UNRECORDED_VARIANT,
                NOTE_UNRECORDED_MODEL.gitlab_identifier: NOTE_UNRECORDED_MODEL,
            }
            with patch.object(
                config, "get_resolved_llm_definitions", return_value=definitions
            ):
                yield

        def test_a_reroute_never_takes_a_variant_with_no_provider(self, config):
            _note_boundary({**NOTE_ACME, "providers": ["Anthropic"]})
            chat = config.get_resolved_unit_primitive_config_map()[NOTE_CHAT]
            feature = chat.model_copy(
                update={
                    "selectable_models": [
                        "claude_opus_5_mystery",
                        *chat.selectable_models,
                    ]
                }
            )
            with patch.object(
                config,
                "get_resolved_unit_primitive_config_map",
                return_value={
                    **config.get_resolved_unit_primitive_config_map(),
                    NOTE_CHAT: feature,
                },
            ):
                served = route_named_model(config.get_model("claude_opus_5"), NOTE_CHAT)

            assert served.gitlab_identifier != "claude_opus_5_mystery"
            assert served.provider is not None

        @pytest.mark.parametrize(
            "block",
            [
                pytest.param({"families": ["GPT"]}, id="family"),
                pytest.param({"countries": ["CN"]}, id="country"),
                pytest.param({"providers": ["Fireworks"]}, id="provider"),
            ],
        )
        def test_a_fallback_never_takes_a_model_the_catalog_cannot_place(
            self, config, block
        ):
            _note_boundary({**NOTE_ACME, "models": ["claude_opus_5"], **block})
            feature = _note_feature(
                config,
                ["claude_opus_5"],
                [
                    "claude_opus_5",
                    "claude_opus_5_mystery",
                    "mystery_model",
                    "claude_haiku_5_5",
                ],
            )

            served = pick_default_model(config, feature, model_boundary_ctx.get())

            assert served.gitlab_identifier == "claude_haiku_5_5"

    class TestFallbackSkipsModelsThatNeedPaidCredits:
        """The same list ``boundary_reroute_candidates`` gives ``PickerScope#default_target`` in gitlab: without models
        that need paid credits the namespace lacks."""

        @pytest.fixture(name="paid")
        def paid_fixture(self):
            return ["gpt_6_astra"]

        @pytest.fixture(autouse=True)
        def paid_models(self, config, paid):
            definitions = config.get_llm_definitions()
            gated = {
                identifier: definitions[identifier].model_copy(
                    update={"requires_paid_credits": True}
                )
                for identifier in paid
            }
            with patch.object(
                config,
                "get_llm_definitions",
                return_value={**definitions, **gated},
            ):
                yield

        @pytest.fixture(autouse=True)
        def gate(self, monkeypatch, claim, mode):
            monkeypatch.setattr(
                get_config().model_selection, "paid_credit_models_gate_mode", mode
            )
            token = paid_credit_models_allowed_ctx.set(claim)
            yield
            paid_credit_models_allowed_ctx.reset(token)

        @pytest.mark.parametrize(
            ("claim", "mode", "expected"),
            [
                pytest.param(False, "enforce", "kimi_k3_fireworks", id="no-credits"),
                pytest.param(True, "enforce", "gpt_6_astra", id="credits"),
                pytest.param(None, "enforce", "gpt_6_astra", id="no-claim"),
                pytest.param(True, "log", "gpt_6_astra", id="log-credits"),
                pytest.param(False, "log", "kimi_k3_fireworks", id="log-no-credits"),
                pytest.param(False, "off", "gpt_6_astra", id="gate-off"),
            ],
        )
        def test_picks_the_first_entitled_model(self, config, expected):
            _note_boundary(_note_block("claude_opus_5"))
            feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)

            served = pick_default_model(config, feature, model_boundary_ctx.get())

            assert served.gitlab_identifier == expected
            assert model_boundary_default_swap_ctx.get() == BoundaryDefaultSwap(
                NOTE_CHAT, "claude_opus_5", expected, "acme"
            )

        @pytest.mark.parametrize(
            ("claim", "mode", "paid"),
            [(False, "enforce", ["gpt_6_astra", "kimi_k3_fireworks"])],
        )
        def test_nothing_entitled_left_refuses(self, config):
            _note_boundary(_note_block("claude_opus_5"))
            feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)

            with pytest.raises(ModelBoundaryRefusal) as error:
                pick_default_model(config, feature, model_boundary_ctx.get())

            assert _fields(error.value) == (
                "boundary.empty",
                "acme",
                7,
            )

        @pytest.mark.parametrize(("claim", "mode", "paid"), [(False, "enforce", [])])
        def test_reads_paid_models_from_the_config_it_is_given(self):
            # ModelSelectionConfig.instance() is the config fixture, where kimi_k3_fireworks needs no paid credits.
            other = ModelSelectionConfig(default_models_override={})
            definitions = other.get_llm_definitions()
            paid = definitions["kimi_k3_fireworks"].model_copy(
                update={"requires_paid_credits": True}
            )
            _note_boundary(_note_block("claude_opus_5"))
            feature = _note_feature(
                other,
                ["claude_opus_5"],
                ["claude_opus_5", "kimi_k3_fireworks", "claude_haiku_5_5"],
            )

            with patch.object(
                other,
                "get_llm_definitions",
                return_value={**definitions, "kimi_k3_fireworks": paid},
            ):
                served = pick_default_model(other, feature, model_boundary_ctx.get())

            assert served.gitlab_identifier == "claude_haiku_5_5"

        @pytest.mark.parametrize(
            ("claim", "mode", "paid"), [(False, "enforce", ["claude_opus_5"])]
        )
        def test_no_boundary_changes_nothing(self, config):
            feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)
            features = {
                **config.get_resolved_unit_primitive_config_map(),
                NOTE_CHAT: feature,
            }
            with patch.object(
                config, "get_resolved_unit_primitive_config_map", return_value=features
            ):
                served = config.get_model_for_feature(NOTE_CHAT)

            assert served.gitlab_identifier == "claude_opus_5"

    class TestServedModelOf:
        def test_a_gitlab_model_is_its_catalog_identifier_and_provider(self, config):
            metadata = create_model_metadata(
                {"provider": "gitlab", "identifier": "claude_sonnet_5_5_vertex"}
            )

            assert served_model_of(metadata) == ServedModel(
                "claude_sonnet_5_5_vertex", "Gemini Enterprise Agent Platform"
            )

        def test_amazon_q_is_outside_the_boundary(self, config):
            metadata = AmazonQModelMetadata(
                llm_definition=config.get_model("amazon_q"),
                provider="amazon_q",
                name="amazon_q",
                role_arn="arn:aws:iam::123456789012:role/q",
            )

            assert served_model_of(metadata) is None

        @pytest.mark.parametrize(
            ("identifier", "expected"),
            [
                pytest.param(
                    "custom_openai/mistral", "custom_openai/mistral", id="sent"
                ),
                pytest.param(None, "mistral", id="family"),
                pytest.param("bad\nvalue", "mistral", id="not-a-header-value"),
            ],
        )
        def test_a_self_hosted_model_is_what_rails_sent_on_self_hosted(
            self, config, identifier, expected, monkeypatch
        ):
            monkeypatch.setattr(get_config().custom_models, "enabled", True)
            metadata = ModelMetadata(
                llm_definition=config.get_model("mistral"),
                name="mistral",
                provider="openai",
                identifier=identifier,
                is_custom_model=True,
            )

            assert served_model_of(metadata) == ServedModel(expected, "self-hosted")

        def test_a_gateway_without_custom_models_says_nothing_for_the_label(
            self, config, monkeypatch
        ):
            # There the request runs on GitLab's keys, so "self-hosted" would be wrong.
            monkeypatch.setattr(get_config().custom_models, "enabled", False)
            metadata = ModelMetadata(
                llm_definition=config.get_model("mistral"),
                name="mistral",
                provider="openai",
                identifier="custom_openai/mistral",
                is_custom_model=True,
            )

            assert served_model_of(metadata) is None

    class TestRecord:
        def test_records_only_beside_a_boundary(self, config):
            record = ServedModelRecord()
            served_model_record_ctx.set(record)
            metadata = create_model_metadata(
                {"provider": "gitlab", "identifier": "claude_haiku_5_5"}
            )

            record_served_model(metadata)
            assert record.served is None

            _note_boundary(NOTE_ACME)
            record_served_model(metadata)
            assert record.served == ServedModel("claude_haiku_5_5", "Anthropic")

        def test_a_record_that_cannot_be_built_is_left_empty(self, config):
            record = ServedModelRecord(served=ServedModel("x", "y"))
            served_model_record_ctx.set(record)
            _note_boundary(NOTE_ACME)

            with patch(
                "ai_gateway.model_selection.boundary.served_model_of",
                side_effect=RuntimeError("boom"),
            ):
                record_served_model(object())

            assert record.served is None

        def test_records_an_uncatalogued_model_by_the_servers_own_names(self, config):
            record = ServedModelRecord()
            served_model_record_ctx.set(record)
            _note_boundary(NOTE_ACME)

            record_uncatalogued_model("codestral-2501", "Fireworks")

            assert record.served == ServedModel("codestral-2501", "Fireworks")

        @pytest.mark.parametrize(
            "record_it",
            [
                pytest.param(
                    lambda: record_served_definition(None), id="definition-is-none"
                ),
                pytest.param(
                    lambda: record_uncatalogued_model(None, "Fireworks"), id="no-name"
                ),
                pytest.param(
                    lambda: record_uncatalogued_model("codestral-2501", None),
                    id="no-provider",
                ),
                pytest.param(
                    lambda: record_uncatalogued_model("bad\nname", "Fireworks"),
                    id="name-is-not-a-header-value",
                ),
                pytest.param(
                    lambda: record_uncatalogued_model(
                        "custom_openai/mistral\n", "Fireworks"
                    ),
                    id="name-ends-in-a-newline",
                ),
                pytest.param(
                    lambda: record_uncatalogued_model("codestral-2501", "x" * 129),
                    id="provider-is-too-long",
                ),
            ],
        )
        def test_nothing_usable_leaves_the_record_empty(self, config, record_it):
            record = ServedModelRecord(served=ServedModel("x", "y"))
            served_model_record_ctx.set(record)
            _note_boundary(NOTE_ACME)

            record_it()

            assert record.served is None

    class TestRerouteNote:
        def test_names_what_ran_only_when_the_reroute_is_what_ran(self, config):
            _note_boundary({**NOTE_ACME, "providers": ["Bedrock"]})
            model_boundary_reroute_ctx.set(
                BoundaryReroute(
                    requested_model="claude_haiku_4_5_20251001_bedrock",
                    served_model="claude_haiku_4_5_20251001",
                    set_by="acme",
                    policy_version=7,
                )
            )

            note = boundary_note(
                NOTE_CHAT, config.get_model("claude_haiku_4_5_20251001")
            )
            for name in ("Claude Haiku 4.5", "Anthropic", "acme", "Bedrock"):
                assert name in note
            # Something replaced the re-routed variant, so the record says nothing about what ran.
            assert (
                boundary_note(NOTE_CHAT, config.get_model("claude_sonnet_5_5")) is None
            )

        @pytest.mark.parametrize(
            ("requested", "ran"),
            [
                pytest.param(
                    "no_such_model", "claude_haiku_4_5_20251001", id="requested-unknown"
                ),
                pytest.param(
                    "claude_haiku_4_5_20251001_bedrock",
                    NOTE_UNRECORDED_VARIANT.gitlab_identifier,
                    id="ran-has-no-provider",
                ),
                pytest.param(
                    NOTE_UNRECORDED_VARIANT.gitlab_identifier,
                    "claude_haiku_4_5_20251001",
                    id="requested-has-no-provider",
                ),
            ],
        )
        def test_says_nothing_when_the_catalog_cannot_name_both_providers(
            self, config, requested, ran
        ):
            definitions = {
                **config.get_resolved_llm_definitions(),
                NOTE_UNRECORDED_VARIANT.gitlab_identifier: NOTE_UNRECORDED_VARIANT,
            }
            _note_boundary({**NOTE_ACME, "providers": ["Bedrock"]})
            model_boundary_reroute_ctx.set(
                BoundaryReroute(
                    requested_model=requested,
                    served_model=ran,
                    set_by="acme",
                    policy_version=7,
                )
            )

            with patch.object(
                config, "get_resolved_llm_definitions", return_value=definitions
            ):
                assert boundary_note(NOTE_CHAT, definitions[ran]) is None

    class TestRailsRerouteNote:
        """Case 1 for a model Rails re-routed: the request names the variant that runs and sends the choice it set aside."""

        @staticmethod
        def _note(config, ran, set_aside, extra_definitions=()):
            definitions = {
                **config.get_resolved_llm_definitions(),
                **{d.gitlab_identifier: d for d in extra_definitions},
            }
            with patch.object(
                config, "get_resolved_llm_definitions", return_value=definitions
            ):
                return boundary_note(NOTE_CHAT, definitions[ran], set_aside, named=True)

        def test_names_the_variant_that_ran_and_the_blocked_provider(self, config):
            _note_boundary({**NOTE_ACME, "providers": ["Bedrock"]})

            note = self._note(config, "claude_opus_5", "claude_opus_5_bedrock")
            for name in ("Claude Opus 5", "Anthropic", "acme", "Bedrock"):
                assert name in note

        @pytest.mark.parametrize(
            ("ran", "set_aside"),
            [
                pytest.param(
                    "claude_opus_5",
                    NOTE_UNRECORDED_VARIANT.gitlab_identifier,
                    id="set-aside-has-no-provider",
                ),
                pytest.param(
                    NOTE_UNRECORDED_VARIANT.gitlab_identifier,
                    "claude_opus_5_bedrock",
                    id="ran-has-no-provider",
                ),
            ],
        )
        def test_says_nothing_when_a_provider_is_not_recorded(
            self, config, ran, set_aside
        ):
            _note_boundary({**NOTE_ACME, "providers": ["Bedrock"]})

            assert (
                self._note(
                    config, ran, set_aside, extra_definitions=[NOTE_UNRECORDED_VARIANT]
                )
                is None
            )

        def test_says_nothing_when_the_boundary_blocks_what_ran_too(self, config):
            _note_boundary({**NOTE_ACME, "providers": ["Bedrock", "Anthropic"]})

            assert self._note(config, "claude_opus_5", "claude_opus_5_bedrock") is None

        # Provenance is keyed by base model, so with real rules a non-provider block on the choice also blocks what
        # ran. The refusal is faked for the choice alone to reach the rule check: only a provider block is a re-route.
        @pytest.mark.parametrize(
            ("rule", "noted"),
            [
                pytest.param("boundary.provider", True, id="provider"),
                pytest.param("boundary.family", False, id="family"),
                pytest.param("boundary.model", False, id="model"),
                pytest.param("boundary.provenance", False, id="provenance"),
            ],
        )
        def test_only_a_provider_refusal_of_the_choice_is_noted(
            self, config, rule, noted
        ):
            _note_boundary(NOTE_ACME)
            real_refusal_for = boundary_module._refusal_for

            def refusal_for(boundary, definition, requested, *args, **kwargs):
                if requested == "claude_opus_5_bedrock":
                    return ModelBoundaryRefusal(
                        rule, "acme", 7, requested, "acme doesn't allow it."
                    )
                return real_refusal_for(
                    boundary, definition, requested, *args, **kwargs
                )

            with patch.object(boundary_module, "_refusal_for", side_effect=refusal_for):
                note = self._note(config, "claude_opus_5", "claude_opus_5_bedrock")

            assert (note is not None) == noted

    class TestSetAsideNote:
        """The model the administrator chose is blocked, and the GitLab default ran."""

        def test_names_the_default_that_ran_and_the_blocked_choice(self, config):
            _note_boundary(_note_block("claude_haiku_5_5"))

            note = boundary_note(
                NOTE_CHAT,
                config.get_model("claude_sonnet_5_5_vertex"),
                "claude_haiku_5_5",
            )
            for name in (
                "Claude Sonnet 5.5",
                "acme",
                "Claude Haiku 5.5",
                "Agentic Chat",
            ):
                assert name in note

        def test_says_nothing_when_what_ran_is_not_a_default_of_the_feature(
            self, config
        ):
            _note_boundary(_note_block("claude_haiku_5_5"))

            assert (
                boundary_note(
                    NOTE_CHAT, config.get_model("claude_opus_5"), "claude_haiku_5_5"
                )
                is None
            )


SELF_HOSTED_RESERVED = "self-hosted"


SELF_HOSTED_DEFAULT = "claude_sonnet_5_5_vertex"


def _self_hosted_boundary(self_hosted_allowed=False, *levels):
    model_boundary_ctx.set(
        parse_model_boundary(
            {
                "v": 1,
                "gitlab_hosted_models_allowed": True,
                "self_hosted_models_allowed": self_hosted_allowed,
                "levels": list(levels) or [{"set_by": "instance", "policy_version": 1}],
            }
        )
    )


class TestBoundaryNoteSelfHosted:
    """The fourth Agentic Chat note: Where models run set the feature's self-hosted model aside, and the GitLab
    default answered.

    Rails sends a reserved value in the set-aside header. It decides nothing: the note shows only when this boundary
    confirms self-hosted models are off, the request names no model, the GitLab default ran, and the feature is Agentic
    Chat.
    """

    @pytest.fixture(name="config")
    def config_fixture(self):
        return ModelSelectionConfig(default_models_override={})

    @pytest.fixture(autouse=True)
    def use_config(self, config):
        tokens = [var.set(None) for var in NOTE_VARS]
        with patch.object(ModelSelectionConfig, "instance", return_value=config):
            yield
        for var, token in zip(NOTE_VARS, tokens):
            var.reset(token)

    # Either member of the default pool counts.
    @pytest.mark.parametrize("ran", [SELF_HOSTED_DEFAULT, "claude_sonnet_5_5"])
    def test_the_sentence(self, config, ran):
        _self_hosted_boundary()

        note = boundary_note(NOTE_CHAT, config.get_model(ran), SELF_HOSTED_RESERVED)

        assert "Claude Sonnet 5.5" in note
        assert "Self-hosted" in note

    class TestNoNote:
        @pytest.mark.parametrize(
            ("self_hosted_allowed", "ran", "named"),
            [
                pytest.param(
                    True, SELF_HOSTED_DEFAULT, False, id="the-claim-allows-self-hosted"
                ),
                pytest.param(
                    False, SELF_HOSTED_DEFAULT, True, id="the-request-names-a-model"
                ),
                pytest.param(
                    False, "claude_haiku_5_5", False, id="what-ran-is-not-a-default"
                ),
            ],
        )
        def test_the_case_does_not_apply(self, config, self_hosted_allowed, ran, named):
            _self_hosted_boundary(self_hosted_allowed=self_hosted_allowed)

            assert (
                boundary_note(
                    NOTE_CHAT, config.get_model(ran), SELF_HOSTED_RESERVED, named=named
                )
                is None
            )

        @pytest.mark.parametrize("feature", ["duo_agent_platform", "duo_chat", None])
        def test_the_feature_is_not_agentic_chat(self, config, feature):
            _self_hosted_boundary()

            assert (
                boundary_note(
                    feature, config.get_model(SELF_HOSTED_DEFAULT), SELF_HOSTED_RESERVED
                )
                is None
            )

        def test_a_malformed_boundary(self, config):
            model_boundary_ctx.set(parse_model_boundary({"v": 1, "levels": "nonsense"}))

            assert model_boundary_ctx.get().malformed
            assert (
                boundary_note(
                    NOTE_CHAT,
                    config.get_model(SELF_HOSTED_DEFAULT),
                    SELF_HOSTED_RESERVED,
                )
                is None
            )

        def test_no_boundary(self, config):
            assert (
                boundary_note(
                    NOTE_CHAT,
                    config.get_model(SELF_HOSTED_DEFAULT),
                    SELF_HOSTED_RESERVED,
                )
                is None
            )

        @pytest.mark.parametrize(
            "value", [None, "", "Self-Hosted", "self_hosted", "self-hosted "]
        )
        def test_any_other_value(self, config, value):
            _self_hosted_boundary()

            assert (
                boundary_note(NOTE_CHAT, config.get_model(SELF_HOSTED_DEFAULT), value)
                is None
            )

    def test_the_gitlab_default_blocked_wins(self, config):
        _self_hosted_boundary(
            False,
            {"set_by": "acme", "policy_version": 1, "models": ["claude_sonnet_5_5"]},
        )
        model_boundary_default_swap_ctx.set(
            BoundaryDefaultSwap(
                NOTE_CHAT, SELF_HOSTED_DEFAULT, "claude_haiku_5_5", "acme"
            )
        )

        note = boundary_note(
            NOTE_CHAT, config.get_model("claude_haiku_5_5"), SELF_HOSTED_RESERVED
        )

        for name in ("Claude Haiku 5.5", "acme", "Claude Sonnet 5.5"):
            assert name in note

    def test_a_reroute_wins(self, config):
        _self_hosted_boundary(
            False,
            {
                "set_by": "acme",
                "policy_version": 1,
                "providers": ["Gemini Enterprise Agent Platform"],
            },
        )
        model_boundary_reroute_ctx.set(
            BoundaryReroute(SELF_HOSTED_DEFAULT, "claude_sonnet_5_5", "acme", 1)
        )

        note = boundary_note(
            NOTE_CHAT,
            config.get_model("claude_sonnet_5_5"),
            SELF_HOSTED_RESERVED,
        )

        for name in ("Claude Sonnet 5.5", "Anthropic", "acme", VERTEX):
            assert name in note

    class TestTheReservedValueIsNoModel:
        """The note never reads the reserved value as a model because no catalog ref can equal it.

        The two note examples hold whatever the catalog holds, so they don't guard a collision. The guards are
        ``test_no_catalog_ref_equals_it`` below, over the shipped catalog, and
        ``test_a_release_named_the_reserved_set_aside_value_is_rejected`` in test_model_selection_config.py, for a
        release injected at runtime.
        """

        def test_no_rails_reroute_note_on_a_named_request(self, config):
            _self_hosted_boundary(
                False,
                {
                    "set_by": "acme",
                    "policy_version": 1,
                    "providers": ["Gemini Enterprise Agent Platform"],
                },
            )

            assert (
                boundary_note(
                    NOTE_CHAT,
                    config.get_model("claude_sonnet_5_5"),
                    SELF_HOSTED_RESERVED,
                    named=True,
                )
                is None
            )

        def test_no_configured_model_note_when_a_level_blocks_models(self, config):
            _self_hosted_boundary(
                True,
                {"set_by": "acme", "policy_version": 1, "models": ["claude_haiku_5_5"]},
            )

            assert (
                boundary_note(
                    NOTE_CHAT,
                    config.get_model(SELF_HOSTED_DEFAULT),
                    SELF_HOSTED_RESERVED,
                )
                is None
            )

        def test_no_catalog_ref_equals_it(self):
            catalog = ModelSelectionConfig(default_models_override={})
            definitions = {
                **catalog.get_llm_definitions(),
                **catalog.get_resolved_llm_definitions(),
            }
            refs = set(definitions) | {
                d.gitlab_identifier for d in definitions.values()
            }

            assert len(refs) > 1
            assert SELF_HOSTED_RESERVED not in refs
            with pytest.raises(ValueError):
                catalog.get_model(SELF_HOSTED_RESERVED)


ORDER_CHAT = "duo_agent_platform_agentic_chat"


ORDER_SELECTABLE = [
    "claude_opus_5_bedrock",
    "claude_opus_5_vertex",
    "claude_opus_5",
    "gpt_6_astra",
]


def _order_block_providers(*providers):
    model_boundary_ctx.set(
        parse_model_boundary(
            {
                "v": 1,
                "gitlab_hosted_models_allowed": True,
                "self_hosted_models_allowed": True,
                "levels": [
                    {
                        "set_by": "instance",
                        "policy_version": 1,
                        "providers": list(providers),
                    }
                ],
            }
        )
    )


class TestBoundaryRerouteOrder:
    """The provider re-route takes the same variant as Rails on the same list.

    Rails re-routes an administrator's model whose providers the boundary blocks to the first other variant of the same
    base model in the feature's selectable list, in catalog order (gitlab
    ``ee/spec/lib/ai/model_selection/user_model_selection_reroute_spec.rb``, "the same target as the AI Gateway"). The
    list and the blocks here are that spec's.
    """

    @pytest.fixture(name="config", autouse=True)
    def config_fixture(self):
        config = ModelSelectionConfig(default_models_override={})
        chat = config.get_resolved_unit_primitive_config_map()[ORDER_CHAT]
        feature = UnitPrimitiveConfig.model_validate(
            {
                **chat.model_dump(),
                "default_models": ["claude_opus_5"],
                "selectable_models": ORDER_SELECTABLE,
            }
        )
        tokens = [
            var.set(None) for var in (model_boundary_ctx, model_boundary_reroute_ctx)
        ]
        with (
            patch.object(ModelSelectionConfig, "instance", return_value=config),
            patch.object(
                config,
                "get_resolved_unit_primitive_config_map",
                return_value={
                    **config.get_resolved_unit_primitive_config_map(),
                    ORDER_CHAT: feature,
                },
            ),
        ):
            yield config
        for var, token in zip((model_boundary_ctx, model_boundary_reroute_ctx), tokens):
            var.reset(token)

    @pytest.mark.parametrize(
        ("blocked", "expected"),
        [
            (["Bedrock"], "claude_opus_5_vertex"),
            (["Bedrock", "Gemini Enterprise Agent Platform"], "claude_opus_5"),
        ],
    )
    def test_the_first_allowed_variant_in_list_order(self, config, blocked, expected):
        _order_block_providers(*blocked)

        served = route_named_model(
            config.get_model("claude_opus_5_bedrock"), ORDER_CHAT
        )

        assert served.gitlab_identifier == expected

    def test_no_variant_left_refuses(self, config):
        _order_block_providers(
            "Bedrock", "Gemini Enterprise Agent Platform", "Anthropic"
        )

        with pytest.raises(ModelBoundaryRefusal):
            route_named_model(config.get_model("claude_opus_5_bedrock"), ORDER_CHAT)


LEVEL = "acme/platform"
MODEL = "Kimi K3"
PROVIDER = "Bedrock"
COUNTRY = "China"
FEATURE = "Agentic Chat"

KIMI_BEDROCK = ChatLiteLLMDefinition(
    name="Kimi K3 - Bedrock",
    gitlab_identifier="kimi_k3_bedrock",
    base_model="kimi_k3",
    provider=PROVIDER,
    max_context_tokens=1000,
)


def _claim(allowed=(True, True), **blocks):
    return {
        "v": 1,
        "gitlab_hosted_models_allowed": allowed[0],
        "self_hosted_models_allowed": allowed[1],
        "levels": [{"set_by": LEVEL, "policy_version": 4, **blocks}],
    }


def _refused(claim, definition, requested=MODEL, **kwargs):
    model_boundary_ctx.set(parse_model_boundary(claim))
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_model(definition, requested, **kwargs)
    return error.value


def _every_rule(blocks, definition=KIMI_BEDROCK, **kwargs):
    return lambda config: _refused(_claim(**blocks), definition, **kwargs).message


def _tag_model(claim):
    def render(config):
        refusal = _refused(claim, KIMI_BEDROCK)
        return tag_model_refusal(refusal, KIMI_BEDROCK, NOTE_CHAT).message

    return render


def _empty(config):
    blocked = {config.get_model(i).base_model for i in NOTE_SELECTABLE}
    feature = _note_feature(config, ["claude_opus_5"], NOTE_SELECTABLE)
    model_boundary_ctx.set(parse_model_boundary(_claim(models=sorted(blocked))))
    with pytest.raises(ModelBoundaryRefusal) as error:
        pick_default_model(config, feature, model_boundary_ctx.get())
    return error.value.message


def _cannot_reroute(config):
    model_boundary_ctx.set(parse_model_boundary(_claim(providers=[PROVIDER])))
    with pytest.raises(ModelBoundaryRefusal) as error:
        check_proxy_model(KIMI_BEDROCK, MODEL)
    return error.value.message


def _default_swap_note(config):
    model_boundary_ctx.set(parse_model_boundary(_claim()))
    model_boundary_default_swap_ctx.set(
        BoundaryDefaultSwap(NOTE_CHAT, "claude_opus_5", "gpt_6_astra", LEVEL)
    )
    return boundary_note(NOTE_CHAT, config.get_model("gpt_6_astra"))


def _reroute_note(config):
    model_boundary_ctx.set(parse_model_boundary(_claim()))
    model_boundary_reroute_ctx.set(
        BoundaryReroute(
            "claude_haiku_4_5_20251001_bedrock",
            "claude_haiku_4_5_20251001",
            LEVEL,
            4,
        )
    )
    return boundary_note(NOTE_CHAT, config.get_model("claude_haiku_4_5_20251001"))


def _set_aside_note(config):
    model_boundary_ctx.set(parse_model_boundary(_claim(models=["claude_haiku_5_5"])))
    return boundary_note(
        NOTE_CHAT, config.get_model("claude_sonnet_5_5_vertex"), "claude_haiku_5_5"
    )


def _self_hosted_note(config):
    model_boundary_ctx.set(parse_model_boundary(_claim(allowed=(True, False))))
    return boundary_note(
        NOTE_CHAT, config.get_model("claude_sonnet_5_5_vertex"), SELF_HOSTED_RESERVED
    )


MESSAGES = [
    pytest.param(_every_rule({"families": ["Kimi"]}), [LEVEL, "Kimi"], id="family"),
    pytest.param(
        _every_rule({"families": ["Kimi"]}, None),
        [LEVEL, MODEL],
        id="family-unknown",
    ),
    pytest.param(
        _every_rule({"models": ["kimi_k3"], "reasons": {"kimi_k3": "cost"}}),
        [LEVEL, MODEL],
        id="model-cost",
    ),
    pytest.param(
        _every_rule({"models": ["kimi_k3"], "reasons": {"kimi_k3": "no_zdr"}}),
        [LEVEL, MODEL],
        id="model-no-zdr",
    ),
    pytest.param(
        _every_rule({"models": ["kimi_k3"]}), [LEVEL, MODEL], id="model-other"
    ),
    pytest.param(
        _every_rule({"models": ["kimi_k3"]}, None, uncatalogued=True),
        [LEVEL, MODEL],
        id="model-uncatalogued",
    ),
    pytest.param(
        _every_rule({"countries": ["CN"]}),
        [LEVEL, MODEL, COUNTRY],
        id="provenance",
    ),
    pytest.param(
        _every_rule({"countries": ["CN"]}, None),
        [LEVEL, MODEL],
        id="provenance-unknown",
    ),
    pytest.param(
        _every_rule({"providers": [PROVIDER]}),
        [LEVEL, MODEL, PROVIDER],
        id="provider",
    ),
    pytest.param(
        _every_rule({"providers": [PROVIDER]}, None),
        [LEVEL, MODEL],
        id="provider-unknown",
    ),
    pytest.param(_empty, [LEVEL], id="empty"),
    pytest.param(
        lambda config: _refused(_claim(allowed=(False, True)), KIMI_BEDROCK).message,
        ["GitLab-hosted"],
        id="gitlab-hosted-off",
    ),
    pytest.param(
        lambda config: (
            _refused(_claim(allowed=(True, False)), None, self_hosted=True).message
        ),
        ["self-hosted"],
        id="self-hosted-off",
    ),
    pytest.param(_cannot_reroute, [LEVEL, MODEL, PROVIDER], id="route-cannot-reroute"),
    pytest.param(
        _tag_model(_claim(models=["kimi_k3"])),
        [LEVEL, MODEL, FEATURE],
        id="tag-model",
    ),
    pytest.param(
        _default_swap_note,
        [LEVEL, "GPT-6 Astra", "Claude Opus 5"],
        id="note-default-swap",
    ),
    pytest.param(
        _reroute_note,
        [LEVEL, "Claude Haiku 4.5", "Anthropic", PROVIDER],
        id="note-reroute",
    ),
    pytest.param(
        _set_aside_note,
        [LEVEL, "Claude Sonnet 5.5", "Claude Haiku 5.5", FEATURE],
        id="note-set-aside",
    ),
    pytest.param(_self_hosted_note, ["Claude Sonnet 5.5"], id="note-self-hosted"),
]


class TestMessageSubstitution:
    @pytest.fixture(autouse=True)
    def clean_context(self):
        tokens = [var.set(None) for var in NOTE_VARS]
        yield
        for var, token in zip(NOTE_VARS, tokens):
            var.reset(token)

    @pytest.mark.parametrize(("render", "values"), MESSAGES)
    def test_fills_every_placeholder(self, config, render, values):
        message = render(config)

        assert message
        for value in values:
            assert value in message
        assert "{" not in message
        assert "}" not in message
        assert message.endswith(".")

    def test_the_malformed_refusal_is_a_sentence(self):
        message = boundary_module._malformed("kimi_k3").message

        assert message.endswith(".")
        assert "{" not in message

    @pytest.mark.parametrize(
        "render",
        [
            _tag_model(_claim(models=["kimi_k3"])),
            _tag_model(_claim(allowed=(False, True))),
        ],
    )
    def test_a_tag_model_refusal_never_offers_another_model(self, config, render):
        assert "Choose another model" not in render(config)

    @pytest.mark.parametrize(
        "blocks",
        [
            pytest.param({"families": ["Kimi"]}, id="family"),
            pytest.param({"models": ["kimi_k3"]}, id="model"),
            pytest.param({"providers": ["Bedrock"]}, id="provider"),
        ],
    )
    def test_the_instance_is_capitalised_only_at_the_start_of_a_sentence(
        self, config, blocks
    ):
        claim = _claim(**blocks)
        claim["levels"][0]["set_by"] = "instance"

        for message in (
            _refused(claim, KIMI_BEDROCK).message,
            _tag_model(claim)(config),
        ):
            assert message.startswith("This instance")
            assert "for this instance" in message


class TestTagModelRefusal:
    @pytest.fixture(autouse=True)
    def clean_context(self):
        # _refused sets the boundary in the context; leaving it set leaks into later tests in the worker.
        tokens = [var.set(None) for var in NOTE_VARS]
        yield
        for var, token in zip(NOTE_VARS, tokens):
            var.reset(token)

    @pytest.mark.parametrize(
        ("blocks", "expected"),
        [
            pytest.param(
                {"families": ["Kimi"]},
                f"{LEVEL} doesn't allow Kimi models. {FEATURE} uses {MODEL} for some of its steps, so it can't run. "
                f"Ask whoever manages Model governance for {LEVEL} to allow them.",
                id="family",
            ),
            pytest.param(
                {"providers": [PROVIDER]},
                f"{LEVEL} doesn't allow {PROVIDER}, and no other allowed provider offers {MODEL}. {FEATURE} uses "
                f"{MODEL} for some of its steps, so it can't run. Ask whoever manages Model governance for {LEVEL} "
                "to allow a provider.",
                id="provider",
            ),
            pytest.param(
                {"countries": ["CN"]},
                f"{LEVEL} doesn't allow models from developers based in {COUNTRY}, so {MODEL} isn't available. "
                f"{FEATURE} uses {MODEL} for some of its steps, so it can't run.",
                id="provenance",
            ),
        ],
    )
    def test_other_rules_keep_their_own_sentence_and_ask(
        self, config, blocks, expected
    ):
        assert _tag_model(_claim(**blocks))(config) == expected

    def test_a_rule_whose_origin_data_is_missing_keeps_its_sentence_without_an_ask(
        self,
    ):
        refusal = ModelBoundaryRefusal(
            RULE_FAMILY,
            LEVEL,
            4,
            "kimi_k3",
            f"{LEVEL} limits models by family, and GitLab doesn't know which family {MODEL} belongs to, so it "
            "isn't allowed. Choose another model.",
        )

        assert tag_model_refusal(refusal, KIMI_BEDROCK, NOTE_CHAT).message == (
            f"{LEVEL} limits models by family, and GitLab doesn't know which family {MODEL} belongs to, so it "
            f"isn't allowed. {FEATURE} uses {MODEL} for some of its steps, so it can't run."
        )

    def test_names_the_level_and_asks_to_allow_the_tag_model(self):
        refusal = ModelBoundaryRefusal(
            RULE_MODEL, "acme", 3, "claude_haiku_4_5", "unused"
        )
        message = tag_model_refusal(refusal, None, None).message

        assert message.startswith("acme doesn't allow ")
        assert "for some of its steps, so it can't run." in message
        assert "Ask whoever manages Model governance for acme to allow " in message
        assert "Choose another model" not in message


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
