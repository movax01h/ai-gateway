# pylint: disable=import-outside-toplevel
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from gitlab_cloud_connector import GitLabUnitPrimitive
from starlette.middleware import Middleware
from starlette_context.middleware import RawContextMiddleware

from ai_gateway.api.middleware import FeatureFlagMiddleware
from ai_gateway.api.v1.models.get_definitions import (
    _response_bodies,
    _ResponseBodyCache,
    _shared_effort_levels,
    router,
)
from ai_gateway.model_selection import (
    ModelProvenance,
    ModelSelectionConfig,
    UnitPrimitiveConfig,
)
from ai_gateway.model_selection.model_selection_config import ChatLiteLLMDefinition
from ai_gateway.model_selection.types import DefaultModelEntry
from lib.jwt.model_boundary import parse_model_boundary


@pytest.fixture(name="clear_response_bodies", autouse=True)
def clear_response_bodies_fixture():
    """Start every test with an empty body cache."""
    _response_bodies.clear()
    yield
    _response_bodies.clear()


def _app():
    from fastapi import FastAPI

    # The endpoint's feature_category decorator writes to the request context
    app = FastAPI(
        middleware=[
            Middleware(RawContextMiddleware),
            # Strips the body-changing flags for self-managed, as production does.
            Middleware(
                FeatureFlagMiddleware,
                disallowed_flags={
                    "self-managed": {"ai_model_release", "ai_model_catalog"}
                },
            ),
        ]
    )
    app.include_router(router)
    return app


@pytest.fixture(name="client")
def client_fixture():
    return TestClient(_app())


@pytest.fixture(name="error_client")
def error_client_fixture():
    """A client that answers a server error with a 500 response, not the exception."""
    return TestClient(_app(), raise_server_exceptions=False)


@pytest.fixture(name="mock_model_config")
def mock_model_config_fixture():
    with patch(
        "ai_gateway.api.v1.models.get_definitions.ModelSelectionConfig",
    ) as mock:
        mock_configs = MagicMock()
        mock.instance.return_value = mock_configs
        mock_configs.get_llm_definitions.return_value = {
            "model1": ChatLiteLLMDefinition(
                name="Model 1",
                gitlab_identifier="model1",
                provider="Anthropic",
                max_context_tokens=200000,
                description="Fast, cost-effective responses.",
                cost_indicator="$",
                params={},
                effort_levels=["low", "medium", "high", "max"],
            ),
            "model2": ChatLiteLLMDefinition(
                name="Model 2",
                gitlab_identifier="model2",
                provider="Gemini Enterprise Agent Platform",
                max_context_tokens=200000,
                description="Fast, cost-effective responses.",
                cost_indicator="$$",
                params={},
                effort_levels=["low", "medium", "high"],
            ),
            "model3": ChatLiteLLMDefinition(
                name="Model 3",
                gitlab_identifier="model3",
                max_context_tokens=200000,
                params={},
                deprecation={
                    "deprecation_date": "2025-10-28",
                    "removal_version": "18.8",
                },
            ),
        }
        _unit_primitives = [
            UnitPrimitiveConfig(
                feature_setting="config1",
                unit_primitives=[
                    GitLabUnitPrimitive.ASK_ISSUE,
                    GitLabUnitPrimitive.ASK_EPIC,
                ],
                default_models=["model1", "model2"],
                selectable_models=["model1", "model2"],
                beta_models=[],
            ),
            UnitPrimitiveConfig(
                feature_setting="config2",
                unit_primitives=[
                    GitLabUnitPrimitive.DUO_CHAT,
                ],
                default_models=["model2"],
                selectable_models=["model2"],
                beta_models=["model1"],
            ),
            UnitPrimitiveConfig(
                feature_setting="config3",
                unit_primitives=[
                    GitLabUnitPrimitive.DUO_CHAT,
                ],
                default_models=["model3"],
                selectable_models=["model3"],
                beta_models=[],
            ),
            UnitPrimitiveConfig(
                feature_setting="config4",
                unit_primitives=[
                    GitLabUnitPrimitive.DUO_CHAT,
                ],
                default_models=["model2"],
                selectable_models=["model1", "model2"],
                beta_models=[],
                deprecated_models=[
                    {
                        "identifier": "model1",
                        "deprecation_date": "2026-08-05",
                        "removal_version": "19.6",
                    }
                ],
            ),
        ]
        mock_configs.provenance_for.return_value = None
        mock_configs.get_unit_primitive_config.return_value = _unit_primitives
        mock_configs.get_resolved_llm_definitions.return_value = (
            mock_configs.get_llm_definitions.return_value
        )
        mock_configs.get_resolved_unit_primitive_config_map.return_value = {
            upc.feature_setting: upc for upc in _unit_primitives
        }

        yield mock_configs


@pytest.mark.usefixtures("mock_model_config")
def test_get_models_returns_correct_data(client):
    response = client.get("/definitions")

    assert response.status_code == 200
    data = response.json()

    assert set(data) == {"models", "unit_primitives", "model_boundary_version"}
    assert data["model_boundary_version"] == 1
    # The version is the claim shape the gateway's boundary parser accepts.
    reported = {
        "v": data["model_boundary_version"],
        "gitlab_hosted_models_allowed": True,
        "self_hosted_models_allowed": True,
        "levels": [],
    }
    assert not parse_model_boundary(reported).malformed
    assert parse_model_boundary({**reported, "v": 2}).malformed

    # Models with a provider should have " - [provider]" appended to their name.
    assert data["models"][0] == {
        "name": "Model 1 - Anthropic",
        "identifier": "model1",
        "provider": "Anthropic",
        "deprecation": None,
        "description": "Fast, cost-effective responses.",
        "cost_indicator": "$",
        "requires_paid_credits": True,
        "effort_levels": ["low", "medium", "high", "max"],
        "base_model": None,
        "family": None,
        "provenance": None,
    }
    assert data["models"][1] == {
        "name": "Model 2 - Gemini Enterprise Agent Platform",
        "identifier": "model2",
        "provider": "Gemini Enterprise Agent Platform",
        "deprecation": None,
        "description": "Fast, cost-effective responses.",
        "cost_indicator": "$$",
        "requires_paid_credits": True,
        "effort_levels": ["low", "medium", "high"],
        "base_model": None,
        "family": None,
        "provenance": None,
    }
    # Models without a provider should not have a suffix appended.
    assert data["models"][2] == {
        "name": "Model 3",
        "identifier": "model3",
        "provider": None,
        "deprecation": {"deprecation_date": "2025-10-28", "removal_version": "18.8"},
        "description": None,
        "cost_indicator": None,
        "requires_paid_credits": True,
        "effort_levels": [],
        "base_model": None,
        "family": None,
        "provenance": None,
    }

    # config1 has multiple default models:
    # a pseudo-model should be created and used as default_model.
    resp0 = data["unit_primitives"][0]
    pseudo_identifier = "__default__config1"
    expected0 = {
        "feature_setting": "config1",
        "unit_primitives": ["ask_issue", "ask_epic"],
        "default_model": pseudo_identifier,
        "default_models": ["model1", "model2"],
        "selectable_models": [pseudo_identifier, "model1", "model2"],
        "beta_models": [],
    }
    # subset match for dict keys/values (tolerates dev_* extras)
    assert expected0.items() <= resp0.items()
    assert set(resp0["unit_primitives"]) == set(expected0["unit_primitives"])

    # The pseudo-model should appear in the models list with the first default model's name,
    # a "Multiple providers" provider and a description explaining the load balancing.
    pseudo_model = next(
        (m for m in data["models"] if m["identifier"] == pseudo_identifier), None
    )
    assert pseudo_model is not None
    assert pseudo_model["name"] == "Model 1"
    assert pseudo_model["provider"] == "Multiple providers"
    assert (
        pseudo_model["description"]
        == "GitLab balances requests across model providers to maintain availability."
    )
    assert pseudo_model["cost_indicator"] == "$"
    # The load-balanced default offers only the levels every member lists.
    assert pseudo_model["effort_levels"] == ["low", "medium", "high"]

    # config2 has a single default model: default_model should point directly to it.
    resp1 = data["unit_primitives"][1]
    expected1 = {
        "feature_setting": "config2",
        "unit_primitives": ["duo_chat"],
        "default_model": "model2",
        "default_models": ["model2"],
        "selectable_models": ["model2"],
        "beta_models": ["model1"],
    }

    assert expected1.items() <= resp1.items()
    assert set(resp1["unit_primitives"]) == set(expected1["unit_primitives"])

    # config3 has a single default model without a provider.
    resp2 = data["unit_primitives"][2]
    expected2 = {
        "feature_setting": "config3",
        "unit_primitives": ["duo_chat"],
        "default_model": "model3",
        "default_models": ["model3"],
        "selectable_models": ["model3"],
        "beta_models": [],
    }
    # subset match for dict keys/values (tolerates dev_* extras)
    assert expected2.items() <= resp2.items()
    assert set(resp2["unit_primitives"]) == set(expected2["unit_primitives"])

    # config4 has a feature-scoped deprecated model that is still selectable.
    resp3 = data["unit_primitives"][3]
    assert resp3["feature_setting"] == "config4"
    assert resp3["selectable_models"] == ["model1", "model2"]
    assert resp3["deprecated_models"] == [
        {
            "identifier": "model1",
            "deprecation_date": "2026-08-05",
            "removal_version": "19.6",
        }
    ]
    # Other unit primitives have no feature-scoped deprecations.
    assert resp0["deprecated_models"] == []
    assert resp1["deprecated_models"] == []
    assert resp2["deprecated_models"] == []


class TestGetModelsEnvRelease:
    """Endpoint mapping given already-resolved definitions.

    Flag gating on env-injected models happens inside
    ``get_resolved_llm_definitions`` / ``get_resolved_unit_primitive_config_map``,
    which are mocked here — real flag gating is covered by
    ``TestEnvModelReleases`` in tests/model_selection/test_model_selection_config.py.
    """

    def test_env_model_in_resolved_definitions_appears_in_response(self, client):
        env_model = ChatLiteLLMDefinition(
            name="Env Model",
            gitlab_identifier="env-model-vertex",
            provider="FakeProvider",
            max_context_tokens=100000,
            description="An env-injected model.",
            cost_indicator="$$",
            params={},
        )
        yaml_model = ChatLiteLLMDefinition(
            name="Yaml Model",
            gitlab_identifier="yaml-model",
            max_context_tokens=100000,
            params={},
        )
        with patch(
            "ai_gateway.api.v1.models.get_definitions.ModelSelectionConfig",
        ) as mock_cls:
            mock_cfg = MagicMock()
            mock_cfg.provenance_for.return_value = None
            mock_cls.instance.return_value = mock_cfg
            mock_cfg.get_resolved_llm_definitions.return_value = {
                "yaml-model": yaml_model,
                "env-model-vertex": env_model,
            }
            mock_cfg.get_resolved_unit_primitive_config_map.return_value = {
                "test_feat": UnitPrimitiveConfig(
                    feature_setting="test_feat",
                    unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                    default_models=["env-model-vertex"],
                    selectable_models=["env-model-vertex"],
                    beta_models=[],
                )
            }
            response = client.get("/definitions")

        assert response.status_code == 200
        identifiers = [m["identifier"] for m in response.json()["models"]]
        assert "env-model-vertex" in identifiers

    def test_env_model_absent_from_resolved_definitions_is_absent_from_response(
        self, client
    ):
        yaml_model = ChatLiteLLMDefinition(
            name="Yaml Model",
            gitlab_identifier="yaml-model",
            max_context_tokens=100000,
            params={},
        )
        with patch(
            "ai_gateway.api.v1.models.get_definitions.ModelSelectionConfig",
        ) as mock_cls:
            mock_cfg = MagicMock()
            mock_cfg.provenance_for.return_value = None
            mock_cls.instance.return_value = mock_cfg
            mock_cfg.get_resolved_llm_definitions.return_value = {
                "yaml-model": yaml_model,
            }
            mock_cfg.get_resolved_unit_primitive_config_map.return_value = {
                "test_feat": UnitPrimitiveConfig(
                    feature_setting="test_feat",
                    unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                    default_models=["yaml-model"],
                    selectable_models=["yaml-model"],
                    beta_models=[],
                )
            }
            response = client.get("/definitions")

        assert response.status_code == 200
        identifiers = [m["identifier"] for m in response.json()["models"]]
        assert "env-model-vertex" not in identifiers
        assert "yaml-model" in identifiers


@pytest.fixture(name="definitions_for_tags")
def definitions_for_tags_fixture(client):
    """Serve /definitions for one feature setting carrying the given tag entries."""
    models = {
        identifier: ChatLiteLLMDefinition(
            name=identifier,
            gitlab_identifier=identifier,
            max_context_tokens=200000,
            params={},
        )
        for identifier in ("tag-model", "other-model")
    }

    def _unit_primitive(models_for_tags: dict) -> dict:
        with patch(
            "ai_gateway.api.v1.models.get_definitions.ModelSelectionConfig",
        ) as mock_cls:
            mock_cfg = MagicMock()
            mock_cfg.provenance_for.return_value = None
            mock_cls.instance.return_value = mock_cfg
            mock_cfg.get_resolved_llm_definitions.return_value = models
            mock_cfg.get_resolved_unit_primitive_config_map.return_value = {
                "tagged": UnitPrimitiveConfig(
                    feature_setting="tagged",
                    unit_primitives=[GitLabUnitPrimitive.DUO_CHAT],
                    default_models=[DefaultModelEntry(identifier="tag-model")],
                    selectable_models=["tag-model"],
                    models_for_tags=models_for_tags,
                )
            }
            response = client.get("/definitions")

        assert response.status_code == 200
        return response.json()["unit_primitives"][0]

    return _unit_primitive


@pytest.mark.parametrize(
    ("models_for_tags", "expected"),
    [
        pytest.param(
            {"small": "tag-model"}, {"small": "tag-model"}, id="bare-model-id"
        ),
        pytest.param(
            {"small": {"models": ["tag-model"]}},
            {"small": "tag-model"},
            id="mapping-single-model",
        ),
        pytest.param(
            {"small": {"models": ["other-model", "tag-model"]}},
            {"small": "other-model"},
            id="several-models-report-the-first",
        ),
        pytest.param(
            {"small": {"models": ["tag-model"], "keywords": ["typo"]}},
            {"small": "tag-model"},
            id="keywords-stay-internal",
        ),
    ],
)
def test_models_for_tags_is_emitted_as_a_flat_mapping(
    definitions_for_tags, models_for_tags, expected
):
    """Every spelling serialises to `dict[str, str]`; an unflattened entry 500s it."""
    primitive = definitions_for_tags(models_for_tags)

    assert primitive["models_for_tags"] == expected
    assert primitive["models_for_size_preference"] == expected
    assert "keywords" not in str(primitive)


def test_requires_paid_credits_is_exposed_per_model(client, mock_model_config):
    """Models default to requiring paid credits; an opted-out model reports False."""
    definitions = mock_model_config.get_llm_definitions.return_value
    definitions["model1"].requires_paid_credits = False

    data = client.get("/definitions").json()
    by_identifier = {m["identifier"]: m for m in data["models"]}

    assert by_identifier["model1"]["requires_paid_credits"] is False
    assert by_identifier["model2"]["requires_paid_credits"] is True
    assert by_identifier["model3"]["requires_paid_credits"] is True


@pytest.mark.parametrize(
    ("free_models", "default_model_ids", "expected"),
    [
        ({"model1", "model2"}, ["model1", "model2"], False),
        ({"model1"}, ["model1", "model2"], True),
        ({"model2"}, ["model1", "model2"], True),
        (set(), ["model1", "model2"], True),
        ({"model1", "model2"}, ["model1", "missing_model"], True),
        ({"model1", "model2"}, ["missing_model", "model2"], True),
    ],
    ids=[
        "all-free",
        "first-free-only",
        "second-free-only",
        "none-free",
        "unresolvable-second",
        "unresolvable-first",
    ],
)
def test_pseudo_model_requires_paid_credits_unless_every_default_is_free(
    client, mock_model_config, free_models, default_model_ids, expected
):
    """The load-balanced pseudo-model is open to trials only when every default is."""
    definitions = mock_model_config.get_llm_definitions.return_value
    for model_id in free_models:
        definitions[model_id].requires_paid_credits = False
    primitives = mock_model_config.get_resolved_unit_primitive_config_map.return_value
    primitives["config1"].default_models = [
        DefaultModelEntry(identifier=model_id) for model_id in default_model_ids
    ]

    data = client.get("/definitions").json()
    pseudo_model = next(
        m for m in data["models"] if m["identifier"] == "__default__config1"
    )

    assert pseudo_model["requires_paid_credits"] is expected


def _definition_with_levels(levels):
    return ChatLiteLLMDefinition(
        name="Model",
        gitlab_identifier="model",
        max_context_tokens=200000,
        effort_levels=levels,
    )


@pytest.mark.parametrize(
    ("members", "expected"),
    [
        pytest.param([], [], id="no_members"),
        pytest.param(
            [["low", "medium", "high", "max"], None],
            [],
            id="member_missing_from_llm_definitions",
        ),
        pytest.param(
            [None, ["low", "medium", "high"]],
            [],
            id="first_member_missing_from_llm_definitions",
        ),
        pytest.param(
            [["low", "medium", "high"], []],
            [],
            id="member_with_no_levels",
        ),
        pytest.param(
            [["minimal", "low"], ["high", "xhigh"]],
            [],
            id="disjoint_levels",
        ),
        pytest.param(
            [["low", "medium", "high", "max"], ["low", "medium", "high"]],
            ["low", "medium", "high"],
            id="subset",
        ),
        pytest.param(
            [["low", "medium", "high"], ["medium", "high", "xhigh"]],
            ["medium", "high"],
            id="partial_overlap",
        ),
        pytest.param(
            [["low", "high"]],
            ["low", "high"],
            id="single_member",
        ),
    ],
)
def test_shared_effort_levels(members, expected):
    definitions = [
        None if levels is None else _definition_with_levels(levels)
        for levels in members
    ]

    assert _shared_effort_levels(definitions) == expected


_RELEASE_HEADERS = {"X-Gitlab-Enabled-Feature-Flags": "ai_model_release"}


@pytest.mark.usefixtures("mock_model_config")
@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        pytest.param({}, "public, max-age=300", id="no-flags"),
        pytest.param(
            {"X-Gitlab-Enabled-Feature-Flags": "expanded_ai_logging"},
            "public, max-age=300",
            id="other-flag",
        ),
        pytest.param(_RELEASE_HEADERS, "private, no-store", id="release-flag"),
        pytest.param(
            {
                "X-Gitlab-Enabled-Feature-Flags": "foo,ai_model_release",
                "X-Gitlab-Realm": "saas",
            },
            "private, no-store",
            id="release-flag-among-others-saas",
        ),
        pytest.param(
            {**_RELEASE_HEADERS, "X-Gitlab-Realm": "self-managed"},
            "public, max-age=300",
            id="release-flag-stripped-for-self-managed",
        ),
        pytest.param(
            {
                "X-Gitlab-Enabled-Feature-Flags": "ai_model_catalog",
                "X-Gitlab-Realm": "saas",
            },
            "private, no-store",
            id="catalog-flag-saas",
        ),
        pytest.param(
            {
                "X-Gitlab-Enabled-Feature-Flags": "ai_model_catalog",
                "X-Gitlab-Realm": "self-managed",
            },
            "public, max-age=300",
            id="catalog-flag-stripped-for-self-managed",
        ),
    ],
)
def test_cache_control_follows_the_body_changing_flags(client, headers, expected):
    response = client.get("/definitions", headers=headers)

    assert response.status_code == 200
    assert response.headers["cache-control"] == expected
    assert response.headers["content-type"] == "application/json"


def test_body_is_built_once_per_flag_value_and_catalog_version(
    client, mock_model_config
):
    build = mock_model_config.get_resolved_llm_definitions
    mock_model_config.catalog_version = "v1"

    first = client.get("/definitions")
    second = client.get("/definitions", headers={"X-Gitlab-Realm": "saas"})
    assert build.call_count == 1
    assert first.content == second.content

    client.get("/definitions", headers=_RELEASE_HEADERS)
    client.get("/definitions", headers=_RELEASE_HEADERS)
    assert build.call_count == 2

    mock_model_config.catalog_version = "v2"
    client.get("/definitions")
    assert build.call_count == 3

    # During a catalog rollout, requests switch between two versions; both stay cached.
    mock_model_config.catalog_version = "v1"
    client.get("/definitions")
    assert build.call_count == 3


def test_a_new_config_object_builds_again(client, mock_model_config):
    """A config with other overrides can share the catalog version, so it must not get the old body."""
    mock_model_config.catalog_version = "v1"
    client.get("/definitions")

    with patch(
        "ai_gateway.api.v1.models.get_definitions.ModelSelectionConfig",
    ) as mock_cls:
        other_config = MagicMock()
        other_config.catalog_version = "v1"
        other_config.get_resolved_llm_definitions.return_value = {}
        other_config.get_resolved_unit_primitive_config_map.return_value = {}
        mock_cls.instance.return_value = other_config
        response = client.get("/definitions")

    assert response.json()["models"] == []


def test_response_body_cache_stays_bounded():
    cache = _ResponseBodyCache()
    config = MagicMock()
    builds: list[str] = []

    def get(version: str) -> bytes:
        def build() -> bytes:
            builds.append(version)
            return b"body"

        return cache.get((config, version, False), build)

    for version in range(_ResponseBodyCache.MAX_ENTRIES):
        get(str(version))
    get("0")
    assert len(builds) == _ResponseBodyCache.MAX_ENTRIES

    # A new key when full empties the cache, so an earlier key builds again.
    get("new")
    get("0")
    assert builds[-2:] == ["new", "0"]


def test_base_and_release_bodies_are_kept_apart(client, mock_model_config):
    from lib.feature_flags import FeatureFlag, is_feature_enabled

    base = mock_model_config.get_llm_definitions.return_value
    release = {
        **base,
        "release-model": ChatLiteLLMDefinition(
            name="Release Model",
            gitlab_identifier="release-model",
            max_context_tokens=200000,
            params={},
        ),
    }
    mock_model_config.get_resolved_llm_definitions.side_effect = lambda: (
        release if is_feature_enabled(FeatureFlag.AI_MODEL_RELEASE) else base
    )

    def identifiers(headers):
        response = client.get("/definitions", headers=headers)
        return {m["identifier"] for m in response.json()["models"]}

    # Fill both entries, then read each again from the cache.
    for _ in range(2):
        assert "release-model" in identifiers(_RELEASE_HEADERS)
        assert "release-model" not in identifiers({})


def test_error_response_has_no_cache_control(error_client, mock_model_config):
    mock_model_config.get_resolved_llm_definitions.side_effect = RuntimeError("boom")

    response = error_client.get("/definitions")

    assert response.status_code == 500
    assert "cache-control" not in response.headers

    # A failed build is not cached: the next request builds again.
    mock_model_config.get_resolved_llm_definitions.side_effect = None
    assert error_client.get("/definitions").status_code == 200


@pytest.fixture(name="shipped_definitions")
def shipped_definitions_fixture(client):
    config = ModelSelectionConfig(default_models_override={})
    with patch.object(ModelSelectionConfig, "instance", return_value=config):
        response = client.get("/definitions")

    assert response.status_code == 200
    return response.json()


@pytest.fixture(name="shipped_models")
def shipped_models_fixture(shipped_definitions):
    return {m["identifier"]: m for m in shipped_definitions["models"]}


def test_hosted_model_reports_where_it_comes_from(shipped_models):
    model = shipped_models["claude_opus_5_vertex"]

    assert model["base_model"] == "claude_opus_5"
    assert model["family"] == "Claude"
    assert model["provenance"] == {
        "developer": "Anthropic",
        "developer_country": "US",
    }


def test_provider_variants_report_the_same_origin(shipped_models):
    variants = [
        shipped_models[i]
        for i in ("claude_opus_5", "claude_opus_5_vertex", "claude_opus_5_bedrock")
    ]

    assert {m["base_model"] for m in variants} == {"claude_opus_5"}
    assert len({m["family"] for m in variants}) == 1
    assert len({str(m["provenance"]) for m in variants}) == 1


def test_load_balanced_pseudo_model_takes_origin_of_its_defaults(
    shipped_definitions, shipped_models
):
    load_balanced = [
        primitive
        for primitive in shipped_definitions["unit_primitives"]
        if len(primitive["default_models"]) > 1
    ]

    assert load_balanced
    for primitive in load_balanced:
        pseudo_model = shipped_models[primitive["default_model"]]
        first_default = shipped_models[primitive["default_models"][0]]

        assert pseudo_model["provider"] == "Multiple providers"
        assert pseudo_model["base_model"]
        for field in ("base_model", "family", "provenance"):
            assert pseudo_model[field] == first_default[field], (
                primitive["feature_setting"],
                field,
            )


@pytest.mark.parametrize(
    ("base_models", "expected_base_model", "expected_family", "expected_provenance"),
    [
        (
            ("m", "m"),
            "m",
            "Acme",
            {"developer": "Acme", "developer_country": "US"},
        ),
        (("m", "other"), None, None, None),
        (("m", None), None, None, None),
    ],
    ids=["shared-base-model", "mixed-base-models", "one-without-base-model"],
)
def test_pseudo_model_has_an_origin_only_when_every_default_shares_it(
    client,
    mock_model_config,
    base_models,
    expected_base_model,
    expected_family,
    expected_provenance,
):
    definitions = mock_model_config.get_llm_definitions.return_value
    for model_id, base_model in zip(("model1", "model2"), base_models):
        definitions[model_id].base_model = base_model
    mock_model_config.provenance_for.side_effect = lambda base_model: (
        ModelProvenance(developer="Acme", developer_country="US", family="Acme")
        if base_model
        else None
    )

    data = client.get("/definitions").json()
    pseudo_model = next(
        m for m in data["models"] if m["identifier"] == "__default__config1"
    )

    assert pseudo_model["base_model"] == expected_base_model
    assert pseudo_model["family"] == expected_family
    assert pseudo_model["provenance"] == expected_provenance


def test_self_hosted_family_has_no_origin(shipped_models):
    model = shipped_models["codestral"]

    assert model["provider"] is None
    assert model["base_model"] is None
    assert model["family"] is None
    assert model["provenance"] is None
