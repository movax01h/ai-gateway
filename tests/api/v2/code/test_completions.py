from typing import Dict

import pytest
from fastapi.testclient import TestClient
from gitlab_cloud_connector import CloudConnectorUser, UserClaims

from ai.apps.aigw.server import setup_custom_exception_handlers
from ai_gateway.api.v2 import api_router
from ai_gateway.model_selection import ModelSelectionConfig

COMPLETIONS_CLAIM = {
    "v": 1,
    "gitlab_hosted_models_allowed": True,
    "self_hosted_models_allowed": True,
    "levels": [
        {"set_by": "instance", "policy_version": 12, "countries": ["CN"]},
        {"set_by": "acme", "policy_version": 4},
    ],
}


COMPLETIONS_HEADERS = (
    "x-gitlab-model",
    "x-gitlab-model-provider",
    "x-gitlab-policy-version",
)


def _completions_complete(mock_client: TestClient):
    return mock_client.post(
        "/code/completions",
        headers={
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-GitLab-Instance-Id": "1234",
            "X-GitLab-Realm": "self-managed",
        },
        json={
            "prompt_version": 1,
            "project_path": "acme/platform/payments-api",
            "current_file": {
                "file_name": "app.py",
                "content_above_cursor": "def add(a, b):\n    ",
                "content_below_cursor": "",
            },
        },
    )


class TestCodeCompletionsServedHeaders:
    """``/v2/code/completions`` says what ran, through the app and the real route, under mocked model responses.

    The GitLab default branch builds a Prompt, which records the catalog entry that runs. The authentication middleware
    writes the three headers from that record when the response starts.
    """

    @pytest.fixture(name="fast_api_router", scope="class")
    def fast_api_router_fixture(self):
        return api_router

    @pytest.fixture(name="test_client", scope="class")
    def test_client_fixture(self, test_client):
        setup_custom_exception_handlers(test_client.app)
        return test_client

    @pytest.fixture(name="claims_extra")
    def claims_extra_fixture(self):
        return {"gitlab_model_boundary": COMPLETIONS_CLAIM}

    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self, claims_extra):
        return CloudConnectorUser(
            authenticated=True,
            claims=UserClaims(
                scopes=["complete_code", "generate_code"],
                subject="1234",
                gitlab_realm="self-managed",
                issuer="issuer",
                extra=claims_extra,
            ),
        )

    @pytest.fixture(name="config_values")
    def config_values_fixture(self, assets_dir) -> Dict:
        return {
            "custom_models": {"enabled": False},
            "mock_model_responses": True,
            "google_cloud_platform": {"location": "us-central1"},
            "self_signed_jwt": {
                "signing_key": open(assets_dir / "keys" / "signing_key.pem").read(),
            },
        }

    @pytest.mark.usefixtures("mock_track_internal_event")
    class TestCodeCompletionsSaysWhatRan:
        def test_the_gitlab_default_names_its_catalog_entry(self, mock_client):
            response = _completions_complete(mock_client)

            assert response.status_code == 200, response.text
            served = response.headers["x-gitlab-model"]
            config = ModelSelectionConfig.instance()
            assert served in config.get_llm_definitions()
            assert (
                response.headers["x-gitlab-model-provider"]
                == config.get_model(served).provider
            )
            assert response.headers["x-gitlab-policy-version"] == "12,4"
            assert response.json()["model"]["name"] == served

        @pytest.mark.parametrize("claims_extra", [{}])
        def test_no_boundary_gets_none_of_the_headers(self, mock_client):
            response = _completions_complete(mock_client)

            assert response.status_code == 200, response.text
            assert all(
                response.headers.get_list(name) == [] for name in COMPLETIONS_HEADERS
            )
