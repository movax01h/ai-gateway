# pylint: disable=file-naming-for-tests,line-too-long
from datetime import datetime, timedelta
from unittest.mock import MagicMock, call, patch

import botocore
import pytest
from fastapi import status
from gitlab_cloud_connector import CloudConnectorUser, GitLabUnitPrimitive, UserClaims

from ai_gateway.api.v1 import api_router
from tests.running_loop import record_running_loop


def create_access_denied_error():
    error_response = {
        "Error": {
            "Code": "AccessDeniedException",
            "Message": "The user does not have access",
        },
        "ResponseMetadata": {
            "HTTPHeaders": {
                "HTTPStatusCode": 400,
                "RequestId": "cef34aa6-ce28-4b6f-a159-a89fad215348",
                "RetryAttempts": 0,
            },
        },
    }
    return botocore.exceptions.ClientError(error_response, "operation_name")


def create_throttle_error():
    error_response = {
        "Error": {
            "Code": "ThrottlingException",
            "Message": "Too many requests",
        },
        "ResponseMetadata": {
            "HTTPHeaders": {
                "HTTPStatusCode": 429,
                "RequestId": "cef34aa6-ce28-4b6f-a159-a89fad215348",
                "RetryAttempts": 0,
            },
        },
    }
    return botocore.exceptions.ClientError(error_response, "operation_name")


def create_param_validation_error():
    error_details = (
        "Invalid length for parameter RoleArn, value: 4, valid min length: 20"
    )

    return botocore.exceptions.ParamValidationError(report=error_details)


def create_conflict_exception_error():
    error_response = {
        "Error": {
            "Code": "ConflictException",
            "Message": "This application conflicted with an existing one.",
        }
    }
    return botocore.exceptions.ClientError(
        error_response, "create_o_auth_app_connection"
    )


def delete_conflict_exception_error():
    error_response = {
        "Error": {
            "Code": "ConflictException",
            "Message": "This application conflicted with an existing one.",
        }
    }
    return botocore.exceptions.ClientError(
        error_response, "delete_o_auth_app_connection"
    )


@pytest.fixture(name="fast_api_router", scope="class")
def fast_api_router_fixture():
    return api_router


def perform_request(mock_client):
    return mock_client.post(
        "/amazon_q/oauth/application",
        headers={
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-GitLab-Instance-Id": "47474",
            "X-GitLab-Realm": "self-managed",
            "X-Gitlab-Global-User-Id": "1",
        },
        json={
            "client_id": "123",
            "client_secret": "some.secret",
            "instance_url": "https://example.com",
            "redirect_url": "https://example.com",
            "role_arn": "arn:aws:iam::123456789012:role/q-dev-role",
        },
    )


def perform_delete_request(mock_client):
    return mock_client.post(
        "/amazon_q/oauth/application/delete",
        headers={
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-GitLab-Instance-Id": "47474",
            "X-GitLab-Realm": "self-managed",
            "X-Gitlab-Global-User-Id": "1",
        },
        json={
            "role_arn": "arn:aws:iam::123456789012:role/q-dev-role",
        },
    )


def perform_verify_request(mock_client):
    return mock_client.post(
        "/amazon_q/oauth/application/verify",
        headers={
            "Authorization": "Bearer 12345",
            "X-Gitlab-Authentication-Type": "oidc",
            "X-GitLab-Instance-Id": "47474",
            "X-GitLab-Realm": "self-managed",
            "X-Gitlab-Global-User-Id": "1",
        },
        json={
            "role_arn": "arn:aws:iam::123456789012:role/q-dev-role",
            "code": "some.code",
        },
    )


@pytest.fixture(name="mock_glgo")
def mock_glgo_fixture():
    with patch("requests.post") as requests_mock:
        requests_mock.json.return_value = {"token": "glgo valid token"}
        requests_mock.raise_for_status.return_value = None

        yield requests_mock


@pytest.fixture(name="credentials")
def credentials_fixture():
    return {
        "region_name": "us-west-1",
        "endpoint_url": "http://example.com",
        "aws_access_key_id": "mock access key id",
        "aws_secret_access_key": "mock secret access key",
        "aws_session_token": "mock session token",
    }


@pytest.fixture(name="mock_sts_client")
def mock_sts_client_fixture(credentials):
    mock_client = MagicMock()
    mock_client.assume_role_with_web_identity.return_value = {
        "Credentials": {
            "AccessKeyId": credentials["aws_access_key_id"],
            "SecretAccessKey": credentials["aws_secret_access_key"],
            "SessionToken": credentials["aws_session_token"],
            "Expiration": datetime.now() + timedelta(days=1),
        }
    }

    return mock_client


@pytest.fixture(name="mock_boto3")
def mock_boto3_fixture(mock_sts_client):
    with patch("ai_gateway.integrations.amazon_q.client.boto3") as mock_boto3:
        mock_boto3.client.return_value = mock_sts_client
        yield mock_boto3


@pytest.fixture(name="mock_q_boto3")
def mock_q_boto3_fixture():
    with patch("ai_gateway.integrations.amazon_q.client.q_boto3") as mock_q_boto3:
        yield mock_q_boto3


@pytest.fixture(name="auth_user")
def auth_user_fixture():
    return CloudConnectorUser(
        authenticated=True,
        global_user_id="1",
        claims=UserClaims(scopes=[GitLabUnitPrimitive.AMAZON_Q_INTEGRATION]),
    )


@pytest.fixture(name="config_values")
def config_values_fixture(assets_dir, credentials):
    return {
        "amazon_q": {
            "endpoint_url": credentials["endpoint_url"],
            "region": credentials["region_name"],
        },
        "self_signed_jwt": {
            "signing_key": open(assets_dir / "keys" / "signing_key.pem").read()
        },
    }


class TestUnauthorizedScopes:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            global_user_id="1",
            claims=UserClaims(scopes=["unauthorized_scope"]),
        )

    def test_failed_authorization_scope(self, mock_client):
        response = perform_request(mock_client)

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json() == {"detail": "Unauthorized to perform action"}

    def test_failed_delete_authorization_scope(self, mock_client):
        response = perform_delete_request(mock_client)

        assert response.status_code == status.HTTP_403_FORBIDDEN
        assert response.json() == {"detail": "Unauthorized to perform action"}


@pytest.mark.usefixtures("mock_boto3", "mock_glgo")
class TestApplication:
    @pytest.fixture(name="auth_user")
    def auth_user_fixture(self):
        return CloudConnectorUser(
            authenticated=True,
            global_user_id="1",
            claims=UserClaims(scopes=[GitLabUnitPrimitive.AMAZON_Q_INTEGRATION]),
        )

    @pytest.mark.parametrize(
        (
            "boto_error",
            "expected_status",
            "expected_msg",
        ),
        [
            (
                create_access_denied_error(),
                status.HTTP_403_FORBIDDEN,
                "An error occurred (AccessDeniedException) when calling the operation_name operation: The user does not have access",
            ),
            (
                create_param_validation_error(),
                status.HTTP_400_BAD_REQUEST,
                "Parameter validation failed:\nInvalid length for parameter RoleArn, value: 4, valid min length: 20",
            ),
        ],
    )
    def test_failed_aws_creds(
        self,
        mock_client,
        mock_sts_client,
        boto_error,
        expected_status,
        expected_msg,
    ):
        mock_sts_client.assume_role_with_web_identity.side_effect = boto_error

        response = perform_request(mock_client)

        assert response.status_code == expected_status
        assert response.json() == {"detail": expected_msg}

    @pytest.mark.parametrize(
        (
            "boto_error",
            "expected_status",
            "expected_msg",
        ),
        [
            (
                create_access_denied_error(),
                status.HTTP_403_FORBIDDEN,
                "An error occurred (AccessDeniedException) when calling the operation_name operation: The user does not have access",
            ),
            (
                create_param_validation_error(),
                status.HTTP_400_BAD_REQUEST,
                "Parameter validation failed:\nInvalid length for parameter RoleArn, value: 4, valid min length: 20",
            ),
        ],
    )
    def test_failed_delete_aws_creds(
        self,
        mock_client,
        mock_sts_client,
        boto_error,
        expected_status,
        expected_msg,
    ):
        mock_sts_client.assume_role_with_web_identity.side_effect = boto_error

        response = perform_delete_request(mock_client)

        assert response.status_code == expected_status
        assert response.json() == {"detail": expected_msg}

    @pytest.mark.usefixtures("mock_sts_client")
    def test_successful_oauth_application(
        self,
        mock_client,
        mock_q_boto3,
        mock_track_internal_event,
        credentials,
    ):
        mock_create_o_auth_app_connection = MagicMock(return_value=None)
        mock_q_client_response = MagicMock()
        mock_q_client_response.create_o_auth_app_connection = (
            mock_create_o_auth_app_connection
        )

        mock_q_boto3.client.return_value = mock_q_client_response

        response = perform_request(mock_client)

        mock_track_internal_event.assert_called_once_with(
            "request_amazon_q_integration",
            category="ai_gateway.api.v1.amazon_q.application",
        )

        assert response.status_code == status.HTTP_204_NO_CONTENT
        mock_q_boto3.client.assert_called_once_with("q", **credentials)

        mock_create_o_auth_app_connection.assert_called_once_with(
            clientId="123",
            clientSecret="some.secret",
            instanceUrl="https://example.com",
            redirectUrl="https://example.com",
        )

    @pytest.mark.usefixtures("mock_sts_client")
    def test_successful_delete_oauth_application(
        self,
        mock_client,
        mock_q_boto3,
        mock_track_internal_event,
        credentials,
    ):
        mock_delete_o_auth_app_connection = MagicMock(return_value=None)
        mock_q_client_response = MagicMock()
        mock_q_client_response.delete_o_auth_app_connection = (
            mock_delete_o_auth_app_connection
        )

        mock_q_boto3.client.return_value = mock_q_client_response

        response = perform_delete_request(mock_client)

        mock_track_internal_event.assert_called_once_with(
            "request_amazon_q_integration",
            category="ai_gateway.api.v1.amazon_q.application",
        )

        assert response.status_code == status.HTTP_204_NO_CONTENT
        mock_q_boto3.client.assert_called_once_with("q", **credentials)

        mock_delete_o_auth_app_connection.assert_called_once_with()

    @pytest.mark.usefixtures("mock_sts_client")
    def test_successful_oauth_application_with_conflict(
        self,
        mock_client,
        mock_q_boto3,
        credentials,
    ):
        mock_create_o_auth_app_connection = MagicMock(
            side_effect=[create_conflict_exception_error(), None]
        )
        mock_delete_o_auth_app_connection = MagicMock()

        mock_q_client_response = MagicMock()
        mock_q_client_response.create_o_auth_app_connection = (
            mock_create_o_auth_app_connection
        )
        mock_q_client_response.delete_o_auth_app_connection = (
            mock_delete_o_auth_app_connection
        )

        mock_q_boto3.client.return_value = mock_q_client_response

        response = perform_request(mock_client)

        assert response.status_code == status.HTTP_204_NO_CONTENT
        mock_q_boto3.client.assert_called_once_with("q", **credentials)

        params = {
            "clientId": "123",
            "clientSecret": "some.secret",
            "instanceUrl": "https://example.com",
            "redirectUrl": "https://example.com",
        }

        mock_create_o_auth_app_connection.assert_has_calls(
            [call(**params), call(**params)]
        )

        mock_delete_o_auth_app_connection.assert_called_once()

    @pytest.mark.usefixtures("mock_sts_client")
    def test_successful_delete_oauth_application_with_conflict(
        self,
        mock_client,
        mock_q_boto3,
        credentials,
    ):
        mock_delete_o_auth_app_connection = MagicMock(
            side_effect=[delete_conflict_exception_error(), None]
        )

        mock_q_client_response = MagicMock()
        mock_q_client_response.delete_o_auth_app_connection = (
            mock_delete_o_auth_app_connection
        )

        mock_q_boto3.client.return_value = mock_q_client_response

        response = perform_delete_request(mock_client)

        assert response.status_code == status.HTTP_204_NO_CONTENT
        mock_q_boto3.client.assert_called_once_with("q", **credentials)
        mock_delete_o_auth_app_connection.assert_called_once_with()

    @pytest.mark.usefixtures("mock_sts_client")
    def test_validate_auth_app_successful(
        self,
        mock_client,
        mock_q_boto3,
        mock_track_internal_event,
        credentials,
    ):
        verify_app_response = {"test1": "PASSED", "test2": "PASSED"}
        mock_verify_o_auth_app_connection = MagicMock(
            return_value={"response": verify_app_response}
        )
        mock_q_client_response = MagicMock()
        mock_q_client_response.verify_o_auth_app_connection = (
            mock_verify_o_auth_app_connection
        )

        mock_q_boto3.client.return_value = mock_q_client_response

        response = mock_client.post(
            "/amazon_q/oauth/application/verify",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "47474",
                "X-GitLab-Realm": "self-managed",
                "X-Gitlab-Global-User-Id": "1",
            },
            json={
                "role_arn": "arn:aws:iam::123456789012:role/q-dev-role",
                "code": "some.code",
            },
        )

        mock_track_internal_event.assert_called_once_with(
            "validate_auth_amazon_q_integration",
            category="ai_gateway.api.v1.amazon_q.application",
        )

        assert response.status_code == status.HTTP_200_OK
        assert response.json() == verify_app_response
        mock_q_boto3.client.assert_called_once_with("q", **credentials)

        mock_verify_o_auth_app_connection.assert_called_once_with()

    @pytest.mark.parametrize(
        ("error_response", "expected_code"),
        [
            (
                create_throttle_error(),
                status.HTTP_429_TOO_MANY_REQUESTS,
            ),
        ],
    )
    @pytest.mark.usefixtures("mock_sts_client")
    def test_validate_auth_app_aws_exception(
        self,
        mock_client,
        mock_q_boto3,
        credentials,
        error_response,
        expected_code,
    ):
        mock_verify_o_auth_app_connection = MagicMock(side_effect=error_response)
        mock_q_client_response = MagicMock()
        mock_q_client_response.verify_o_auth_app_connection = (
            mock_verify_o_auth_app_connection
        )

        mock_q_boto3.client.return_value = mock_q_client_response

        response = mock_client.post(
            "/amazon_q/oauth/application/verify",
            headers={
                "Authorization": "Bearer 12345",
                "X-Gitlab-Authentication-Type": "oidc",
                "X-GitLab-Instance-Id": "47474",
                "X-GitLab-Realm": "self-managed",
                "X-Gitlab-Global-User-Id": "1",
            },
            json={
                "role_arn": "arn:aws:iam::123456789012:role/q-dev-role",
                "code": "some.code",
            },
        )

        assert response.status_code == expected_code
        mock_q_boto3.client.assert_called_once_with("q", **credentials)

        mock_verify_o_auth_app_connection.assert_called_once_with()

    @pytest.mark.parametrize(
        ("perform", "q_operation", "expected_status"),
        [
            (
                perform_request,
                "create_o_auth_app_connection",
                status.HTTP_204_NO_CONTENT,
            ),
            (
                perform_delete_request,
                "delete_o_auth_app_connection",
                status.HTTP_204_NO_CONTENT,
            ),
            (
                perform_verify_request,
                "verify_o_auth_app_connection",
                status.HTTP_200_OK,
            ),
        ],
    )
    def test_application_calls_keep_event_loop_free(
        self,
        mock_client,
        mock_glgo,
        mock_sts_client,
        mock_q_boto3,
        perform,
        q_operation,
        expected_status,
    ):
        loops: list = []
        mock_glgo.side_effect = record_running_loop(loops)
        mock_sts_client.assume_role_with_web_identity.side_effect = record_running_loop(
            loops
        )
        mock_q_operation = getattr(mock_q_boto3.client.return_value, q_operation)
        mock_q_operation.return_value = {"response": {}}
        mock_q_operation.side_effect = record_running_loop(loops)

        response = perform(mock_client)

        assert response.status_code == expected_status
        # One entry for each of the glgo, STS and Amazon Q calls.
        assert loops == [None, None, None]
