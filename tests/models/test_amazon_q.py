from unittest.mock import MagicMock

import pytest

from ai_gateway.integrations.amazon_q.client import AmazonQClientFactory
from ai_gateway.models.amazon_q import AmazonQModel, KindAmazonQModel
from ai_gateway.models.base_text import TextGenModelChunk, TextGenModelOutput
from ai_gateway.safety_attributes import SafetyAttributes
from lib.context import StarletteUser
from tests.running_loop import record_running_loop


def test_amazon_q_model_init():
    mock_user = MagicMock(spec=StarletteUser)
    mock_factory = MagicMock(spec=AmazonQClientFactory)

    model = AmazonQModel(mock_user, "test-role", mock_factory)

    assert model._current_user == mock_user
    assert model._role_arn == "test-role"
    assert model.metadata.name == KindAmazonQModel.AMAZON_Q
    assert model.metadata.engine == KindAmazonQModel.AMAZON_Q


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("suffix", "expected_suffix"),
    [
        ("suffix", "suffix"),
        (None, ""),
    ],
)
async def test_amazon_q_model_generate(suffix, expected_suffix):
    mock_user = MagicMock(spec=StarletteUser)
    mock_factory = MagicMock(spec=AmazonQClientFactory)
    mock_client = MagicMock()
    mock_factory.get_client.return_value = mock_client

    model = AmazonQModel(mock_user, "test-role", mock_factory)

    mock_client.generate_code_recommendations.return_value = {
        "CodeRecommendations": [{"content": "Generated Code"}]
    }

    output = await model.generate("prefix", suffix, "file.py", "Python", False)

    assert isinstance(output, TextGenModelOutput)
    assert output.text == "Generated Code"
    assert output.score == 10**5
    assert isinstance(output.safety_attributes, SafetyAttributes)
    mock_client.generate_code_recommendations.assert_called_once_with(
        {
            "fileContext": {
                "leftFileContent": "prefix",
                "rightFileContent": expected_suffix,
                "filename": "file.py",
                "programmingLanguage": {"languageName": "Python"},
            },
            "maxResults": 1,
        }
    )


@pytest.mark.asyncio
async def test_amazon_q_model_generate_streaming():
    mock_user = MagicMock(spec=StarletteUser)
    mock_factory = MagicMock(spec=AmazonQClientFactory)
    mock_client = MagicMock()
    mock_factory.get_client.return_value = mock_client

    model = AmazonQModel(mock_user, "test-role", mock_factory)

    mock_client.generate_code_recommendations.return_value = {
        "CodeRecommendations": [{"content": "Generated Code"}]
    }

    response = await model.generate("prefix", "suffix", "file.py", "Python", True)
    content = []
    async for chunk in response:
        assert isinstance(chunk, TextGenModelChunk)
        content.append(chunk.text)

    assert content == ["Generated Code"]
    mock_client.generate_code_recommendations.assert_called_once_with(
        {
            "fileContext": {
                "leftFileContent": "prefix",
                "rightFileContent": "suffix",
                "filename": "file.py",
                "programmingLanguage": {"languageName": "Python"},
            },
            "maxResults": 1,
        }
    )


@pytest.mark.asyncio
async def test_amazon_q_model_generate_keeps_event_loop_free():
    mock_user = MagicMock(spec=StarletteUser)
    mock_factory = MagicMock(spec=AmazonQClientFactory)
    mock_client = mock_factory.get_client.return_value
    mock_client.generate_code_recommendations.return_value = {
        "CodeRecommendations": [{"content": "Generated Code"}]
    }

    loops: list = []
    mock_factory.get_client.side_effect = record_running_loop(loops)
    mock_client.generate_code_recommendations.side_effect = record_running_loop(loops)

    model = AmazonQModel(mock_user, "test-role", mock_factory)

    output = await model.generate("prefix", "suffix", "file.py", "Python", False)

    assert output.text == "Generated Code"
    # One entry for the client creation and one for the Amazon Q call.
    assert loops == [None, None]
