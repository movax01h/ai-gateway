from enum import StrEnum

from ai_gateway.models.base import KindModelProvider

__all__ = ["KindVertexTextModel"]


class KindVertexTextModel(StrEnum):
    # Avoid using model versions that only specify the major version number
    # similar to `KindAnthropicModel`.
    TEXTEMBEDDING_005 = "text-embedding-005"

    # Mistral AI
    # codestral-2501 is redirected to codestral-2508.
    # check LEGACY_COMPLETION_MODEL_TO_GITLAB_IDENTIFIER in ai_gateway/api/v2/code/completions.py
    CODESTRAL_2501 = "codestral-2501"
    CODESTRAL_2508 = "codestral-2508"

    # This method handles the provider prefix transformation for
    # Vertex AI models
    # It's necessary because we're using LiteLLM abstraction
    # instead of the Vertex AI SDK directly for the codestral@2405
    # model in code completions
    def _text_provider_prefix(self, provider):  # pylint: disable=unused-argument
        # KindModelProvider.VERTEX_AI is 'vertex-ai', whereas LiteLLM uses 'vertex_ai' as the key for Vertex provider
        # We need to transform the provider prefix to what's compatible with LiteLLM
        return "vertex_ai"

    def text_model(self, provider=KindModelProvider.VERTEX_AI) -> str:
        return f"{self._text_provider_prefix(provider)}/{self.value}"
