"""AWS Bedrock chat model provider for DeerFlow.

Bridges the DeerFlow ``model`` config field to the ``model_id`` parameter
expected by ``langchain_aws.ChatBedrockConverse``.

Authentication uses the ``AWS_BEARER_TOKEN_BEDROCK`` environment variable
(API Key auth).  Set it in ``.env`` or export it in your shell.
See: https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html

Config example::

    models:
      - name: bedrock-claude-sonnet
        display_name: Claude 3.5 Sonnet (Bedrock)
        use: deerflow.models.bedrock_provider:BedrockChatModel
        model: anthropic.claude-3-5-sonnet-20241022-v2:0
        region_name: us-east-1
        max_tokens: 8192
        supports_thinking: true
        supports_vision: true
"""

from typing import Any

from langchain_aws import ChatBedrockConverse


class BedrockChatModel(ChatBedrockConverse):
    """ChatBedrockConverse wrapper that accepts DeerFlow's ``model`` kwarg."""

    def __init__(self, **kwargs: Any) -> None:
        # DeerFlow config dumps ``model`` from ModelConfig; ChatBedrockConverse also
        # accepts ``model`` directly, but we normalise for safety.
        if "model_id" not in kwargs and "model" in kwargs:
            kwargs["model_id"] = kwargs.pop("model")
        super().__init__(**kwargs)
