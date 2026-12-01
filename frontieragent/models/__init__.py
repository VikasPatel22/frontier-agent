"""Multi-provider LLM adapters and failover router."""

from .base import BaseModelAdapter, ModelProviderError, estimate_cost_usd
from .gemini import GeminiAdapter
from .openai_compat import OpenAICompatAdapter
from .anthropic import AnthropicAdapter
from .ollama import OllamaAdapter
from .router import CognitiveModelRouter

__all__ = [
    "BaseModelAdapter",
    "ModelProviderError",
    "estimate_cost_usd",
    "GeminiAdapter",
    "OpenAICompatAdapter",
    "AnthropicAdapter",
    "OllamaAdapter",
    "CognitiveModelRouter",
]
