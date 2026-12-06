"""Cognitive Model Router: multi-provider routing, tiered selection, and failover cascade."""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from ..config import ConfigManager, DEFAULT_MODELS, probe_ollama
from ..types import AgentConfig, EffortLevel, LLMMessage, ModelResponse
from .anthropic import AnthropicAdapter
from .base import BaseModelAdapter, ModelProviderError
from .gemini import GeminiAdapter
from .ollama import OllamaAdapter
from .openai_compat import OpenAICompatAdapter


_DEFAULT_RETRY_DELAYS: tuple[float, ...] = (1.0, 2.0, 5.0, 8.0, 12.0, 16.0, 20.0, 25.0)


def _format_retry_reason(err: ModelProviderError) -> str:
    code = getattr(err, "status_code", None)
    if code == 429:
        return "Rate limited"
    if code in (500, 502, 503, 504, 529):
        return "Model unavailable"
    if "timed out" in str(err).lower():
        return "Request timed out"
    return "Connection unavailable"


class CognitiveModelRouter:
    """
    Routes prompts across Gemini, OpenAI/OpenRouter/DeepSeek/Groq, Anthropic Claude,
    and local Ollama adapters with automatic retry and failover.
    """

    def __init__(self, config: AgentConfig, config_mgr: Optional[ConfigManager] = None):
        self.config = config
        self.config_mgr = config_mgr or ConfigManager()
        self.active_provider, self.active_model = self.config_mgr.detect_active_provider(config)
        self._custom_adapter: Optional[BaseModelAdapter] = None

    def set_custom_adapter(self, adapter: BaseModelAdapter) -> None:
        self._custom_adapter = adapter
        self.active_provider = adapter.provider_name
        self.active_model = adapter.model

    def switch_model(
        self,
        provider: str,
        model: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        persist: bool = True,
    ) -> None:
        prov = provider.strip().lower()
        same_provider = (prov == self.active_provider)
        self.active_provider = prov
        self.active_model = self.config_mgr.resolve_provider_model(prov, (model or "").strip() or None)
        self.config.provider = prov
        self.config.model = self.active_model
        if api_base is not None:
            self.config.api_base = api_base.strip().rstrip("/") or None
        elif not same_provider:
            self.config.api_base = None
        if api_key is not None:
            self.config.api_key = api_key.strip() or None
        self._custom_adapter = None
        if persist:
            self.config_mgr.set_provider_config(
                provider=prov,
                api_key=api_key,
                api_base=api_base,
                model=self.active_model,
                set_default=True,
            )

    def build_adapter(self, provider: str, model: str) -> BaseModelAdapter:
        key = self.config_mgr.resolve_api_key(provider, self.config.api_key)
        base = self.config_mgr.resolve_api_base(provider, self.config.api_base if provider == self.active_provider else None)
        if provider == "gemini":
            return GeminiAdapter(model=model, api_key=key, api_base=base)
        if provider == "anthropic":
            return AnthropicAdapter(model=model, api_key=key, api_base=base)
        if provider in ("openai", "openrouter", "deepseek", "groq", "nvidia", "custom"):
            if provider == "custom" and not base:
                raise ModelProviderError(
                    "Custom endpoint URL missing. Run `frontier config --provider custom --base-url <URL>` or `/endpoint <URL>`.",
                    retryable=False,
                )
            return OpenAICompatAdapter(provider_name=provider, model=model, api_key=key, api_base=base)
        if provider == "ollama":
            return OllamaAdapter(model=model, api_base=base or self.config.ollama_host)
        if provider == "unconfigured":
            raise ModelProviderError(
                "No LLM provider configured. Run `/provider` or `frontier config --provider <name> --key <KEY>`, "
                "set an API key environment variable, or start Ollama (`ollama serve`).",
                retryable=False,
            )
        raise ModelProviderError(f"Unknown model provider: '{provider}'")

    def _failover_candidates(self) -> List[tuple[str, str]]:
        """Ordered fallback chain if primary provider hits rate limit / outage."""
        candidates: List[tuple[str, str]] = []
        if self.active_provider != "unconfigured":
            candidates.append((self.active_provider, self.active_model))
        # Explicit custom endpoint should report its own diagnostics directly instead of
        # silently switching to a completely different cloud provider's default model.
        if self.active_provider == "custom":
            return candidates
        for prov in ("gemini", "anthropic", "openai", "openrouter", "deepseek", "groq", "nvidia"):
            if prov == self.active_provider:
                continue
            if self.config_mgr.resolve_api_key(prov):
                candidates.append((prov, DEFAULT_MODELS[prov]))
        if self.active_provider != "ollama" and probe_ollama(self.config.ollama_host):
            candidates.append(("ollama", DEFAULT_MODELS["ollama"]))
        if not candidates:
            candidates.append(("unconfigured", ""))
        return candidates

    def _wait_retry_countdown(
        self,
        reason: str,
        attempt_num: int,
        max_attempts: int,
        wait_seconds: float,
        status_cb: Optional[Callable[[str, str], None]],
        cancel_event: Optional[Any],
    ) -> None:
        deadline = time.monotonic() + max(0.0, wait_seconds)
        last_sec: Optional[int] = None
        while True:
            if cancel_event is not None and cancel_event.is_set():
                raise ModelProviderError("Turn cancelled by user (ESC).", retryable=False)
            rem = deadline - time.monotonic()
            if rem <= 0:
                break
            rem_sec = max(1, int(rem + 0.999))
            if status_cb is not None and rem_sec != last_sec:
                last_sec = rem_sec
                status_cb("retry", f"{reason} (attempt {attempt_num}/{max_attempts}), retrying in {rem_sec}s...")
            time.sleep(min(0.2, rem))

    def _call_with_retries(
        self,
        adapter: BaseModelAdapter,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]],
        effort: EffortLevel,
        max_retries: int,
        status_cb: Optional[Callable[[str, str], None]],
        cancel_event: Optional[Any],
        delays: tuple[float, ...],
    ) -> ModelResponse:
        last_err: Optional[ModelProviderError] = None
        for attempt in range(max(1, max_retries)):
            if cancel_event is not None and cancel_event.is_set():
                raise ModelProviderError("Turn cancelled by user (ESC).", retryable=False)
            try:
                chat_kwargs: Dict[str, Any] = {
                    "messages": messages,
                    "tools": tools,
                    "effort": effort,
                    "temperature": self.config.temperature,
                }
                if getattr(adapter, "supports_stream_callbacks", False):
                    chat_kwargs["status_cb"] = status_cb
                    chat_kwargs["cancel_event"] = cancel_event
                return adapter.chat(**chat_kwargs)
            except ModelProviderError as exc:
                last_err = exc
                if exc.retryable and attempt + 1 < max_retries:
                    wait_s = delays[min(attempt, len(delays) - 1)] if delays else 1.0
                    self._wait_retry_countdown(
                        reason=_format_retry_reason(exc),
                        attempt_num=attempt + 1,
                        max_attempts=max_retries,
                        wait_seconds=wait_s,
                        status_cb=status_cb,
                        cancel_event=cancel_event,
                    )
                    continue
                raise
        raise last_err or ModelProviderError("Model call failed after retries.")

    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: Optional[EffortLevel] = None,
        use_fast_model: bool = False,
        max_retries: int = 9,
        status_cb: Optional[Callable[[str, str], None]] = None,
        cancel_event: Optional[Any] = None,
        retry_delays: Optional[tuple[float, ...] | List[float]] = None,
    ) -> ModelResponse:
        effective_effort = effort or self.config.effort
        delays = tuple(retry_delays) if retry_delays is not None else _DEFAULT_RETRY_DELAYS

        if self._custom_adapter is not None:
            return self._call_with_retries(
                adapter=self._custom_adapter,
                messages=messages,
                tools=tools,
                effort=effective_effort,
                max_retries=max_retries,
                status_cb=status_cb,
                cancel_event=cancel_event,
                delays=delays,
            )

        candidates = self._failover_candidates()
        if use_fast_model and self.config.fast_model:
            candidates[0] = (self.active_provider, self.config.fast_model)

        first_err: Optional[ModelProviderError] = None
        for idx, (prov, model_name) in enumerate(candidates):
            adapter = self.build_adapter(prov, model_name)
            try:
                resp = self._call_with_retries(
                    adapter=adapter,
                    messages=messages,
                    tools=tools,
                    effort=effective_effort,
                    max_retries=max_retries,
                    status_cb=status_cb,
                    cancel_event=cancel_event,
                    delays=delays,
                )
                if idx > 0:
                    self.active_provider, self.active_model = prov, model_name
                return resp
            except ModelProviderError as e:
                if first_err is None:
                    first_err = e
                # Non-retryable client/model/endpoint errors (e.g. 400, 404, 410) or ESC cancel fail fast without hiding behind failover
                if not e.retryable:
                    raise first_err or e

        raise first_err or ModelProviderError("No available LLM providers succeeded.")
