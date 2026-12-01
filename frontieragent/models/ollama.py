"""Local Ollama offline REST adapter (/api/chat, zero dependencies)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from ..types import EffortLevel, LLMMessage, ModelResponse, ToolCallRequest
from .base import BaseModelAdapter, ModelProviderError, post_json, split_think_tags


class OllamaAdapter(BaseModelAdapter):
    """Connects directly to local Ollama daemon for zero-cost offline autonomy."""

    provider_name = "ollama"

    def __init__(
        self,
        model: str = "qwen2.5-coder:latest",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        super().__init__(model=model, api_key=api_key, api_base=api_base or "http://localhost:11434")

    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: EffortLevel = EffortLevel.HIGH,
        temperature: float = 0.2,
    ) -> ModelResponse:
        formatted: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                formatted.append({"role": "tool", "content": msg.content})
                continue

            text_content = msg.content
            images: List[str] = []
            extra_notes: List[str] = []
            for att in msg.attachments:
                kind = att.media_kind
                if kind == "image":
                    images.append(att.to_base64())
                elif kind == "file":
                    extra_notes.append(f"[Attached file: {att.label}]\n{att.to_text_preview()}")
                else:
                    extra_notes.append(f"[Attached {kind}: {att.label} ({att.mime_type}, {att.size_human})]")
            if extra_notes:
                text_content = (text_content + "\n\n" + "\n".join(extra_notes)).strip()

            entry: Dict[str, Any] = {"role": msg.role, "content": text_content}
            if images:
                entry["images"] = images

            if msg.tool_calls:
                entry["tool_calls"] = [
                    {"function": {"name": tc.name, "arguments": tc.arguments}}
                    for tc in msg.tool_calls
                ]
            formatted.append(entry)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": formatted,
            "stream": False,
            "options": {"temperature": temperature},
        }
        if tools:
            payload["tools"] = tools

        url = f"{self.api_base.rstrip('/')}/api/chat"
        t0 = time.perf_counter()
        raw = post_json(url, payload, timeout=180.0)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        msg_out = raw.get("message", {})
        if not msg_out and "error" in raw:
            raise ModelProviderError(f"Ollama error: {raw['error']}")

        raw_content = msg_out.get("content") or ""
        thinking_field = msg_out.get("thinking") or ""
        tag_thought, cleaned = split_think_tags(raw_content)

        tool_calls: List[ToolCallRequest] = []
        for tc in msg_out.get("tool_calls", []) or []:
            fn = tc.get("function", {})
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            tool_calls.append(
                ToolCallRequest(
                    id=f"oll_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=args or {},
                )
            )

        p_tok = int(raw.get("prompt_eval_count", 0))
        c_tok = int(raw.get("eval_count", 0))

        return ModelResponse(
            content=cleaned,
            thought=thinking_field or tag_thought,
            tool_calls=tool_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=0.0,
            latency_ms=latency_ms,
            model=self.model,
            provider=self.provider_name,
            finish_reason="stop",
        )
