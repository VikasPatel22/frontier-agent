"""Native Anthropic Messages REST API adapter (zero external dependencies)."""

from __future__ import annotations

import time
import uuid
from typing import Any, Dict, List, Optional

from ..types import EffortLevel, LLMMessage, ModelResponse, ToolCallRequest
from .base import BaseModelAdapter, ModelProviderError, estimate_cost_usd, post_json


_ANTHROPIC_THINK_BUDGETS: Dict[EffortLevel, int] = {
    EffortLevel.LOW: 0,
    EffortLevel.MEDIUM: 2048,
    EffortLevel.HIGH: 4096,
    EffortLevel.XHIGH: 8192,
}


class AnthropicAdapter(BaseModelAdapter):
    """Calls Anthropic /v1/messages with native tool_use, extended thinking, and vision blocks."""

    provider_name = "anthropic"

    def __init__(
        self,
        model: str = "claude-3-7-sonnet-latest",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        super().__init__(model=model, api_key=api_key, api_base=api_base or "https://api.anthropic.com/v1")

    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: EffortLevel = EffortLevel.HIGH,
        temperature: float = 0.2,
    ) -> ModelResponse:
        if not self.api_key:
            raise ModelProviderError("Missing ANTHROPIC_API_KEY for Anthropic provider.", retryable=False)

        system_prompts: List[str] = []
        convo: List[Dict[str, Any]] = []

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_prompts.append(msg.content)
                continue

            if msg.role == "tool":
                tool_block = {
                    "type": "tool_result",
                    "tool_use_id": msg.tool_call_id or "call_0",
                    "content": msg.content,
                }
                # Merge sequential tool results into same user turn per Anthropic schema
                if convo and convo[-1]["role"] == "user" and isinstance(convo[-1]["content"], list):
                    convo[-1]["content"].append(tool_block)
                else:
                    convo.append({"role": "user", "content": [tool_block]})
                continue

            blocks: List[Dict[str, Any]] = []
            if msg.content:
                blocks.append({"type": "text", "text": msg.content})
            for att in msg.attachments:
                kind = att.media_kind
                if kind == "image":
                    blocks.append({
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": att.mime_type,
                            "data": att.to_base64(),
                        },
                    })
                elif kind == "pdf":
                    blocks.append({
                        "type": "document",
                        "source": {
                            "type": "base64",
                            "media_type": "application/pdf",
                            "data": att.to_base64(),
                        },
                    })
                elif kind == "file":
                    blocks.append({
                        "type": "text",
                        "text": f"[Attached file: {att.label} ({att.mime_type})]\n{att.to_text_preview()}",
                    })
                else:
                    blocks.append({
                        "type": "text",
                        "text": f"[Attached {kind}: {att.label} ({att.mime_type}, {att.size_human}) — note: Anthropic Messages API accepts image/PDF inline; switch to Gemini (`/model gemini`) for native audio/video]",
                    })
            for tc in msg.tool_calls:
                blocks.append({
                    "type": "tool_use",
                    "id": tc.id,
                    "name": tc.name,
                    "input": tc.arguments,
                })

            if blocks:
                convo.append({"role": msg.role, "content": blocks})

        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": 8192,
            "messages": convo,
            "temperature": temperature,
        }
        if system_prompts:
            payload["system"] = "\n\n".join(system_prompts)

        budget = _ANTHROPIC_THINK_BUDGETS.get(effort, 0)
        if budget > 0 and ("3-7" in self.model or "sonnet-4" in self.model or "opus-4" in self.model):
            payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
            payload["temperature"] = 1.0  # Required by Anthropic extended thinking

        if tools:
            anth_tools = []
            for t in tools:
                fn = t.get("function", t)
                anth_tools.append({
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "input_schema": fn.get("parameters", {"type": "object", "properties": {}}),
                })
            payload["tools"] = anth_tools

        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        url = f"{self.api_base.rstrip('/')}/messages"
        t0 = time.perf_counter()
        raw = post_json(url, payload, headers=headers)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text_chunks: List[str] = []
        thought_chunks: List[str] = []
        tool_calls: List[ToolCallRequest] = []

        for blk in raw.get("content", []):
            btype = blk.get("type")
            if btype == "thinking":
                thought_chunks.append(blk.get("thinking", ""))
            elif btype == "text":
                text_chunks.append(blk.get("text", ""))
            elif btype == "tool_use":
                tool_calls.append(
                    ToolCallRequest(
                        id=blk.get("id") or f"ant_{uuid.uuid4().hex[:8]}",
                        name=blk.get("name", ""),
                        arguments=blk.get("input", {}) or {},
                    )
                )

        usage = raw.get("usage", {})
        p_tok = int(usage.get("input_tokens", 0))
        c_tok = int(usage.get("output_tokens", 0))

        return ModelResponse(
            content="\n".join(text_chunks).strip(),
            thought="\n".join(thought_chunks).strip(),
            tool_calls=tool_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=estimate_cost_usd(self.model, p_tok, c_tok, self.provider_name),
            latency_ms=latency_ms,
            model=self.model,
            provider=self.provider_name,
            finish_reason=str(raw.get("stop_reason", "end_turn")),
        )
