"""Native Anthropic Messages REST API adapter (zero external dependencies)."""

from __future__ import annotations

import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from ..types import EffortLevel, LLMMessage, ModelResponse, ToolCallRequest
from .base import (
    BaseModelAdapter,
    ModelProviderError,
    estimate_cost_usd,
    post_json,
    stream_json_events,
)


_ANTHROPIC_THINK_BUDGETS: Dict[EffortLevel, int] = {
    EffortLevel.LOW: 0,
    EffortLevel.MEDIUM: 2048,
    EffortLevel.HIGH: 4096,
    EffortLevel.XHIGH: 8192,
}


class AnthropicAdapter(BaseModelAdapter):
    """Calls Anthropic /v1/messages with native tool_use, extended thinking, and vision blocks."""

    provider_name = "anthropic"
    supports_stream_callbacks = True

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
        status_cb: Optional[Callable[[str, str], None]] = None,
        cancel_event: Optional[Any] = None,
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
        if status_cb is not None:
            payload["stream"] = True

        t0 = time.perf_counter()
        stream_text_chunks: List[str] = []
        stream_thought_chunks: List[str] = []
        stream_blocks: Dict[int, Dict[str, Any]] = {}
        stream_p_tok = 0
        stream_c_tok = 0
        stream_stop = "end_turn"
        last_phase = ""

        def _emit_phase(phase: str, label: str) -> None:
            nonlocal last_phase
            if status_cb is not None and phase != last_phase:
                last_phase = phase
                status_cb(phase, label)

        def _on_sse(evt: Dict[str, Any]) -> None:
            nonlocal stream_p_tok, stream_c_tok, stream_stop
            etype = evt.get("type", "")
            if etype == "message_start":
                msg = evt.get("message") or {}
                stream_p_tok = int((msg.get("usage") or {}).get("input_tokens", stream_p_tok))
            elif etype == "content_block_start":
                idx = int(evt.get("index", 0))
                blk = evt.get("content_block") or {}
                btype = blk.get("type", "")
                if btype == "thinking":
                    _emit_phase("thinking", f"Reasoning ({self.model})...")
                elif btype == "tool_use":
                    _emit_phase("drafting", "Drafting tool call...")
                    stream_blocks[idx] = {
                        "id": blk.get("id") or f"ant_{uuid.uuid4().hex[:8]}",
                        "name": blk.get("name", ""),
                        "arg_parts": [],
                    }
                elif btype == "text":
                    _emit_phase("generating", "Generating...")
            elif etype == "content_block_delta":
                idx = int(evt.get("index", 0))
                delta = evt.get("delta") or {}
                dtype = delta.get("type", "")
                if dtype == "thinking_delta":
                    _emit_phase("thinking", f"Reasoning ({self.model})...")
                    stream_thought_chunks.append(delta.get("thinking", ""))
                elif dtype == "text_delta":
                    _emit_phase("generating", "Generating...")
                    stream_text_chunks.append(delta.get("text", ""))
                elif dtype == "input_json_delta":
                    _emit_phase("drafting", "Drafting tool call...")
                    if idx in stream_blocks:
                        stream_blocks[idx]["arg_parts"].append(delta.get("partial_json", ""))
            elif etype == "message_delta":
                u = evt.get("usage") or {}
                stream_c_tok = int(u.get("output_tokens", stream_c_tok))
                d = evt.get("delta") or {}
                if d.get("stop_reason"):
                    stream_stop = str(d["stop_reason"])

        if status_cb is not None:
            raw = stream_json_events(url, payload, headers=headers, on_event=_on_sse, cancel_event=cancel_event)
        else:
            raw = post_json(url, payload, headers=headers)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if raw is None:
            import json as _json
            stream_tcs: List[ToolCallRequest] = []
            for idx in sorted(stream_blocks.keys()):
                b = stream_blocks[idx]
                raw_json = "".join(b["arg_parts"]) or "{}"
                try:
                    parsed = _json.loads(raw_json)
                except _json.JSONDecodeError:
                    parsed = {}
                stream_tcs.append(
                    ToolCallRequest(
                        id=b["id"],
                        name=b["name"],
                        arguments=parsed if isinstance(parsed, dict) else {},
                    )
                )
            return ModelResponse(
                content="".join(stream_text_chunks).strip(),
                thought="".join(stream_thought_chunks).strip(),
                tool_calls=stream_tcs,
                prompt_tokens=stream_p_tok,
                completion_tokens=stream_c_tok,
                cost_usd=estimate_cost_usd(self.model, stream_p_tok, stream_c_tok, self.provider_name),
                latency_ms=latency_ms,
                model=self.model,
                provider=self.provider_name,
                finish_reason=stream_stop,
            )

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
