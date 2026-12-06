"""Unified OpenAI-compatible Chat Completions REST adapter (OpenAI, OpenRouter, DeepSeek, Groq, vLLM)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Callable, Dict, List, Optional

from ..types import EffortLevel, LLMMessage, ModelResponse, ToolCallRequest
from .base import (
    BaseModelAdapter,
    ModelProviderError,
    estimate_cost_usd,
    post_json,
    split_think_tags,
    stream_json_events,
)


PROVIDER_DEFAULT_BASES: Dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
}


class OpenAICompatAdapter(BaseModelAdapter):
    """Calls any OpenAI-compatible /chat/completions endpoint using pure stdlib."""

    supports_stream_callbacks: bool = True

    def __init__(
        self,
        provider_name: str = "openai",
        model: str = "gpt-4o",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        self.provider_name = provider_name
        base = api_base or PROVIDER_DEFAULT_BASES.get(provider_name, "https://api.openai.com/v1")
        super().__init__(model=model, api_key=api_key, api_base=base)

    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: EffortLevel = EffortLevel.HIGH,
        temperature: float = 0.2,
        status_cb: Optional[Callable[[str, str], None]] = None,
        cancel_event: Optional[Any] = None,
    ) -> ModelResponse:
        if not self.api_key and (
            self.provider_name in ("openai", "openrouter", "deepseek", "groq")
            or (self.provider_name == "nvidia" and "nvidia.com" in (self.api_base or ""))
        ):
            raise ModelProviderError(f"Missing API key for provider '{self.provider_name}'.", retryable=False)

        formatted_msgs: List[Dict[str, Any]] = []
        for msg in messages:
            if msg.role == "tool":
                formatted_msgs.append({
                    "role": "tool",
                    "tool_call_id": msg.tool_call_id or "call_0",
                    "content": msg.content,
                })
                continue

            entry: Dict[str, Any] = {"role": msg.role}
            if msg.attachments:
                blocks: List[Dict[str, Any]] = []
                if msg.content:
                    blocks.append({"type": "text", "text": msg.content})
                for att in msg.attachments:
                    kind = att.media_kind
                    if kind == "image":
                        blocks.append({
                            "type": "image_url",
                            "image_url": {"url": f"data:{att.mime_type};base64,{att.to_base64()}"},
                        })
                    elif kind == "audio" and att.mime_type in ("audio/wav", "audio/mpeg", "audio/x-wav"):
                        fmt = "wav" if "wav" in att.mime_type else "mp3"
                        blocks.append({
                            "type": "input_audio",
                            "input_audio": {"data": att.to_base64(), "format": fmt},
                        })
                    elif kind == "file":
                        blocks.append({
                            "type": "text",
                            "text": f"[Attached file: {att.label} ({att.mime_type})]\n{att.to_text_preview()}",
                        })
                    else:
                        blocks.append({
                            "type": "text",
                            "text": f"[Attached {kind}: {att.label} ({att.mime_type}, {att.size_human}) — note: use `/model gemini` for native video/PDF/multi-format media inputs]",
                        })
                entry["content"] = blocks
            else:
                entry["content"] = msg.content

            if msg.tool_calls:
                is_gem_route = any(
                    tok in (self.model or "").lower()
                    for tok in ("gemini-2.5", "gemini-3", "gemini-4", "gemini-5", "gemini/", "thinking")
                )
                tc_out: List[Dict[str, Any]] = []
                for tc_idx, tc in enumerate(msg.tool_calls):
                    tc_obj: Dict[str, Any] = {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    if tc.thought_signature:
                        tc_obj["extra_content"] = {"google": {"thought_signature": tc.thought_signature}}
                    elif tc_idx == 0 and is_gem_route:
                        tc_obj["extra_content"] = {"google": {"thought_signature": "skip_thought_signature_validator"}}
                    tc_out.append(tc_obj)
                entry["tool_calls"] = tc_out
            formatted_msgs.append(entry)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": formatted_msgs,
        }
        if not self.model.startswith(("o1", "o3", "o4")):
            payload["temperature"] = temperature
        else:
            payload["reasoning_effort"] = "high" if effort == EffortLevel.XHIGH else effort.value

        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers: Dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.provider_name == "openrouter":
            headers["HTTP-Referer"] = "https://github.com/VikasPatel22/frontier-agent"
            headers["X-Title"] = "FrontierAgent"

        base_clean = self.api_base.rstrip("/")
        url = base_clean if base_clean.endswith("/chat/completions") else f"{base_clean}/chat/completions"
        if status_cb is not None:
            payload["stream"] = True
            payload["stream_options"] = {"include_usage": True}

        t0 = time.perf_counter()
        stream_content_parts: List[str] = []
        stream_thought_parts: List[str] = []
        stream_tc_map: Dict[int, Dict[str, Any]] = {}
        stream_usage: Dict[str, Any] = {}
        stream_finish_reason = "stop"
        last_phase = ""

        def _emit_phase(phase: str, label: str) -> None:
            nonlocal last_phase
            if status_cb is not None and phase != last_phase:
                last_phase = phase
                status_cb(phase, label)

        def _on_sse(evt: Dict[str, Any]) -> None:
            nonlocal stream_finish_reason
            usage_blk = evt.get("usage")
            if isinstance(usage_blk, dict) and usage_blk:
                stream_usage.update(usage_blk)
            ch_list = evt.get("choices") or []
            if not ch_list:
                return
            ch0 = ch_list[0]
            if ch0.get("finish_reason"):
                stream_finish_reason = str(ch0.get("finish_reason"))
            delta = ch0.get("delta") or {}
            if not isinstance(delta, dict):
                return

            r_chunk = delta.get("reasoning_content") or delta.get("reasoning") or delta.get("thought") or ""
            if r_chunk:
                stream_thought_parts.append(str(r_chunk))
                _emit_phase("thinking", f"Reasoning ({self.model})...")

            tc_deltas = delta.get("tool_calls") or []
            if tc_deltas:
                _emit_phase("drafting", "Drafting tool call...")
                for tc_d in tc_deltas:
                    idx = int(tc_d.get("index", 0))
                    entry = stream_tc_map.setdefault(idx, {"id": "", "name": "", "arg_parts": [], "thought_signature": None})
                    if tc_d.get("id"):
                        entry["id"] = str(tc_d["id"])
                    extra = tc_d.get("extra_content")
                    if isinstance(extra, dict):
                        g_extra = extra.get("google")
                        if isinstance(g_extra, dict) and g_extra.get("thought_signature"):
                            entry["thought_signature"] = str(g_extra["thought_signature"])
                    elif tc_d.get("thought_signature"):
                        entry["thought_signature"] = str(tc_d["thought_signature"])
                    fn_d = tc_d.get("function") or {}
                    if fn_d.get("name"):
                        entry["name"] += str(fn_d["name"])
                    if fn_d.get("arguments") is not None:
                        entry["arg_parts"].append(str(fn_d["arguments"]))

            c_val = delta.get("content")
            if isinstance(c_val, list):
                c_chunk = "".join(
                    str(b.get("text", "")) if isinstance(b, dict) else str(b)
                    for b in c_val
                )
            else:
                c_chunk = str(c_val or "")
            if c_chunk:
                stream_content_parts.append(c_chunk)
                joined = "".join(stream_content_parts)
                if "<think>" in joined and "</think>" not in joined:
                    _emit_phase("thinking", f"Reasoning ({self.model})...")
                else:
                    _emit_phase("generating", "Generating...")

        def _send(req_payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
            if status_cb is not None and req_payload.get("stream"):
                return stream_json_events(
                    url,
                    req_payload,
                    headers=headers,
                    on_event=_on_sse,
                    cancel_event=cancel_event,
                )
            return post_json(url, req_payload, headers=headers)

        try:
            raw = _send(payload)
        except ModelProviderError as exc:
            # Compatibility fallback for custom/reasoning endpoints that reject optional params (temperature, tool_choice, tools, stream)
            if exc.status_code == 400:
                msg_l = str(exc).lower()
                retry_payload = dict(payload)
                changed = False
                if "stream_options" in msg_l and "stream_options" in retry_payload:
                    retry_payload.pop("stream_options", None)
                    changed = True
                if "stream" in msg_l and "stream" in retry_payload:
                    retry_payload.pop("stream", None)
                    retry_payload.pop("stream_options", None)
                    changed = True
                if "temperature" in msg_l and "temperature" in retry_payload:
                    retry_payload.pop("temperature", None)
                    changed = True
                if "reasoning_effort" in msg_l and "reasoning_effort" in retry_payload:
                    retry_payload.pop("reasoning_effort", None)
                    changed = True
                if "tool_choice" in msg_l and "tool_choice" in retry_payload:
                    retry_payload.pop("tool_choice", None)
                    changed = True
                elif ("tool" in msg_l or "function" in msg_l) and "tools" in retry_payload:
                    retry_payload.pop("tools", None)
                    retry_payload.pop("tool_choice", None)
                    changed = True
                if changed:
                    stream_content_parts.clear()
                    stream_thought_parts.clear()
                    stream_tc_map.clear()
                    raw = _send(retry_payload)
                else:
                    raise
            else:
                raise
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if raw is None:
            raw_content = "".join(stream_content_parts)
            reasoning_content = "".join(stream_thought_parts)
            tag_thought, cleaned_content = split_think_tags(raw_content)
            thought = reasoning_content or tag_thought
            tool_calls: List[ToolCallRequest] = []
            for idx in sorted(stream_tc_map.keys()):
                entry = stream_tc_map[idx]
                raw_args = "".join(entry["arg_parts"]) or "{}"
                try:
                    parsed_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                tool_calls.append(
                    ToolCallRequest(
                        id=entry["id"] or f"oai_{uuid.uuid4().hex[:8]}",
                        name=entry["name"],
                        arguments=parsed_args if isinstance(parsed_args, dict) else {},
                        thought_signature=entry.get("thought_signature"),
                    )
                )
            p_tok = int(stream_usage.get("prompt_tokens", 0))
            c_tok = int(stream_usage.get("completion_tokens", 0))
            return ModelResponse(
                content=cleaned_content,
                thought=thought,
                tool_calls=tool_calls,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                cost_usd=estimate_cost_usd(self.model, p_tok, c_tok, self.provider_name),
                latency_ms=latency_ms,
                model=self.model,
                provider=self.provider_name,
                finish_reason=stream_finish_reason,
            )

        choices = raw.get("choices", [])
        if not choices:
            raise ModelProviderError(f"{self.provider_name} returned no choices.")

        choice = choices[0]
        msg_out = choice.get("message", {})
        raw_content_val = msg_out.get("content")
        if isinstance(raw_content_val, list):
            raw_content = "".join(
                str(b.get("text", "")) if isinstance(b, dict) else str(b)
                for b in raw_content_val
            )
        else:
            raw_content = str(raw_content_val or "")
        reasoning_content = str(msg_out.get("reasoning_content") or msg_out.get("reasoning") or "")

        tag_thought, cleaned_content = split_think_tags(raw_content)
        thought = reasoning_content or tag_thought

        tool_calls: List[ToolCallRequest] = []
        for tc in msg_out.get("tool_calls", []) or []:
            fn = tc.get("function", {})
            raw_args = fn.get("arguments", "{}")
            try:
                parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
            except json.JSONDecodeError:
                parsed_args = {}
            sig = None
            extra = tc.get("extra_content")
            if isinstance(extra, dict):
                g_extra = extra.get("google")
                if isinstance(g_extra, dict) and g_extra.get("thought_signature"):
                    sig = str(g_extra["thought_signature"])
            if not sig and tc.get("thought_signature"):
                sig = str(tc["thought_signature"])
            tool_calls.append(
                ToolCallRequest(
                    id=tc.get("id") or f"oai_{uuid.uuid4().hex[:8]}",
                    name=fn.get("name", ""),
                    arguments=parsed_args,
                    thought_signature=sig,
                )
            )

        usage = raw.get("usage", {})
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))

        return ModelResponse(
            content=cleaned_content,
            thought=thought,
            tool_calls=tool_calls,
            prompt_tokens=p_tok,
            completion_tokens=c_tok,
            cost_usd=estimate_cost_usd(self.model, p_tok, c_tok, self.provider_name),
            latency_ms=latency_ms,
            model=self.model,
            provider=self.provider_name,
            finish_reason=str(choice.get("finish_reason", "stop")),
        )
