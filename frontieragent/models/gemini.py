"""Native Google Gemini REST API adapter (zero external dependencies)."""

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
    stream_json_events,
)


_GEMINI_EFFORT_BUDGETS: Dict[EffortLevel, int] = {
    EffortLevel.LOW: 512,
    EffortLevel.MEDIUM: 2048,
    EffortLevel.HIGH: 8192,
    EffortLevel.XHIGH: 16384,
}


class GeminiAdapter(BaseModelAdapter):
    """Calls Gemini Developer REST API with native function calling, vision, and thought extraction."""

    provider_name = "gemini"
    supports_stream_callbacks = True

    def __init__(
        self,
        model: str = "gemini-2.5-flash",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
    ):
        super().__init__(model=model, api_key=api_key, api_base=api_base or "https://generativelanguage.googleapis.com/v1beta")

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
            raise ModelProviderError("Missing GEMINI_API_KEY for Gemini provider.", retryable=False)

        system_parts: List[Dict[str, Any]] = []
        contents: List[Dict[str, Any]] = []

        # Map call_id -> tool name for Gemini functionResponse format
        id_to_name: Dict[str, str] = {}
        for m in messages:
            for tc in m.tool_calls:
                id_to_name[tc.id] = tc.name

        for msg in messages:
            if msg.role == "system":
                if msg.content:
                    system_parts.append({"text": msg.content})
                continue

            if msg.role == "tool":
                fn_name = msg.tool_name or id_to_name.get(msg.tool_call_id or "", "tool")
                fn_resp_part = {
                    "functionResponse": {
                        "name": fn_name,
                        "response": {"output": msg.content},
                    }
                }
                if (
                    contents
                    and contents[-1].get("role") == "user"
                    and contents[-1].get("parts")
                    and "functionResponse" in contents[-1]["parts"][0]
                ):
                    contents[-1]["parts"].append(fn_resp_part)
                else:
                    contents.append({"role": "user", "parts": [fn_resp_part]})
                continue

            role = "model" if msg.role == "assistant" else "user"
            parts: List[Dict[str, Any]] = []

            if msg.content:
                parts.append({"text": msg.content})

            for att in msg.attachments:
                if att.media_kind in ("image", "audio", "video", "pdf"):
                    parts.append({
                        "inlineData": {
                            "mimeType": att.mime_type,
                            "data": att.to_base64(),
                        }
                    })
                else:
                    parts.append({
                        "text": f"[Attached file: {att.label} ({att.mime_type})]\n{att.to_text_preview()}"
                    })

            m_lower = self.model.lower()
            requires_sig = any(tok in m_lower for tok in ("gemini-3", "gemini-4", "2.5", "thinking"))
            for tc_idx, tc in enumerate(msg.tool_calls):
                fc_part: Dict[str, Any] = {
                    "functionCall": {
                        "name": tc.name,
                        "args": tc.arguments,
                    }
                }
                if tc.thought_signature:
                    fc_part["thoughtSignature"] = tc.thought_signature
                elif tc_idx == 0 and requires_sig:
                    fc_part["thoughtSignature"] = "skip_thought_signature_validator"
                parts.append(fc_part)

            if parts:
                contents.append({"role": role, "parts": parts})

        payload: Dict[str, Any] = {
            "contents": contents,
            "generationConfig": {
                "temperature": temperature,
            },
        }
        if system_parts:
            payload["systemInstruction"] = {"parts": system_parts}

        if "2.5" in self.model or "thinking" in self.model.lower():
            payload["generationConfig"]["thinkingConfig"] = {
                "thinkingBudget": _GEMINI_EFFORT_BUDGETS.get(effort, 4096),
                "includeThoughts": True,
            }

        if tools:
            declarations = []
            for t in tools:
                fn = t.get("function", t)
                declarations.append({
                    "name": fn["name"],
                    "description": fn.get("description", ""),
                    "parameters": fn.get("parameters", {"type": "object", "properties": {}}),
                })
            payload["tools"] = [{"functionDeclarations": declarations}]

        url = f"{self.api_base.rstrip('/')}/models/{self.model}:generateContent?key={self.api_key}"
        stream_url = f"{self.api_base.rstrip('/')}/models/{self.model}:streamGenerateContent?alt=sse&key={self.api_key}"
        t0 = time.perf_counter()

        stream_text_chunks: List[str] = []
        stream_thought_chunks: List[str] = []
        stream_tool_calls: List[ToolCallRequest] = []
        stream_p_tok = 0
        stream_c_tok = 0
        stream_finish = "STOP"
        last_phase = ""

        def _emit_phase(phase: str, label: str) -> None:
            nonlocal last_phase
            if status_cb is not None and phase != last_phase:
                last_phase = phase
                status_cb(phase, label)

        def _on_sse(evt: Dict[str, Any]) -> None:
            nonlocal stream_p_tok, stream_c_tok, stream_finish
            u = evt.get("usageMetadata") or {}
            if u:
                stream_p_tok = int(u.get("promptTokenCount", stream_p_tok))
                stream_c_tok = int(u.get("candidatesTokenCount", 0)) + int(u.get("thoughtsTokenCount", 0))
            cands = evt.get("candidates") or []
            if not cands:
                return
            c0 = cands[0]
            if c0.get("finishReason"):
                stream_finish = str(c0.get("finishReason"))
            for p in c0.get("content", {}).get("parts", []):
                if "functionCall" in p:
                    _emit_phase("drafting", "Drafting tool call...")
                    fc = p["functionCall"]
                    sig = p.get("thoughtSignature") or p.get("thought_signature")
                    stream_tool_calls.append(
                        ToolCallRequest(
                            id=f"gem_{uuid.uuid4().hex[:8]}",
                            name=fc.get("name", ""),
                            arguments=fc.get("args", {}) or {},
                            thought_signature=str(sig) if sig else None,
                        )
                    )
                elif p.get("thought") and "text" in p:
                    _emit_phase("thinking", f"Reasoning ({self.model})...")
                    stream_thought_chunks.append(p["text"])
                elif "text" in p:
                    _emit_phase("generating", "Generating...")
                    stream_text_chunks.append(p["text"])

        raw: Optional[Dict[str, Any]]
        if status_cb is not None:
            try:
                raw = stream_json_events(stream_url, payload, on_event=_on_sse, cancel_event=cancel_event)
            except ModelProviderError as exc:
                if exc.status_code in (400, 404):
                    raw = post_json(url, payload)
                else:
                    raise
        else:
            raw = post_json(url, payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        if raw is None:
            return ModelResponse(
                content="".join(stream_text_chunks).strip(),
                thought="".join(stream_thought_chunks).strip(),
                tool_calls=stream_tool_calls,
                prompt_tokens=stream_p_tok,
                completion_tokens=stream_c_tok,
                cost_usd=estimate_cost_usd(self.model, stream_p_tok, stream_c_tok, self.provider_name),
                latency_ms=latency_ms,
                model=self.model,
                provider=self.provider_name,
                finish_reason=stream_finish,
            )

        candidates = raw.get("candidates", [])
        if not candidates:
            raise ModelProviderError(f"Gemini returned empty candidates: {json.dumps(raw)[:300]}")

        cand = candidates[0]
        parts_out = cand.get("content", {}).get("parts", [])

        text_chunks: List[str] = []
        thought_chunks: List[str] = []
        tool_calls: List[ToolCallRequest] = []

        for p in parts_out:
            if "functionCall" in p:
                fc = p["functionCall"]
                sig = p.get("thoughtSignature") or p.get("thought_signature")
                tool_calls.append(
                    ToolCallRequest(
                        id=f"gem_{uuid.uuid4().hex[:8]}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args", {}) or {},
                        thought_signature=str(sig) if sig else None,
                    )
                )
            elif p.get("thought") and "text" in p:
                thought_chunks.append(p["text"])
            elif "text" in p:
                text_chunks.append(p["text"])

        usage = raw.get("usageMetadata", {})
        p_tok = int(usage.get("promptTokenCount", 0))
        c_tok = int(usage.get("candidatesTokenCount", 0)) + int(usage.get("thoughtsTokenCount", 0))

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
            finish_reason=str(cand.get("finishReason", "STOP")),
        )
