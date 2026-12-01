"""Native Google Gemini REST API adapter (zero external dependencies)."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from ..types import EffortLevel, LLMMessage, ModelResponse, ToolCallRequest
from .base import BaseModelAdapter, ModelProviderError, estimate_cost_usd, post_json


_GEMINI_EFFORT_BUDGETS: Dict[EffortLevel, int] = {
    EffortLevel.LOW: 512,
    EffortLevel.MEDIUM: 2048,
    EffortLevel.HIGH: 8192,
    EffortLevel.XHIGH: 16384,
}


class GeminiAdapter(BaseModelAdapter):
    """Calls Gemini Developer REST API with native function calling, vision, and thought extraction."""

    provider_name = "gemini"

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
                contents.append({
                    "role": "user",
                    "parts": [{
                        "functionResponse": {
                            "name": fn_name,
                            "response": {"output": msg.content},
                        }
                    }],
                })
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

            for tc in msg.tool_calls:
                parts.append({
                    "functionCall": {
                        "name": tc.name,
                        "args": tc.arguments,
                    }
                })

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
        t0 = time.perf_counter()
        raw = post_json(url, payload)
        latency_ms = (time.perf_counter() - t0) * 1000.0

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
                tool_calls.append(
                    ToolCallRequest(
                        id=f"gem_{uuid.uuid4().hex[:8]}",
                        name=fc.get("name", ""),
                        arguments=fc.get("args", {}) or {},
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
