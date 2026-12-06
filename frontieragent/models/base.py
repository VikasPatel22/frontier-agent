"""Base LLM adapter, shared stdlib HTTP JSON client, and token cost telemetry."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request


def _redact_url_secret(url: str) -> str:
    """Strip query API keys (e.g. ?key=...) before surfacing URLs in error messages."""
    return re.sub(r'([?&]key=)[^&\s]+', r'\1***', url)
from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..types import EffortLevel, LLMMessage, ModelResponse


class ModelProviderError(RuntimeError):
    """Raised when an upstream LLM provider fails or rejects a request."""

    def __init__(self, message: str, status_code: Optional[int] = None, retryable: bool = False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable


# Approximate USD per 1M tokens (input_per_m, output_per_m) for telemetry estimates
_COST_TABLE: Dict[str, Tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.0-flash": (0.10, 0.40),
    "gpt-4o": (2.50, 10.00),
    "gpt-4o-mini": (0.15, 0.60),
    "o3-mini": (1.10, 4.40),
    "claude-3-7-sonnet": (3.00, 15.00),
    "claude-3-5-sonnet": (3.00, 15.00),
    "claude-3-5-haiku": (0.80, 4.00),
    "deepseek-chat": (0.27, 1.10),
    "deepseek-reasoner": (0.55, 2.19),
    "llama-3.3-70b": (0.59, 0.79),
}


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int, provider: str = "") -> float:
    """Calculate approximate USD spend for telemetry display."""
    if provider == "ollama":
        return 0.0
    m_lower = model.lower()
    in_rate, out_rate = (1.00, 4.00)
    for key, rates in _COST_TABLE.items():
        if key in m_lower:
            in_rate, out_rate = rates
            break
    return (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000.0


def post_json(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 90.0,
) -> Dict[str, Any]:
    """Perform pure-stdlib JSON POST with normalized retry classification."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {"Content-Type": "application/json", "User-Agent": "FrontierAgent/0.1.0"}
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw)
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        retryable = e.code in (408, 429, 500, 502, 503, 504, 529)
        safe_url = _redact_url_secret(url)
        raise ModelProviderError(
            f"HTTP {e.code} from {safe_url}: {err_body or e.reason}",
            status_code=e.code,
            retryable=retryable,
        ) from e
    except urllib.error.URLError as e:
        raise ModelProviderError(f"Network error contacting {_redact_url_secret(url)}: {e.reason}", retryable=True) from e
    except TimeoutError as e:
        raise ModelProviderError(f"Request timed out contacting {_redact_url_secret(url)}", retryable=True) from e
    except json.JSONDecodeError as e:
        raise ModelProviderError(f"Invalid JSON response from {_redact_url_secret(url)}: {e}", retryable=False) from e


def stream_json_events(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]] = None,
    timeout: float = 90.0,
    on_event: Optional[Callable[[Dict[str, Any]], None]] = None,
    cancel_event: Optional[Any] = None,
) -> Optional[Dict[str, Any]]:
    """POST JSON and consume SSE/NDJSON stream incrementally, or return full JSON if non-streaming."""
    body = json.dumps(payload).encode("utf-8")
    req_headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream, application/x-ndjson, application/json",
        "User-Agent": "FrontierAgent/0.2.0",
    }
    if headers:
        req_headers.update(headers)

    req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ctype = (resp.headers.get("Content-Type") or "").lower()
            is_sse = "text/event-stream" in ctype
            is_ndjson = "ndjson" in ctype or "stream+json" in ctype

            first_bytes = b""
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ModelProviderError("Turn cancelled by user (ESC).", retryable=False)
                line_bytes = resp.readline()
                if not line_bytes:
                    break
                if line_bytes.strip():
                    first_bytes = line_bytes
                    break

            if not first_bytes:
                return None

            first_text = first_bytes.decode("utf-8", errors="replace").strip()
            if not is_sse and not is_ndjson:
                if first_text.startswith(("data:", "event:", ":")):
                    is_sse = True
                else:
                    rest = resp.read().decode("utf-8", errors="replace")
                    raw = first_bytes.decode("utf-8", errors="replace") + rest
                    return json.loads(raw)

            def _dispatch_line(line: str) -> bool:
                s = line.strip()
                if not s or s.startswith(":") or s.startswith("event:"):
                    return True
                if s.startswith("data:"):
                    data_str = s[5:].strip()
                    if data_str == "[DONE]":
                        return False
                elif is_sse:
                    return True
                else:
                    data_str = s
                try:
                    evt = json.loads(data_str)
                except json.JSONDecodeError:
                    return True
                if isinstance(evt, dict) and on_event is not None:
                    on_event(evt)
                return True

            if not _dispatch_line(first_text):
                return None

            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ModelProviderError("Turn cancelled by user (ESC).", retryable=False)
                line_bytes = resp.readline()
                if not line_bytes:
                    break
                if not _dispatch_line(line_bytes.decode("utf-8", errors="replace")):
                    break
            return None
    except urllib.error.HTTPError as e:
        err_body = ""
        try:
            err_body = e.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        retryable = e.code in (408, 429, 500, 502, 503, 504, 529)
        safe_url = _redact_url_secret(url)
        raise ModelProviderError(
            f"HTTP {e.code} from {safe_url}: {err_body or e.reason}",
            status_code=e.code,
            retryable=retryable,
        ) from e
    except urllib.error.URLError as e:
        raise ModelProviderError(f"Network error contacting {_redact_url_secret(url)}: {e.reason}", retryable=True) from e
    except TimeoutError as e:
        raise ModelProviderError(f"Request timed out contacting {_redact_url_secret(url)}", retryable=True) from e
    except json.JSONDecodeError as e:
        raise ModelProviderError(f"Invalid JSON response from {_redact_url_secret(url)}: {e}", retryable=False) from e


def split_think_tags(text: str) -> Tuple[str, str]:
    """Extract <think>...</think> reasoning traces cleanly if embedded in model text."""
    import re
    thoughts: List[str] = []

    def _capture(match: re.Match[str]) -> str:
        thoughts.append(match.group(1).strip())
        return ""

    cleaned = re.sub(r"<think>(.*?)</think>", _capture, text, flags=re.DOTALL).strip()
    return "\n\n".join(thoughts).strip(), cleaned


class BaseModelAdapter(ABC):
    """Abstract provider interface normalizing chat + tool calling across LLMs."""

    provider_name: str = "base"
    supports_stream_callbacks: bool = False

    def __init__(self, model: str, api_key: Optional[str] = None, api_base: Optional[str] = None):
        self.model = model
        self.api_key = api_key
        self.api_base = api_base

    @abstractmethod
    def chat(
        self,
        messages: List[LLMMessage],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: EffortLevel = EffortLevel.HIGH,
        temperature: float = 0.2,
    ) -> ModelResponse:
        """Execute a single chat completion round with optional tool schemas."""
