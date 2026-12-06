"""Core types, enums, and state models for FrontierAgent."""

from __future__ import annotations

import base64
import mimetypes
import time
import uuid
from dataclasses import dataclass, field, asdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class AutonomyMode(str, Enum):
    """Interactive execution and human-in-the-loop approval policy."""
    SAFE = "safe"        # Auto-run reads/searches; confirm edits & shell commands
    AUTO = "auto"        # Auto-run reads, searches & workspace edits (checkpointed); confirm destructive shell
    PLAN = "plan"        # Read-only Explorer mode: synthesize and render plan without mutating disk
    YOLO = "yolo"        # Fully autonomous headless execution (for sandbox/CI)

    @classmethod
    def cycle(cls, current: "AutonomyMode") -> "AutonomyMode":
        order = [cls.SAFE, cls.AUTO, cls.PLAN, cls.YOLO]
        idx = order.index(current) if current in order else 0
        return order[(idx + 1) % len(order)]

    @property
    def description(self) -> str:
        mapping = {
            AutonomyMode.SAFE: "Safe mode: confirm edits & commands (shift+tab to cycle)",
            AutonomyMode.AUTO: "Auto mode: edits & safe commands auto-approved (shift+tab to cycle)",
            AutonomyMode.PLAN: "Plan mode: read-only analysis & roadmap synthesis (shift+tab to cycle)",
            AutonomyMode.YOLO: "Yolo mode: autonomous execution inside sandbox (shift+tab to cycle)",
        }
        return mapping.get(self, self.value)


class EffortLevel(str, Enum):
    """Reasoning budget / effort tier for compatible models."""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    XHIGH = "xhigh"

    @classmethod
    def cycle(cls, current: "EffortLevel") -> "EffortLevel":
        order = [cls.LOW, cls.MEDIUM, cls.HIGH, cls.XHIGH]
        idx = order.index(current) if current in order else 2
        return order[(idx + 1) % len(order)]


_EXT_MIME_FALLBACK: Dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".svg": "image/svg+xml",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".m4a": "audio/mp4",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
    ".pdf": "application/pdf",
}

MEDIA_EXTENSIONS = set(_EXT_MIME_FALLBACK.keys())


@dataclass
class Attachment:
    """Multimodal image, audio, video, PDF, or file attachment bound to a user prompt."""
    path: Optional[str] = None
    mime_type: str = "image/png"
    data_bytes: Optional[bytes] = None
    label: str = "attachment"
    is_image: bool = True

    @property
    def media_kind(self) -> str:
        mt = (self.mime_type or "").lower()
        if mt.startswith("image/"):
            return "image"
        if mt.startswith("audio/"):
            return "audio"
        if mt.startswith("video/"):
            return "video"
        if mt == "application/pdf":
            return "pdf"
        return "file"

    @property
    def size_bytes(self) -> int:
        if self.data_bytes is not None:
            return len(self.data_bytes)
        if self.path and Path(self.path).exists():
            return Path(self.path).stat().st_size
        return 0

    @property
    def size_human(self) -> str:
        b = self.size_bytes
        if b >= 1024 * 1024:
            return f"{b / (1024 * 1024):.1f} MB"
        return f"{max(1, round(b / 1024))} KB"

    @property
    def size_kb(self) -> str:
        return self.size_human

    def to_base64(self) -> str:
        raw = self.data_bytes
        if raw is None and self.path and Path(self.path).exists():
            raw = Path(self.path).read_bytes()
        return base64.b64encode(raw or b"").decode("ascii")

    def to_text_preview(self, max_chars: int = 12000) -> str:
        raw = self.data_bytes
        if raw is None and self.path and Path(self.path).exists():
            raw = Path(self.path).read_bytes()
        return (raw or b"").decode("utf-8", errors="replace")[:max_chars]

    @classmethod
    def from_path(cls, file_path: str) -> "Attachment":
        p = Path(file_path).resolve()
        ext = p.suffix.lower()
        mime, _ = mimetypes.guess_type(str(p))
        mime_type = _EXT_MIME_FALLBACK.get(ext) or mime or "application/octet-stream"
        is_img = mime_type.startswith("image/")
        raw = p.read_bytes() if p.exists() and p.is_file() else b""
        return cls(
            path=str(p),
            mime_type=mime_type,
            data_bytes=raw,
            label=p.name,
            is_image=is_img,
        )


def format_attachments_summary(attachments: List[Attachment]) -> str:
    """Format multi-media counts & total human size cleanly (e.g. '2 image(s), 1 video (1.2 MB)')."""
    counts: Dict[str, int] = {}
    total_b = 0
    for att in attachments:
        kind = att.media_kind
        counts[kind] = counts.get(kind, 0) + 1
        total_b += att.size_bytes

    noun_map = {
        "image": ("image(s)", "image(s)"),
        "audio": ("audio", "audio files"),
        "video": ("video", "videos"),
        "pdf": ("PDF", "PDFs"),
        "file": ("file", "files"),
    }
    parts: List[str] = []
    for k, cnt in counts.items():
        sing, plur = noun_map.get(k, (k, f"{k}s"))
        parts.append(f"{cnt} {sing if cnt == 1 else plur}")

    size_str = f"{total_b / (1024 * 1024):.1f} MB" if total_b >= 1024 * 1024 else f"{max(1, round(total_b / 1024))} KB"
    return f"{', '.join(parts)} ({size_str})"


@dataclass
class ToolCallRequest:
    """Structured tool invocation requested by an LLM."""
    id: str
    name: str
    arguments: Dict[str, Any] = field(default_factory=dict)
    thought_signature: Optional[str] = None


@dataclass
class LLMMessage:
    """Provider-agnostic conversational turn message."""
    role: str  # "system", "user", "assistant", "tool"
    content: str = ""
    thought: Optional[str] = None
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    tool_name: Optional[str] = None
    attachments: List[Attachment] = field(default_factory=list)
    timestamp: float = field(default_factory=time.time)


@dataclass
class ModelResponse:
    """Normalized LLM output across Gemini, OpenAI, Anthropic, and Ollama."""
    content: str = ""
    thought: str = ""
    tool_calls: List[ToolCallRequest] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    model: str = ""
    provider: str = ""
    finish_reason: str = "stop"


@dataclass
class AgentActionRecord:
    """Single executed tool step captured for UI coalescing and auditing."""
    step_index: int
    tool_name: str
    category: str  # "read", "search", "edit", "command", "verify", "checkpoint", "skill"
    summary: str
    target: str = ""
    success: bool = True
    duration_ms: float = 0.0
    detail: str = ""
    additions: int = 0
    deletions: int = 0


@dataclass
class PlanNode:
    """Hierarchical DAG node for dynamic planning & repair."""
    id: str
    title: str
    role: str = "implementer"  # explorer, implementer, verifier
    status: str = "pending"    # pending, in_progress, blocked, done, failed, skipped
    depends_on: List[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class GroundingAuditSummary:
    """Consolidated GroundAnchor audit result for a finalized turn."""
    checked: bool = False
    is_grounded: bool = True
    grounding_score: float = 1.0
    risk_level: str = "verified"
    contradictions: List[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class TurnRewindPoint:
    """Per-turn rewind anchor linking chat indices, checkpoints, and line-diff totals."""
    turn_number: int
    user_prompt: str
    timestamp: float = field(default_factory=time.time)
    message_index_before: int = 0
    completed_turns_before: int = 0
    checkpoint_id: str = ""
    total_cost_before: float = 0.0
    total_tokens_before: int = 0
    lines_added: int = 0
    lines_removed: int = 0
    commands_run: List[str] = field(default_factory=list)
    files_touched: List[str] = field(default_factory=list)


@dataclass
class TurnResult:
    """Complete result returned after an autonomous agent turn."""
    turn_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    user_prompt: str = ""
    final_answer: str = ""
    thought_text: str = ""
    thought_duration_s: float = 0.0
    actions: List[AgentActionRecord] = field(default_factory=list)
    tasks: List[Dict[str, str]] = field(default_factory=list)
    modified_files: List[str] = field(default_factory=list)
    grounding: GroundingAuditSummary = field(default_factory=GroundingAuditSummary)
    circuit_tripped: bool = False
    interventions: List[str] = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    duration_s: float = 0.0
    cancelled: bool = False
    error: Optional[str] = None


@dataclass
class AgentConfig:
    """Runtime configuration for FrontierAgent."""
    provider: str = "auto"  # "auto", "gemini", "openai", "openrouter", "anthropic", "deepseek", "groq", "ollama"
    model: str = ""
    fast_model: str = ""    # Optional lighter model for exploration/compaction
    effort: EffortLevel = EffortLevel.HIGH
    mode: AutonomyMode = AutonomyMode.AUTO
    theme: str = "cyberpunk"
    use_docker: bool = False
    enable_grounding: bool = True
    grounding_threshold: float = 0.65
    auto_compact: bool = True
    max_steps: int = 60
    non_interactive: bool = False
    max_cost_usd: float = 5.00
    max_context_tokens: int = 0  # 0 = auto-resolve active model's context window
    custom_skills_path: Optional[str] = None
    api_base: Optional[str] = None
    api_key: Optional[str] = None
    ollama_host: str = "http://localhost:11434"
    temperature: float = 0.2
