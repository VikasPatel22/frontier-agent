"""Hierarchical working scratchpad, episodic session trace, compaction, and evidence buffer."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional

from frontierharness import SessionManager, TokenBudget

from .types import (
    AgentActionRecord,
    Attachment,
    GroundingAuditSummary,
    LLMMessage,
    ToolCallRequest,
    TurnResult,
    TurnRewindPoint,
)


class AgentMemory:
    """
    Combines:
    - L1 Working Conversation Window (LLMMessage list)
    - L2 Persistent Episodic Trace via frontierharness.SessionManager (.frontier/sessions/<id>.jsonl)
    - L3 Verified Evidence Store (accumulated read/search observations per turn for GroundAnchor audit)
    """

    def __init__(
        self,
        workspace: Path,
        session_id: Optional[str] = None,
        max_context_tokens: int = 262144,
    ):
        self.workspace = workspace.resolve()
        self.sessions_dir = self.workspace / ".frontier" / "sessions"
        self.sessions_dir.mkdir(parents=True, exist_ok=True)
        resolved_max = max_context_tokens if max_context_tokens and max_context_tokens > 0 else 262144

        self.session = SessionManager(
            session_id=session_id or f"fa_{uuid.uuid4().hex[:10]}",
            storage_dir=self.sessions_dir,
            max_context_tokens=resolved_max,
        )
        self.messages: List[LLMMessage] = []
        self.turn_evidence_sources: List[str] = []
        self.episodic_lessons: List[str] = []
        self.completed_turns: List[TurnResult] = []
        self.rewind_points: List[TurnRewindPoint] = []
        self.last_reported_prompt_tokens: int = 0
        self.created_at: float = time.time()
        self._episodes_file = self.workspace / ".frontier" / "episodes.jsonl"

    @property
    def session_id(self) -> str:
        return self.session.session_id

    def set_max_context_tokens(self, max_tokens: int) -> None:
        """Dynamically update context budget ceiling to match active model's limit."""
        self.session.budget.max_context_tokens = max(1, int(max_tokens))

    @property
    def context_usage_ratio(self) -> float:
        text_len = sum(
            len(m.content)
            + len(m.thought or "")
            + sum(len(tc.name) + len(json.dumps(tc.arguments, default=str)) for tc in m.tool_calls)
            for m in self.messages
        )
        est_tokens = TokenBudget.estimate_tokens("x" * text_len)
        tokens = max(est_tokens, self.last_reported_prompt_tokens)
        max_tok = max(1, self.session.budget.max_context_tokens)
        return min(1.0, tokens / max_tok)

    def reset_turn_evidence(self) -> None:
        self.turn_evidence_sources.clear()

    def add_evidence(self, source_name: str, text: str) -> None:
        """Record verified source evidence read or fetched during a turn."""
        if not text:
            return
        trimmed = text[:6000]
        self.turn_evidence_sources.append(f"[{source_name}]\n{trimmed}")

    def add_message(self, msg: LLMMessage) -> None:
        self.messages.append(msg)
        self.session.append_event(
            f"msg_{msg.role}",
            {
                "role": msg.role,
                "content": msg.content[:4000],
                "tool_calls": [tc.name for tc in msg.tool_calls],
                "tool_name": msg.tool_name,
            },
        )

    def record_lesson(self, lesson: str) -> None:
        """Persist short resolved architectural/debugging lesson to L2 episodic store."""
        cleaned = lesson.strip()
        if not cleaned or cleaned in self.episodic_lessons:
            return
        self.episodic_lessons.append(cleaned)
        try:
            self._episodes_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self._episodes_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"session": self.session_id, "lesson": cleaned}) + "\n")
        except OSError:
            pass

    def load_recent_lessons(self, limit: int = 5) -> List[str]:
        if not self._episodes_file.exists():
            return []
        try:
            lines = self._episodes_file.read_text(encoding="utf-8", errors="replace").splitlines()
            lessons = []
            for ln in lines[-limit:]:
                try:
                    lessons.append(json.loads(ln).get("lesson", ""))
                except json.JSONDecodeError:
                    pass
            return [l for l in lessons if l]
        except OSError:
            return []

    def needs_compaction(self) -> bool:
        return self.context_usage_ratio >= 0.80 or len(self.messages) > 48

    def compact(self, keep_recent: int = 8) -> int:
        """Collapse older tool messages & logs into a high-density state summary."""
        self.session.compact(keep_recent_turns=max(2, keep_recent // 2))
        if len(self.messages) <= keep_recent + 1:
            return 0

        head_system = [m for m in self.messages[:1] if m.role == "system"]
        min_idx = len(head_system)
        split_idx = max(min_idx, len(self.messages) - keep_recent)

        # Avoid splitting an assistant(tool_calls)->tool sequence; align tail to a clean user boundary
        cand = split_idx
        while cand > min_idx and (
            self.messages[cand].role == "tool"
            or (self.messages[cand].role == "assistant" and self.messages[cand - 1].role == "user")
        ):
            cand -= 1
        if cand <= min_idx or self.messages[cand].role != "user":
            fwd = split_idx
            while fwd < len(self.messages) and self.messages[fwd].role != "user":
                fwd += 1
            cand = fwd if fwd < len(self.messages) else cand

        middle = self.messages[min_idx:cand]
        tail = self.messages[cand:]

        if not middle:
            return 0

        user_goals = [m.content[:200] for m in middle if m.role == "user" and m.content]
        tools_used = sorted({m.tool_name for m in middle if m.tool_name})
        files = self.session.modified_files

        summary_parts = ["[Compacted Context Summary]"]
        if user_goals:
            summary_parts.append("Prior goals: " + " | ".join(user_goals[-3:]))
        if tools_used:
            summary_parts.append("Tools invoked earlier: " + ", ".join(tools_used))
        if files:
            summary_parts.append("Files modified: " + ", ".join(files[-10:]))

        summary_msg = LLMMessage(role="assistant", content="\n".join(summary_parts))
        self.messages = head_system + [summary_msg] + tail
        self.last_reported_prompt_tokens = 0
        return len(middle)

    def clear(self) -> None:
        self.messages.clear()
        self.turn_evidence_sources.clear()
        self.completed_turns.clear()
        self.rewind_points.clear()
        self.last_reported_prompt_tokens = 0

    def _serialize_message(self, msg: LLMMessage) -> Dict[str, Any]:
        att_refs = [
            {"path": a.path, "mime_type": a.mime_type, "label": a.label, "is_image": a.is_image}
            for a in msg.attachments
            if a.path
        ]
        return {
            "role": msg.role,
            "content": msg.content,
            "thought": msg.thought,
            "tool_calls": [asdict(tc) for tc in msg.tool_calls],
            "tool_call_id": msg.tool_call_id,
            "tool_name": msg.tool_name,
            "attachments": att_refs,
            "timestamp": msg.timestamp,
        }

    def _deserialize_message(self, raw: Dict[str, Any]) -> LLMMessage:
        tcs = [
            ToolCallRequest(
                id=str(tc.get("id", "")),
                name=str(tc.get("name", "")),
                arguments=dict(tc.get("arguments") or {}),
                thought_signature=tc.get("thought_signature"),
            )
            for tc in (raw.get("tool_calls") or [])
        ]
        atts: List[Attachment] = []
        for a in raw.get("attachments") or []:
            ap = a.get("path")
            if ap and Path(ap).is_file():
                atts.append(Attachment.from_path(ap))
        return LLMMessage(
            role=str(raw.get("role", "user")),
            content=str(raw.get("content", "")),
            thought=raw.get("thought"),
            tool_calls=tcs,
            tool_call_id=raw.get("tool_call_id"),
            tool_name=raw.get("tool_name"),
            attachments=atts,
            timestamp=float(raw.get("timestamp", time.time())),
        )

    def _serialize_turn(self, turn: TurnResult) -> Dict[str, Any]:
        return {
            "turn_id": turn.turn_id,
            "user_prompt": turn.user_prompt,
            "final_answer": turn.final_answer,
            "thought_text": turn.thought_text,
            "thought_duration_s": turn.thought_duration_s,
            "actions": [asdict(a) for a in turn.actions],
            "modified_files": list(turn.modified_files),
            "grounding": asdict(turn.grounding),
            "circuit_tripped": turn.circuit_tripped,
            "interventions": list(turn.interventions),
            "prompt_tokens": turn.prompt_tokens,
            "completion_tokens": turn.completion_tokens,
            "cost_usd": turn.cost_usd,
            "duration_s": turn.duration_s,
            "cancelled": turn.cancelled,
            "error": turn.error,
        }

    def _deserialize_turn(self, raw: Dict[str, Any]) -> TurnResult:
        g_raw = raw.get("grounding") or {}
        actions = [AgentActionRecord(**a) for a in (raw.get("actions") or [])]
        return TurnResult(
            turn_id=str(raw.get("turn_id", uuid.uuid4().hex[:8])),
            user_prompt=str(raw.get("user_prompt", "")),
            final_answer=str(raw.get("final_answer", "")),
            thought_text=str(raw.get("thought_text", "")),
            thought_duration_s=float(raw.get("thought_duration_s", 0.0)),
            actions=actions,
            modified_files=list(raw.get("modified_files") or []),
            grounding=GroundingAuditSummary(
                checked=bool(g_raw.get("checked", False)),
                is_grounded=bool(g_raw.get("is_grounded", True)),
                grounding_score=float(g_raw.get("grounding_score", 1.0)),
                risk_level=str(g_raw.get("risk_level", "verified")),
                contradictions=list(g_raw.get("contradictions") or []),
                latency_ms=float(g_raw.get("latency_ms", 0.0)),
            ),
            circuit_tripped=bool(raw.get("circuit_tripped", False)),
            interventions=list(raw.get("interventions") or []),
            prompt_tokens=int(raw.get("prompt_tokens", 0)),
            completion_tokens=int(raw.get("completion_tokens", 0)),
            cost_usd=float(raw.get("cost_usd", 0.0)),
            duration_s=float(raw.get("duration_s", 0.0)),
            cancelled=bool(raw.get("cancelled", False)),
            error=raw.get("error"),
        )

    def save_snapshot(
        self,
        provider: str,
        model: str,
        total_cost_usd: float,
        total_tokens: int,
        global_sessions_dir: Optional[Path] = None,
    ) -> Optional[Path]:
        """Persist full session conversation, turn metrics, and rewind metadata for `/resume`."""
        if not self.completed_turns:
            return None

        preview = self.completed_turns[0].user_prompt.replace("\n", " ").strip()[:80]
        last_prompt = self.completed_turns[-1].user_prompt.replace("\n", " ").strip()[:80]
        payload = {
            "session_id": self.session_id,
            "workspace": str(self.workspace),
            "created_at": self.created_at,
            "updated_at": time.time(),
            "provider": provider,
            "model": model,
            "total_cost_usd": total_cost_usd,
            "total_tokens": total_tokens,
            "preview": preview,
            "last_prompt": last_prompt,
            "messages": [self._serialize_message(m) for m in self.messages[1:]],
            "completed_turns": [self._serialize_turn(t) for t in self.completed_turns],
            "rewind_points": [asdict(rp) for rp in self.rewind_points],
        }
        raw_json = json.dumps(payload, indent=2)
        ws_path = self.sessions_dir / f"{self.session_id}.state.json"
        try:
            self.sessions_dir.mkdir(parents=True, exist_ok=True)
            ws_path.write_text(raw_json, encoding="utf-8")
            if global_sessions_dir is not None:
                global_sessions_dir.mkdir(parents=True, exist_ok=True)
                (global_sessions_dir / f"{self.session_id}.json").write_text(raw_json, encoding="utf-8")
            return ws_path
        except OSError:
            return None

    def load_snapshot(
        self,
        state_path: Path,
        preserve_system_msg: Optional[LLMMessage] = None,
    ) -> Dict[str, Any]:
        """Restore saved session state, messages, completed turns, and rewind points."""
        data = json.loads(state_path.read_text(encoding="utf-8"))
        restored_id = str(data.get("session_id") or f"fa_{uuid.uuid4().hex[:10]}")
        self.session = SessionManager(
            session_id=restored_id,
            storage_dir=self.sessions_dir,
            max_context_tokens=self.session.budget.max_context_tokens,
        )
        self.created_at = float(data.get("created_at", time.time()))
        restored_msgs = [self._deserialize_message(m) for m in (data.get("messages") or [])]
        sys_head = [preserve_system_msg] if preserve_system_msg is not None else [m for m in self.messages[:1] if m.role == "system"]
        self.messages = sys_head + restored_msgs
        self.completed_turns = [self._deserialize_turn(t) for t in (data.get("completed_turns") or [])]
        self.rewind_points = [TurnRewindPoint(**rp) for rp in (data.get("rewind_points") or [])]
        self.turn_evidence_sources.clear()
        return data

    @staticmethod
    def list_saved_sessions(
        workspace: Path,
        global_sessions_dir: Optional[Path] = None,
    ) -> List[Dict[str, Any]]:
        """List all saved sessions newest-first across workspace and global `.frontier/sessions`."""
        ws_dir = workspace.resolve() / ".frontier" / "sessions"
        candidates: List[Path] = []
        if ws_dir.exists():
            candidates.extend(ws_dir.glob("*.state.json"))
        if global_sessions_dir is not None and global_sessions_dir.exists():
            candidates.extend(global_sessions_dir.glob("*.json"))

        by_id: Dict[str, Dict[str, Any]] = {}
        for p in candidates:
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                sid = str(data.get("session_id") or p.stem)
                upd = float(data.get("updated_at", p.stat().st_mtime))
                if sid not in by_id or upd > by_id[sid]["updated_at"]:
                    by_id[sid] = {
                        "session_id": sid,
                        "path": str(p),
                        "workspace": str(data.get("workspace", "")),
                        "updated_at": upd,
                        "provider": str(data.get("provider", "")),
                        "model": str(data.get("model", "")),
                        "turn_count": len(data.get("completed_turns") or []),
                        "preview": str(data.get("preview") or data.get("last_prompt") or "(empty session)"),
                        "total_cost_usd": float(data.get("total_cost_usd", 0.0)),
                    }
            except (OSError, json.JSONDecodeError, ValueError):
                continue

        return sorted(by_id.values(), key=lambda item: item["updated_at"], reverse=True)
