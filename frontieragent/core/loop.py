"""Cognitive ReAct + Triad Execution Loop with LoopCircuit & GroundAnchor governance."""

from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from groundanchor import Verifier as GroundVerifier
from loopcircuit import CircuitBreaker, CircuitState

from ..memory import AgentMemory
from ..models.base import ModelProviderError
from ..models.router import CognitiveModelRouter
from ..tools.registry import UnifiedToolRegistry
from ..types import (
    AgentActionRecord,
    AgentConfig,
    Attachment,
    AutonomyMode,
    GroundingAuditSummary,
    LLMMessage,
    TurnResult,
)


def _tool_status_label(tool_name: str, args: Dict[str, Any]) -> str:
    """Map local tool execution to user-specified lifecycle phase verbs."""
    name = (tool_name or "").strip()
    if name in ("read_file", "grep_search", "find_files", "list_dir"):
        raw = str(args.get("path") or args.get("pattern") or args.get("query") or "workspace").strip()
        target = Path(raw).name if ("/" in raw or "\\" in raw) and Path(raw).name else raw
        if len(target) > 36:
            target = target[:33] + "..."
        return f"Inspecting {target or 'workspace'}..."
    if name in ("edit_file", "write_file"):
        raw = str(args.get("path") or "file").strip()
        target = Path(raw).name or raw
        if len(target) > 36:
            target = target[:33] + "..."
        return f"Patching {target}..."
    if name == "run_command":
        cmd = " ".join(str(args.get("command") or "").split())
        if len(cmd) > 42:
            cmd = cmd[:39] + "..."
        return f"Running {cmd}..." if cmd else "Running command..."
    if name in ("web_search", "web_scrape", "grounded_search"):
        q = " ".join(str(args.get("query") or args.get("url") or "").split())
        if len(q) > 38:
            q = q[:35] + "..."
        return f"Searching web ({q})..." if q else "Searching web ()..."
    if name == "browser_open":
        u = str(args.get("url") or "").strip()[:38]
        return f"Opening {u}..." if u else "Opening browser..."
    if name == "browser_snapshot":
        return "Inspecting page accessibility tree..."
    if name == "browser_act":
        return f"Acting on [{args.get('ref') or args.get('action') or 'page'}]..."
    if name == "browser_screenshot":
        return "Capturing browser screenshot..."
    if name == "browser_eval":
        return "Evaluating page DOM..."
    if name == "ask_user":
        return "Waiting for user selection..."
    if name == "update_tasks":
        return "Updating task checklist..."
    return f"Running {name}..."


class CognitiveLoop:
    """
    Executes multi-step autonomous reasoning + tool execution with:
    - Real-time steering queue injection (mid-turn user guidance)
    - Cooperative ESC cancellation
    - Microsecond-level loopcircuit anti-thrashing governance
    - Automatic context compaction
    - Pre-finalization GroundAnchor hallucination verification
    """

    def __init__(
        self,
        config: AgentConfig,
        router: CognitiveModelRouter,
        tools: UnifiedToolRegistry,
        memory: AgentMemory,
        context_limit: int = 262144,
    ):
        self.config = config
        self.router = router
        self.tools = tools
        self.memory = memory
        self.context_limit = max(1024, int(context_limit or config.max_context_tokens or 262144))
        self.ground_verifier = GroundVerifier(grounding_threshold=config.grounding_threshold)
        self.circuit = CircuitBreaker(
            max_steps=config.max_steps,
            max_cost_usd=config.max_cost_usd,
            max_tokens=self._compaction_token_trigger(),
            on_trip="intervene",
        )

    def _compaction_token_trigger(self) -> int:
        return max(1024, int(self.context_limit * 0.80))

    def set_max_context_tokens(self, limit: int) -> None:
        self.context_limit = max(1024, int(limit))
        self.circuit.max_tokens = self._compaction_token_trigger()

    def reset_circuit(self) -> None:
        self.circuit = CircuitBreaker(
            max_steps=self.config.max_steps,
            max_cost_usd=self.config.max_cost_usd,
            max_tokens=self._compaction_token_trigger(),
            on_trip="intervene",
        )

    def run_turn(
        self,
        user_prompt: str,
        attachments: Optional[List[Attachment]] = None,
        status_cb: Optional[Callable[[str, str], None]] = None,
        action_cb: Optional[Callable[[AgentActionRecord], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        steering_queue: Optional[queue.Queue] = None,
        ephemeral_context: str = "",
    ) -> TurnResult:
        t0 = time.perf_counter()
        result = TurnResult(user_prompt=user_prompt)
        self.memory.reset_turn_evidence()
        self.reset_circuit()

        user_msg = LLMMessage(role="user", content=user_prompt, attachments=list(attachments or []))
        self.memory.add_message(user_msg)

        thought_chunks: List[str] = []
        thought_time_s = 0.0
        modified_set = set()

        for step_idx in range(1, self.config.max_steps + 1):
            if cancel_event and cancel_event.is_set():
                result.cancelled = True
                result.final_answer = "Turn cancelled by user (ESC)."
                break

            # Drain any live steering messages sent mid-turn by user
            if steering_queue is not None:
                steers: List[str] = []
                while True:
                    try:
                        steers.append(str(steering_queue.get_nowait()))
                    except queue.Empty:
                        break
                if steers:
                    combined = "\n".join(f"[Live user steering]: {s}" for s in steers)
                    self.memory.add_message(LLMMessage(role="user", content=combined))

            if self.config.auto_compact and self.memory.needs_compaction():
                if status_cb:
                    status_cb("compact", "Compacting context...")
                self.memory.compact()

            if status_cb:
                status_cb("connecting", f"Connecting to {self.router.active_model}...")

            def _build_req_messages() -> List[LLMMessage]:
                msgs = list(self.memory.messages)
                if ephemeral_context and msgs:
                    if msgs[0].role == "system":
                        msgs[0] = LLMMessage(
                            role="system",
                            content=f"{msgs[0].content}\n\n{ephemeral_context}",
                        )
                    else:
                        msgs.insert(0, LLMMessage(role="system", content=ephemeral_context))
                return msgs

            schemas = self.tools.get_schemas(mode=self.config.mode)
            req_messages = _build_req_messages()

            t_llm = time.perf_counter()
            try:
                llm_resp = self.router.chat(
                    messages=req_messages,
                    tools=schemas,
                    effort=self.config.effort,
                    status_cb=status_cb,
                    cancel_event=cancel_event,
                )
            except ModelProviderError as exc:
                if cancel_event and cancel_event.is_set():
                    result.cancelled = True
                    result.final_answer = "Turn cancelled by user (ESC)."
                    break
                err_low = str(exc).lower()
                is_ctx_overflow = any(
                    kw in err_low
                    for kw in (
                        "context length",
                        "maximum context",
                        "context window",
                        "too many tokens",
                        "token limit",
                        "prompt is too long",
                        "exceeds the maximum",
                    )
                )
                if self.config.auto_compact and is_ctx_overflow and self.memory.compact(keep_recent=4) > 0:
                    if status_cb:
                        status_cb("compact", "Compacting context...")
                    if status_cb:
                        status_cb("connecting", f"Connecting to {self.router.active_model}...")
                    llm_resp = self.router.chat(
                        messages=_build_req_messages(),
                        tools=schemas,
                        effort=self.config.effort,
                        status_cb=status_cb,
                        cancel_event=cancel_event,
                    )
                else:
                    raise
            thought_time_s += time.perf_counter() - t_llm
            if llm_resp.prompt_tokens > 0:
                self.memory.last_reported_prompt_tokens = llm_resp.prompt_tokens

            result.prompt_tokens += llm_resp.prompt_tokens
            result.completion_tokens += llm_resp.completion_tokens
            result.cost_usd += llm_resp.cost_usd

            if llm_resp.thought:
                thought_chunks.append(llm_resp.thought)

            self.memory.add_message(
                LLMMessage(
                    role="assistant",
                    content=llm_resp.content,
                    thought=llm_resp.thought,
                    tool_calls=llm_resp.tool_calls,
                )
            )

            # Finalize if no more tool calls requested
            if not llm_resp.tool_calls:
                result.final_answer = llm_resp.content
                break

            # Execute requested tool calls
            step_tokens = llm_resp.prompt_tokens + llm_resp.completion_tokens
            step_cost = llm_resp.cost_usd
            for tc_idx, tc in enumerate(llm_resp.tool_calls):
                if cancel_event and cancel_event.is_set():
                    result.cancelled = True
                    result.final_answer = "Turn cancelled by user (ESC)."
                    break

                if status_cb:
                    status_cb("tool", _tool_status_label(tc.name, tc.arguments or {}))

                ok, out, err, rec = self.tools.execute(
                    tool_name=tc.name,
                    args=tc.arguments,
                    mode=self.config.mode,
                    step_index=step_idx,
                )
                result.actions.append(rec)
                if action_cb:
                    action_cb(rec)

                if ok and rec.category in ("read", "search") and out:
                    self.memory.add_evidence(f"{tc.name}:{rec.target}", out)

                if ok and tc.name in ("edit_file", "write_file") and "path" in tc.arguments:
                    modified_set.add(str(tc.arguments["path"]))

                obs_payload = out if ok else f"ERROR: {err or out}"
                if len(obs_payload) > 12000:
                    obs_payload = obs_payload[:12000] + "\n...[truncated]..."

                self.memory.add_message(
                    LLMMessage(
                        role="tool",
                        content=obs_payload,
                        tool_call_id=tc.id,
                        tool_name=tc.name,
                    )
                )

                # Feed step into LoopCircuit governor (count LLM response tokens/cost once per step)
                effective_err = err if not ok else None
                if not ok and tc.name == "run_command" and effective_err and out:
                    if effective_err.startswith("Exit code ") and " — " not in effective_err and ": " not in effective_err:
                        out_lines = [ln.strip() for ln in str(out).splitlines() if ln.strip() and ln.strip() != "[STDERR]"]
                        if out_lines:
                            effective_err = f"{effective_err}: {' | '.join(out_lines[-2:])[:160]}"
                intervention = self.circuit.record(
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    result=out if ok else None,
                    error=effective_err,
                    cost_usd=step_cost if tc_idx == 0 else 0.0,
                    tokens_used=step_tokens if tc_idx == 0 else 0,
                )
                if intervention.should_trip or intervention.is_warning:
                    reason = intervention.reason or ""
                    if "Token budget exceeded" in reason and self.config.auto_compact:
                        compacted_n = self.memory.compact(keep_recent=4)
                        if compacted_n == 0:
                            compacted_n = self.memory.compact(keep_recent=2)
                        self.circuit._total_tokens = 0
                        self.circuit._state = CircuitState.CLOSED
                        if status_cb:
                            status_cb("compact", "Compacting context...")
                        continue
                    result.interventions.append(reason)
                    if intervention.recovery_prompt:
                        self.memory.add_message(
                            LLMMessage(role="user", content=f"[LoopCircuit Intervention]\n{intervention.recovery_prompt}")
                        )
                    if self.circuit.state == CircuitState.OPEN:
                        result.circuit_tripped = True
                        result.final_answer = (
                            llm_resp.content
                            or f"Stopped safely by LoopCircuit governor: {reason}"
                        )
                        break

            if result.circuit_tripped or result.cancelled:
                break

            pending_imgs = self.tools.pop_pending_attachments() if hasattr(self.tools, "pop_pending_attachments") else []
            if pending_imgs:
                labels = ", ".join(a.label for a in pending_imgs)
                self.memory.add_message(
                    LLMMessage(
                        role="user",
                        content=f"[Attached visual output from tool execution: {labels}]",
                        attachments=pending_imgs,
                    )
                )
        else:
            result.final_answer = (
                "Reached maximum step budget for this turn. Use `/stats` or continue with a focused prompt."
            )

        # GroundAnchor deterministic verification against retrieved sources
        if (
            self.config.enable_grounding
            and self.memory.turn_evidence_sources
            and result.final_answer
            and not result.cancelled
        ):
            if status_cb:
                status_cb("ground", "Auditing with GroundAnchor...")
            report = self.ground_verifier.verify(
                sources=self.memory.turn_evidence_sources,
                response=result.final_answer,
            )
            result.grounding = GroundingAuditSummary(
                checked=True,
                is_grounded=report.is_grounded,
                grounding_score=report.grounding_score,
                risk_level=report.risk_level.value,
                contradictions=[c.message for c in report.contradictions],
                latency_ms=report.latency_ms,
            )

        result.thought_text = "\n\n".join(thought_chunks).strip()
        result.thought_duration_s = round(thought_time_s, 1)
        result.actions = list(result.actions)
        if hasattr(self.tools, "current_tasks") and self.tools.current_tasks:
            result.tasks = list(self.tools.current_tasks)
        result.modified_files = sorted(modified_set)
        result.duration_s = round(time.perf_counter() - t0, 2)
        self.memory.completed_turns.append(result)
        return result
