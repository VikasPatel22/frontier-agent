"""Master FrontierAgent Runtime coordinating router, memory, tools, skills, and loop."""

from __future__ import annotations

import os
import platform
import queue
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from frontierharness import CheckpointManager, PromptBuilder

from ..config import ConfigManager, discover_project_context, load_global_frontier_md, shorten_path
from ..mcp import McpManager
from ..memory import AgentMemory
from ..models.base import BaseModelAdapter
from ..models.router import CognitiveModelRouter
from ..tools.registry import UnifiedToolRegistry
from ..tools.skills_bridge import SkillsBridge
from ..types import (
    AgentActionRecord,
    AgentConfig,
    Attachment,
    AutonomyMode,
    EffortLevel,
    LLMMessage,
    TurnResult,
    TurnRewindPoint,
)
from .loop import CognitiveLoop
from .planner import TaskDAGPlanner


class FrontierAgent:
    """
    Sovereign, multi-model autonomous AI agent uniting:
    - frontierharness (safe workspace execution, diffs, checkpoints, verification)
    - loopcircuit (sub-millisecond anti-thrash governor)
    - groundanchor (sub-10ms factual hallucination verification)
    - searchharnes (subscription-free web search & markdown scraping)
    - tuiharness (TrueColor cybernetic UI cockpit)
    - agent-skills (dynamic modular SKILL.md integration)
    """

    def __init__(
        self,
        workspace: Optional[Path] = None,
        config: Optional[AgentConfig] = None,
        config_mgr: Optional[ConfigManager] = None,
        approval_gate: Optional[Any] = None,
    ):
        self.workspace = Path(workspace or Path.cwd()).resolve()
        self.config_mgr = config_mgr or ConfigManager()
        self.config = config or self.config_mgr.load_config()

        self.memory = AgentMemory(
            workspace=self.workspace,
            max_context_tokens=self.config.max_context_tokens,
        )
        self.checkpoint_mgr = CheckpointManager(
            storage_dir=self.workspace / ".frontier" / "checkpoints",
            session_id=self.memory.session_id,
        )
        self.skills = SkillsBridge(
            workspace=self.workspace,
            frontier_skills_dir=self.config_mgr.skills_dir,
            custom_skills_path=self.config.custom_skills_path,
        )
        self.mcp = McpManager(home_dir=self.config_mgr.home, workspace=self.workspace)
        self.tools = UnifiedToolRegistry(
            workspace=self.workspace,
            checkpoint_mgr=self.checkpoint_mgr,
            approval_gate=approval_gate,
            use_docker=self.config.use_docker,
            skills=self.skills,
            mcp=self.mcp,
        )
        self.router = CognitiveModelRouter(config=self.config, config_mgr=self.config_mgr)
        initial_ctx_limit = self.config_mgr.resolve_model_context_limit(
            self.router.active_provider,
            self.router.active_model,
            explicit_limit=self.config.max_context_tokens,
        )
        self.memory.set_max_context_tokens(initial_ctx_limit)
        self.planner = TaskDAGPlanner()
        self.loop = CognitiveLoop(
            config=self.config,
            router=self.router,
            tools=self.tools,
            memory=self.memory,
            context_limit=initial_ctx_limit,
        )

        self.total_cost_usd: float = 0.0
        self.total_tokens: int = 0
        self._global_sessions_dir: Path = self.config_mgr.home / "sessions"
        self._init_system_prompt()

    def _init_system_prompt(self) -> None:
        role_name = "explorer" if self.config.mode == AutonomyMode.PLAN else "general"
        builder = PromptBuilder(engine=self.tools.engine, skill_manager=None)
        base_prompt = builder.build(
            role=role_name,
            workspace_root=str(self.workspace),
        )
        global_md = load_global_frontier_md(self.config_mgr.home)
        repo_ctx = discover_project_context(
            self.workspace,
            skip_frontier_md=(self.workspace.resolve() == self.config_mgr.home.resolve()),
        )
        skills_ctx = self.skills.build_system_prompt_section()
        lessons = self.memory.load_recent_lessons()

        os_name = platform.system() or "Unknown"
        shell_hint = (
            "Windows (`run_command` executes in cmd/COMSPEC; pass `cwd=\"subdir\"` for subdirectories; if invoking PowerShell use `;` rather than `&&`)"
            if os_name.lower().startswith("win")
            else f"{os_name} (`run_command` executes in POSIX sh; pass `cwd=\"subdir\"` for subdirectories)"
        )
        extra = [
            base_prompt,
            "### Core Capabilities & Intent-Aware Routing",
            f"- **Runtime Environment**: OS={os_name} ({platform.release()}), Workspace=`{self.workspace}`, Shell={shell_hint}.",
            "- **Direct Answer Mode** (questions, explanations, code reviews, single-step lookups): Answer immediately in crisp text/code. Do NOT call `update_tasks`, do NOT create files, and do NOT emit a Completion Walkthrough.",
            "- **Clarification (`ask_user`)**: Call `ask_user(question, options)` with 2-4 concrete choices ONLY when a build, refactor, or destructive action has genuine ambiguity.",
            "- **Task Execution Mode** (multi-file builds, refactors, debugging, or 3+ sequential tool calls): Track live progress via `update_tasks` and close with an Antigravity-style Completion Walkthrough (`Summary`, `Changes Made` with `+added -removed`, and `Verification`).",
            "- Use `read_file`, `grep_search`, `find_files`, `list_dir` to inspect code efficiently before editing.",
            "- Use `web_search`, `web_scrape`, `grounded_search` (SearchHarnes) for live up-to-date web docs with zero subscription cost.",
            "- Use `edit_file` for surgical diffs; prefer `verify_workspace` after edits.",
            "- To start a local server for testing or `browser_*` checks, ALWAYS use `start_background` (and stop it cleanly with `kill_task` afterwards)—never append `&` inside `run_command`.",
            "- Never redirect test output to scratch files (`out.txt`, `test_output.txt`), never depend on external URLs like `example.com` in unit tests (spin up a local `127.0.0.1` mock server instead), and never mark a task completed or passing if any test failed or requested `browser_*` checks were skipped.",
            "- Never fabricate numbers, test results, routes, file contents, or versions not directly observed.",
        ]
        if global_md:
            f_path = shorten_path(self.config_mgr.home / "FRONTIER.md")
            extra.append(
                f"### Global User Instructions ({f_path})\n"
                f"Read and obey ALL rules inside the `<frontier_md>` block below verbatim (everything between the tags is from `{f_path}`):\n"
                f"<frontier_md path=\"{f_path}\">\n{global_md}\n</frontier_md>"
            )
        if repo_ctx:
            extra.append(repo_ctx)
        if skills_ctx:
            extra.append(skills_ctx)
        if lessons:
            extra.append("### Recent Episodic Lessons\n" + "\n".join(f"- {l}" for l in lessons))

        sys_msg = LLMMessage(role="system", content="\n\n".join(extra))
        if self.memory.messages and self.memory.messages[0].role == "system":
            self.memory.messages[0] = sys_msg
        else:
            self.memory.messages.insert(0, sys_msg)

    def refresh_system_prompt(self) -> None:
        self._init_system_prompt()

    def close(self) -> None:
        """Cleanly terminate background LSP, MCP, and Chromium processes."""
        if getattr(self.tools, "lsp", None) is not None:
            self.tools.lsp.close()
        if getattr(self.tools, "browser", None) is not None:
            self.tools.browser.close()
        if getattr(self, "mcp", None) is not None:
            self.mcp.close()

    def set_model_adapter(self, adapter: BaseModelAdapter) -> None:
        self.router.set_custom_adapter(adapter)
        self.sync_context_limit()

    def sync_context_limit(self) -> int:
        """Resolve active model's context length and sync AgentMemory + LoopCircuit 80% trigger."""
        limit = self.config_mgr.resolve_model_context_limit(
            self.router.active_provider,
            self.router.active_model,
            explicit_limit=self.config.max_context_tokens,
        )
        self.memory.set_max_context_tokens(limit)
        self.loop.set_max_context_tokens(limit)
        return limit

    def run(
        self,
        prompt: str,
        attachments: Optional[List[Attachment]] = None,
        status_cb: Optional[Callable[[str, str], None]] = None,
        action_cb: Optional[Callable[[AgentActionRecord], None]] = None,
        tasks_cb: Optional[Callable[[List[Dict[str, str]]], None]] = None,
        ask_user_cb: Optional[Callable[[str, List[str], bool], str]] = None,
        cancel_event: Optional[threading.Event] = None,
        steering_queue: Optional[queue.Queue] = None,
    ) -> TurnResult:
        self.tools.current_tasks = []
        self.tools.tasks_cb = tasks_cb
        self.tools.non_interactive = bool(self.config.non_interactive)
        if ask_user_cb is not None:
            self.tools.ask_user_cb = ask_user_cb
        else:
            gate = self.tools.engine.approval_gate
            self.tools.ask_user_cb = getattr(gate, "request_ask_user", None)
        self.sync_context_limit()
        turn_num = len(self.memory.completed_turns) + 1
        cp = self.checkpoint_mgr.create_checkpoint(
            label=f"turn_{turn_num}: {prompt.strip()[:40]}",
            session_event_index=len(self.memory.messages),
        )
        rp = TurnRewindPoint(
            turn_number=turn_num,
            user_prompt=prompt,
            message_index_before=len(self.memory.messages),
            completed_turns_before=len(self.memory.completed_turns),
            checkpoint_id=cp.checkpoint_id,
            total_cost_before=self.total_cost_usd,
            total_tokens_before=self.total_tokens,
        )

        # Refresh live skill discovery & MCP connections before every turn
        if status_cb:
            status_cb("loading", "Loading workspace & skills...")
        self.mcp.ensure_connected()
        self.skills.discover()
        self.refresh_system_prompt()
        skill_context, _ = self.skills.build_turn_skill_context(prompt)

        proc_mgr = getattr(self.tools.engine, "proc", None)
        if proc_mgr is not None:
            proc_mgr.active_cancel_event = cancel_event
        try:
            turn = self.loop.run_turn(
                user_prompt=prompt,
                attachments=attachments,
                status_cb=status_cb,
                action_cb=action_cb,
                cancel_event=cancel_event,
                steering_queue=steering_queue,
                ephemeral_context=skill_context,
            )
        finally:
            if proc_mgr is not None:
                proc_mgr.active_cancel_event = None
            if cancel_event is not None and cancel_event.is_set():
                self.tools.cancel_active()
        rp.lines_added = sum(a.additions for a in turn.actions)
        rp.lines_removed = sum(a.deletions for a in turn.actions)
        rp.commands_run = [a.target for a in turn.actions if a.category == "command" and a.target]
        rp.files_touched = list(turn.modified_files)
        self.memory.rewind_points.append(rp)

        self.total_cost_usd += turn.cost_usd
        self.total_tokens += turn.prompt_tokens + turn.completion_tokens
        self.save_session()
        return turn

    def save_session(self) -> Optional[Path]:
        """Persist active session conversation, turn metrics, and rewind anchors for `/resume`."""
        return self.memory.save_snapshot(
            provider=self.router.active_provider,
            model=self.router.active_model,
            total_cost_usd=self.total_cost_usd,
            total_tokens=self.total_tokens,
            global_sessions_dir=self._global_sessions_dir,
        )

    def list_saved_sessions(self) -> List[Dict[str, Any]]:
        """List saved past sessions newest-first for `/resume`."""
        return self.memory.list_saved_sessions(
            workspace=self.workspace,
            global_sessions_dir=self._global_sessions_dir,
        )

    def resume_session(self, state_path: Path) -> Dict[str, Any]:
        """Restore a previous saved session into active memory and update checkpoint session id."""
        sys_msg = self.memory.messages[0] if self.memory.messages and self.memory.messages[0].role == "system" else None
        meta = self.memory.load_snapshot(Path(state_path), preserve_system_msg=sys_msg)
        self.total_cost_usd = float(meta.get("total_cost_usd", 0.0))
        self.total_tokens = int(meta.get("total_tokens", 0))
        self.checkpoint_mgr.session_id = self.memory.session_id
        self.checkpoint_mgr.storage_dir = self.workspace / ".frontier" / "checkpoints" / self.memory.session_id
        self.checkpoint_mgr._checkpoints.clear()
        self.checkpoint_mgr._active_checkpoint = None
        self.checkpoint_mgr._ensure_storage()
        return meta

    def rewind_to(self, turn_number: int) -> Dict[str, Any]:
        """
        Rewind both conversation state and workspace files back to BEFORE `turn_number` ran.
        Reverts checkpoints in reverse chronological order so multi-turn edits undo cleanly.
        """
        rp_idx: Optional[int] = None
        for idx, rp in enumerate(self.memory.rewind_points):
            if rp.turn_number == turn_number:
                rp_idx = idx
                break
        if rp_idx is None:
            return {"success": False, "error": f"Turn #{turn_number} not found in rewind history."}

        target_rp = self.memory.rewind_points[rp_idx]
        undone_rps = self.memory.rewind_points[rp_idx:]

        reverted_files: List[str] = []
        deleted_files: List[str] = []

        # Revert checkpoints from newest down to target_rp.checkpoint_id
        cp_list = self.checkpoint_mgr._checkpoints
        cp_start_idx: Optional[int] = None
        for idx, cp in enumerate(cp_list):
            if cp.checkpoint_id == target_rp.checkpoint_id:
                cp_start_idx = idx
                break

        if cp_start_idx is not None:
            for _ in range(len(cp_list) - cp_start_idx):
                res = self.checkpoint_mgr.revert()
                if res.get("success"):
                    reverted_files.extend(res.get("reverted_files", []))
                    deleted_files.extend(res.get("deleted_files", []))

        self.memory.messages = self.memory.messages[:target_rp.message_index_before]
        self.memory.completed_turns = self.memory.completed_turns[:target_rp.completed_turns_before]
        self.memory.rewind_points = self.memory.rewind_points[:rp_idx]
        self.memory.reset_turn_evidence()
        self.total_cost_usd = target_rp.total_cost_before
        self.total_tokens = target_rp.total_tokens_before
        self.save_session()

        return {
            "success": True,
            "target_turn_number": target_rp.turn_number,
            "target_prompt": target_rp.user_prompt,
            "rewound_turns": len(undone_rps),
            "reverted_files": sorted(set(reverted_files)),
            "deleted_files": sorted(set(deleted_files)),
            "lines_reverted_added": sum(r.lines_added for r in undone_rps),
            "lines_reverted_removed": sum(r.lines_removed for r in undone_rps),
            "commands_that_ran": [c for r in undone_rps for c in r.commands_run],
        }

    def run_direct_command(self, command: str) -> tuple[bool, str, Optional[str], AgentActionRecord]:
        """Execute a direct shell command via `/run-command` or `!cmd` inside workspace."""
        return self.tools.execute(
            tool_name="run_command",
            args={"command": command},
            mode=AutonomyMode.YOLO,
            step_index=0,
        )

    def btw(self, question: str) -> str:
        """Answer a side-question cleanly without polluting the main session history."""
        ephemeral = [
            self.memory.messages[0],
            LLMMessage(role="user", content=f"[Quick /btw side question — answer concisely]\n{question}"),
        ]
        resp = self.router.chat(messages=ephemeral, tools=None, effort=EffortLevel.LOW, use_fast_model=True)
        self.total_cost_usd += resp.cost_usd
        self.total_tokens += resp.prompt_tokens + resp.completion_tokens
        return resp.content

    def undo(self) -> Dict[str, Any]:
        return self.checkpoint_mgr.revert()

    def list_checkpoints(self) -> List[Dict[str, Any]]:
        return self.checkpoint_mgr.list_checkpoints()

    def compact(self) -> int:
        return self.memory.compact()

    def clear(self) -> None:
        self.memory.clear()
        self._init_system_prompt()
