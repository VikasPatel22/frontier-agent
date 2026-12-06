"""Unified Tool Registry uniting FrontierHarness, SearchHarnes, WorkspaceTools, and Verification."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from frontierharness import (
    CheckpointManager,
    DiffViewer,
    ToolEngine,
    VerificationGate,
)
from searchharnes import AGENT_TOOL_SCHEMAS as SEARCH_SCHEMAS, SearchHarnes, execute_agent_tool

from ..lsp import LspManager
from ..mcp import McpManager
from ..types import AgentActionRecord, Attachment, AutonomyMode
from .browser import BrowserController
from .workspace import WorkspaceTools


_MUTATING_TOOLS = {
    "edit_file",
    "write_file",
    "run_command",
    "run_skill_script",
    "start_background",
    "kill_task",
    "revert_checkpoint",
    "browser_act",
    "browser_eval",
}
_READ_ONLY_TOOLS = {
    "read_file",
    "list_dir",
    "grep_search",
    "find_files",
    "git_status",
    "git_diff",
    "list_tasks",
    "list_checkpoints",
    "web_search",
    "web_scrape",
    "web_crawl",
    "grounded_search",
    "get_task_status",
    "list_skills",
    "use_skill",
    "ask_user",
    "update_tasks",
    "browser_open",
    "browser_snapshot",
    "browser_screenshot",
}


class UnifiedToolRegistry:
    """
    Combines all execution, search, grounding, verification, and workspace tools
    under sandboxed boundaries and mode enforcement.
    """

    def __init__(
        self,
        workspace: Path,
        checkpoint_mgr: CheckpointManager,
        approval_gate: Optional[Any] = None,
        use_docker: bool = False,
        skills: Optional[Any] = None,
        lsp: Optional[LspManager] = None,
        mcp: Optional[McpManager] = None,
    ):
        self.workspace = workspace.resolve()
        self.checkpoint_mgr = checkpoint_mgr
        self.skills = skills
        self.lsp = lsp or LspManager(workspace=self.workspace)
        self.mcp = mcp
        self.browser = BrowserController(workspace=self.workspace)
        self._pending_attachments: List[Attachment] = []
        self.current_tasks: List[Dict[str, str]] = []
        self.ask_user_cb: Optional[Callable[[str, List[str], bool], str]] = None
        self.tasks_cb: Optional[Callable[[List[Dict[str, str]]], None]] = None
        self.non_interactive: bool = False
        self.engine = ToolEngine(
            workspace_roots=[self.workspace],
            default_cwd=str(self.workspace),
            approval_gate=approval_gate,
            checkpoint_manager=self.checkpoint_mgr,
        )
        self.engine.proc.use_docker = use_docker
        self.ws_tools = WorkspaceTools(self.engine.fs, self.workspace)
        self.search_engine = SearchHarnes()
        self.verifier = VerificationGate(process_manager=self.engine.proc)

        self._register_extensions()

    def _register_extensions(self) -> None:
        self.engine.register_tool("grep_search", self.ws_tools.grep_search, "Search codebase with text or regex.")
        self.engine.register_tool("find_files", self.ws_tools.find_files, "Find files matching glob pattern.")
        self.engine.register_tool("git_status", self.ws_tools.git_status, "Inspect git branch and modified files.")
        self.engine.register_tool("git_diff", self.ws_tools.git_diff, "Inspect unified git diff of changes.")

        # Register SearchHarnes live web & GroundAnchor tools
        for s_name in ("web_search", "web_scrape", "web_crawl", "grounded_search"):
            self.engine.register_tool(
                s_name,
                lambda _n=s_name, **kw: execute_agent_tool(_n, kw, search_engine=self.search_engine.orchestrator),
                f"SearchHarnes tool: {s_name}",
            )

        self.engine.register_tool(
            "verify_workspace",
            self._tool_verify_workspace,
            "Run syntax validation and automated test suite across modified files.",
        )

        if self.skills is not None:
            self.engine.register_tool(
                "list_skills",
                lambda query="": self._tool_list_skills(query=query),
                "Discover available agent skills from ~/.frontier/skills and workspace.",
            )
            self.engine.register_tool(
                "use_skill",
                lambda name, resource="": self._tool_use_skill(name=name, resource=resource),
                "Load full SKILL.md instructions or a specific reference resource for a skill.",
            )
            self.engine.register_tool(
                "run_skill_script",
                lambda skill_name, script_name, args="": self._tool_run_skill_script(
                    skill_name=skill_name, script_name=script_name, args=args
                ),
                "Execute a bundled script from an installed skill folder.",
            )

    def _tool_list_skills(self, query: str = "") -> str:
        if not self.skills:
            return json.dumps({"skills": [], "skills_dir": ""})
        skills = self.skills.list_skills()
        q = (query or "").strip().lower()
        out = []
        for sk in skills:
            if q and q not in sk.name.lower() and q not in sk.description.lower():
                continue
            out.append({
                "name": sk.name,
                "description": sk.description,
                "path": str(sk.path),
                "scripts": sorted(sk.scripts.keys()),
                "resources": self.skills.skill_resources.get(sk.name, []),
            })
        return json.dumps({"skills_dir": str(self.skills.frontier_skills_dir), "skills": out}, indent=2)

    def _tool_use_skill(self, name: str, resource: str = "") -> str:
        if not self.skills:
            return json.dumps({"success": False, "error": "Skills system unavailable."})
        return json.dumps(self.skills.load_skill_content(name=name, resource=resource), indent=2)

    def _tool_run_skill_script(self, skill_name: str, script_name: str, args: str = "") -> str:
        if not self.skills:
            raise ValueError("Skills system unavailable.")
        sk = self.skills.get_skill(skill_name)
        if not sk:
            raise ValueError(f"Skill '{skill_name}' not found.")
        script_path = sk.scripts.get(script_name)
        if not script_path or not script_path.exists():
            avail = ", ".join(sorted(sk.scripts.keys())) or "none"
            raise ValueError(f"Script '{script_name}' not found in '{sk.name}'. Available: {avail}")
        extra_args = shlex.split(args, posix=(os.name != "nt")) if args else []
        argv = [sys.executable, str(script_path), *extra_args] if script_path.suffix == ".py" else [str(script_path), *extra_args]
        cmd_str = subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv)
        res = self.engine.execute(tool_name="run_command", args={"command": cmd_str})
        if not res.success:
            raise RuntimeError(res.error or res.output or f"Skill script '{script_name}' failed.")
        return res.output

    def _tool_verify_workspace(self, test_command: Optional[str] = None) -> str:
        cmd = test_command or self.detect_test_command()
        report = self.verifier.verify_change(
            modified_files=[],
            test_command=cmd,
            cwd=str(self.workspace),
        )
        return json.dumps(report.to_dict(), indent=2)

    def detect_test_command(self) -> Optional[str]:
        if (self.workspace / "pytest.ini").exists() or (self.workspace / "tests").exists() or (self.workspace / "pyproject.toml").exists():
            return "pytest -q"
        if (self.workspace / "package.json").exists():
            return "npm test"
        if (self.workspace / "Cargo.toml").exists():
            return "cargo test"
        if (self.workspace / "go.mod").exists():
            return "go test ./..."
        return None

    def set_docker_mode(self, enabled: bool) -> None:
        self.engine.proc.use_docker = enabled

    def set_approval_gate(self, gate: Optional[Any]) -> None:
        self.engine.approval_gate = gate

    def get_schemas(self, mode: AutonomyMode = AutonomyMode.AUTO) -> List[Dict[str, Any]]:
        """Return OpenAI-compatible JSON schemas filtered cleanly by active autonomy mode."""
        core_schemas: List[Dict[str, Any]] = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file or line slice inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "description": "Relative or workspace path"},
                            "start_line": {"type": "integer", "description": "Optional 1-indexed start line"},
                            "end_line": {"type": "integer", "description": "Optional 1-indexed inclusive end line"},
                        },
                        "required": ["path"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_dir",
                    "description": "List files and directories inside the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string", "default": "."},
                            "recursive": {"type": "boolean", "default": False},
                            "max_entries": {"type": "integer", "default": 100},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "grep_search",
                    "description": "Search workspace files for substring or regex patterns.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "path": {"type": "string", "default": "."},
                            "is_regex": {"type": "boolean", "default": False},
                            "case_sensitive": {"type": "boolean", "default": False},
                            "max_matches": {"type": "integer", "default": 40},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "find_files",
                    "description": "Find files matching a glob pattern (e.g. '*.py').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "pattern": {"type": "string", "default": "*"},
                            "path": {"type": "string", "default": "."},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_status",
                    "description": "Show git branch and changed files in workspace.",
                    "parameters": {"type": "object", "properties": {}},
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "git_diff",
                    "description": "Inspect unified git diff of changes in workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "staged": {"type": "boolean", "default": False},
                            "file_path": {"type": "string"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "edit_file",
                    "description": "Surgical exact-match string replacement in an existing file.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "target": {"type": "string", "description": "Exact existing snippet to replace"},
                            "replacement": {"type": "string", "description": "Replacement snippet"},
                        },
                        "required": ["path", "target", "replacement"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "write_file",
                    "description": "Create or overwrite a file in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                            "overwrite": {"type": "boolean", "default": True},
                        },
                        "required": ["path", "content"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "run_command",
                    "description": "Execute short-lived shell command inside workspace (or a validated relative subdirectory via cwd). NEVER use for long-running servers—use start_background instead.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "cwd": {"type": "string", "description": "Optional relative subdirectory within workspace root."},
                            "timeout_seconds": {"type": "number", "default": 30.0},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "start_background",
                    "description": "Start a long-running localhost server or watcher in the background inside workspace (returns task_id cleanly for kill_task).",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string"},
                            "cwd": {"type": "string", "description": "Optional relative subdirectory within workspace root."},
                        },
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_task_status",
                    "description": "Check running/completed status of a background task started with start_background.",
                    "parameters": {
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "kill_task",
                    "description": "Terminate a background server/process tree started with start_background.",
                    "parameters": {
                        "type": "object",
                        "properties": {"task_id": {"type": "string"}},
                        "required": ["task_id"],
                    },
                },
            },
                {
                    "type": "function",
                    "function": {
                        "name": "verify_workspace",
                        "description": "Run syntax validation and project test suite.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "test_command": {"type": "string"},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "browser_open",
                        "description": "Open a URL in a persistent Chromium browser (auto-detects system Chrome/Edge or connects to CDP --remote-debugging-port=9222). In SAFE/AUTO modes external URLs require approval while localhost is allowed.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "url": {"type": "string", "description": "Target URL (e.g. http://localhost:3000)"},
                                "headed": {"type": "boolean", "default": False, "description": "Show visible browser window"},
                                "cdp_url": {"type": "string", "default": "", "description": "Optional existing CDP URL like http://127.0.0.1:9222"},
                            },
                            "required": ["url"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "browser_snapshot",
                        "description": "Capture accessibility-style interactive element tree with short refs ([e1], [e2]) and page console errors.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "max_elements": {"type": "integer", "default": 80},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "browser_act",
                        "description": "Interact with an element ref from browser_snapshot (click, type, scroll, press_key).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "action": {"type": "string", "enum": ["click", "type", "fill", "scroll", "press_key"]},
                                "ref": {"type": "string", "default": "", "description": "Element ref from browser_snapshot, e.g. 'e1'"},
                                "value": {"type": "string", "default": "", "description": "Text to type, key name, or 'up'/'down'"},
                            },
                            "required": ["action"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "browser_screenshot",
                        "description": "Capture a PNG screenshot of the open browser page and attach it directly to your multimodal vision context.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "full_page": {"type": "boolean", "default": False},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "browser_eval",
                        "description": "Evaluate JavaScript expression on the active browser page for DOM/state debugging.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "js": {"type": "string", "description": "JavaScript expression to evaluate"},
                            },
                            "required": ["js"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "ask_user",
                        "description": "Prompt the user with 2-4 concrete options (and optional custom input) ONLY when a build, refactor, or destructive action has genuine ambiguity.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "question": {"type": "string", "description": "Concise clarifying question"},
                                "options": {"type": "array", "items": {"type": "string"}, "description": "2-4 concrete choices"},
                                "allow_custom": {"type": "boolean", "default": True},
                            },
                            "required": ["question", "options"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "update_tasks",
                        "description": "Update live task checklist during multi-step builds, refactors, debugging, or 3+ sequential tool calls (do NOT use for simple Q&A/lookups).",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "tasks": {
                                    "type": "array",
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "id": {"type": "string"},
                                            "title": {"type": "string"},
                                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                                        },
                                        "required": ["id", "title", "status"],
                                    },
                                }
                            },
                            "required": ["tasks"],
                        },
                    },
                },
            ]

        if self.skills is not None:
            core_schemas.extend([
                {
                    "type": "function",
                    "function": {
                        "name": "list_skills",
                        "description": "Discover available SKILL.md modules in ~/.frontier/skills and workspace.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "query": {"type": "string", "description": "Optional filter text", "default": ""},
                            },
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "use_skill",
                        "description": "Load full instructions (SKILL.md) or a bundled resource file for a specific skill before applying it.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string", "description": "Skill name, e.g. 'frontend-design'"},
                                "resource": {"type": "string", "description": "Optional relative file inside skill folder", "default": ""},
                            },
                            "required": ["name"],
                        },
                    },
                },
                {
                    "type": "function",
                    "function": {
                        "name": "run_skill_script",
                        "description": "Run a bundled helper script from a discovered skill's scripts/ directory.",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "skill_name": {"type": "string"},
                                "script_name": {"type": "string"},
                                "args": {"type": "string", "default": ""},
                            },
                            "required": ["skill_name", "script_name"],
                        },
                    },
                },
            ])

        all_schemas = core_schemas + SEARCH_SCHEMAS
        if self.mcp is not None:
            all_schemas = all_schemas + self.mcp.get_tool_schemas(mode=mode)
        if mode == AutonomyMode.PLAN:
            return [
                s for s in all_schemas
                if s["function"]["name"] in _READ_ONLY_TOOLS
                or (self.mcp is not None and self.mcp.is_read_only(s["function"]["name"]))
            ]
        return all_schemas

    def pop_pending_attachments(self) -> List[Attachment]:
        """Return and clear transient multimodal attachments emitted by tools (e.g. MCP/browser screenshots)."""
        out = list(self._pending_attachments)
        self._pending_attachments.clear()
        return out

    def cancel_active(self) -> int:
        """Immediately terminate any active foreground commands or background servers."""
        proc = getattr(self.engine, "proc", None)
        if proc is not None and hasattr(proc, "cancel_active"):
            try:
                return int(proc.cancel_active())
            except Exception:
                return 0
        return 0

    def execute(
        self,
        tool_name: str,
        args: Dict[str, Any],
        mode: AutonomyMode,
        step_index: int = 1,
    ) -> tuple[bool, str, Optional[str], AgentActionRecord]:
        """Execute a tool with mode guard, diff calculation, and telemetry recording."""
        if tool_name == "ask_user":
            question = str(args.get("question") or "").strip()
            raw_opts = [str(o).strip() for o in (args.get("options") or []) if str(o).strip()]
            allow_custom = bool(args.get("allow_custom", True))
            t_q = time.perf_counter()
            if self.non_interactive or self.ask_user_cb is None:
                default_choice = raw_opts[0] if raw_opts else "proceed with safest default"
                ans = f"[non-interactive] Skipped ask_user prompt; defaulted to: {default_choice}"
            else:
                ans = self.ask_user_cb(question, raw_opts, allow_custom)
            rec = AgentActionRecord(
                step_index=step_index,
                tool_name="ask_user",
                category="ui",
                summary=question[:60] or "ask_user",
                target=question[:60],
                success=True,
                duration_ms=(time.perf_counter() - t_q) * 1000.0,
                detail=f"User selected: {ans}",
            )
            return True, ans, None, rec

        if tool_name == "update_tasks":
            raw_tasks = args.get("tasks") or []
            norm_tasks: List[Dict[str, str]] = []
            for idx_t, item in enumerate(raw_tasks, 1):
                if not isinstance(item, dict):
                    continue
                st = str(item.get("status") or "pending").lower()
                if st not in ("pending", "in_progress", "completed"):
                    st = "pending"
                norm_tasks.append({
                    "id": str(item.get("id") or idx_t),
                    "title": str(item.get("title") or "").strip() or f"Task {idx_t}",
                    "status": st,
                })
            self.current_tasks = norm_tasks
            if self.tasks_cb is not None:
                self.tasks_cb(list(norm_tasks))
            done_n = sum(1 for t in norm_tasks if t["status"] == "completed")
            msg = f"Updated checklist: {done_n}/{len(norm_tasks)} completed."
            rec = AgentActionRecord(
                step_index=step_index,
                tool_name="update_tasks",
                category="ui",
                summary=f"{done_n}/{len(norm_tasks)} tasks",
                target="tasks",
                success=True,
                duration_ms=0.5,
                detail="\n".join(f"[{t['status']}] {t['title']}" for t in norm_tasks),
            )
            return True, msg, None, rec

        if tool_name in ("browser_open", "browser_snapshot", "browser_act", "browser_screenshot", "browser_eval"):
            if mode == AutonomyMode.PLAN and tool_name in _MUTATING_TOOLS:
                err = f"Blocked in PLAN mode: '{tool_name}' mutates browser state."
                rec = AgentActionRecord(step_index=step_index, tool_name=tool_name, category="browser", summary=f"Blocked {tool_name}", success=False, detail=err)
                return False, "", err, rec
            if mode == AutonomyMode.SAFE and tool_name in _MUTATING_TOOLS and self.engine.approval_gate is not None:
                gate = self.engine.approval_gate
                approved = gate.request_approval(tool_name, args) if hasattr(gate, "request_approval") else (gate(tool_name, args) if callable(gate) else True)
                if not approved:
                    err = f"User rejected browser action '{tool_name}'."
                    rec = AgentActionRecord(step_index=step_index, tool_name=tool_name, category="browser", summary=f"Rejected {tool_name}", success=False, detail=err)
                    return False, "", err, rec
            t_b = time.perf_counter()
            try:
                if tool_name == "browser_open":
                    out_txt = self.browser.open_url(
                        str(args.get("url") or ""),
                        headed=bool(args.get("headed", False)),
                        cdp_url=str(args.get("cdp_url") or ""),
                        mode=mode,
                        approval_gate=self.engine.approval_gate,
                    )
                elif tool_name == "browser_snapshot":
                    out_txt = self.browser.snapshot(max_elements=int(args.get("max_elements", 80)))
                elif tool_name == "browser_act":
                    out_txt = self.browser.act(
                        str(args.get("action") or ""),
                        ref=str(args.get("ref") or ""),
                        value=str(args.get("value") or ""),
                    )
                elif tool_name == "browser_screenshot":
                    out_txt, att = self.browser.screenshot(full_page=bool(args.get("full_page", False)))
                    self._pending_attachments.append(att)
                else:
                    out_txt = self.browser.eval_js(str(args.get("js") or ""))
                target_b = self._extract_target(tool_name, args)
                rec = AgentActionRecord(
                    step_index=step_index,
                    tool_name=tool_name,
                    category="browser",
                    summary=target_b,
                    target=target_b,
                    success=True,
                    duration_ms=(time.perf_counter() - t_b) * 1000.0,
                    detail=out_txt[:1500],
                )
                return True, out_txt, None, rec
            except Exception as exc:
                err_txt = str(exc)
                rec = AgentActionRecord(
                    step_index=step_index,
                    tool_name=tool_name,
                    category="browser",
                    summary=f"{tool_name} failed",
                    target=self._extract_target(tool_name, args),
                    success=False,
                    duration_ms=(time.perf_counter() - t_b) * 1000.0,
                    detail=err_txt[:1500],
                )
                return False, "", err_txt, rec

        if self.mcp is not None and self.mcp.is_mcp_tool(tool_name):
            if mode == AutonomyMode.PLAN and not self.mcp.is_read_only(tool_name):
                err = f"Blocked in PLAN mode: '{tool_name}' may mutate external MCP state."
                rec = AgentActionRecord(
                    step_index=step_index,
                    tool_name=tool_name,
                    category="mcp",
                    summary=f"Blocked {tool_name} in plan mode",
                    success=False,
                    detail=err,
                )
                return False, "", err, rec
            if mode == AutonomyMode.SAFE and not self.mcp.is_read_only(tool_name) and self.engine.approval_gate is not None:
                gate = self.engine.approval_gate
                approved = True
                if hasattr(gate, "request_approval"):
                    approved = bool(gate.request_approval(tool_name, args))
                elif callable(gate):
                    approved = bool(gate(tool_name, args))
                if not approved:
                    err = f"User rejected MCP tool execution: {tool_name}"
                    rec = AgentActionRecord(
                        step_index=step_index,
                        tool_name=tool_name,
                        category="mcp",
                        summary=f"Rejected {tool_name}",
                        success=False,
                        detail=err,
                    )
                    return False, "", err, rec
            t_mcp = time.perf_counter()
            ok, out_txt, atts, err_txt = self.mcp.call_tool(tool_name, args)
            if atts:
                self._pending_attachments.extend(atts)
            rec = AgentActionRecord(
                step_index=step_index,
                tool_name=tool_name,
                category="mcp",
                summary=f"{tool_name}",
                target=tool_name,
                success=ok,
                duration_ms=(time.perf_counter() - t_mcp) * 1000.0,
                detail=(out_txt or err_txt or "")[:1500],
            )
            return ok, out_txt, err_txt, rec

        if mode == AutonomyMode.PLAN and tool_name in _MUTATING_TOOLS:
            err = f"Blocked in PLAN mode: '{tool_name}' mutates state. Switch mode with Shift+Tab to execute edits."
            rec = AgentActionRecord(
                step_index=step_index,
                tool_name=tool_name,
                category="command",
                summary=f"Blocked {tool_name} in plan mode",
                success=False,
                detail=err,
            )
            return False, "", err, rec

        norm_args = dict(args)
        if tool_name in ("read_file", "edit_file", "write_file", "list_dir", "grep_search", "find_files") and "path" in norm_args:
            raw_p = Path(str(norm_args["path"]))
            norm_args["path"] = str(raw_p if raw_p.is_absolute() else (self.workspace / raw_p).resolve())
        if tool_name in ("run_command", "start_background") and norm_args.get("cwd"):
            try:
                norm_args["cwd"] = str(self.engine.fs.resolve_and_validate_dir(str(norm_args["cwd"])))
            except Exception as cwd_exc:
                err_msg = str(cwd_exc)
                rec = AgentActionRecord(
                    step_index=step_index,
                    tool_name=tool_name,
                    category="command",
                    summary=f"Invalid cwd '{norm_args['cwd']}'",
                    target=str(norm_args["cwd"]),
                    success=False,
                    detail=err_msg,
                )
                return False, "", err_msg, rec

        adds, dels = 0, 0
        if tool_name in ("edit_file", "write_file") and "path" in norm_args:
            try:
                p = self.engine.fs._resolve_and_validate(norm_args["path"])
                old_txt = p.read_text(encoding="utf-8", errors="replace") if p.exists() else ""
                if tool_name == "edit_file":
                    new_txt = old_txt.replace(norm_args.get("target", ""), norm_args.get("replacement", ""), 1)
                else:
                    new_txt = norm_args.get("content", "")
                diff_info = DiffViewer.compute_diff(old_txt, new_txt, file_path=str(norm_args["path"]))
                adds = int(diff_info.get("additions", 0))
                dels = int(diff_info.get("deletions", 0))
            except Exception:
                pass

        res = self.engine.execute(tool_name=tool_name, args=norm_args)
        output_txt = res.output or ""
        err_msg = res.error
        if not res.success and self.engine.approval_gate is not None:
            fb = getattr(self.engine.approval_gate, "last_rejection_feedback", None)
            if fb:
                err_msg = f"{err_msg or ''}\n[User Amendment]: {fb}".strip()
                self.engine.approval_gate.last_rejection_feedback = None

        if res.success and tool_name in ("edit_file", "write_file") and "path" in norm_args and self.lsp is not None:
            diag_txt = self.lsp.check_file(Path(norm_args["path"]))
            if diag_txt:
                output_txt = f"{output_txt}\n\n{diag_txt}".strip()

        category = self._categorize_tool(tool_name)
        target = self._extract_target(tool_name, norm_args)

        rec = AgentActionRecord(
            step_index=step_index,
            tool_name=tool_name,
            category=category,
            summary=self._format_summary(tool_name, target, adds, dels),
            target=target,
            success=res.success,
            duration_ms=res.duration_ms,
            detail=(output_txt or err_msg or "")[:1500],
            additions=adds,
            deletions=dels,
        )
        return res.success, output_txt, err_msg, rec

    @staticmethod
    def _categorize_tool(name: str) -> str:
        if name in ("read_file", "list_dir", "grep_search", "find_files", "git_status", "git_diff"):
            return "read"
        if name in ("list_skills", "use_skill"):
            return "skill"
        if name in ("web_search", "web_scrape", "web_crawl", "grounded_search"):
            return "search"
        if name in ("edit_file", "write_file"):
            return "edit"
        if name in ("verify_workspace",):
            return "verify"
        if name in ("list_tasks", "get_task_status", "manage_task", "check_task", "list_checkpoints"):
            return "task"
        return "command"

    @staticmethod
    def _extract_target(name: str, args: Dict[str, Any]) -> str:
        if name == "run_skill_script" and args.get("skill_name"):
            return f"{args['skill_name']}/{args.get('script_name', '')}".strip("/")
        for key in ("path", "file_path", "name", "skill_name", "task_id", "query", "url", "start_url", "command", "pattern"):
            val = args.get(key)
            if val:
                txt = str(val).replace("\n", " ").strip()
                if key in ("path", "file_path"):
                    return Path(txt).name or txt
                return txt[:70]
        return name

    @staticmethod
    def _format_summary(name: str, target: str, adds: int, dels: int) -> str:
        if name in ("edit_file", "write_file"):
            delta = f" (+{adds} -{dels})" if (adds or dels) else ""
            return f"{target}{delta}"
        return target
