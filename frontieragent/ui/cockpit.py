"""Master Antigravity-Grade Cockpit: TrustGate, Live Spinner/Shimmer, Queue/Steering & Diff Approvals."""

from __future__ import annotations

import os
import queue
import random
import re
import shutil
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from frontierharness import DiffViewer as FH_DiffViewer
from tuiharness import TUIHarness, fg_color, lerp_color, style, get_theme, visible_len
from tuiharness.ansi import init_terminal

from ..types import AgentActionRecord, Attachment, AutonomyMode, EffortLevel, TurnResult
from .coalescer import format_elapsed_duration, render_turn_header, render_turn_trace, style_action_summary
from .logo import render_welcome_header
from .markdown_plus import (
    CONTEXT_GREY,
    MUTED_GREY,
    RULE_GREY,
    SHIMMER_BASE_GREY,
    SHIMMER_SPOTLIGHT_CYAN,
    SPINNER_GREY,
    MarkdownPlusRenderer,
    clear_reflowed_block,
    count_terminal_rows,
    erase_terminal_rows,
    neutralize_theme,
    vis_len,
    write_frame_atomic,
)
from .prompt_bar import InteractivePromptBar, format_prompt_footer, poll_key


_BRAILLE_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

_ROTATING_TIPS = [
    "Tip: When rejecting an edit, press tab to amend or tell the agent what to do instead.",
    "Tip: Press Shift+Tab anytime to cycle safe / auto / plan / yolo.",
    "Tip: Press ctrl+o after a turn (or with attachments) to expand full details.",
    "Tip: Use /btw <question> to ask a quick side question without altering main context.",
    "Tip: Use /rewind to roll back up to any of your last 5 prompts and revert code edits.",
    "Tip: Use /resume to pick and restore any previous coding session.",
    "Tip: Use /run-command <cmd> or !<cmd> to run shell commands directly in workspace.",
    "Tip: Use /provider or /models to browse live endpoint model catalogs.",
    "Tip: Right-click, press Ctrl+V / Alt+V, or run /paste to attach a screenshot or image.",
    "Tip: Type @filename to reference workspace files, or /export to save a transcript.",
    "Tip: Use /copy to copy the last response straight to clipboard, or /undo to revert edits.",
    "Tip: Use /skills to browse and manage agent skills.",
]


_count_printed_rows = count_terminal_rows
_erase_printed_rows = erase_terminal_rows


@dataclass
class ApprovalRequest:
    kind: str  # "file" or "command"
    path_or_cmd: str
    old_text: str = ""
    new_text: str = ""
    reason: str = ""
    event: threading.Event = None  # type: ignore
    decision: bool = False
    switch_to_auto: bool = False
    feedback: Optional[str] = None


@dataclass
class AskUserRequest:
    question: str
    options: List[str]
    allow_custom: bool = True
    event: threading.Event = None  # type: ignore
    answer: str = ""


class CockpitApprovalGate:
    """
    Thread-safe Human-in-the-Loop gate integrating cleanly with FrontierHarness ToolEngine.
    Routes prompts onto UI thread when running interactively so terminal stdout stays lock-free.
    """

    def __init__(
        self,
        cockpit: "AgentCockpit",
        mode_getter: Callable[[], AutonomyMode],
        mode_setter: Callable[[AutonomyMode], None],
        ui_queue: Optional[queue.Queue] = None,
        workspace: Optional[Path] = None,
    ):
        self.cockpit = cockpit
        self.mode_getter = mode_getter
        self.mode_setter = mode_setter
        self.ui_queue = ui_queue
        self.workspace = Path(workspace).resolve() if workspace else None
        self.last_rejection_feedback: Optional[str] = None

    def request_file_edit(
        self,
        file_path: str,
        old_content: str,
        new_content: str,
        reason: Optional[str] = None,
    ) -> bool:
        mode = self.mode_getter()
        if mode in (AutonomyMode.AUTO, AutonomyMode.YOLO):
            return True
        if mode == AutonomyMode.PLAN:
            return False
        if not sys.stdin.isatty():
            return False

        self.last_rejection_feedback = None
        if self.ui_queue is not None:
            evt = threading.Event()
            req = ApprovalRequest(
                kind="file",
                path_or_cmd=file_path,
                old_text=old_content,
                new_text=new_content,
                reason=reason or "Workspace edit",
                event=evt,
            )
            self.ui_queue.put(("approval", req))
            evt.wait()
            if req.switch_to_auto:
                self.mode_setter(AutonomyMode.AUTO)
            if not req.decision and req.feedback:
                self.last_rejection_feedback = req.feedback
            return req.decision

        approved, fb = self.cockpit.prompt_file_approval(file_path, old_content, new_content, self.mode_setter, reason=reason)
        if not approved and fb:
            self.last_rejection_feedback = fb
        return approved

    def request_command(self, command: str, cwd: Optional[str] = None) -> bool:
        mode = self.mode_getter()
        cmd_check = command.strip()
        # Allow leading workspace-internal `cd <subdir> && ...` / `Set-Location <subdir>; ...` when evaluating safe commands
        cd_match = re.match(
            r'^(?:cd\s+(?:/d\s+)?|Set-Location\s+)(["\']?)(.+?)\1\s*(?:&&|;)\s*(.+)$',
            cmd_check,
            flags=re.IGNORECASE,
        )
        if cd_match:
            sub_target = cd_match.group(2).strip()
            rest_cmd = cd_match.group(3).strip()
            base_dir = Path(cwd or self.workspace or Path.cwd()).resolve()
            cand_dir = (Path(sub_target) if Path(sub_target).is_absolute() else (base_dir / sub_target)).resolve()
            try:
                cand_dir.relative_to(base_dir)
                cmd_check = rest_cmd
            except ValueError:
                cmd_check = command.strip()

        cmd_l = cmd_check.lower()
        safe_prefixes = (
            "git status", "git diff", "git log", "git show",
            "ls", "dir", "pwd", "echo ",
            "pytest", "python -m pytest", "python -m unittest",
            "npm test", "npm run typecheck", "npm run test", "node --test", "npx tsc --noemit",
        )
        is_safe_cmd = any(cmd_l.startswith(p) for p in safe_prefixes) and not any(
            bad in cmd_l for bad in ("rm -rf", "del /s", "push --force", "reset --hard", "remove-item -recurse")
        )
        if mode == AutonomyMode.YOLO:
            return True
        if mode == AutonomyMode.AUTO and is_safe_cmd:
            return True
        if mode == AutonomyMode.PLAN:
            return False
        if not sys.stdin.isatty():
            return False

        self.last_rejection_feedback = None
        if self.ui_queue is not None:
            evt = threading.Event()
            req = ApprovalRequest(
                kind="command",
                path_or_cmd=command,
                reason=cwd or "",
                event=evt,
            )
            self.ui_queue.put(("approval", req))
            evt.wait()
            if req.switch_to_auto:
                self.mode_setter(AutonomyMode.AUTO)
            if not req.decision and req.feedback:
                self.last_rejection_feedback = req.feedback
            return req.decision

        approved, fb = self.cockpit.prompt_command_approval(command, cwd, self.mode_setter)
        if not approved and fb:
            self.last_rejection_feedback = fb
        return approved

    def request_ask_user(self, question: str, options: List[str], allow_custom: bool = True) -> str:
        """Prompt user cleanly in ALL autonomy modes via interactive selector (or safe default if non-TTY)."""
        if not sys.stdin.isatty():
            first = options[0] if options else "proceed with safest default"
            return f"[non-interactive] Defaulted to: {first}"
        if self.ui_queue is not None:
            evt = threading.Event()
            req = AskUserRequest(question=question, options=options, allow_custom=allow_custom, event=evt)
            self.ui_queue.put(("ask_user", req))
            evt.wait()
            return req.answer
        return self.cockpit.prompt_ask_user(question, options, allow_custom=allow_custom)


class AgentCockpit:
    """Unified Antigravity-grade Terminal UI for FrontierAgent."""

    def __init__(self, workspace: Path, theme_name: str = "cyberpunk"):
        init_terminal()
        self.workspace = workspace.resolve()
        self.theme_name = theme_name
        self.theme = neutralize_theme(theme_name)
        self.tui = TUIHarness(theme=self.theme)
        self.md = MarkdownPlusRenderer(theme=self.theme)
        self.prompt_bar = InteractivePromptBar(workspace=self.workspace, theme=self.theme)
        self.tip_dismissed = False
        self.expanded = False
        self.last_turn_record: Optional[Tuple[str, List[Attachment], TurnResult]] = None
        self._last_tip: Optional[str] = None
        self._alt_screen_depth: int = 0

    def alt_screen(self):
        """Context manager switching interactive full-list wizards to alternate screen buffer so zero clutter remains."""
        cockpit = self

        class _AltScreenCtx:
            def __init__(self) -> None:
                self.entered = False

            def __enter__(self) -> "_AltScreenCtx":
                if sys.stdin.isatty() and sys.stdout.isatty():
                    cockpit._alt_screen_depth += 1
                    if cockpit._alt_screen_depth == 1:
                        sys.stdout.write("\033[?1049h\033[2J\033[H")
                        sys.stdout.flush()
                        self.entered = True
                return self

            def __exit__(self, exc_type, exc_val, exc_tb) -> None:
                if sys.stdin.isatty() and sys.stdout.isatty() and cockpit._alt_screen_depth > 0:
                    cockpit._alt_screen_depth -= 1
                    if self.entered and cockpit._alt_screen_depth == 0:
                        sys.stdout.write("\033[?1049l")
                        sys.stdout.flush()

        return _AltScreenCtx()

    def _shuffled_tips_for_turn(self) -> List[str]:
        """Return a freshly shuffled copy of tips per prompt without repeating the last start tip."""
        tips = list(_ROTATING_TIPS)
        random.shuffle(tips)
        if len(tips) > 1 and tips[0] == self._last_tip:
            tips[0], tips[1] = tips[1], tips[0]
        self._last_tip = tips[0]
        return tips

    def set_theme(self, theme_name: str) -> None:
        self.theme_name = theme_name
        self.theme = neutralize_theme(theme_name)
        self.tui = TUIHarness(theme=self.theme)
        self.md = MarkdownPlusRenderer(theme=self.theme)
        self.prompt_bar.theme = self.theme

    # --- Screenshot 2: Workspace Trust Gate ---

    def show_trust_gate(self) -> bool:
        """Interactive arrow-key workspace security prompt matching Antigravity CLI."""
        if not sys.stdin.isatty():
            return True

        intro = "\n".join([
            "",
            style("Accessing workspace:", fg=self.theme.warning, bold=True),
            "",
            style(str(self.workspace), fg=self.theme.subheads, bold=True),
            "",
            "Do you trust the contents of this project?",
            "",
            f"{style('FrontierAgent CLI', fg=self.theme.info, bold=True)} requires permission to read, edit, and execute files here.",
            "",
        ])
        print(intro)

        options = ["Yes, I trust this folder", "No, exit"]
        idx = 0

        def _opts_text() -> str:
            lines_o = []
            for i, opt in enumerate(options):
                if i == idx:
                    lines_o.append(f"{style('>', fg=self.theme.info, bold=True)} {style(opt, fg=self.theme.info, bold=True)}")
                else:
                    lines_o.append(f"  {style(opt, fg=self.theme.quote)}")
            lines_o.append(f"\n{style('↑/↓ Navigate · enter Confirm', fg=self.theme.dim)}")
            return "\n".join(lines_o)

        opts_txt = _opts_text()
        print(opts_txt)

        def _erase_all() -> None:
            cols = shutil.get_terminal_size((100, 30)).columns
            _erase_printed_rows(_count_printed_rows(intro, cols) + _count_printed_rows(opts_txt, cols))

        try:
            while True:
                key = poll_key(non_blocking=False)
                if key in ("UP", "DOWN"):
                    idx = 1 - idx
                    _erase_printed_rows(_count_printed_rows(opts_txt, shutil.get_terminal_size((100, 30)).columns))
                    opts_txt = _opts_text()
                    print(opts_txt)
                elif key == "ENTER":
                    _erase_all()
                    return idx == 0
                elif key in ("ESC", "q"):
                    _erase_all()
                    return False
        except KeyboardInterrupt:
            _erase_all()
            return False

    # --- Screenshot 1: Logo Header + Tip Bar ---

    def show_welcome(
        self,
        version: str,
        provider: str,
        model: str,
        effort: EffortLevel,
        grounding_enabled: bool,
    ) -> None:
        print(
            render_welcome_header(
                theme=self.theme,
                version=version,
                provider=provider,
                model=model,
                effort=effort.value,
                workspace=self.workspace,
                grounding_enabled=grounding_enabled,
            )
        )

    def show_shortcuts_help(self) -> None:
        md = (
            "### Keyboard Shortcuts & Slash Commands\n\n"
            "| Key / Command | Action |\n"
            "| :--- | :--- |\n"
            "| `Shift + Tab` | Cycle mode live: `safe` -> `auto` -> `plan` -> `yolo` |\n"
            "| `/` | Interactive slash command menu & autocomplete |\n"
            "| `@` | Attach workspace file (`@app/main.py`) |\n"
            "| `Right-Click` / `Ctrl+V` / `Alt+V` | Paste clipboard screenshot, Explorer files, or media paths |\n"
            "| `/paste` | Capture screenshot or copied files directly from clipboard |\n"
            "| `/attach` | Attach images, audio, video, PDFs, or files (`/attach <path>`) |\n"
            "| `ctrl + o` | Expand / collapse thought summary, tool logs & attachment details |\n"
            "| `ESC × 2` | Press Esc twice on empty prompt to exit FrontierAgent cleanly |\n"
            "| `/btw <q>` | Ask a quick side question even while agent is busy |\n"
            "| `/resume` | Browse and resume any previous saved session |\n"
            "| `/rewind` | Pick from last 5 prompts (with +added/-removed) to rewind chat & edits |\n"
            "| `/run-command` | Run a workspace shell command directly (`!<cmd>` also works) |\n"
            "| `/mode` | View or switch mode (`safe` / `auto` / `plan` / `yolo`) |\n"
            "| `/copy` / `/export` | Copy latest answer to clipboard or export session to Markdown |\n"
            "| `/context` / `/cost` | Inspect context budget usage or per-turn token/cost metrics |\n"
            "| `/history` / `/status` | View session prompt history or full runtime telemetry |\n"
            "| `/provider` / `/model` | Configure provider, API key, endpoint URL, or active model |\n"
        )
        print(self.md.render(md))

    def select_menu(
        self,
        title: str,
        styled_options: List[str],
        default_index: int = 0,
        hint: str = "↑/↓ Navigate · enter Select · esc Cancel",
    ) -> Optional[int]:
        """Interactive styled arrow/number menu that cleanly erases itself once resolved."""
        if not styled_options or not sys.stdin.isatty():
            return None

        idx = max(0, min(default_index, len(styled_options) - 1))

        def _render() -> str:
            ts = shutil.get_terminal_size((100, 30))
            max_vis = max(5, ts.lines - 7)
            total = len(styled_options)
            start = 0
            if total > max_vis:
                start = max(0, min(idx - max_vis // 2, total - max_vis))
            visible_slice = styled_options[start:start + max_vis]

            out = ["", style(title, fg=self.theme.subheads, bold=True)]
            if start > 0:
                out.append(f"   {style(f'↑ {start} more above', fg=MUTED_GREY)}")
            for rel_i, opt in enumerate(visible_slice):
                real_i = start + rel_i
                if real_i == idx:
                    out.append(f" {style('❯', fg=self.theme.info, bold=True)} {opt}")
                else:
                    out.append(f"   {opt}")
            rem_below = total - (start + len(visible_slice))
            if rem_below > 0:
                out.append(f"   {style(f'↓ {rem_below} more below', fg=MUTED_GREY)}")
            out.append(f"\n {style(hint, fg=MUTED_GREY)}")
            return "\n".join(out)

        block_txt = _render()
        print(block_txt)
        last_size = shutil.get_terminal_size((100, 30))

        try:
            while True:
                k = poll_key(non_blocking=True)
                if k is None:
                    cur_size = shutil.get_terminal_size((100, 30))
                    if cur_size != last_size:
                        time.sleep(0.03)
                        _erase_printed_rows(_count_printed_rows(block_txt, cur_size.columns))
                        last_size = shutil.get_terminal_size((100, 30))
                        block_txt = _render()
                        print(block_txt)
                    else:
                        time.sleep(0.025)
                    continue
                if k in ("UP", "DOWN"):
                    idx = (idx - 1) % len(styled_options) if k == "UP" else (idx + 1) % len(styled_options)
                    _erase_printed_rows(_count_printed_rows(block_txt, shutil.get_terminal_size((100, 30)).columns))
                    block_txt = _render()
                    print(block_txt)
                elif k == "ENTER":
                    _erase_printed_rows(_count_printed_rows(block_txt, shutil.get_terminal_size((100, 30)).columns))
                    return idx
                elif isinstance(k, str) and k.isdigit() and 1 <= int(k) <= len(styled_options):
                    _erase_printed_rows(_count_printed_rows(block_txt, shutil.get_terminal_size((100, 30)).columns))
                    return int(k) - 1
                elif k in ("ESC", "q"):
                    _erase_printed_rows(_count_printed_rows(block_txt, shutil.get_terminal_size((100, 30)).columns))
                    return None
        except KeyboardInterrupt:
            _erase_printed_rows(_count_printed_rows(block_txt, shutil.get_terminal_size((100, 30)).columns))
            return None

    # --- Interactive Diff / Command Approval (Screenshot 1 & 2 Polish) ---

    def render_pending_diff_block(
        self,
        file_path: str,
        old_content: str,
        new_content: str,
        reason: Optional[str] = None,
        full_diff: bool = False,
    ) -> str:
        """Render background-highlighted diff box matching modern frontier CLIs."""
        import difflib
        cols = shutil.get_terminal_size((100, 30)).columns
        rule = style("─" * max(12, cols - 2), fg=RULE_GREY)
        old_lines = old_content.splitlines()
        new_lines = new_content.splitlines()
        context_n = max(len(old_lines), len(new_lines), 3) if full_diff else 2

        diff = list(difflib.unified_diff(
            old_lines,
            new_lines,
            fromfile=f"a/{file_path}",
            tofile=f"b/{file_path}",
            n=context_n,
            lineterm="",
        ))

        lines = [
            "",
            style("Pending edit", fg=self.theme.warning, bold=True),
            rule,
            style(file_path, fg=self.theme.subheads, bold=True),
        ]

        old_ln, new_ln = 1, 1
        max_w = max(50, cols - 10)
        for d in diff:
            if d.startswith(("---", "+++")):
                continue
            if d.startswith("@@"):
                # Parse @@ -old_s,old_c +new_s,new_c @@
                import re
                m = re.match(r"@@ -(\d+)(?:,\d+)? \+(\d+)(?:,\d+)? @@", d)
                if m:
                    old_ln = int(m.group(1))
                    new_ln = int(m.group(2))
                continue

            raw_txt = d[1:] if len(d) > 0 else ""
            clamped = (raw_txt[:max_w - 3] + "...") if len(raw_txt) > max_w else raw_txt
            pad = " " * max(0, max_w - len(clamped))

            if d.startswith("-"):
                lines.append(
                    f" {style(f'{old_ln:4d}', fg=MUTED_GREY)} "
                    + style(f" -  {clamped}{pad}", fg="#fca5a5", bg="#3d1414")
                )
                old_ln += 1
            elif d.startswith("+"):
                lines.append(
                    f" {style(f'{new_ln:4d}', fg=MUTED_GREY)} "
                    + style(f" +  {clamped}{pad}", fg="#4ade80", bg="#12381f")
                )
                new_ln += 1
            else:
                lines.append(f" {style(f'{new_ln:4d}', fg=MUTED_GREY)}    {style(clamped, fg=CONTEXT_GREY)}")
                old_ln += 1
                new_ln += 1

        if reason:
            lines.append(f"{style('Reason: ' + reason, fg=self.theme.subheads)}")
        return "\n".join(lines)

    def _run_approval_menu(
        self,
        question: str,
        options: List[str],
        render_preview_fn: Callable[[bool], str],
        extra_review_fn: Optional[Callable[[], Optional[str]]] = None,
        allow_diff_toggle: bool = True,
    ) -> Tuple[int, Optional[str]]:
        """
        Shared interactive selector supporting ↑/↓, 1-3, optional f/ctrl+r, tab amend, and esc.
        Erases the entire approval block from terminal UI once resolved so scrollback stays clean.
        """
        full_diff = False
        idx = 0

        hint_parts = [
            f"{style('↑/↓', fg=self.theme.info, bold=True)} {style('Navigate', fg=MUTED_GREY)}",
        ]
        if allow_diff_toggle:
            hint_parts.append(f"{style('f', fg=self.theme.info, bold=True)} {style('full diff', fg=MUTED_GREY)}")
        if extra_review_fn is not None:
            hint_parts.append(f"{style('ctrl+r', fg=self.theme.info, bold=True)} {style('Review', fg=MUTED_GREY)}")
        hint_parts.append(f"{style('tab', fg=self.theme.info, bold=True)} {style('Amend', fg=MUTED_GREY)}")
        sep = f" {style('·', fg=MUTED_GREY)} "
        key_hints = f"  {sep.join(hint_parts)}\n {style('esc to cancel', fg=MUTED_GREY)}"

        def _cols() -> int:
            return shutil.get_terminal_size((100, 30)).columns

        def _emit(text: str) -> int:
            print(text)
            return _count_printed_rows(text, _cols())

        def _render_menu_text() -> str:
            out_lines: List[str] = []
            for i, opt in enumerate(options):
                if i == idx:
                    out_lines.append(f"{style('>', fg=self.theme.info, bold=True)} {style(opt, fg=self.theme.info, bold=True)}")
                else:
                    out_lines.append(f"  {style(opt, fg='#c9d1d9')}")
            out_lines.append("")
            out_lines.append(key_hints)
            return "\n".join(out_lines)

        def _draw_all() -> Tuple[int, int]:
            h_rows = _emit(render_preview_fn(full_diff))
            h_rows += _emit(f"\n{style(question, fg=self.theme.subheads, bold=True)}")
            m_rows = _emit(_render_menu_text())
            return h_rows, m_rows

        header_rows, menu_rows = _draw_all()
        try:
            while True:
                key = poll_key(non_blocking=False)
                if key in ("UP", "DOWN"):
                    idx = (idx - 1) % len(options) if key == "UP" else (idx + 1) % len(options)
                    _erase_printed_rows(menu_rows)
                    menu_rows = _emit(_render_menu_text())
                elif key in ("1", "2", "3") and int(key) <= len(options):
                    _erase_printed_rows(header_rows + menu_rows)
                    return int(key) - 1, None
                elif key == "ENTER":
                    _erase_printed_rows(header_rows + menu_rows)
                    return idx, None
                elif key in ("ESC", "q"):
                    _erase_printed_rows(header_rows + menu_rows)
                    return len(options) - 1, None
                elif key == "TAB":
                    amend_prompt = f"\n  {style('Amend / tell agent what to do instead:', fg=self.theme.warning, bold=True)} "
                    amend_txt = input(amend_prompt)
                    amend_rows = _count_printed_rows(amend_prompt + amend_txt, _cols())
                    _erase_printed_rows(header_rows + menu_rows + amend_rows)
                    return len(options) - 1, amend_txt.strip() or None
                elif allow_diff_toggle and key in ("f", "F"):
                    full_diff = not full_diff
                    _erase_printed_rows(header_rows + menu_rows)
                    header_rows, menu_rows = _draw_all()
                elif key == "CTRL_R" and extra_review_fn is not None:
                    _erase_printed_rows(header_rows + menu_rows)
                    review_txt = extra_review_fn() or ""
                    header_rows = _emit(review_txt) if review_txt else 0
                    header_rows += _emit(f"\n{style(question, fg=self.theme.subheads, bold=True)}")
                    menu_rows = _emit(_render_menu_text())
        except KeyboardInterrupt:
            _erase_printed_rows(header_rows + menu_rows)
            return len(options) - 1, None

    def prompt_ask_user(
        self,
        question: str,
        options: List[str],
        allow_custom: bool = True,
    ) -> str:
        """Render interactive arrow/hotkey selector with optional custom text input."""
        clean_opts = [o.strip() for o in options if o.strip()][:4]
        items = [f"{i}. {opt}" for i, opt in enumerate(clean_opts, 1)]
        custom_idx = -1
        if allow_custom:
            custom_idx = len(items)
            items.append(f"{len(items) + 1}. Other (custom input)")
        if not items:
            return input(f"\n  {style(question, fg=self.theme.info, bold=True)}: ").strip()

        cols = shutil.get_terminal_size((100, 30)).columns
        hdr = f"\n  {style('?', fg=self.theme.info, bold=True)} {style(question, fg=self.theme.subheads, bold=True)}\n"
        print(hdr)
        idx = 0

        def _render_choices() -> str:
            out_l: List[str] = []
            for i, lbl in enumerate(items):
                if i == idx:
                    out_l.append(f"  {style('>', fg=self.theme.info, bold=True)} {style(lbl, fg=self.theme.info, bold=True)}")
                else:
                    out_l.append(f"    {style(lbl, fg='#c9d1d9')}")
            out_l.append(f"\n  {style('↑/↓ or 1-' + str(len(items)) + ' · enter Confirm', fg=self.theme.dim)}")
            return "\n".join(out_l)

        body = _render_choices()
        print(body)

        def _cleanup(extra_rows: int = 0) -> None:
            _erase_printed_rows(_count_printed_rows(hdr, cols) + _count_printed_rows(body, cols) + extra_rows)

        chosen_idx = 0
        try:
            while True:
                k = poll_key(non_blocking=False)
                if k in ("UP", "DOWN"):
                    idx = (idx - 1) % len(items) if k == "UP" else (idx + 1) % len(items)
                    _erase_printed_rows(_count_printed_rows(body, cols))
                    body = _render_choices()
                    print(body)
                elif isinstance(k, str) and k.isdigit() and 1 <= int(k) <= len(items):
                    chosen_idx = int(k) - 1
                    break
                elif k == "ENTER":
                    chosen_idx = idx
                    break
                elif k == "ESC":
                    _cleanup()
                    return clean_opts[0] if clean_opts else "Cancelled"
        except KeyboardInterrupt:
            _cleanup()
            return clean_opts[0] if clean_opts else "Cancelled"

        if allow_custom and chosen_idx == custom_idx:
            p_str = f"\n  {style('Custom answer:', fg=self.theme.warning, bold=True)} "
            custom_val = input(p_str).strip()
            _cleanup(_count_printed_rows(p_str + custom_val, cols))
            return custom_val or (clean_opts[0] if clean_opts else "")

        _cleanup()
        return clean_opts[chosen_idx] if chosen_idx < len(clean_opts) else ""

    def prompt_file_approval(
        self,
        file_path: str,
        old_content: str,
        new_content: str,
        mode_setter: Callable[[AutonomyMode], None],
        reason: Optional[str] = None,
    ) -> Tuple[bool, Optional[str]]:
        options = [
            "1. Yes, accept this change",
            "2. Yes, allow edits this session (auto)",
            "3. No, reject this change",
        ]
        choice, feedback = self._run_approval_menu(
            question="Accept this file edit?",
            options=options,
            render_preview_fn=lambda full: self.render_pending_diff_block(
                file_path, old_content, new_content, reason=reason, full_diff=full
            ),
            extra_review_fn=lambda: self.tui.diff(file_path, old_content, new_content, side_by_side=True),
            allow_diff_toggle=True,
        )
        if choice == 1:
            mode_setter(AutonomyMode.AUTO)
            return True, None
        return (choice == 0), feedback

    def prompt_command_approval(
        self,
        command: str,
        cwd: Optional[str],
        mode_setter: Callable[[AutonomyMode], None],
    ) -> Tuple[bool, Optional[str]]:
        cols = shutil.get_terminal_size((100, 30)).columns
        rule = style("─" * max(12, cols - 2), fg=RULE_GREY)

        def _render_cmd(_: bool) -> str:
            out = [
                "",
                style("Pending command", fg=self.theme.warning, bold=True),
                rule,
                f"  {style('$ ' + command, fg=self.theme.subheads, bold=True)}",
            ]
            if cwd:
                out.append(f"  {style('Directory: ' + cwd, fg=MUTED_GREY)}")
            return "\n".join(out)

        options = [
            "1. Yes, execute command",
            "2. Yes, allow commands in sandbox (yolo)",
            "3. No, reject command",
        ]
        choice, feedback = self._run_approval_menu(
            question="Execute this command?",
            options=options,
            render_preview_fn=_render_cmd,
            extra_review_fn=None,
            allow_diff_toggle=False,
        )
        if choice == 1:
            mode_setter(AutonomyMode.YOLO)
            return True, None
        return (choice == 0), feedback

    # --- Shimmer Text Helper ---

    def _shimmer_line(self, text: str, offset: float, frame_idx: int, elapsed_s: Optional[int] = None) -> str:
        import math
        cols = shutil.get_terminal_size((100, 30)).columns
        suffix = f" {format_elapsed_duration(elapsed_s)}" if elapsed_s is not None and elapsed_s >= 1 else ""
        max_len = max(20, cols - 14 - len(suffix))
        clamped = text[:max_len] + ("..." if len(text) > max_len else "")
        spinner = style(_BRAILLE_FRAMES[frame_idx % len(_BRAILLE_FRAMES)], fg=SPINNER_GREY, bold=True)

        base_grey = SHIMMER_BASE_GREY
        highlight_cyan = SHIMMER_SPOTLIGHT_CYAN
        span = len(clamped) + 12
        center = (offset % span) - 4.0

        chars_out: List[str] = []
        for i, ch in enumerate(clamped):
            if ch.isspace():
                chars_out.append(ch)
                continue
            dist = abs(i - center)
            intensity = math.exp(-(dist * dist) / 5.5)
            rgb = lerp_color(base_grey, highlight_cyan, intensity)
            chars_out.append(f"{fg_color(rgb)}{ch}")

        suffix_styled = f"{fg_color(SPINNER_GREY)}{suffix}" if suffix else ""
        return f" {spinner}  {''.join(chars_out)}{suffix_styled}\033[0m"

    # --- Concurrent Live Execution Engine (Spinner + Shimmer + Queued Steering Input) ---

    def execute_turn_interactive(
        self,
        agent: Any,
        user_prompt: str,
        attachments: List[Attachment],
        ui_queue: queue.Queue,
        steering_queue: queue.Queue,
        btw_handler: Callable[[str], str],
        display_prompt: Optional[str] = None,
    ) -> Tuple[TurnResult, List[str]]:
        """
        Runs agent.run(...) in a worker thread while main thread renders:
        - Animated Braille spinner + 24-bit TrueColor shimmer wave
        - Rotating └ Tip: hints
        - Live queued user messages (▸ msg / └ Sending to agent...)
        - Live responsive > input box (type & queue next turns, ↑ to edit queued, /btw, ESC to cancel)
        """
        print(render_turn_header(display_prompt or user_prompt, attachments, self.theme, expanded=self.expanded))

        if not sys.stdin.isatty() or not sys.stdout.isatty():
            turn = agent.run(
                prompt=user_prompt,
                attachments=attachments,
                cancel_event=None,
                steering_queue=steering_queue,
            )
            self._print_turn_completion(user_prompt, attachments, turn)
            return turn, []

        cancel_event = threading.Event()
        done_event = threading.Event()
        holder: Dict[str, Any] = {"turn": None, "err": None}

        def _status_cb(stage: str, text: str) -> None:
            ui_queue.put(("status", text))

        def _action_cb(rec: AgentActionRecord) -> None:
            ui_queue.put(("action", rec))

        def _tasks_cb(task_list: List[Dict[str, str]]) -> None:
            ui_queue.put(("tasks", task_list))

        def _worker() -> None:
            try:
                holder["turn"] = agent.run(
                    prompt=user_prompt,
                    attachments=attachments,
                    status_cb=_status_cb,
                    action_cb=_action_cb,
                    tasks_cb=_tasks_cb,
                    cancel_event=cancel_event,
                    steering_queue=steering_queue,
                )
            except Exception as exc:
                holder["err"] = exc
            finally:
                done_event.set()

        t = threading.Thread(target=_worker, daemon=True)
        t.start()

        status_text = "Loading workspace & skills..."
        completed_actions: List[AgentActionRecord] = []
        live_tasks: List[Dict[str, str]] = []
        queued_next_turns: List[str] = []
        live_buf = ""
        turn_tips = self._shuffled_tips_for_turn()
        tip_idx = 0
        tip_tick = 0
        offset = 0.0
        frame_idx = 0
        stage_started_at = time.perf_counter()
        cancel_started_at: Optional[float] = None
        zone_lines: List[str] = []
        zone_cursor_idx = 0
        zone_cursor_pos = 0

        def _clear_zone() -> None:
            nonlocal zone_lines
            if zone_lines:
                cols = shutil.get_terminal_size((100, 30)).columns
                clear_reflowed_block(zone_lines, zone_cursor_idx, zone_cursor_pos, cols)
                zone_lines = []

        def _draw_zone() -> None:
            nonlocal zone_lines, zone_cursor_idx, zone_cursor_pos
            cols = shutil.get_terminal_size((100, 30)).columns
            muted_grey = MUTED_GREY
            rule_grey = RULE_GREY
            rule = style("─" * max(12, cols - 2), fg=rule_grey)
            chunk_w = max(12, cols - 4)
            lines: List[str] = []

            if completed_actions:
                last = completed_actions[-1]
                st_dot = style("●", fg=self.theme.success if last.success else self.theme.error)
                sum_budget = max(8, cols - len(last.tool_name) - 6)
                styled_sum = style_action_summary(last, self.theme, muted_fg=muted_grey, max_width=sum_budget)
                lines.append(f" {st_dot} {style(last.tool_name, fg=self.theme.warning, bold=True)} {styled_sum}")

            if live_tasks:
                for t_item in live_tasks[:6]:
                    st_t = t_item.get("status", "pending")
                    title_t = str(t_item.get("title") or "")[:max(12, cols - 8)]
                    if st_t == "completed":
                        lines.append(f"   {style('✓', fg=self.theme.success, bold=True)} {style(title_t, fg=muted_grey)}")
                    elif st_t == "in_progress":
                        lines.append(f"   {style('●', fg=self.theme.info, bold=True)} {style(title_t, fg=self.theme.subheads, bold=True)}")
                    else:
                        lines.append(f"   {style('○', fg=muted_grey)} {style(title_t, fg=muted_grey)}")

            elapsed_now = int(time.perf_counter() - stage_started_at)
            lines.append(self._shimmer_line(status_text, offset, frame_idx, elapsed_s=elapsed_now))
            tip_txt = turn_tips[tip_idx % len(turn_tips)]
            tip_budget = max(10, cols - 6)
            tip_clamped = (tip_txt[: tip_budget - 1] + "…") if len(tip_txt) > tip_budget else tip_txt
            lines.append(f"  {style('└', fg=muted_grey)} {style(tip_clamped, fg=muted_grey)}")

            for q_msg in queued_next_turns[-2:]:
                preview = q_msg[:max(10, cols - 10)]
                lines.append(f" {style('▸', fg=muted_grey)} {style(preview, fg=muted_grey)}")
                lines.append(f"   {style('└ Sending to agent...', fg=self.theme.warning)}")

            lines.append(rule)
            # Keep live_buf within single visible window tail if extraordinarily long
            visible_tail = live_buf[-(chunk_w - 1):] if len(live_buf) >= chunk_w else live_buf
            cursor_row = len(lines)
            cursor_col = 3 + len(visible_tail)
            lines.append(f"{style('>', fg=self.theme.info, bold=True)} {style(visible_tail, fg=self.theme.subheads)}")
            lines.append(rule)

            raw_hint = "Press up to edit queued messages" if queued_next_turns else "esc to cancel"
            lines.append(
                format_prompt_footer(
                    left_hint=raw_hint,
                    mode=agent.config.mode,
                    model=agent.router.active_model,
                    effort=agent.config.effort,
                    theme=self.theme,
                    cols=cols,
                )
            )

            write_frame_atomic(
                prev_lines=zone_lines,
                prev_cursor_idx=zone_cursor_idx,
                prev_cursor_pos=zone_cursor_pos,
                new_lines=lines,
                new_cursor_idx=cursor_row,
                new_cursor_col=cursor_col,
                cols=cols,
            )
            zone_lines = list(lines)
            zone_cursor_idx = cursor_row
            zone_cursor_pos = 2 + len(visible_tail)

        try:
            while not done_event.is_set():
                # Drain worker UI queue
                while True:
                    try:
                        ev_type, ev_val = ui_queue.get_nowait()
                    except queue.Empty:
                        break

                    if ev_type == "status":
                        new_status = str(ev_val)
                        if new_status != status_text:
                            status_text = new_status
                            stage_started_at = time.perf_counter()
                    elif ev_type == "action":
                        completed_actions.append(ev_val)
                    elif ev_type == "tasks":
                        live_tasks = list(ev_val or [])
                    elif ev_type == "ask_user":
                        _clear_zone()
                        qreq: AskUserRequest = ev_val
                        qreq.answer = self.prompt_ask_user(qreq.question, qreq.options, allow_custom=qreq.allow_custom)
                        qreq.event.set()
                    elif ev_type == "approval":
                        _clear_zone()
                        req: ApprovalRequest = ev_val
                        if req.kind == "file":
                            req.decision, req.feedback = self.prompt_file_approval(
                                req.path_or_cmd, req.old_text, req.new_text, lambda m: agent.config.__setattr__("mode", m), reason=req.reason
                            )
                        else:
                            req.decision, req.feedback = self.prompt_command_approval(
                                req.path_or_cmd, req.reason, lambda m: agent.config.__setattr__("mode", m)
                            )
                        req.event.set()

                # Drain all pending keys cleanly so typing never lags behind spinner frames
                for _ in range(64):
                    k = poll_key(non_blocking=True)
                    if k is None:
                        break
                    if k == "ESC":
                        cancel_event.set()
                        if cancel_started_at is None:
                            cancel_started_at = time.perf_counter()
                        if hasattr(agent, "tools") and hasattr(agent.tools, "cancel_active"):
                            agent.tools.cancel_active()
                        status_text = "Cancelling turn..."
                    elif k == "UP" and not live_buf and queued_next_turns:
                        live_buf = queued_next_turns.pop()
                    elif k == "BACKSPACE":
                        if live_buf:
                            live_buf = live_buf[:-1]
                    elif k == "ENTER" and live_buf.strip():
                        msg = live_buf.strip()
                        live_buf = ""
                        if msg.lower().startswith("/btw "):
                            _clear_zone()
                            ans = btw_handler(msg[5:].strip())
                            print(f"\n {style('💬 /btw:', fg=self.theme.info, bold=True)} {ans}\n")
                        else:
                            queued_next_turns.append(msg)
                            steering_queue.put(msg)
                    elif isinstance(k, str) and len(k) == 1 and k.isprintable():
                        live_buf += k

                _draw_zone()
                if cancel_event.is_set() and cancel_started_at is not None and (time.perf_counter() - cancel_started_at) >= 1.5:
                    holder["timed_out_cancel"] = True
                    break
                offset += 0.65
                frame_idx += 1
                tip_tick += 1
                if tip_tick % 75 == 0:
                    tip_idx += 1
                time.sleep(0.065)
        except KeyboardInterrupt:
            cancel_event.set()
            if hasattr(agent, "tools") and hasattr(agent.tools, "cancel_active"):
                agent.tools.cancel_active()
            holder["interrupted"] = True
        finally:
            _clear_zone()

        t.join(timeout=0.15 if (cancel_event.is_set() or holder.get("interrupted")) else 1.0)
        if holder.get("timed_out_cancel") or ((holder.get("interrupted") or cancel_event.is_set()) and holder["turn"] is None):
            turn = TurnResult(user_prompt=user_prompt, cancelled=True, final_answer="Turn cancelled by user (ESC).")
        elif holder["err"] is not None:
            turn = TurnResult(user_prompt=user_prompt, error=str(holder["err"]), final_answer=f"Error: {holder['err']}")
        else:
            turn = holder["turn"]

        self._print_turn_completion(user_prompt, attachments, turn)
        # Return leftover queued items if user typed after LLM finished last step
        remaining: List[str] = []
        while True:
            try:
                remaining.append(str(steering_queue.get_nowait()))
            except queue.Empty:
                break
        return turn, remaining

    def print_typewriter(self, rendered_text: str, max_duration_s: float = 0.85) -> None:
        """Render finalized ANSI/Markdown text with an ultra-fast, escape-safe typewriter effect."""
        import re

        if not rendered_text:
            return
        if not sys.stdout.isatty() or not sys.stdin.isatty():
            print(rendered_text)
            return

        tokens = re.findall(r"\x1b\]8;;[^\x1b]*\x1b\\|\x1b\[[0-?]*[ -/]*[@-~]|[^\x1b]", rendered_text)
        visible_count = sum(1 for t in tokens if not t.startswith("\x1b"))
        if visible_count == 0:
            print(rendered_text)
            return

        # Group characters into crisp 2-8 char chunks so even long outputs finish within ~0.85s
        chunk_size = max(2, min(12, visible_count // 45 + 2))
        n_steps = max(1, visible_count // chunk_size)
        delay = min(0.012, max_duration_s / n_steps)

        vis_acc = 0
        skip_anim = False
        idx = 0
        sys.stdout.write("\033[?25l")
        sys.stdout.flush()
        try:
            while idx < len(tokens):
                tok = tokens[idx]
                sys.stdout.write(tok)
                if not tok.startswith("\x1b"):
                    vis_acc += 1
                    if not skip_anim and vis_acc >= chunk_size:
                        vis_acc = 0
                        sys.stdout.flush()
                        if poll_key(non_blocking=True) in ("ENTER", " ", "ESC"):
                            skip_anim = True
                        else:
                            time.sleep(delay)
                idx += 1
            sys.stdout.write("\n")
        finally:
            sys.stdout.write("\033[?25h")
            sys.stdout.flush()

    def _print_turn_completion(self, prompt: str, attachments: List[Attachment], turn: TurnResult) -> None:
        self.last_turn_record = (prompt, attachments, turn)
        trace = render_turn_trace(turn, self.theme, expanded=self.expanded)
        if trace:
            print(trace)
        if turn.final_answer:
            print()
            self.print_typewriter(self.md.render(turn.final_answer))
            print()

    def toggle_expand_and_redraw(self) -> None:
        self.expanded = not self.expanded
        if self.last_turn_record is None:
            print(style(f"  Verbose mode: {'EXPANDED' if self.expanded else 'COLLAPSED'}", fg=self.theme.dim))
            return
        prompt, attachments, turn = self.last_turn_record
        print(f"\n{style('─── Toggled View (' + ('EXPANDED' if self.expanded else 'COLLAPSED') + ') ───', fg=self.theme.border)}")
        print(render_turn_header(prompt, attachments, self.theme, expanded=self.expanded))
        trace = render_turn_trace(turn, self.theme, expanded=self.expanded)
        if trace:
            print(trace)
        print()
