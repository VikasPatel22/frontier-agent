"""Smart Action Trace Coalescer, Middle Elision & ctrl+o Expand/Collapse Renderer."""

from __future__ import annotations

import re
import shutil
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from tuiharness import Theme, style

from ..types import AgentActionRecord, Attachment, TurnResult


def style_action_summary(
    rec: AgentActionRecord,
    theme: Theme,
    muted_fg: Optional[tuple[int, int, int]] = None,
    max_width: int = 80,
) -> str:
    """Render action summary with green `+lines` and red `-lines` diff counters."""
    text = rec.summary or ""
    fg_muted = muted_fg or theme.dim
    m = re.search(r"^(.*?)\s*\(\+(\d+)\s+-(\d+)\)\s*$", text)
    if m or (rec.additions > 0 or rec.deletions > 0):
        base = m.group(1) if m else re.sub(r"\s*\(\+\d+\s+-\d+\)\s*$", "", text)
        add_n = int(m.group(2)) if m else rec.additions
        del_n = int(m.group(3)) if m else rec.deletions
        diff_plain = f"(+{add_n} -{del_n})"
        base_budget = max(4, max_width - len(diff_plain) - 1)
        if len(base) > base_budget:
            base = base[: base_budget - 1] + "…"
        plus_s = style(f"+{add_n}", fg=theme.success, bold=True)
        minus_s = style(f"-{del_n}", fg=theme.error, bold=True)
        return (
            f"{style(base, fg=fg_muted)} "
            f"{style('(', fg=fg_muted)}{plus_s} {minus_s}{style(')', fg=fg_muted)}"
        ).strip()
    if len(text) > max_width:
        text = text[: max_width - 1] + "…"
    return style(text, fg=fg_muted)


def format_media_strip_lines(
    attachments: List[Attachment],
    theme: Theme,
    expanded: bool = False,
) -> List[str]:
    """
    Format attachment header strip matching frontier CLI style:
    - Single: `  ▸  📎 1 media attached (clipboard, 20 KB, image/png)  (ctrl+o to expand)`
    - Multi:  `  ▸  📎 2 media attached  (ctrl+o to expand)`
    """
    if not attachments:
        return []

    def _source_name(att: Attachment) -> str:
        return "clipboard" if (att.label or "").startswith("clip_") else att.label

    if len(attachments) == 1:
        att = attachments[0]
        summary = f"1 media attached ({_source_name(att)}, {att.size_human}, {att.mime_type})"
    else:
        summary = f"{len(attachments)} media attached"

    arrow = "▾" if expanded else "▸"
    hint = "" if expanded else "  (ctrl+o to expand)"
    lines = [
        f"  {style(arrow, fg=theme.subheads)}  {style(f'📎 {summary}', fg=theme.subheads)}{style(hint, fg=theme.dim)}"
    ]
    if expanded:
        for att in attachments:
            lines.append(
                f"     {style('•', fg=theme.dim)} {style(f'[{att.media_kind.upper()}]', fg=theme.info)} "
                f"{style(_source_name(att), fg=theme.subheads)} {style(f'({att.size_human}, {att.mime_type})', fg=theme.dim)}"
            )
    return lines


@dataclass
class ActionGroup:
    """Coalesced consecutive actions sharing category/verb."""
    category: str
    items: List[AgentActionRecord] = field(default_factory=list)

    @property
    def all_ok(self) -> bool:
        return all(i.success for i in self.items)

    def render_summary(self, theme: Theme, expanded: bool = False) -> List[str]:
        dot = style("●", fg=theme.success if self.all_ok else theme.error, bold=True)
        verb_map = {
            "read": "Explored",
            "search": "Searched",
            "edit": "Edited",
            "command": "Ran",
            "verify": "Verified",
            "task": "Checked",
            "skill": "Loaded",
        }
        verb = style(verb_map.get(self.category, "Executed"), fg=theme.warning, bold=True)

        noun = {
            "read": ("file", "files"),
            "search": ("query", "queries"),
            "edit": ("file", "files"),
            "command": ("command", "commands"),
            "verify": ("check", "checks"),
            "task": ("task", "tasks"),
            "skill": ("skill", "skills"),
        }.get(self.category, ("step", "steps"))

        unique_targets: List[str] = []
        seen_t: set[str] = set()
        for it in self.items:
            t = (it.target or it.tool_name or "").strip()
            if t and t not in seen_t:
                seen_t.add(t)
                unique_targets.append(t)

        # File reads/edits count distinct files explored/modified; other actions count steps
        if self.category in ("read", "edit") and unique_targets:
            count = len(unique_targets)
        else:
            count = len(self.items)
        unit = noun[0] if count == 1 else noun[1]
        fail_count = sum(1 for i in self.items if not i.success)

        if not unique_targets:
            preview = ""
        elif len(unique_targets) == 1:
            preview = f"({unique_targets[0]})"
        else:
            shown: List[str] = []
            used_chars = 0
            for t in unique_targets:
                if len(shown) >= 3 or (shown and used_chars + len(t) + 2 > 54):
                    break
                shown.append(t)
                used_chars += len(t) + 2
            if not shown:
                shown = [unique_targets[0]]
            rem = len(unique_targets) - len(shown)
            preview = f"({', '.join(shown)}, +{rem})" if rem > 0 else f"({', '.join(shown)})"

        if not self.all_ok and len(self.items) == 1 and unique_targets:
            header = f" {dot} {verb} {style(f'({unique_targets[0]}) failed', fg=theme.dim)}"
        elif fail_count > 0:
            fail_tag = f" ({fail_count} failed)"
            header = f" {dot} {verb} {style(f'{count} {unit}', bold=True)} {style(preview + fail_tag, fg=theme.dim)}"
        else:
            header = f" {dot} {verb} {style(f'{count} {unit}', bold=True)} {style(preview, fg=theme.dim)}".rstrip()

        if not expanded:
            return [header]

        lines = [header]
        for rec in self.items:
            st = style("✓", fg=theme.success) if rec.success else style("✗", fg=theme.error)
            sum_rendered = style_action_summary(rec, theme, muted_fg=theme.subheads, max_width=72)
            lines.append(
                f"     {st} {style(rec.tool_name, fg=theme.info)} {sum_rendered} "
                f"{style(f'[{rec.duration_ms:.1f}ms]', fg=theme.dim)}"
            )
            if rec.detail and not rec.success:
                lines.append(f"       {style(rec.detail.splitlines()[0][:100], fg=theme.error)}")
        return lines


def coalesce_actions(actions: List[AgentActionRecord]) -> List[ActionGroup]:
    """Batch consecutive actions of the same category into clean visual groups."""
    groups: List[ActionGroup] = []
    for act in actions:
        if groups and groups[-1].category == act.category:
            groups[-1].items.append(act)
        else:
            groups.append(ActionGroup(category=act.category, items=[act]))
    return groups


def format_elapsed_duration(elapsed_s: float, decimals_under_minute: int = 0) -> str:
    """Format elapsed seconds concisely (`42s`, `2m 38s`, or `1h 5m 12s`)."""
    total_int = max(0, int(elapsed_s))
    if total_int >= 3600:
        hrs, rem = divmod(total_int, 3600)
        mins, secs = divmod(rem, 60)
        return f"{hrs}h {mins}m {secs}s"
    if total_int >= 60:
        mins, secs = divmod(total_int, 60)
        return f"{mins}m {secs}s"
    if decimals_under_minute > 0:
        return f"{elapsed_s:.{decimals_under_minute}f}s"
    return f"{total_int}s"


def render_turn_header(
    user_prompt: str,
    attachments: Optional[List[Attachment]],
    theme: Theme,
    expanded: bool = False,
) -> str:
    cols = shutil.get_terminal_size((100, 30)).columns
    rule = style("─" * max(40, cols - 2), fg=theme.border)
    chevron = style(">", fg=theme.info, bold=True)
    prompt_styled = style(user_prompt, fg=theme.info, bold=True)

    lines: List[str] = []
    if attachments:
        lines.extend(format_media_strip_lines(attachments, theme, expanded=expanded))
    lines.extend([rule, f"{chevron} {prompt_styled}"])
    return "\n".join(lines)


def render_turn_trace(turn: TurnResult, theme: Theme, expanded: bool = False) -> str:
    """Render Thought summary + Coalesced Actions with Middle Elision (... N more actions ...)."""
    lines: List[str] = []

    if turn.thought_text or turn.thought_duration_s > 0:
        cols = shutil.get_terminal_size((100, 30)).columns
        icon = style("▾" if expanded else "○", fg=theme.subheads)
        dur = f"Thought for {format_elapsed_duration(turn.thought_duration_s, decimals_under_minute=1)}"
        max_prev = max(48, cols - len(dur) - 16)
        flat_thought = " ".join(turn.thought_text.split())
        preview = flat_thought[:max_prev]
        ellipsis = "..." if len(flat_thought) > max_prev else ""
        if preview and not expanded:
            lines.append(f" {icon} {style(f'{dur} ({preview}{ellipsis})', fg=theme.dim)}")
        else:
            lines.append(f" {icon} {style(dur, fg=theme.dim)}")
        if expanded and turn.thought_text:
            for tline in turn.thought_text.splitlines()[:25]:
                lines.append(f"   {style('│', fg=theme.border)} {style(tline, fg=theme.quote)}")

    groups = coalesce_actions(turn.actions)
    if groups:
        if not expanded and len(groups) > 4:
            # Show first 2 groups, collapse middle, show last 2 groups
            for g in groups[:2]:
                lines.extend(g.render_summary(theme, expanded=False))

            middle_actions = [a for g in groups[2:-2] for a in g.items]
            counts: Dict[str, int] = {}
            fails: Dict[str, int] = {}
            for a in middle_actions:
                counts[a.category] = counts.get(a.category, 0) + 1
                if not a.success:
                    fails[a.category] = fails.get(a.category, 0) + 1
            noun_labels = {
                "read": ("read", "reads"),
                "search": ("search", "searches"),
                "edit": ("edit", "edits"),
                "command": ("command", "commands"),
                "verify": ("check", "checks"),
                "task": ("task", "tasks"),
            }
            parts: List[str] = []
            for k, v in counts.items():
                sing, plur = noun_labels.get(k, (k, f"{k}s"))
                lbl = sing if v == 1 else plur
                f_cnt = fails.get(k, 0)
                parts.append(f"{v} {lbl}: {f_cnt} failed" if f_cnt else f"{v} {lbl}")
            breakdown = ", ".join(parts)
            lines.append(f" {style(f'... {len(middle_actions)} more actions ({breakdown}) ...', fg=theme.dim)}")

            for idx, g in enumerate(groups[-2:]):
                g_lines = g.render_summary(theme, expanded=False)
                if idx == 1:
                    g_lines[-1] += style(" (ctrl+o to expand)", fg=theme.dim)
                lines.extend(g_lines)
        else:
            for idx, g in enumerate(groups):
                g_lines = g.render_summary(theme, expanded=expanded)
                if not expanded and idx == len(groups) - 1:
                    g_lines[-1] += style(" (ctrl+o to expand)", fg=theme.dim)
                lines.extend(g_lines)

    if getattr(turn, "tasks", None):
        lines.append(f" {style('Checklist:', fg=theme.subheads, bold=True)}")
        for t_item in turn.tasks[:8]:
            st_t = str(t_item.get("status") or "pending")
            title_t = str(t_item.get("title") or "")
            if st_t == "completed":
                lines.append(f"   {style('✓', fg=theme.success, bold=True)} {style(title_t, fg=theme.dim)}")
            elif st_t == "in_progress":
                lines.append(f"   {style('●', fg=theme.info, bold=True)} {style(title_t, fg=theme.subheads, bold=True)}")
            else:
                lines.append(f"   {style('○', fg=theme.dim)} {style(title_t, fg=theme.dim)}")

    if turn.interventions:
        for inv in turn.interventions:
            lines.append(f" {style('▲ LoopCircuit:', fg=theme.warning, bold=True)} {style(inv, fg=theme.warning)}")

    if turn.grounding.checked:
        score_pct = int(round(turn.grounding.grounding_score * 100))
        if turn.grounding.is_grounded and not turn.grounding.contradictions:
            lines.append(
                f" {style('🛡️ GroundAnchor:', fg=theme.success, bold=True)} "
                f"{style(f'Verified {score_pct}% ({turn.grounding.latency_ms:.2f}ms)', fg=theme.dim)}"
            )
        else:
            c_msg = "; ".join(turn.grounding.contradictions[:2]) or f"score {score_pct}%"
            lines.append(
                f" {style('🛡️ GroundAnchor Warning:', fg=theme.warning, bold=True)} {style(c_msg, fg=theme.warning)}"
            )

    return "\n".join(lines)
