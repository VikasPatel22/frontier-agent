"""Enhanced terminal Markdown renderer extending tuiharness with width-wrapped tables,
copy-clean syntax highlighting, diagram detection, and clickable OSC-8 links.
"""

from __future__ import annotations

import re
import shutil
import sys
from dataclasses import replace
from typing import List, Tuple, Union

from tuiharness import MarkdownRenderer, Theme, format_inline_math, format_math_block, get_theme, style, visible_len
from tuiharness.icons import Icons


# Pure neutral grayscale constants (R == G == B) so muted terminal text never renders bluish-grey
MUTED_GREY = "#7a7a7a"
CONTEXT_GREY = "#9a9a9a"
RULE_GREY = "#383838"
SPINNER_GREY = "#848484"
SHIMMER_BASE_GREY = "#767676"
SHIMMER_SPOTLIGHT_CYAN = "#7dd3fc"


def neutralize_theme(theme: Union[str, Theme]) -> Theme:
    """Replace blue-tinted slate grays on default themes with crisp neutral grays."""
    t = get_theme(theme) if isinstance(theme, str) else theme
    if t.name in ("cyberpunk", "minimal"):
        return replace(t, dim=MUTED_GREY, quote=CONTEXT_GREY, border=RULE_GREY, code_bg="#1c1c1c")
    return t


_BOX_DRAWING_CHARS = set("┌┐└┘├┤┬┴┼─│═║╔╗╚╝╠╣╦╩╬▲▼◄►")

_PY_KEYWORDS = {
    "False", "None", "True", "and", "as", "assert", "async", "await", "break",
    "class", "continue", "def", "del", "elif", "else", "except", "finally",
    "for", "from", "global", "if", "import", "in", "is", "lambda", "nonlocal",
    "not", "or", "pass", "raise", "return", "try", "while", "with", "yield",
}

_JS_KEYWORDS = {
    "async", "await", "const", "let", "var", "function", "return", "if", "else",
    "for", "while", "import", "from", "export", "default", "class", "new",
    "try", "catch", "throw", "true", "false", "null", "undefined", "type", "interface",
}


def vis_len(text: str) -> int:
    """Measure visible terminal column width ignoring both CSI colors and OSC-8 hyperlinks."""
    no_osc8 = re.sub(r"\x1b\]8;;[^\x1b]*\x1b\\", "", text)
    return visible_len(no_osc8)


def count_terminal_rows(text: str, cols: int) -> int:
    """Count physical terminal rows occupied by printing `text`, accounting for line wrapping."""
    safe_cols = max(1, cols)
    rows = 0
    for ln in text.split("\n"):
        plain_w = vis_len(ln)
        rows += max(1, (plain_w + safe_cols - 1) // safe_cols)
    return rows


def erase_terminal_rows(rows: int) -> None:
    """Erase `rows` physical lines above the current cursor position cleanly."""
    if rows <= 0:
        return
    sys.stdout.write(f"\033[{rows}A\r\033[J")
    sys.stdout.flush()


def clear_reflowed_block(
    prev_lines: List[str],
    cursor_line_idx: int,
    cursor_pos_in_line: int,
    current_cols: int,
) -> None:
    """Erase a previously rendered block accurately even after terminal resize reflow."""
    if not prev_lines:
        return
    safe_cols = max(1, current_cols)
    line_rows = [max(1, (vis_len(ln) + safe_cols - 1) // safe_cols) for ln in prev_lines]
    cur_idx = max(0, min(cursor_line_idx, len(prev_lines) - 1))
    rows_before = sum(line_rows[:cur_idx])
    cursor_sub_row = max(0, cursor_pos_in_line) // safe_cols
    cursor_phys_row = rows_before + cursor_sub_row
    if cursor_phys_row > 0:
        sys.stdout.write(f"\033[{cursor_phys_row}A")
    sys.stdout.write("\r\033[J")
    sys.stdout.flush()


def write_frame_atomic(
    prev_lines: List[str],
    prev_cursor_idx: int,
    prev_cursor_pos: int,
    new_lines: List[str],
    new_cursor_idx: int,
    new_cursor_col: int,
    cols: int,
) -> Tuple[int, int]:
    """
    Render or overwrite a multi-line TUI block atomically using DEC Synchronized Output
    (\\033[?2026h ... \\033[?2026l) and in-place line overwrites so the terminal never blinks.
    """
    safe_cols = max(1, cols)
    new_row_counts = [max(1, (vis_len(ln) + safe_cols - 1) // safe_cols) for ln in new_lines]
    total_rows = sum(new_row_counts)
    cur_idx = max(0, min(new_cursor_idx, max(0, len(new_lines) - 1)))
    cursor_phys_row = sum(new_row_counts[:cur_idx])

    out: List[str] = ["\033[?2026h\033[?25l"]
    if prev_lines:
        prev_row_counts = [max(1, (vis_len(ln) + safe_cols - 1) // safe_cols) for ln in prev_lines]
        prev_total_rows = sum(prev_row_counts)
        prev_cur_idx = max(0, min(prev_cursor_idx, len(prev_lines) - 1))
        prev_cursor_phys = sum(prev_row_counts[:prev_cur_idx]) + (max(0, prev_cursor_pos) // safe_cols)
        if prev_cursor_phys > 0:
            out.append(f"\033[{prev_cursor_phys}A")
        out.append("\r")

        # Avoid emitting a trailing newline on the bottom line when height is steady
        # so terminals with "scroll to output" never yank mouse-wheel scroll position.
        steady_no_trail_nl = (
            prev_total_rows == total_rows
            and bool(new_lines)
            and new_row_counts[-1] == 1
            and vis_len(new_lines[-1]) < safe_cols
        )
        if steady_no_trail_nl:
            for ln in new_lines[:-1]:
                out.append(f"\033[2K{ln}\n")
            out.append(f"\033[2K{new_lines[-1]}")
            rows_up = max(0, (total_rows - 1) - cursor_phys_row)
        else:
            for ln in new_lines:
                out.append(f"\033[2K{ln}\n")
            if prev_total_rows > total_rows:
                out.append("\033[J")
            rows_up = total_rows - cursor_phys_row
    else:
        out.append("\n".join(new_lines) + "\n")
        rows_up = total_rows - cursor_phys_row

    if rows_up > 0:
        out.append(f"\033[{rows_up}A")
    out.append(f"\033[{new_cursor_col}G\033[?25h\033[?2026l")

    sys.stdout.write("".join(out))
    sys.stdout.flush()
    return total_rows, cursor_phys_row


def osc8_link(url: str, label: str) -> str:
    """Wrap text in terminal OSC-8 hyperlink escape sequence."""
    return f"\033]8;;{url}\033\\{label}\033]8;;\033\\"


def wrap_ansi_text(text: str, width: int) -> List[str]:
    """Word-wrap text containing ANSI TrueColor / hyperlink escapes by visible column width."""
    if width <= 4:
        return [text]
    if vis_len(text) <= width:
        return [text]

    # Keep styled ANSI/OSC spans together when splitting tokens
    tokens = re.findall(r"(?:\x1b\]8;;[^\x1b]*\x1b\\[^\x1b]*\x1b\]8;;\x1b\\|\x1b\[[0-9;]*m[^\x1b]*\x1b\[0m|\S+)\s*", text)
    if not tokens:
        return [text]

    lines: List[str] = []
    cur = ""
    cur_len = 0

    for tok in tokens:
        tok_vis = vis_len(tok.rstrip())
        tok_full_vis = vis_len(tok)
        if cur and (cur_len + tok_vis > width):
            lines.append(cur.rstrip() + "\033[0m")
            cur = tok
            cur_len = tok_full_vis
        elif not cur and tok_vis > width:
            # Force break oversized single token smoothly
            lines.append(tok.rstrip() + "\033[0m")
            cur = ""
            cur_len = 0
        else:
            cur += tok
            cur_len += tok_full_vis

    if cur.strip():
        lines.append(cur.rstrip() + "\033[0m")
    return lines or [""]


class MarkdownPlusRenderer(MarkdownRenderer):
    """
    Production terminal Markdown engine built on tuiharness:
    - Terminal-width-aware word-wrapped Markdown tables with inline pills & crisp dividers
    - Copy-paste clean syntax-highlighted code blocks (Python, Bash, JSON, JS/TS, Diff)
    - Smart Unicode diagram block preservation (no double-boxing)
    - Clickable cyan OSC-8 links & snake_case-safe inline formatting
    """

    def __init__(self, theme: Union[str, Theme] = "cyberpunk", max_width: int = 110):
        super().__init__(theme=neutralize_theme(theme))
        self.max_width = max_width

    def _term_width(self) -> int:
        cols = shutil.get_terminal_size((100, 30)).columns
        return max(50, min(cols - 2, self.max_width))

    def render(self, md_text: str) -> str:
        lines = md_text.strip().splitlines()
        rendered_lines: List[str] = []

        in_code_block = False
        code_block_lines: List[str] = []
        code_lang = ""

        in_math_block = False
        math_block_lines: List[str] = []

        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if stripped.startswith("```"):
                if not in_code_block:
                    in_code_block = True
                    code_lang = stripped[3:].strip()
                    code_block_lines = []
                else:
                    in_code_block = False
                    rendered_lines.append(self._render_code_block(code_block_lines, code_lang))
                i += 1
                continue

            if in_code_block:
                code_block_lines.append(line)
                i += 1
                continue

            if stripped.startswith("$$"):
                if stripped.endswith("$$") and len(stripped) > 2:
                    rendered_lines.append(format_math_block(stripped[2:-2].strip(), theme=self.theme))
                    i += 1
                    continue
                elif not in_math_block:
                    in_math_block = True
                    math_block_lines = []
                    i += 1
                    continue
                else:
                    in_math_block = False
                    rendered_lines.append(format_math_block(" ".join(math_block_lines), theme=self.theme))
                    i += 1
                    continue

            if in_math_block:
                math_block_lines.append(line)
                i += 1
                continue

            if re.match(r"^(\*\*\*|---|___)$", stripped):
                rendered_lines.append(style("─────", fg=self.theme.dim))
                i += 1
                continue

            if stripped.startswith("#"):
                m = re.match(r"^(#{1,6})\s+(.*)$", stripped)
                if m:
                    level = len(m.group(1))
                    title = self._render_inlines(m.group(2))
                    if level == 1:
                        rendered_lines.append(f"\n{style(title, fg=self.theme.h1, bold=True, underline=True)}")
                    elif level == 2:
                        rendered_lines.append(f"\n{style(title, fg=self.theme.h1, bold=True, underline=True)}")
                    else:
                        rendered_lines.append(f"\n{style(title, fg=self.theme.h2, bold=True)}")
                    i += 1
                    continue

            if stripped.startswith(">"):
                quote_text = stripped[1:].strip()
                if quote_text.startswith("[!"):
                    cm = re.match(r"^\[!([A-Z]+)\]\s*(.*)$", quote_text)
                    if cm:
                        c_type, c_msg = cm.group(1), cm.group(2)
                        badge_col = self.theme.warning if c_type in ("WARNING", "CAUTION") else (
                            self.theme.success if c_type in ("TIP", "IMPORTANT") else self.theme.info
                        )
                        hdr = style(f" {Icons.SPARKLE} {c_type} ", fg="#000000", bg=badge_col, bold=True)
                        rendered_lines.append(f"  {hdr} {self._render_inlines(c_msg)}")
                        i += 1
                        continue
                rendered_lines.append(
                    f"  {style('│', fg=self.theme.quote)} {style(self._render_inlines(quote_text), fg=self.theme.quote, italic=True)}"
                )
                i += 1
                continue

            list_match = re.match(r"^(\s*)[-*+]\s+(.*)$", line)
            if list_match:
                indent = "  " * (len(list_match.group(1)) // 2 + 1)
                item = self._render_inlines(list_match.group(2))
                rendered_lines.append(f"{indent}{style('•', fg=self.theme.bullets)} {item}")
                i += 1
                continue

            num_match = re.match(r"^(\s*)(\d+)\.\s+(.*)$", line)
            if num_match:
                indent = "  " * (len(num_match.group(1)) // 2)
                num = num_match.group(2)
                item = self._render_inlines(num_match.group(3))
                rendered_lines.append(f"{indent}{style(f'{num}.', fg=self.theme.info, bold=True)} {item}")
                i += 1
                continue

            if "|" in stripped and stripped.startswith("|") and stripped.endswith("|"):
                table_lines = [stripped]
                while i + 1 < len(lines) and "|" in lines[i + 1]:
                    i += 1
                    table_lines.append(lines[i].strip())
                rendered_lines.append(self._render_table(table_lines))
                i += 1
                continue

            rendered_lines.append(self._render_inlines(line))
            i += 1

        return "\n".join(rendered_lines)

    def _render_inlines(self, text: str) -> str:
        # Protect code spans & links from accidental bold/italic substitutions
        placeholders: List[str] = []

        def _hold(styled: str) -> str:
            idx = len(placeholders)
            placeholders.append(styled)
            return f"\x00PH{idx}\x00"

        # 1. Markdown links: [label](url)
        text = re.sub(
            r"\[([^\]]+)\]\((https?://[^)\s]+|file://[^)\s]+)\)",
            lambda m: _hold(osc8_link(m.group(2), style(m.group(1), fg=self.theme.info, underline=True))),
            text,
        )

        # 2. Inline code: `code`
        text = re.sub(
            r"`([^`]+)`",
            lambda m: _hold(style(f" {m.group(1)} ", fg=self.theme.h1, bg=self.theme.code_bg, bold=True)),
            text,
        )

        # 3. Raw URLs (only outside already-held tokens)
        text = re.sub(
            r"(https?://[^\s\])>]+)",
            lambda m: _hold(osc8_link(m.group(1), style(m.group(1), fg=self.theme.info, underline=True))),
            text,
        )

        # 4. Inline math: $formula$
        text = re.sub(
            r"\$([^$\n]+)\$",
            lambda m: _hold(format_inline_math(m.group(1), theme=self.theme)),
            text,
        )

        # 5. Bold & Italic (snake_case safe!)
        text = re.sub(r"\*\*([^*]+)\*\*|__([^_]+)__", lambda m: style(m.group(1) or m.group(2), bold=True), text)
        text = re.sub(r"(?<!\w)\*([^*\n]+)\*(?!\w)|(?<!\w)_([^_\n]+)_(?!\w)", lambda m: style(m.group(1) or m.group(2), italic=True), text)
        text = re.sub(r"~~([^~]+)~~", lambda m: style(m.group(1), strike=True), text)

        for idx, rep in enumerate(placeholders):
            text = text.replace(f"\x00PH{idx}\x00", rep)
        return text

    def _render_code_block(self, lines: List[str], lang: str) -> str:
        joined = "\n".join(lines)
        is_diagram = any(ch in _BOX_DRAWING_CHARS for ch in joined)
        if is_diagram:
            return "\n".join(f"  {style(ln, fg=self.theme.subheads)}" for ln in lines)

        lang_l = (lang or "").lower()
        highlighted: List[str] = []
        for ln in lines:
            highlighted.append("  " + self._highlight_code_line(ln, lang_l))
        return "\n" + "\n".join(highlighted) + "\n"

    def _highlight_code_line(self, line: str, lang: str) -> str:
        s = line.lstrip()
        if lang in ("diff",):
            if line.startswith("+"):
                return style(line, fg=self.theme.success)
            if line.startswith("-"):
                return style(line, fg=self.theme.error)
            if line.startswith("@@"):
                return style(line, fg=self.theme.info)
            return style(line, fg=self.theme.dim)

        if s.startswith("#") or (lang in ("js", "ts", "javascript", "typescript", "go", "rust") and s.startswith("//")):
            return style(line, fg=self.theme.dim, italic=True)

        # Inline string + comment + keyword tokenizing cleanly without destroying spacing
        token_pattern = re.compile(
            r"""(#.*$|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\b\d+(?:\.\d+)?\b|--?[a-zA-Z0-9_-]+|\b[A-Za-z_][A-Za-z0-9_]*\b)"""
        )
        kw_set = _PY_KEYWORDS if lang in ("py", "python", "") else (_JS_KEYWORDS if lang in ("js", "ts", "javascript", "typescript") else set())

        out: List[str] = []
        pos = 0
        for m in token_pattern.finditer(line):
            if m.start() > pos:
                out.append(style(line[pos:m.start()], fg=self.theme.subheads))
            tok = m.group(0)
            if tok.startswith("#") and lang in ("", "py", "python", "bash", "sh", "zsh", "powershell", "yaml", "yml", "toml"):
                out.append(style(tok, fg=self.theme.dim, italic=True))
            elif (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
                out.append(style(tok, fg=self.theme.code))
            elif tok.startswith("-"):
                out.append(style(tok, fg=self.theme.info))
            elif tok.isdigit() or re.match(r"^\d+\.\d+$", tok):
                out.append(style(tok, fg=self.theme.bullets))
            elif tok in kw_set:
                out.append(style(tok, fg=self.theme.h3, bold=True))
            else:
                out.append(style(tok, fg=self.theme.subheads))
            pos = m.end()

        if pos < len(line):
            out.append(style(line[pos:], fg=self.theme.subheads))
        return "".join(out)

    def _render_table(self, lines: List[str]) -> str:
        rows = [[c.strip() for c in l.split("|")[1:-1]] for l in lines]
        if len(rows) < 2:
            return "\n".join(lines)

        headers = rows[0]
        data_rows = [r for r in rows[1:] if not all(re.match(r"^[-:]+$", c.replace(" ", "")) for c in r)]
        ncols = len(headers)
        term_w = self._term_width()

        # Render inline markup first so visible widths reflect final styled pills/links
        styled_headers = [self._render_inlines(h) for h in headers]
        styled_rows = [[self._render_inlines(c) for c in (r + [""] * ncols)[:ncols]] for r in data_rows]

        # Compute natural vs proportional column budgets fitting cleanly within terminal width
        natural_widths = [vis_len(h) for h in styled_headers]
        for r in styled_rows:
            for c_idx in range(ncols):
                natural_widths[c_idx] = max(natural_widths[c_idx], vis_len(r[c_idx]))

        sep_overhead = (ncols - 1) * 3 + 2
        avail = max(ncols * 8, term_w - sep_overhead)
        if sum(natural_widths) <= avail:
            col_widths = natural_widths
        else:
            # Give shorter columns (like key/shortcut) their natural width when small, wrap long columns
            col_widths = list(natural_widths)
            total = sum(col_widths)
            while total > avail:
                widest_idx = max(range(ncols), key=lambda k: col_widths[k])
                if col_widths[widest_idx] <= 10:
                    break
                col_widths[widest_idx] -= 1
                total -= 1

        def format_row(cells: List[str], is_header: bool = False) -> List[str]:
            wrapped_cols = [wrap_ansi_text(cells[idx], col_widths[idx]) for idx in range(ncols)]
            max_lines = max(len(wc) for wc in wrapped_cols)
            out_lines: List[str] = []
            for line_idx in range(max_lines):
                parts: List[str] = []
                for col_idx in range(ncols):
                    cell_txt = wrapped_cols[col_idx][line_idx] if line_idx < len(wrapped_cols[col_idx]) else ""
                    pad = " " * max(0, col_widths[col_idx] - vis_len(cell_txt))
                    if is_header:
                        parts.append(style(cell_txt, fg=self.theme.subheads, bold=True) + pad)
                    else:
                        parts.append(cell_txt + pad)
                divider = style(" │ ", fg=self.theme.border)
                out_lines.append(" " + divider.join(parts))
            return out_lines

        sep_segments = [style("─" * w, fg=self.theme.border) for w in col_widths]
        mid_sep = " " + style("─┼─", fg=self.theme.border).join(sep_segments)

        output = ["", *format_row(styled_headers, is_header=True), mid_sep]
        for r in styled_rows:
            output.extend(format_row(r, is_header=False))
        output.append("")
        return "\n".join(output)
