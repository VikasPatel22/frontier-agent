"""Cross-platform Raw Terminal Keyboard Engine, Slash/Mention Autocomplete, Shift+Tab & Ctrl+V Paste."""

from __future__ import annotations

import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from tuiharness import Theme, style

from ..types import Attachment, AutonomyMode, EffortLevel, MEDIA_EXTENSIONS
from .coalescer import format_media_strip_lines
from .markdown_plus import (
    MUTED_GREY,
    RULE_GREY,
    clear_reflowed_block,
    count_terminal_rows,
    vis_len,
    write_frame_atomic,
)


SLASH_COMMANDS: List[Tuple[str, str]] = [
    ("/help", "Show keyboard shortcuts & slash command reference"),
    ("/resume", "Browse saved past sessions and pick one to resume"),
    ("/rewind", "Rewind chat & file edits up to any of last 5 prompts"),
    ("/run-command", "Run a shell command directly in workspace (or use !cmd)"),
    ("/btw", "Ask a quick side question without altering session context"),
    ("/attach", "Attach image, audio, video, PDF, or file (/attach <path>)"),
    ("/paste", "Paste screenshot image or copied files from OS clipboard"),
    ("/provider", "Choose provider, enter API key / custom URL & pick model"),
    ("/key", "Enter or update provider API key (masked input)"),
    ("/endpoint", "Configure custom OpenAI-compatible endpoint URL"),
    ("/models", "List all live models available on active endpoint"),
    ("/model", "Switch model or interactively pick from endpoint models"),
    ("/mode", "Switch autonomy mode directly (safe / auto / plan / yolo)"),
    ("/steps", "Configure max steps per turn (default 60)"),
    ("/plan", "Switch to Plan mode or outline steps for a goal"),
    ("/effort", "Cycle reasoning effort (low / medium / high / xhigh)"),
    ("/undo", "Revert workspace files to previous checkpoint"),
    ("/checkpoints", "List and inspect saved state snapshots"),
    ("/diff", "Display colored git diff of workspace modifications"),
    ("/verify", "Run syntax validation and project test suite"),
    ("/search", "Run live SearchHarnes query (free DDG/SearXNG/Wiki)"),
    ("/ground", "Toggle automatic GroundAnchor hallucination verification"),
    ("/compact", "Compact older messages while preserving key decisions"),
    ("/context", "Inspect context window usage and token budget breakdown"),
    ("/cost", "Show per-turn token counts and USD spend summary"),
    ("/history", "Show recent prompts, line diffs, and turn outcomes"),
    ("/copy", "Copy the latest assistant response to OS clipboard"),
    ("/export", "Export full session conversation to Markdown file"),
    ("/status", "Display active provider, model, files, and session state"),
    ("/doctor", "Run live engine & API configuration diagnostics"),
    ("/init", "Scan repo and generate FRONTIER.md project memory"),
    ("/skills", "Browse and pin modular agent skills"),
    ("/mcp", "List, add, reload, or toggle MCP servers (~/.frontier/mcp.json)"),
    ("/stats", "Show session tokens, cost, latency, and grounding telemetry"),
    ("/theme", "Switch cockpit theme (cyberpunk, monokai_pro, dracula, nord)"),
    ("/clear", "Clear current conversation memory"),
    ("/exit", "Save trace and exit FrontierAgent"),
]


def _win_shift_pressed() -> bool:
    """Detect physical Shift key state on Windows for Shift+Tab recognition."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        return bool(ctypes.windll.user32.GetAsyncKeyState(0x10) & 0x8000)
    except Exception:
        return False


def _read_csi_sequence(
    getch_fn: Callable[[], str],
    has_char_fn: Callable[[], bool],
) -> str:
    """
    Parse CSI sequence after leading ESC+'[' cleanly across Windows VT & Unix.
    Supports arrows, Shift+Tab, Home/End/Delete, SGR mouse (right-click -> RIGHT_CLICK),
    and Bracketed Paste (\\x1b[200~ ... \\x1b[201~ -> 'PASTE:...').
    """
    buf = ""
    for _ in range(64):
        if not has_char_fn():
            time.sleep(0.004)
            if not has_char_fn():
                break
        ch = getch_fn()
        buf += ch
        if "\x40" <= ch <= "\x7e":  # CSI final byte (@ through ~)
            break

    exact_map = {
        "A": "UP",
        "B": "DOWN",
        "C": "RIGHT",
        "D": "LEFT",
        "H": "HOME",
        "F": "END",
        "Z": "SHIFT_TAB",
        "1~": "HOME",
        "4~": "END",
        "7~": "HOME",
        "8~": "END",
        "3~": "DELETE",
    }
    if buf in exact_map:
        return exact_map[buf]

    # SGR extended mouse reporting: <button;x;yM (press) or <button;x;ym (release)
    if buf.startswith("<") and buf.endswith(("M", "m")):
        parts = buf[1:-1].split(";")
        if len(parts) >= 1 and parts[0].isdigit():
            btn_code = int(parts[0])
            # Mask Shift/Alt/Ctrl bits (4|8|16), preserve button (0..3) + motion (32) + wheel (64)
            if (btn_code & 0x63) == 2 and buf.endswith("M"):
                return "RIGHT_CLICK"
        return "MOUSE_EVENT"

    # Bracketed Paste payload up to \x1b[201~
    if buf == "200~":
        pasted: List[str] = []
        tail = ""
        for _ in range(65536):
            if not has_char_fn():
                time.sleep(0.008)
                if not has_char_fn():
                    break
            c = getch_fn()
            pasted.append(c)
            tail = (tail + c)[-6:]
            if tail == "\x1b[201~":
                del pasted[-6:]
                break
        return "PASTE:" + "".join(pasted)

    return "NOOP" if len(buf) > 1 else "ESC"


def poll_key(non_blocking: bool = False) -> Optional[str]:
    """Read normalized keypress across Windows (msvcrt) and Unix (termios)."""
    if os.name == "nt":
        import msvcrt
        if non_blocking and not msvcrt.kbhit():
            return None
        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ch2 = msvcrt.getwch()
            # DOS/BIOS Alt+V sends prefix \x00 + '/' (scan code 0x2F) in ConHost
            if ch == "\x00" and ch2 == "/":
                return "CTRL_V"
            mapping = {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT", "S": "DELETE", "G": "HOME", "O": "END"}
            return mapping.get(ch2, f"EXT_{ch2}")
        if ch == "\t":
            return "SHIFT_TAB" if _win_shift_pressed() else "TAB"
        if ch == "\x1b":
            # Briefly yield for trailing VT sequence (\x1bv Alt+V, \x1b[... CSI/mouse/paste)
            if not msvcrt.kbhit():
                time.sleep(0.005)
            if msvcrt.kbhit():
                nxt = msvcrt.getwch()
                if nxt in ("v", "V"):
                    return "CTRL_V"
                if nxt == "[":
                    return _read_csi_sequence(msvcrt.getwch, msvcrt.kbhit)
                if nxt == "O":
                    if not msvcrt.kbhit():
                        time.sleep(0.004)
                    if msvcrt.kbhit():
                        ss3 = msvcrt.getwch()
                        return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT", "H": "HOME", "F": "END"}.get(ss3, "NOOP")
            return "ESC"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch in ("\x08", "\x7f"):
            return "BACKSPACE"
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\x12":
            return "CTRL_R"
        if ch == "\x0f":
            return "CTRL_O"
        if ch == "\x16":
            return "CTRL_V"
        if ch == "\x0c":
            return "CTRL_L"
        return ch

    import select
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        if non_blocking:
            ready, _, _ = select.select([sys.stdin], [], [], 0.0)
            if not ready:
                return None
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            ready, _, _ = select.select([sys.stdin], [], [], 0.02)
            if ready:
                ch2 = sys.stdin.read(1)
                if ch2 in ("v", "V"):
                    return "CTRL_V"
                if ch2 == "[":
                    return _read_csi_sequence(
                        lambda: sys.stdin.read(1),
                        lambda: bool(select.select([sys.stdin], [], [], 0.02)[0]),
                    )
                if ch2 == "O" and select.select([sys.stdin], [], [], 0.02)[0]:
                    ss3 = sys.stdin.read(1)
                    return {"A": "UP", "B": "DOWN", "C": "RIGHT", "D": "LEFT", "H": "HOME", "F": "END"}.get(ss3, "NOOP")
            return "ESC"
        if ch == "\t":
            return "TAB"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch in ("\x08", "\x7f"):
            return "BACKSPACE"
        if ch == "\x03":
            raise KeyboardInterrupt
        if ch == "\x12":
            return "CTRL_R"
        if ch == "\x0f":
            return "CTRL_O"
        if ch == "\x16":
            return "CTRL_V"
        if ch == "\x0c":
            return "CTRL_L"
        return ch
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _win_window_text(hwnd: int) -> str:
    """Return window title for foreground terminal window comparison on Windows."""
    if not hwnd or os.name != "nt":
        return ""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(256)
        ctypes.windll.user32.GetWindowTextW(hwnd, buf, 256)
        return buf.value
    except Exception:
        return ""


class _WinCtrlVWatcher:
    """
    Active-tab-scoped detector for Ctrl+V bitmap image pastes in Windows Terminal,
    which swallows Ctrl+V without writing to ConPTY stdin when clipboard has no text.
    Only activates while read_prompt() owns the active foreground terminal window & tab.
    """

    def __init__(self) -> None:
        self.enabled = (os.name == "nt")
        self.anchor_hwnd = 0
        self.anchor_title = ""
        self._last_paste_ts = 0.0
        self._v_was_down = False
        if self.enabled:
            self.refresh_focus(clear_key_edge=True)

    def refresh_focus(self, clear_key_edge: bool = False) -> None:
        if not self.enabled:
            return
        try:
            import ctypes
            u32 = ctypes.windll.user32
            fg = int(u32.GetForegroundWindow() or 0)
            if fg:
                self.anchor_hwnd = fg
                self.anchor_title = _win_window_text(fg)
            if clear_key_edge:
                u32.GetAsyncKeyState(0x56)
                self._v_was_down = bool(u32.GetAsyncKeyState(0x56) & 0x8000)
        except Exception:
            self.enabled = False

    def note_paste(self) -> None:
        self._last_paste_ts = time.monotonic()

    def poll_swallowed_ctrl_v(self) -> bool:
        if not self.enabled:
            return False
        if not self.anchor_hwnd:
            self.refresh_focus(clear_key_edge=True)
            if not self.anchor_hwnd:
                return False
        if (time.monotonic() - self._last_paste_ts) < 0.35:
            return False
        try:
            import ctypes
            import msvcrt
            u32 = ctypes.windll.user32
            fg = int(u32.GetForegroundWindow() or 0)
            cur_title = _win_window_text(fg) if fg else ""
            if fg != self.anchor_hwnd or (self.anchor_title and cur_title != self.anchor_title):
                self._v_was_down = False
                return False

            v_state = u32.GetAsyncKeyState(0x56)
            v_down = bool(v_state & 0x8000)
            v_tapped = bool(v_state & 0x0001)
            edge_pressed = (v_down or v_tapped) and not self._v_was_down
            self._v_was_down = v_down
            if not edge_pressed:
                return False

            ctrl_down = bool(u32.GetAsyncKeyState(0x11) & 0x8000)
            alt_down = bool(u32.GetAsyncKeyState(0x12) & 0x8000)
            if not ctrl_down or alt_down:
                return False

            # Yield briefly: if terminal forwarded \x16 or pasted text into stdin, let stdin handle it
            time.sleep(0.025)
            if msvcrt.kbhit():
                self._last_paste_ts = time.monotonic()
                return False

            self._last_paste_ts = time.monotonic()
            return True
        except Exception:
            return False


class _PromptTerminalMode:
    """
    Enable Bracketed Paste (\\033[?2004h) while keeping native terminal mouse wheel
    scrolling and text selection completely unintercepted.
    """

    def __init__(self) -> None:
        self._active = sys.stdin.isatty() and sys.stdout.isatty()
        self._win_in_handle = None
        self._win_orig_mode: Optional[int] = None

    def __enter__(self) -> "_PromptTerminalMode":
        if not self._active:
            return self
        if os.name == "nt":
            try:
                import ctypes
                k32 = ctypes.windll.kernel32
                h_in = k32.GetStdHandle(-10)
                mode = ctypes.c_ulong()
                if k32.GetConsoleMode(h_in, ctypes.byref(mode)):
                    self._win_in_handle = h_in
                    self._win_orig_mode = mode.value
                    # Enable VT input (0x0200) without stealing native mouse wheel / QuickEdit scroll
                    new_mode = (mode.value | 0x0200) & ~0x0010
                    k32.SetConsoleMode(h_in, new_mode)
            except Exception:
                pass
        # Ensure X11 mouse wheel capture stays OFF so terminal wheel scroll is native and smooth
        sys.stdout.write("\033[?1000l\033[?1006l\033[?2004h")
        sys.stdout.flush()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if not self._active:
            return
        sys.stdout.write("\033[?2004l")
        sys.stdout.flush()
        if os.name == "nt" and self._win_in_handle is not None and self._win_orig_mode is not None:
            try:
                import ctypes
                ctypes.windll.kernel32.SetConsoleMode(self._win_in_handle, self._win_orig_mode)
            except Exception:
                pass


def resolve_media_path(raw_path: str, workspace: Path) -> Optional[Path]:
    """Resolve user-supplied or pasted file path relative to home or workspace."""
    cleaned = raw_path.strip().strip("\"'")
    if not cleaned:
        return None
    p = Path(os.path.expanduser(cleaned))
    cand = p.resolve() if p.is_absolute() else (workspace / p).resolve()
    return cand if cand.exists() and cand.is_file() else None


def extract_media_attachments(
    text: str,
    workspace: Path,
    strip_media_tokens: bool = False,
    keep_at_mentions: bool = True,
) -> Tuple[str, List[Attachment]]:
    """
    Extract @mentions, quoted local file paths, and unquoted media file tokens
    whose extensions belong to MEDIA_EXTENSIONS.
    Optionally strips standalone pasted/dragged media tokens from `text`.
    """
    atts: List[Attachment] = []
    seen_paths: set[str] = set()
    matched_spans: List[Tuple[int, int]] = []

    def _try_add(raw_tok: str, span: Optional[Tuple[int, int]] = None) -> bool:
        cand = resolve_media_path(raw_tok, workspace)
        if cand and cand.suffix.lower() in MEDIA_EXTENSIONS:
            key = str(cand)
            if key not in seen_paths:
                seen_paths.add(key)
                atts.append(Attachment.from_path(key))
            if span is not None:
                matched_spans.append(span)
            return True
        return False

    for m in re.finditer(r"@([^\s]+)", text):
        _try_add(m.group(1), None if keep_at_mentions else m.span())

    for m in re.finditer(r'(["\'])([^"\'\r\n]+\.[A-Za-z0-9]{2,5})\1', text):
        _try_add(m.group(2), m.span())

    # Match Windows drive paths (C:\...) or POSIX/relative paths (/... or ./...) with media extensions
    path_pat = re.compile(r'(?<!\S)(?:[A-Za-z]:[\\/][^\s"\']+|(?:\.{1,2}[\\/]|~[\\/]|/)[^\s"\']+|[A-Za-z0-9_.\-/\\]+?\.[A-Za-z0-9]{2,5})(?=\s|$)')
    for m in path_pat.finditer(text):
        tok = m.group(0)
        if tok.startswith("@"):
            continue
        # Skip ranges already covered by a quoted span
        if any(s0 <= m.start() and m.end() <= s1 for s0, s1 in matched_spans):
            continue
        _try_add(tok, m.span())

    if not strip_media_tokens or not matched_spans:
        return text, atts

    out_parts: List[str] = []
    cursor = 0
    for s0, s1 in sorted(matched_spans):
        if s0 >= cursor:
            out_parts.append(text[cursor:s0])
            cursor = s1
    out_parts.append(text[cursor:])
    cleaned = re.sub(r" {2,}", " ", "".join(out_parts)).strip()
    return cleaned, atts


def _win_clipboard_fast_probe() -> Tuple[bool, List[str], Optional[str]]:
    """
    Fast (<2ms) ctypes inspection of Windows clipboard formats:
    Returns (has_image_format, drop_file_paths, text_if_no_image_or_drop).
    Avoids slow PowerShell startup when pasting plain text or Explorer file drops.
    """
    import ctypes
    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32
    sh32 = ctypes.windll.shell32

    CF_BITMAP = 2
    CF_DIB = 8
    CF_UNICODETEXT = 13
    CF_HDROP = 15
    CF_DIBV5 = 17
    png_fmt = u32.RegisterClipboardFormatW("PNG")
    mime_png_fmt = u32.RegisterClipboardFormatW("image/png")

    has_img = any(bool(u32.IsClipboardFormatAvailable(fmt)) for fmt in (CF_DIB, CF_DIBV5, CF_BITMAP, png_fmt, mime_png_fmt))
    has_drop = bool(u32.IsClipboardFormatAvailable(CF_HDROP))
    has_text = bool(u32.IsClipboardFormatAvailable(CF_UNICODETEXT))

    u32.GetClipboardData.restype = ctypes.c_void_p
    u32.GetClipboardData.argtypes = [ctypes.c_uint]
    k32.GlobalLock.restype = ctypes.c_void_p
    k32.GlobalLock.argtypes = [ctypes.c_void_p]
    k32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    sh32.DragQueryFileW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_wchar_p, ctypes.c_uint]
    sh32.DragQueryFileW.restype = ctypes.c_uint

    if not u32.OpenClipboard(0):
        return has_img, [], None
    try:
        drop_files: List[str] = []
        if has_drop:
            h_drop = u32.GetClipboardData(CF_HDROP)
            if h_drop:
                cnt = sh32.DragQueryFileW(h_drop, 0xFFFFFFFF, None, 0)
                for idx in range(cnt):
                    buf = ctypes.create_unicode_buffer(1024)
                    if sh32.DragQueryFileW(h_drop, idx, buf, 1024) > 0:
                        drop_files.append(buf.value)
        if drop_files:
            return False, drop_files, None
        if has_img:
            return True, [], None
        if has_text:
            h_txt = u32.GetClipboardData(CF_UNICODETEXT)
            if h_txt:
                ptr = k32.GlobalLock(h_txt)
                if ptr:
                    try:
                        txt = ctypes.wstring_at(ptr)
                        return False, [], txt
                    finally:
                        k32.GlobalUnlock(h_txt)
    finally:
        u32.CloseClipboard()
    return has_img, [], None


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


def _dib_to_png_bytes(dib: bytes) -> Optional[bytes]:
    """Convert raw Win32 CF_DIB / CF_DIBV5 (24-bit BGR or 32-bit BGRA/bitfields) to PNG bytes."""
    if len(dib) < 40:
        return None
    header_size = struct.unpack_from("<I", dib, 0)[0]
    if header_size < 40 or header_size > len(dib):
        return None
    width, raw_height, _planes, bpp, compression = struct.unpack_from("<iiHHI", dib, 4)
    if width <= 0 or raw_height == 0 or bpp not in (24, 32) or compression not in (0, 3):
        return None

    height = abs(raw_height)
    top_down = raw_height < 0
    clr_used = struct.unpack_from("<I", dib, 32)[0]
    offset = header_size
    if header_size == 40 and compression == 3:
        offset += 12
    offset += clr_used * 4

    stride = ((width * bpp + 31) // 32) * 4
    if offset + stride * height > len(dib):
        return None

    rows: List[bytes] = []
    if bpp == 24:
        for y in range(height):
            src_y = y if top_down else (height - 1 - y)
            base = offset + src_y * stride
            row_px = bytearray(1 + width * 3)
            for x in range(width):
                p = base + x * 3
                row_px[1 + x * 3] = dib[p + 2]
                row_px[2 + x * 3] = dib[p + 1]
                row_px[3 + x * 3] = dib[p]
            rows.append(bytes(row_px))
        color_type = 2
    else:
        any_alpha = False
        raw_rgba: List[bytearray] = []
        for y in range(height):
            src_y = y if top_down else (height - 1 - y)
            base = offset + src_y * stride
            row_px = bytearray(1 + width * 4)
            for x in range(width):
                p = base + x * 4
                a = dib[p + 3]
                if a:
                    any_alpha = True
                row_px[1 + x * 4] = dib[p + 2]
                row_px[2 + x * 4] = dib[p + 1]
                row_px[3 + x * 4] = dib[p]
                row_px[4 + x * 4] = a
            raw_rgba.append(row_px)
        if not any_alpha:
            for row_px in raw_rgba:
                for x in range(width):
                    row_px[4 + x * 4] = 255
        rows = [bytes(r) for r in raw_rgba]
        color_type = 6

    ihdr = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    idat = zlib.compress(b"".join(rows), level=6)
    return b"\x89PNG\r\n\x1a\n" + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _win_ctypes_save_clipboard_image(target_png: Path) -> bool:
    """Fast (<5ms) pure-Python Win32 clipboard image extractor supporting PNG, DIBV5, and DIB."""
    import ctypes

    u32 = ctypes.windll.user32
    k32 = ctypes.windll.kernel32

    CF_DIB = 8
    CF_DIBV5 = 17
    png_fmt = u32.RegisterClipboardFormatW("PNG")
    mime_png_fmt = u32.RegisterClipboardFormatW("image/png")

    u32.GetClipboardData.restype = ctypes.c_void_p
    u32.GetClipboardData.argtypes = [ctypes.c_uint]
    k32.GlobalLock.restype = ctypes.c_void_p
    k32.GlobalLock.argtypes = [ctypes.c_void_p]
    k32.GlobalSize.restype = ctypes.c_size_t
    k32.GlobalSize.argtypes = [ctypes.c_void_p]
    k32.GlobalUnlock.argtypes = [ctypes.c_void_p]

    for _ in range(3):
        if u32.OpenClipboard(0):
            break
        time.sleep(0.015)
    else:
        return False

    try:
        for fmt in (png_fmt, mime_png_fmt):
            if fmt and u32.IsClipboardFormatAvailable(fmt):
                h = u32.GetClipboardData(fmt)
                if h:
                    sz = k32.GlobalSize(h)
                    ptr = k32.GlobalLock(h)
                    if ptr and sz > 8:
                        try:
                            raw = ctypes.string_at(ptr, sz)
                            if raw.startswith(b"\x89PNG"):
                                target_png.write_bytes(raw)
                                return True
                        finally:
                            k32.GlobalUnlock(h)

        for fmt in (CF_DIBV5, CF_DIB):
            if u32.IsClipboardFormatAvailable(fmt):
                h = u32.GetClipboardData(fmt)
                if h:
                    sz = k32.GlobalSize(h)
                    ptr = k32.GlobalLock(h)
                    if ptr and sz >= 40:
                        try:
                            dib = ctypes.string_at(ptr, sz)
                        finally:
                            k32.GlobalUnlock(h)
                        png_bytes = _dib_to_png_bytes(dib)
                        if png_bytes:
                            target_png.write_bytes(png_bytes)
                            return True
    except Exception:
        return False
    finally:
        u32.CloseClipboard()
    return False


def _win_powershell_save_clipboard_image(target_png: Path) -> Tuple[List[Attachment], Optional[str]]:
    """Invoke STA PowerShell with retry + System.Drawing to save clipboard bitmap/PNG to disk."""
    ps_script = (
        "Add-Type -AssemblyName System.Windows.Forms, System.Drawing; "
        "$outPath = $env:FRONTIER_CLIP_PNG; "
        "for ($k = 0; $k -lt 5; $k++) { "
        "  try { "
        "    $img = [System.Windows.Forms.Clipboard]::GetImage(); "
        "    if ($null -ne $img) { $img.Save($outPath, [System.Drawing.Imaging.ImageFormat]::Png); Write-Output 'IMAGE'; break } "
        "    $dobj = [System.Windows.Forms.Clipboard]::GetDataObject(); "
        "    if ($null -ne $dobj -and $dobj.GetDataPresent('PNG')) { "
        "      $ms = $dobj.GetData('PNG'); "
        "      if ($null -ne $ms) { "
        "        $fs = [System.IO.File]::Create($outPath); $ms.CopyTo($fs); $fs.Close(); "
        "        Write-Output 'IMAGE'; break "
        "      } "
        "    } "
        "    if ([System.Windows.Forms.Clipboard]::ContainsFileDropList()) { "
        "      foreach ($f in [System.Windows.Forms.Clipboard]::GetFileDropList()) { Write-Output ('FILE:' + $f) }; break "
        "    } "
        "    $txt = [System.Windows.Forms.Clipboard]::GetText(); "
        "    if ($txt) { Write-Output ('TEXT:' + $txt) } "
        "    break "
        "  } catch { Start-Sleep -Milliseconds 60 } "
        "}"
    )
    ps_env = os.environ.copy()
    ps_env["FRONTIER_CLIP_PNG"] = str(target_png)
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Sta", "-Command", ps_script],
            capture_output=True,
            text=True,
            env=ps_env,
            timeout=12.0,
            creationflags=0x08000000 if os.name == "nt" else 0,
        )
        out_lines = (proc.stdout or "").splitlines()
        if out_lines and out_lines[0].strip() == "IMAGE" and target_png.exists() and target_png.stat().st_size > 0:
            return [Attachment.from_path(str(target_png))], None
        drop_atts: List[Attachment] = []
        for ln in out_lines:
            if ln.startswith("FILE:"):
                fp = ln[5:].strip().strip("\"'")
                if fp and Path(fp).is_file():
                    drop_atts.append(Attachment.from_path(fp))
        if drop_atts:
            return drop_atts, None
        joined_txt = "\n".join(out_lines)
        if joined_txt.startswith("TEXT:"):
            return [], joined_txt[5:]
    except Exception:
        pass
    return [], None


def capture_clipboard_attachment(workspace: Path) -> Tuple[List[Attachment], Optional[str]]:
    """
    Capture clipboard screenshot bitmap, copied Explorer files, pasted media file paths, or plain text.
    Supports Ctrl+V / Alt+V / /paste on Windows, macOS, and Linux.
    """
    attach_dir = workspace / ".frontier" / "attachments"
    if os.name == "nt":
        has_img, drop_files, clip_txt = _win_clipboard_fast_probe()
        if drop_files:
            drop_atts = [Attachment.from_path(fp) for fp in drop_files if Path(fp).is_file()]
            if drop_atts:
                return drop_atts, None
        if has_img:
            attach_dir.mkdir(parents=True, exist_ok=True)
            target_png = attach_dir / f"clip_{uuid.uuid4().hex[:8]}.png"
            if _win_ctypes_save_clipboard_image(target_png) and target_png.exists() and target_png.stat().st_size > 0:
                return [Attachment.from_path(str(target_png))], None
            atts, txt = _win_powershell_save_clipboard_image(target_png)
            if not atts and target_png.exists():
                try:
                    target_png.unlink()
                except Exception:
                    pass
            if atts or txt:
                return atts, txt
        if clip_txt:
            rem, txt_atts = extract_media_attachments(clip_txt, workspace, strip_media_tokens=True, keep_at_mentions=False)
            if txt_atts and not rem.strip():
                return txt_atts, None
            return [], clip_txt
        return [], None

    # Best-effort macOS / Linux clipboard image & text fallback
    if sys.platform == "darwin":
        attach_dir.mkdir(parents=True, exist_ok=True)
        target_png = attach_dir / f"clip_{uuid.uuid4().hex[:8]}.png"
        if shutil.which("pngpaste"):
            r = subprocess.run(["pngpaste", str(target_png)], capture_output=True, timeout=4.0)
            if r.returncode == 0 and target_png.exists() and target_png.stat().st_size > 0:
                return [Attachment.from_path(str(target_png))], None
        if shutil.which("pbpaste"):
            r = subprocess.run(["pbpaste"], capture_output=True, text=True, timeout=3.0)
            if r.returncode == 0 and r.stdout:
                rem, txt_atts = extract_media_attachments(r.stdout, workspace, strip_media_tokens=True, keep_at_mentions=False)
                if txt_atts and not rem.strip():
                    return txt_atts, None
                return [], r.stdout
    elif sys.platform.startswith("linux"):
        attach_dir.mkdir(parents=True, exist_ok=True)
        target_png = attach_dir / f"clip_{uuid.uuid4().hex[:8]}.png"
        img_cmds = []
        if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
            img_cmds.append(["wl-paste", "--type", "image/png"])
        if shutil.which("xclip"):
            img_cmds.append(["xclip", "-selection", "clipboard", "-t", "image/png", "-o"])
        for cmd in img_cmds:
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=4.0)
                if r.returncode == 0 and r.stdout and r.stdout.startswith(b"\x89PNG"):
                    target_png.write_bytes(r.stdout)
                    return [Attachment.from_path(str(target_png))], None
            except Exception:
                pass
        txt_cmds = []
        if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-paste"):
            txt_cmds.append(["wl-paste", "--no-newline"])
        if shutil.which("xclip"):
            txt_cmds.append(["xclip", "-selection", "clipboard", "-o"])
        elif shutil.which("xsel"):
            txt_cmds.append(["xsel", "-ob"])
        for cmd in txt_cmds:
            try:
                r = subprocess.run(cmd, capture_output=True, text=True, timeout=3.0)
                if r.returncode == 0 and r.stdout:
                    rem, txt_atts = extract_media_attachments(r.stdout, workspace, strip_media_tokens=True, keep_at_mentions=False)
                    if txt_atts and not rem.strip():
                        return txt_atts, None
                    return [], r.stdout
            except Exception:
                pass
    return [], None


def copy_text_to_clipboard(text: str) -> bool:
    """Copy plain text to the OS clipboard cleanly on Windows, macOS, and Linux."""
    if not text:
        return False
    if os.name == "nt":
        try:
            import ctypes
            u32 = ctypes.windll.user32
            k32 = ctypes.windll.kernel32
            GMEM_MOVEABLE = 0x0002
            CF_UNICODETEXT = 13
            data = (text + "\0").encode("utf-16-le")
            k32.GlobalAlloc.restype = ctypes.c_void_p
            k32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
            k32.GlobalLock.restype = ctypes.c_void_p
            k32.GlobalLock.argtypes = [ctypes.c_void_p]
            k32.GlobalUnlock.argtypes = [ctypes.c_void_p]
            u32.SetClipboardData.restype = ctypes.c_void_p
            u32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
            h = k32.GlobalAlloc(GMEM_MOVEABLE, len(data))
            if not h:
                return False
            ptr = k32.GlobalLock(h)
            if not ptr:
                return False
            ctypes.memmove(ptr, data, len(data))
            k32.GlobalUnlock(h)
            if u32.OpenClipboard(0):
                try:
                    u32.EmptyClipboard()
                    return bool(u32.SetClipboardData(CF_UNICODETEXT, h))
                finally:
                    u32.CloseClipboard()
        except Exception:
            pass
    elif sys.platform == "darwin" and shutil.which("pbcopy"):
        try:
            r = subprocess.run(["pbcopy"], input=text, text=True, timeout=3.0)
            return r.returncode == 0
        except Exception:
            return False
    elif sys.platform.startswith("linux"):
        for cmd in (
            ["wl-copy"] if os.environ.get("WAYLAND_DISPLAY") and shutil.which("wl-copy") else None,
            ["xclip", "-selection", "clipboard"] if shutil.which("xclip") else None,
            ["xsel", "-bi"] if shutil.which("xsel") else None,
        ):
            if cmd:
                try:
                    r = subprocess.run(cmd, input=text, text=True, timeout=3.0)
                    if r.returncode == 0:
                        return True
                except Exception:
                    pass
    return False


def read_masked_secret(prompt_text: str, mask_char: str = "•") -> str:
    """
    Read API key interactively with masked visual bullets and native Ctrl+V paste support.
    Falls back cleanly to stdin readline in non-TTY scripts.
    """
    if not sys.stdin.isatty():
        line = sys.stdin.readline()
        return line.strip() if line else ""

    sys.stdout.write(prompt_text)
    sys.stdout.flush()

    chars: List[str] = []
    while True:
        try:
            k = poll_key(non_blocking=False)
        except KeyboardInterrupt:
            sys.stdout.write("\n")
            sys.stdout.flush()
            return ""
        if k is None:
            continue
        if k == "ENTER":
            sys.stdout.write("\n")
            sys.stdout.flush()
            return "".join(chars).strip()
        if k == "ESC":
            sys.stdout.write("\n")
            sys.stdout.flush()
            return ""
        if k == "BACKSPACE":
            if chars:
                chars.pop()
                sys.stdout.write("\b \b")
                sys.stdout.flush()
        elif k == "CTRL_V":
            _, clip_txt = capture_clipboard_attachment(Path.cwd())
            if clip_txt:
                clean = "".join(c for c in clip_txt if c.isprintable() and c not in "\r\n")
                if clean:
                    chars.extend(clean)
                    sys.stdout.write(mask_char * len(clean))
                    sys.stdout.flush()
        elif isinstance(k, str) and len(k) == 1 and k.isprintable():
            chars.append(k)
            sys.stdout.write(mask_char)
            sys.stdout.flush()


def format_prompt_footer(
    left_hint: str,
    mode: AutonomyMode,
    model: str,
    effort: EffortLevel,
    theme: Theme,
    cols: int,
) -> str:
    """Format the CSS-responsive footer status row below the input divider for both idle and busy states."""
    muted_grey = MUTED_GREY
    mode_colors = {
        AutonomyMode.AUTO: muted_grey,
        AutonomyMode.SAFE: muted_grey,
        AutonomyMode.PLAN: theme.info,
        AutonomyMode.YOLO: theme.warning,
    }
    m_badge = style(mode.value, fg=mode_colors.get(mode, muted_grey))

    if cols >= 68:
        left_plain_len = len(left_hint)
        reserved = 4 + left_plain_len + len(mode.value) + 6 + len(effort.value) + 2
        max_mod = max(8, cols - reserved)
        disp_model = (model[:max_mod - 1] + "…") if len(model) > max_mod else model
        right_status = (
            f"{m_badge} {style('·', fg=muted_grey)} {style(disp_model, fg=muted_grey)} "
            f"{style('·', fg=muted_grey)} {style(effort.value, fg=muted_grey)}"
        )
        right_plain_len = len(mode.value) + 3 + len(disp_model) + 3 + len(effort.value)
        gap = max(2, cols - 4 - left_plain_len - right_plain_len)
        return f" {style(left_hint, fg=muted_grey)}{' ' * gap}{right_status}"

    if cols >= 44:
        compact_left = "? keys" if left_hint.startswith("?") else left_hint[:13]
        left_plain_len = len(compact_left)
        reserved = 4 + left_plain_len + len(mode.value) + 3 + 2
        max_mod = max(6, cols - reserved)
        disp_model = (model[:max_mod - 1] + "…") if len(model) > max_mod else model
        right_status = f"{m_badge} {style('·', fg=muted_grey)} {style(disp_model, fg=muted_grey)}"
        right_plain_len = len(mode.value) + 3 + len(disp_model)
        gap = max(2, cols - 4 - left_plain_len - right_plain_len)
        return f" {style(compact_left, fg=muted_grey)}{' ' * gap}{right_status}"

    max_mod = max(4, cols - len(mode.value) - 6)
    disp_model = (model[:max_mod - 1] + "…") if len(model) > max_mod else model
    return f" {m_badge} {style('·', fg=muted_grey)} {style(disp_model, fg=muted_grey)}"


class InteractivePromptBar:
    """
    Antigravity-style interactive terminal prompt bar with:
    - Live Shift+Tab approval mode cycling
    - Slash command autocomplete menu
    - @file mention resolution + image drop/paste detection
    - Prompt history navigation + ctrl+o + ? shortcuts + ESC dismiss
    """

    def __init__(self, workspace: Path, theme: Theme):
        self.workspace = workspace.resolve()
        self.theme = theme
        self.history: List[str] = []
        self.hist_index: int = 0
        self.expanded_attachments: bool = False
        self.last_display_prompt: str = ""
        self._last_lines: List[str] = []
        self._last_cursor_line_idx: int = 0
        self._last_cursor_pos_in_line: int = 0

    def _rule(self) -> str:
        cols = shutil.get_terminal_size((100, 30)).columns
        return style("─" * max(12, cols - 2), fg=self.theme.border)

    def _draw_bar(
        self,
        buf: str,
        cursor_pos: int,
        mode: AutonomyMode,
        model: str,
        effort: EffortLevel,
        attachments: List[Attachment],
        show_placeholder: bool = True,
        extra_hint: str = "? for shortcuts",
        suggestions: Optional[List[Tuple[str, str]]] = None,
        sel_sug: int = 0,
        inplace: bool = False,
    ) -> Tuple[int, int]:
        cols = shutil.get_terminal_size((100, 30)).columns
        muted_grey = MUTED_GREY
        rule_grey = RULE_GREY
        rule = style("─" * max(12, cols - 2), fg=rule_grey)
        chev = style(">", fg=self.theme.info, bold=True)
        chunk_w = max(12, cols - 4)

        lines: List[str] = []
        if attachments:
            lines.extend(format_media_strip_lines(attachments, self.theme, expanded=self.expanded_attachments))
        lines.append(rule)
        typed_line_idx = len(lines)

        if not buf and show_placeholder:
            placeholder = mode.description[:chunk_w]
            lines.append(f"{chev} {style(placeholder, fg=muted_grey)}")
            cursor_line_idx = typed_line_idx
            cursor_in_line = 2
            cursor_col = 3
        else:
            chunks = [buf[i:i + chunk_w] for i in range(0, len(buf), chunk_w)] or [""]
            if len(buf) > 0 and len(buf) % chunk_w == 0:
                chunks.append("")
            for idx_c, chunk in enumerate(chunks):
                prefix = f"{chev} " if idx_c == 0 else "  "
                lines.append(f"{prefix}{style(chunk, fg=self.theme.subheads)}")
            clamped_pos = max(0, min(cursor_pos, len(buf)))
            sub_row = clamped_pos // chunk_w
            cursor_line_idx = typed_line_idx + sub_row
            cursor_in_line = 2 + (clamped_pos % chunk_w)
            cursor_col = 3 + (clamped_pos % chunk_w)

        footer_line = format_prompt_footer(
            left_hint=extra_hint,
            mode=mode,
            model=model,
            effort=effort,
            theme=self.theme,
            cols=cols,
        )

        lines.append(rule)
        lines.append(footer_line)

        if suggestions:
            cmd_w = 14 if cols >= 56 else 11
            desc_w = max(8, cols - cmd_w - 8)
            for i, (cmd, desc) in enumerate(suggestions[:6]):
                prefix = style("❯", fg=self.theme.info, bold=True) if i == sel_sug else " "
                cmd_disp = f"{cmd:<{cmd_w}}"[:cmd_w]
                cmd_styled = style(cmd_disp, fg=self.theme.info if i == sel_sug else self.theme.subheads, bold=(i == sel_sug))
                lines.append(f"  {prefix} {cmd_styled} {style(desc[:desc_w], fg=self.theme.dim)}")

        prev_lines = self._last_lines if inplace else []
        prev_idx = self._last_cursor_line_idx
        prev_pos = self._last_cursor_pos_in_line

        total_rows, cursor_phys_row = write_frame_atomic(
            prev_lines=prev_lines,
            prev_cursor_idx=prev_idx,
            prev_cursor_pos=prev_pos,
            new_lines=lines,
            new_cursor_idx=cursor_line_idx,
            new_cursor_col=cursor_col,
            cols=cols,
        )
        self._last_lines = list(lines)
        self._last_cursor_line_idx = cursor_line_idx
        self._last_cursor_pos_in_line = cursor_in_line
        return total_rows, cursor_phys_row

    def _clear_drawn_lines(self, state: Tuple[int, int]) -> None:
        if self._last_lines:
            cur_cols = shutil.get_terminal_size((100, 30)).columns
            clear_reflowed_block(
                self._last_lines,
                self._last_cursor_line_idx,
                self._last_cursor_pos_in_line,
                cur_cols,
            )
            self._last_lines = []
            return
        total_rows, cursor_row = state
        if total_rows <= 0:
            return
        if cursor_row > 0:
            sys.stdout.write(f"\033[{cursor_row}A")
        sys.stdout.write("\r\033[J")
        sys.stdout.flush()

    def _matching_suggestions(self, buf: str) -> List[Tuple[str, str]]:
        if buf.startswith("/") and " " not in buf:
            q = buf.lower()
            return [(c, d) for c, d in SLASH_COMMANDS if c.startswith(q)]
        if "@" in buf:
            m = re.search(r"@([A-Za-z0-9_./\\-]*)$", buf)
            if m:
                prefix = m.group(1).lower()
                matches: List[Tuple[str, str]] = []
                for p in sorted(self.workspace.iterdir()):
                    if p.name.startswith(".git"):
                        continue
                    rel = p.name + ("/" if p.is_dir() else "")
                    if not prefix or rel.lower().startswith(prefix):
                        matches.append((f"@{rel}", "Attach workspace file"))
                return matches[:6]
        return []

    def read_prompt(
        self,
        mode: AutonomyMode,
        model: str,
        effort: EffortLevel,
        on_cycle_mode: Callable[[], AutonomyMode],
        on_toggle_expand: Optional[Callable[[], None]] = None,
        on_dismiss_tip: Optional[Callable[[], None]] = None,
        on_show_shortcuts: Optional[Callable[[], None]] = None,
        initial_attachments: Optional[List[Attachment]] = None,
    ) -> Tuple[str, List[Attachment]]:
        """Read next user prompt interactively with full shortcut & autocomplete support."""
        if not sys.stdin.isatty():
            line = sys.stdin.readline()
            if not line:
                return "/exit", list(initial_attachments or [])
            return line.rstrip("\r\n"), list(initial_attachments or [])

        buf = ""
        cursor_pos = 0
        attachments: List[Attachment] = list(initial_attachments or [])
        sel_sug = 0
        self.hist_index = len(self.history)
        self.last_display_prompt = ""
        pending_keys: List[str] = []
        pasted_blocks: Dict[str, str] = {}
        paste_seq = 0

        def _append_unique_attachments(candidates: List[Attachment]) -> None:
            seen_p = {a.path for a in attachments if a.path}
            for item in candidates:
                if not item.path or item.path not in seen_p:
                    attachments.append(item)
                    if item.path:
                        seen_p.add(item.path)

        def _insert_pasted_text(raw_text: str) -> None:
            nonlocal buf, cursor_pos, paste_seq
            if not raw_text:
                return
            cleaned_clip, extra_atts = extract_media_attachments(
                raw_text, self.workspace, strip_media_tokens=True, keep_at_mentions=False
            )
            _append_unique_attachments(extra_atts)
            norm = cleaned_clip.replace("\r\n", "\n").replace("\r", "\n")
            if not norm.strip():
                return

            trimmed = norm.rstrip("\n")
            extra_lines = trimmed.count("\n")
            if extra_lines >= 2:
                paste_seq += 1
                token = f"[Pasted text #{paste_seq} +{extra_lines} lines]"
                pasted_blocks[token] = trimmed
                insert_txt = token
            elif len(norm) >= 180:
                paste_seq += 1
                token = f"[Pasted text #{paste_seq} +{len(norm)} chars]"
                pasted_blocks[token] = norm
                insert_txt = token
            else:
                insert_txt = " ".join(norm.splitlines()).strip() if "\n" in norm else norm

            if insert_txt.startswith("[Pasted text #") and cursor_pos > 0 and not buf[cursor_pos - 1].isspace():
                insert_txt = " " + insert_txt
            buf = buf[:cursor_pos] + insert_txt + buf[cursor_pos:]
            cursor_pos += len(insert_txt)

        suggestions = self._matching_suggestions(buf)
        drawn = self._draw_bar(buf, cursor_pos, mode, model, effort, attachments, suggestions=suggestions, sel_sug=sel_sug)
        ctrl_v_watcher = _WinCtrlVWatcher() if os.name == "nt" else None
        last_term_size = shutil.get_terminal_size((100, 30))
        esc_armed = False
        last_esc_ts = 0.0

        def _active_hint() -> str:
            return "Press esc again to exit" if esc_armed else "? for shortcuts"

        with _PromptTerminalMode():
            while True:
                try:
                    if pending_keys:
                        key = pending_keys.pop(0)
                    else:
                        key = poll_key(non_blocking=True)
                        if key is None:
                            if esc_armed and (time.monotonic() - last_esc_ts) > 1.8:
                                esc_armed = False
                                suggestions = self._matching_suggestions(buf)
                                drawn = self._draw_bar(
                                    buf, cursor_pos, mode, model, effort, attachments,
                                    extra_hint=_active_hint(), suggestions=suggestions, sel_sug=sel_sug, inplace=True,
                                )
                            cur_size = shutil.get_terminal_size((100, 30))
                            if cur_size != last_term_size:
                                time.sleep(0.035)
                                last_term_size = shutil.get_terminal_size((100, 30))
                                suggestions = self._matching_suggestions(buf)
                                drawn = self._draw_bar(
                                    buf, cursor_pos, mode, model, effort, attachments,
                                    extra_hint=_active_hint(), suggestions=suggestions, sel_sug=sel_sug, inplace=True,
                                )
                                continue
                            if ctrl_v_watcher is not None and ctrl_v_watcher.poll_swallowed_ctrl_v():
                                key = "CTRL_V"
                            else:
                                time.sleep(0.025)
                                continue
                except KeyboardInterrupt:
                    self._clear_drawn_lines(drawn)
                    return "/exit", []

                if key is None or key in ("MOUSE_EVENT", "NOOP"):
                    continue

                if ctrl_v_watcher is not None and key not in ("CTRL_V", "RIGHT_CLICK"):
                    ctrl_v_watcher.refresh_focus()

                if key != "ESC":
                    prev_esc_armed = esc_armed
                    esc_armed = False
                else:
                    prev_esc_armed = esc_armed

                state_before = (buf, cursor_pos, mode, len(attachments), sel_sug, prev_esc_armed)

                if key == "SHIFT_TAB":
                    mode = on_cycle_mode()
                elif key == "CTRL_O":
                    self._clear_drawn_lines(drawn)
                    if attachments:
                        self.expanded_attachments = not self.expanded_attachments
                    elif on_toggle_expand:
                        on_toggle_expand()
                    suggestions = self._matching_suggestions(buf)
                    drawn = self._draw_bar(
                        buf, cursor_pos, mode, model, effort, attachments,
                        extra_hint=_active_hint(), suggestions=suggestions, sel_sug=sel_sug,
                    )
                    continue
                elif key in ("CTRL_V", "RIGHT_CLICK"):
                    if ctrl_v_watcher is not None:
                        ctrl_v_watcher.note_paste()
                    atts, clip_txt = capture_clipboard_attachment(self.workspace)
                    _append_unique_attachments(atts)
                    if clip_txt:
                        _insert_pasted_text(clip_txt)
                elif isinstance(key, str) and key.startswith("PASTE:"):
                    if ctrl_v_watcher is not None:
                        ctrl_v_watcher.note_paste()
                    paste_payload = key[6:]
                    if not paste_payload.strip():
                        atts, clip_txt = capture_clipboard_attachment(self.workspace)
                        _append_unique_attachments(atts)
                        if clip_txt:
                            _insert_pasted_text(clip_txt)
                    else:
                        _insert_pasted_text(paste_payload)
                elif key == "ESC":
                    if buf:
                        buf = ""
                        cursor_pos = 0
                        esc_armed = False
                    elif esc_armed and (time.monotonic() - last_esc_ts) <= 1.8:
                        self._clear_drawn_lines(drawn)
                        return "/exit", []
                    else:
                        esc_armed = True
                        last_esc_ts = time.monotonic()
                        if on_dismiss_tip:
                            on_dismiss_tip()
                        suggestions = self._matching_suggestions(buf)
                        drawn = self._draw_bar(
                            buf, cursor_pos, mode, model, effort, attachments,
                            extra_hint=_active_hint(), suggestions=suggestions, sel_sug=sel_sug, inplace=True,
                        )
                        continue
                elif key == "?" and not buf:
                    self._clear_drawn_lines(drawn)
                    if on_show_shortcuts:
                        on_show_shortcuts()
                    drawn = self._draw_bar(buf, cursor_pos, mode, model, effort, attachments, extra_hint=_active_hint())
                    continue
                elif key == "TAB" and suggestions:
                    chosen = suggestions[sel_sug % len(suggestions)][0]
                    if chosen.startswith("/"):
                        buf = chosen + " "
                    elif chosen.startswith("@"):
                        buf = re.sub(r"@[A-Za-z0-9_./\\-]*$", chosen + " ", buf)
                    cursor_pos = len(buf)
                elif key == "UP":
                    if suggestions:
                        sel_sug = (sel_sug - 1) % len(suggestions)
                    elif self.history and self.hist_index > 0:
                        self.hist_index -= 1
                        buf = self.history[self.hist_index]
                        cursor_pos = len(buf)
                elif key == "DOWN":
                    if suggestions:
                        sel_sug = (sel_sug + 1) % len(suggestions)
                    elif self.hist_index + 1 < len(self.history):
                        self.hist_index += 1
                        buf = self.history[self.hist_index]
                        cursor_pos = len(buf)
                    else:
                        self.hist_index = len(self.history)
                        buf = ""
                        cursor_pos = 0
                elif key == "LEFT":
                    if cursor_pos > 0:
                        cursor_pos -= 1
                elif key == "RIGHT":
                    if cursor_pos < len(buf):
                        cursor_pos += 1
                elif key == "HOME":
                    cursor_pos = 0
                elif key == "END":
                    cursor_pos = len(buf)
                elif key == "DELETE":
                    matched_del = next((tok for tok in pasted_blocks if buf[cursor_pos:].startswith(tok)), None)
                    if matched_del:
                        buf = buf[:cursor_pos] + buf[cursor_pos + len(matched_del):]
                    elif cursor_pos < len(buf):
                        buf = buf[:cursor_pos] + buf[cursor_pos + 1:]
                elif key == "BACKSPACE":
                    matched_bs = next((tok for tok in pasted_blocks if buf[:cursor_pos].endswith(tok)), None)
                    if matched_bs:
                        buf = buf[:cursor_pos - len(matched_bs)] + buf[cursor_pos:]
                        cursor_pos -= len(matched_bs)
                    elif cursor_pos > 0:
                        buf = buf[:cursor_pos - 1] + buf[cursor_pos:]
                        cursor_pos -= 1
                    elif not buf and attachments:
                        attachments.pop()
                elif key == "ENTER":
                    if suggestions and buf.startswith("/") and buf not in [c for c, _ in SLASH_COMMANDS]:
                        buf = suggestions[sel_sug % len(suggestions)][0]
                    if not buf.strip() and not attachments:
                        if prev_esc_armed != esc_armed:
                            suggestions = self._matching_suggestions(buf)
                            drawn = self._draw_bar(
                                buf, cursor_pos, mode, model, effort, attachments,
                                extra_hint=_active_hint(), suggestions=suggestions, sel_sug=sel_sug, inplace=True,
                            )
                        continue
                    self._clear_drawn_lines(drawn)
                    disp_clean, _ = extract_media_attachments(
                        buf.strip(), self.workspace, strip_media_tokens=True, keep_at_mentions=True
                    )
                    self.last_display_prompt = disp_clean
                    expanded = buf
                    for tok, full_val in pasted_blocks.items():
                        expanded = expanded.replace(tok, full_val)
                    cleaned = expanded.strip()
                    cleaned, dropped_atts = extract_media_attachments(
                        cleaned, self.workspace, strip_media_tokens=True, keep_at_mentions=True
                    )
                    _append_unique_attachments(dropped_atts)
                    if not cleaned and attachments:
                        labels = ", ".join(a.label for a in attachments[:3])
                        cleaned = f"Analyze attached media: {labels}"
                        self.last_display_prompt = cleaned
                    if cleaned and (not self.history or self.history[-1] != cleaned):
                        self.history.append(cleaned)
                    return cleaned, attachments
                elif isinstance(key, str) and len(key) == 1 and key.isprintable():
                    # Drain queued burst characters from terminal paste/drag-and-drop without losing non-printable keys
                    burst = [key]
                    saw_newline = False
                    while len(burst) < 8192:
                        nxt = poll_key(non_blocking=True)
                        if nxt is None:
                            break
                        if isinstance(nxt, str) and len(nxt) == 1 and nxt.isprintable():
                            burst.append(nxt)
                        elif nxt == "ENTER":
                            peek = poll_key(non_blocking=True)
                            if peek is not None:
                                saw_newline = True
                                burst.append("\n")
                                if isinstance(peek, str) and len(peek) == 1 and peek.isprintable():
                                    burst.append(peek)
                                elif peek == "ENTER":
                                    burst.append("\n")
                                else:
                                    pending_keys.append(peek)
                            else:
                                pending_keys.append("ENTER")
                                break
                        else:
                            pending_keys.append(nxt)
                            break
                    chunk = "".join(burst)
                    if saw_newline or len(chunk) >= 180:
                        _insert_pasted_text(chunk)
                    else:
                        buf = buf[:cursor_pos] + chunk + buf[cursor_pos:]
                        cursor_pos += len(chunk)
                        if len(chunk) > 3 or key in ('"', "'", " "):
                            new_buf, pasted_atts = extract_media_attachments(
                                buf, self.workspace, strip_media_tokens=True, keep_at_mentions=True
                            )
                            if pasted_atts:
                                _append_unique_attachments(pasted_atts)
                                buf = new_buf
                                cursor_pos = min(cursor_pos, len(buf))
                    sel_sug = 0

                state_after = (buf, cursor_pos, mode, len(attachments), sel_sug, esc_armed)
                if state_after == state_before:
                    continue

                suggestions = self._matching_suggestions(buf)
                drawn = self._draw_bar(
                    buf, cursor_pos, mode, model, effort, attachments,
                    extra_hint=_active_hint(), suggestions=suggestions, sel_sug=sel_sug, inplace=True,
                )
