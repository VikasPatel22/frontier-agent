"""TrueColor Unicode Half-Block Pixel Logo and Antigravity-grade Side-by-Side Header."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import List, Tuple

from tuiharness import Theme, bg_color, fg_color, lerp_color, style

from ..config import shorten_path


# 10x12 pixel grid representing Frontier "F" emblem
_LOGO_GRID = [
    ".1111111111.",
    "11111111111.",
    "111.........",
    "111.........",
    "111111111...",
    "11111111....",
    "111.........",
    "111.........",
    "111.........",
    "111.........",
]

_SPECTRUM = ["#38bdf8", "#818cf8", "#c084fc", "#f472b6", "#fb923c"]


def _pixel_color(row: int, col: int, total_rows: int, total_cols: int) -> Tuple[int, int, int]:
    """Smooth diagonal spectrum interpolation across pixel coordinates."""
    t = ((row / max(1, total_rows - 1)) * 0.55) + ((col / max(1, total_cols - 1)) * 0.45)
    scaled = max(0.0, min(1.0, t)) * (len(_SPECTRUM) - 1)
    i1 = int(scaled)
    i2 = min(len(_SPECTRUM) - 1, i1 + 1)
    return lerp_color(_SPECTRUM[i1], _SPECTRUM[i2], scaled - i1)


def render_halfblock_logo() -> List[str]:
    """Render 10x12 pixel grid as 5 crisp terminal lines using Unicode half-blocks (▀ ▄ █)."""
    rows = len(_LOGO_GRID)
    cols = len(_LOGO_GRID[0])
    lines: List[str] = []

    for r in range(0, rows, 2):
        top_row = _LOGO_GRID[r]
        bot_row = _LOGO_GRID[r + 1] if r + 1 < rows else ("." * cols)
        buf: List[str] = ["  "]

        for c in range(cols):
            top_on = top_row[c] == "1"
            bot_on = bot_row[c] == "1"
            c_top = _pixel_color(r, c, rows, cols)
            c_bot = _pixel_color(min(rows - 1, r + 1), c, rows, cols)

            if top_on and bot_on:
                buf.append(f"{fg_color(c_top)}{bg_color(c_bot)}▀\033[0m")
            elif top_on:
                buf.append(f"{fg_color(c_top)}▀\033[0m")
            elif bot_on:
                buf.append(f"{fg_color(c_bot)}▄\033[0m")
            else:
                buf.append(" ")
        lines.append("".join(buf))
    return lines


def render_welcome_header(
    theme: Theme,
    version: str,
    provider: str,
    model: str,
    effort: str,
    workspace: Path,
    grounding_enabled: bool = True,
) -> str:
    """Render Antigravity-grade side-by-side logo + runtime identity card."""
    logo_lines = render_halfblock_logo()
    prov_label = {
        "gemini": "Google Gemini API",
        "anthropic": "Anthropic Claude API",
        "openai": "OpenAI API",
        "openrouter": "OpenRouter Gateway",
        "deepseek": "DeepSeek API",
        "groq": "Groq Fast Inference",
        "nvidia": "NVIDIA NIM API",
        "ollama": "Local Ollama (Offline)",
        "custom": "Custom Endpoint (OpenAI-Compatible)",
        "unconfigured": "Setup Needed (run `/provider` or `frontier config`)",
    }.get(provider, provider.title())

    cols = shutil.get_terminal_size((100, 30)).columns
    wide_layout = cols >= 62
    text_budget = max(16, (cols - 19) if wide_layout else (cols - 4))

    def _clamp(s: str) -> str:
        return (s[: text_budget - 1] + "…") if len(s) > text_budget else s

    info_lines = [
        f"{style(_clamp('FrontierAgent CLI'), fg=theme.info, bold=True)}",
        f"{style(_clamp(prov_label), fg=theme.quote)}",
        f"{style(_clamp(f'{model} ({effort})'), fg=theme.subheads)}",
        f"{style(_clamp(shorten_path(workspace)), fg=theme.dim)}",
    ]

    combined: List[str] = [""]
    if wide_layout:
        for idx in range(max(len(logo_lines), len(info_lines))):
            left = logo_lines[idx] if idx < len(logo_lines) else " " * 14
            right = info_lines[idx] if idx < len(info_lines) else ""
            combined.append(f"{left}   {right}")
    else:
        # Stacked responsive layout on narrow panes (<62 columns)
        combined.extend(logo_lines)
        combined.append("")
        combined.extend(f"  {ln}" for ln in info_lines)
    combined.append("")
    return "\n".join(combined)
