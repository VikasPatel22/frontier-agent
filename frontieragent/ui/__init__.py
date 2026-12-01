"""Antigravity-grade Terminal Cockpit UI modules for FrontierAgent."""

from .cockpit import AgentCockpit, CockpitApprovalGate
from .coalescer import ActionGroup, coalesce_actions, render_turn_header, render_turn_trace
from .logo import render_halfblock_logo, render_welcome_header
from .markdown_plus import MarkdownPlusRenderer
from .prompt_bar import InteractivePromptBar, SLASH_COMMANDS

__all__ = [
    "AgentCockpit",
    "CockpitApprovalGate",
    "ActionGroup",
    "coalesce_actions",
    "render_turn_header",
    "render_turn_trace",
    "render_halfblock_logo",
    "render_welcome_header",
    "MarkdownPlusRenderer",
    "InteractivePromptBar",
    "SLASH_COMMANDS",
]
