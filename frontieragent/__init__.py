"""FrontierAgent: Sovereign, Hallucination-Verified Autonomous Coding & Research AI Agent."""

from __future__ import annotations

from .types import (
    AgentActionRecord,
    AgentConfig,
    Attachment,
    AutonomyMode,
    EffortLevel,
    GroundingAuditSummary,
    LLMMessage,
    ModelResponse,
    PlanNode,
    ToolCallRequest,
    TurnResult,
    format_attachments_summary,
)
from .config import (
    ConfigManager,
    discover_project_context,
    ensure_global_frontier_md,
    initialize_frontier_md,
    load_global_frontier_md,
)
from .memory import AgentMemory
from .core.agent import FrontierAgent
from .core.loop import CognitiveLoop
from .core.planner import TaskDAGPlanner
from .models.router import CognitiveModelRouter
from .tools.registry import UnifiedToolRegistry
from .ui.cockpit import AgentCockpit

__version__ = "0.4.0"
__author__ = "FrontierAgent Core Team"
__license__ = "MIT"

__all__ = [
    "FrontierAgent",
    "CognitiveLoop",
    "TaskDAGPlanner",
    "CognitiveModelRouter",
    "UnifiedToolRegistry",
    "AgentMemory",
    "AgentCockpit",
    "ConfigManager",
    "discover_project_context",
    "ensure_global_frontier_md",
    "initialize_frontier_md",
    "load_global_frontier_md",
    "AgentConfig",
    "AgentActionRecord",
    "Attachment",
    "AutonomyMode",
    "EffortLevel",
    "GroundingAuditSummary",
    "LLMMessage",
    "ModelResponse",
    "PlanNode",
    "ToolCallRequest",
    "TurnResult",
    "format_attachments_summary",
]
