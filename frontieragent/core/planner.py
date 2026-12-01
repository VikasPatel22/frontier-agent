"""Hierarchical Task DAG Planner and dynamic self-healing plan repair."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from ..types import PlanNode


class TaskDAGPlanner:
    """Manages hierarchical dependency-aware milestones and error repair."""

    def __init__(self) -> None:
        self.nodes: List[PlanNode] = []

    def set_plan(self, items: List[Dict[str, Any]]) -> List[PlanNode]:
        self.nodes = [
            PlanNode(
                id=str(item.get("id", f"step_{i + 1}")),
                title=str(item["title"]),
                role=str(item.get("role", "implementer")),
                status=str(item.get("status", "pending")),
                depends_on=list(item.get("depends_on", [])),
                notes=str(item.get("notes", "")),
            )
            for i, item in enumerate(items)
        ]
        return list(self.nodes)

    def next_ready(self) -> Optional[PlanNode]:
        done_ids = {n.id for n in self.nodes if n.status == "done"}
        for node in self.nodes:
            if node.status == "pending" and all(dep in done_ids for dep in node.depends_on):
                return node
        return None

    def mark_status(self, node_id: str, status: str, notes: str = "") -> None:
        for n in self.nodes:
            if n.id == node_id:
                n.status = status
                if notes:
                    n.notes = notes
                return

    def inject_repair_step(self, blocked_node_id: str, reason: str) -> PlanNode:
        """Insert a root-cause investigation & repair step immediately before blocked node."""
        repair = PlanNode(
            id=f"repair_{len(self.nodes) + 1}",
            title=f"Diagnose & fix failure: {reason[:60]}",
            role="implementer",
            status="pending",
            notes=reason,
        )
        for idx, n in enumerate(self.nodes):
            if n.id == blocked_node_id:
                n.status = "blocked"
                n.depends_on.append(repair.id)
                self.nodes.insert(idx, repair)
                return repair
        self.nodes.append(repair)
        return repair

    def render_summary(self) -> str:
        if not self.nodes:
            return "(no active plan)"
        done = sum(1 for n in self.nodes if n.status == "done")
        lines = [f"Task Plan ({done}/{len(self.nodes)} completed):"]
        icons = {
            "done": "✓",
            "in_progress": "●",
            "blocked": "⏸",
            "failed": "✗",
            "pending": "○",
            "skipped": "⊘",
        }
        for n in self.nodes:
            lines.append(f"  {icons.get(n.status, '○')} [{n.role}] {n.title}")
        return "\n".join(lines)
