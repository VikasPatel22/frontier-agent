"""Automatic recursive discovery, task-relevance matching, and on-demand loading for ~/.frontier/skills."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from frontierharness import Skill, SkillManager

from ..config import get_frontier_skills_dir


_SKIP_DIR_NAMES = {".git", "__pycache__", "node_modules", ".venv", "venv"}
_FRONTMATTER_RE = re.compile(r"^---\s*\n(.*?)\n---\s*\n?", re.DOTALL)
_STOP_WORDS = {
    "the", "and", "for", "with", "this", "that", "from", "into", "your", "you",
    "are", "was", "were", "use", "using", "used", "make", "build", "create",
    "help", "please", "need", "want", "how", "what", "when", "where", "which",
    "file", "files", "code", "project", "app", "can", "will", "should", "must",
    "only", "also", "then", "than", "have", "has", "had", "not", "but", "all",
}


def _tokenize(text: str) -> List[str]:
    raw = re.findall(r"[a-z0-9]{2,}", (text or "").lower())
    return [t for t in raw if t not in _STOP_WORDS]


def _stem_match(tok: str, vocab: set[str]) -> bool:
    if tok in vocab:
        return True
    if len(tok) >= 4:
        pref = tok[:4]
        return any(v.startswith(pref) for v in vocab if len(v) >= 4)
    return False


class SkillsBridge:
    """Discovers ~/.frontier/skills and workspace skills recursively and matches them to prompts."""

    def __init__(
        self,
        workspace: Path,
        frontier_skills_dir: Optional[Path] = None,
        custom_skills_path: Optional[str] = None,
    ):
        self.workspace = Path(workspace).resolve()
        self.frontier_skills_dir = Path(frontier_skills_dir or get_frontier_skills_dir()).resolve()
        self.frontier_skills_dir.mkdir(parents=True, exist_ok=True)
        self.custom_skills_path = Path(custom_skills_path).resolve() if custom_skills_path else None

        self.search_dirs: List[Path] = [
            self.workspace / ".frontier" / "skills",
            self.workspace / ".agents" / "skills",
            self.workspace / ".agent" / "skills",
            self.frontier_skills_dir,
        ]
        if self.custom_skills_path and self.custom_skills_path not in self.search_dirs:
            self.search_dirs.append(self.custom_skills_path)

        self.manager = SkillManager(
            skills_dirs=self.search_dirs,
            custom_storage_path=str(self.frontier_skills_dir),
        )
        self.pinned_skills: List[str] = []
        self.used_skills: List[str] = []
        self._skills: Dict[str, Skill] = {}
        self.skill_resources: Dict[str, List[str]] = {}
        self.discover()

    def discover(self) -> Dict[str, Skill]:
        """Recursively scan workspace and ~/.frontier/skills directories for SKILL.md modules."""
        discovered: Dict[str, Skill] = {}
        resources_map: Dict[str, List[str]] = {}

        for root in self.search_dirs:
            if not root.exists() or not root.is_dir():
                continue

            skill_files: List[Path] = []
            for dirpath, dirnames, filenames in os.walk(root):
                dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
                if "SKILL.md" in filenames:
                    skill_files.append(Path(dirpath) / "SKILL.md")
                    # Once inside a valid skill folder, do not treat its subfolders as separate skills
                    dirnames[:] = []

            for skill_md in sorted(skill_files):
                skill = self._parse_skill_file(skill_md.parent, skill_md)
                if skill and skill.name not in discovered:
                    discovered[skill.name] = skill
                    resources_map[skill.name] = self._collect_resources(skill_md.parent)

        self._skills = discovered
        self.skill_resources = resources_map
        self.manager._skills = dict(discovered)
        return dict(discovered)

    @staticmethod
    def _collect_resources(folder: Path) -> List[str]:
        rels: List[str] = []
        for dirpath, dirnames, filenames in os.walk(folder):
            dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIR_NAMES)
            for fname in sorted(filenames):
                if fname == "SKILL.md":
                    continue
                p = Path(dirpath) / fname
                try:
                    rels.append(p.relative_to(folder).as_posix())
                except ValueError:
                    pass
                if len(rels) >= 40:
                    return rels
        return rels

    @staticmethod
    def _parse_skill_file(folder: Path, skill_md: Path) -> Optional[Skill]:
        try:
            content = skill_md.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None

        name = folder.name
        description = "Modular agent operational skill."
        instructions = content

        match = _FRONTMATTER_RE.match(content)
        if match:
            frontmatter_text = match.group(1)
            instructions = content[match.end():].strip()
            for line in frontmatter_text.splitlines():
                if line.startswith("name:"):
                    parsed = line.split("name:", 1)[1].strip().strip("\"'")
                    if parsed:
                        name = parsed
                elif line.startswith("description:"):
                    parsed = line.split("description:", 1)[1].strip().strip("\"'")
                    if parsed:
                        description = parsed

        scripts_map: Dict[str, Path] = {}
        scripts_dir = folder / "scripts"
        if scripts_dir.exists() and scripts_dir.is_dir():
            for script_file in sorted(scripts_dir.iterdir()):
                if script_file.is_file() and script_file.suffix in (".py", ".sh", ".ps1", ".bat"):
                    scripts_map[script_file.name] = script_file

        return Skill(
            name=name,
            description=description,
            path=folder,
            skill_file=skill_md,
            instructions=instructions,
            scripts=scripts_map,
        )

    def list_skills(self) -> List[Skill]:
        """Return all currently discovered skills (refreshing from disk first)."""
        self.discover()
        return list(self._skills.values())

    def get_skill(self, name: str) -> Optional[Skill]:
        """Find a skill by exact or case-insensitive normalized name."""
        if name not in self._skills:
            self.discover()
        if name in self._skills:
            return self._skills[name]
        norm = name.strip().lower().replace("_", "-")
        for k, sk in self._skills.items():
            if k.lower() == norm or sk.path.name.lower() == norm:
                return sk
        return None

    def pin_skill(self, name: str) -> bool:
        skill = self.get_skill(name)
        if not skill:
            return False
        if skill.name not in self.pinned_skills:
            self.pinned_skills.append(skill.name)
        return True

    def unpin_skill(self, name: str) -> bool:
        skill = self.get_skill(name)
        target = skill.name if skill else name
        if target in self.pinned_skills:
            self.pinned_skills.remove(target)
            return True
        return False

    def install_skill(self, source_dir: Path) -> Skill:
        """Install a folder containing SKILL.md directly into ~/.frontier/skills/."""
        installed = self.manager.install_skill(source_dir=source_dir, target_dir=self.frontier_skills_dir)
        self.discover()
        return installed

    def match_skills_for_prompt(
        self,
        prompt: str,
        top_k: int = 2,
        min_score: float = 0.25,
    ) -> List[Tuple[Skill, float]]:
        """Score discovered skills automatically against a user prompt and return top relevant matches."""
        if not prompt or not prompt.strip():
            return []
        self.discover()
        if not self._skills:
            return []

        prompt_low = prompt.lower()
        p_tokens = _tokenize(prompt)
        if not p_tokens:
            return []
        p_unique = set(p_tokens)

        scored: List[Tuple[Skill, float]] = []
        for sk in self._skills.values():
            name_low = sk.name.lower()
            name_spaced = name_low.replace("-", " ").replace("_", " ")
            explicit = name_low in prompt_low or name_spaced in prompt_low

            name_vocab = set(_tokenize(name_spaced))
            desc_vocab = set(_tokenize(sk.description))
            body_vocab = set(_tokenize(sk.instructions[:1200]))

            name_hits = sum(1 for t in p_unique if _stem_match(t, name_vocab))
            desc_hits = sum(1 for t in p_unique if _stem_match(t, desc_vocab))
            body_hits = sum(1 for t in p_unique if _stem_match(t, body_vocab))

            score = (1.5 if explicit else 0.0) + (name_hits * 0.45) + (desc_hits * 0.22) + (body_hits * 0.08)
            total_distinct_hits = len({t for t in p_unique if _stem_match(t, name_vocab | desc_vocab | body_vocab)})
            if explicit or (score >= min_score and total_distinct_hits >= 2):
                scored.append((sk, round(score, 3)))

        scored.sort(key=lambda item: (-item[1], item[0].name))
        return scored[:top_k]

    def load_skill_content(self, name: str, resource: str = "") -> Dict[str, Any]:
        """Load SKILL.md instructions or a specific safe relative resource inside a skill folder."""
        sk = self.get_skill(name)
        if not sk:
            available = ", ".join(sorted(self._skills.keys())) or "none"
            return {"success": False, "error": f"Skill '{name}' not found. Available: {available}"}

        if sk.name not in self.used_skills:
            self.used_skills.append(sk.name)

        resources = self.skill_resources.get(sk.name, [])
        if resource:
            skill_root = sk.path.resolve()
            target = (skill_root / resource).resolve()
            try:
                target.relative_to(skill_root)
            except ValueError:
                return {"success": False, "error": f"Blocked resource traversal outside skill '{sk.name}'."}
            if not target.exists() or not target.is_file():
                return {
                    "success": False,
                    "error": f"Resource '{resource}' not found in '{sk.name}'. Available: {', '.join(resources) or 'none'}",
                }
            return {
                "success": True,
                "name": sk.name,
                "resource": resource,
                "content": target.read_text(encoding="utf-8", errors="replace")[:16000],
            }

        return {
            "success": True,
            "name": sk.name,
            "description": sk.description,
            "path": str(sk.path),
            "scripts": sorted(sk.scripts.keys()),
            "resources": resources,
            "instructions": sk.instructions[:16000],
        }

    def build_system_prompt_section(self) -> str:
        """Format discovered skills and usage tools concisely for the agent system prompt."""
        skills = self.list_skills()
        if not skills:
            return ""
        lines = [
            f"### Available Modular Agent Skills (from `{self.frontier_skills_dir}` and workspace)",
            "When a task relates to any skill below, call `use_skill(name=...)` to read its full SKILL.md workflow, or `list_skills(query=...)` to search, or `run_skill_script(skill_name, script_name)` to run its bundled script.",
        ]
        for sk in skills:
            marker = " [PINNED]" if sk.name in self.pinned_skills else ""
            scripts_note = f" (scripts: {', '.join(sorted(sk.scripts.keys()))})" if sk.scripts else ""
            desc = " ".join(sk.description.split())[:180]
            lines.append(f"- `{sk.name}`{marker}: {desc}{scripts_note}")
            if sk.name in self.pinned_skills:
                lines.append(f"  Pinned Instructions:\n{sk.instructions[:3500]}")
        return "\n".join(lines)

    def build_turn_skill_context(self, prompt: str, top_k: int = 2) -> Tuple[str, List[str]]:
        """Automatically select relevant skills for the current prompt and format transient turn guidance."""
        matches = self.match_skills_for_prompt(prompt, top_k=top_k)
        if not matches:
            return "", []

        blocks = [
            "### Auto-Matched Skills for This Request",
            "Follow the matching skill instructions below when relevant (or call `use_skill` / `run_skill_script` for referenced files/scripts):",
        ]
        matched_names: List[str] = []
        for sk, score in matches:
            matched_names.append(sk.name)
            if sk.name not in self.used_skills:
                self.used_skills.append(sk.name)
            if sk.name in self.pinned_skills:
                blocks.append(f"- `{sk.name}` (score={score}, already pinned above)")
                continue
            scripts = ", ".join(sorted(sk.scripts.keys())) or "none"
            blocks.append(
                f"#### Skill `{sk.name}` (match={score}, scripts={scripts})\n"
                f"{sk.instructions[:4500]}"
            )
        return "\n\n".join(blocks), matched_names
