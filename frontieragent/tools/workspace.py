"""Sandboxed workspace search, glob discovery, and Git inspection tools."""

from __future__ import annotations

import fnmatch
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from frontierharness import SafeFilesystem

_IGNORED_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    ".venv",
    "venv",
    "dist",
    "build",
    ".frontier",
    ".harness",
    ".pytest_cache",
}


class WorkspaceTools:
    """Fast, pure-Python search and git tools guarded by SafeFilesystem."""

    def __init__(self, fs: SafeFilesystem, workspace_root: Path):
        self.fs = fs
        self.root = workspace_root.resolve()

    def _validate(self, path: str) -> Path:
        p = Path(path)
        candidate = p if p.is_absolute() else (self.root / p)
        return self.fs._resolve_and_validate(candidate)

    def grep_search(
        self,
        query: str,
        path: str = ".",
        is_regex: bool = False,
        case_sensitive: bool = False,
        max_matches: int = 50,
    ) -> Dict[str, Any]:
        """Search workspace files for text or regex matches."""
        target = self._validate(path)
        flags = 0 if case_sensitive else re.IGNORECASE
        pattern = re.compile(query if is_regex else re.escape(query), flags)

        matches: List[Dict[str, Any]] = []
        files_searched = 0

        if target.is_file():
            candidates = [target]
        else:
            candidates = []
            for dirpath, dirnames, filenames in os.walk(target):
                dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORED_DIRS and not d.endswith(".egg-info")]
                for fname in sorted(filenames):
                    candidates.append(Path(dirpath) / fname)

        for fpath in candidates:
            if len(matches) >= max_matches:
                break
            try:
                if fpath.stat().st_size > 1_000_000:
                    continue
                files_searched += 1
                with open(fpath, "r", encoding="utf-8", errors="ignore") as f:
                    for lineno, line in enumerate(f, 1):
                        if pattern.search(line):
                            try:
                                rel = fpath.relative_to(self.root).as_posix()
                            except ValueError:
                                rel = str(fpath)
                            matches.append({
                                "file": rel,
                                "line": lineno,
                                "text": line.rstrip()[:200],
                            })
                            if len(matches) >= max_matches:
                                break
            except OSError:
                continue

        return {
            "query": query,
            "files_searched": files_searched,
            "match_count": len(matches),
            "truncated": len(matches) >= max_matches,
            "matches": matches,
        }

    def find_files(
        self,
        pattern: str = "*",
        path: str = ".",
        max_results: int = 100,
    ) -> Dict[str, Any]:
        """Find files matching glob pattern within sandboxed workspace."""
        target = self._validate(path)
        results: List[str] = []

        for dirpath, dirnames, filenames in os.walk(target):
            dirnames[:] = [d for d in sorted(dirnames) if d not in _IGNORED_DIRS and not d.endswith(".egg-info")]
            for fname in sorted(filenames):
                full = Path(dirpath) / fname
                try:
                    rel = full.relative_to(self.root).as_posix()
                except ValueError:
                    rel = str(full)
                if fnmatch.fnmatch(fname, pattern) or fnmatch.fnmatch(rel, pattern):
                    results.append(rel)
                    if len(results) >= max_results:
                        return {
                            "pattern": pattern,
                            "count": len(results),
                            "truncated": True,
                            "files": results,
                        }

        return {
            "pattern": pattern,
            "count": len(results),
            "truncated": False,
            "files": results,
        }

    def git_status(self) -> Dict[str, Any]:
        """Return concise git branch and working tree changes."""
        try:
            proc = subprocess.run(
                ["git", "-C", str(self.root), "status", "--short", "--branch"],
                capture_output=True,
                text=True,
                timeout=5.0,
            )
            return {
                "is_git_repo": proc.returncode == 0,
                "output": (proc.stdout or proc.stderr).strip(),
            }
        except Exception as e:
            return {"is_git_repo": False, "output": str(e)}

    def git_diff(self, staged: bool = False, file_path: Optional[str] = None) -> str:
        """Return bounded unified git diff for workspace review."""
        cmd = ["git", "-C", str(self.root), "diff"]
        if staged:
            cmd.append("--staged")
        if file_path:
            validated = self._validate(file_path)
            cmd.extend(["--", str(validated)])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=8.0, errors="replace")
            out = proc.stdout or proc.stderr or "(no diff)"
            return out[:16000]
        except Exception as e:
            return f"git diff failed: {e}"
