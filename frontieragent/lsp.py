"""Built-in pure-stdlib Language Server Protocol (LSP) stdio diagnostics manager."""

from __future__ import annotations

import atexit
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# Extension -> ordered list of candidate stdio LSP commands
DEFAULT_LSP_SERVERS: Dict[str, List[List[str]]] = {
    ".py": [["pyright-langserver", "--stdio"], ["pylsp"]],
    ".pyi": [["pyright-langserver", "--stdio"], ["pylsp"]],
    ".ts": [["typescript-language-server", "--stdio"]],
    ".tsx": [["typescript-language-server", "--stdio"]],
    ".mts": [["typescript-language-server", "--stdio"]],
    ".cts": [["typescript-language-server", "--stdio"]],
    ".js": [["typescript-language-server", "--stdio"]],
    ".jsx": [["typescript-language-server", "--stdio"]],
    ".mjs": [["typescript-language-server", "--stdio"]],
    ".cjs": [["typescript-language-server", "--stdio"]],
    ".go": [["gopls"]],
    ".rs": [["rust-analyzer"]],
}

_LANGUAGE_IDS: Dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".tsx": "typescriptreact",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascriptreact",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".rs": "rust",
}


def resolve_lsp_command(
    ext: str,
    custom_servers: Optional[Dict[str, List[str]]] = None,
) -> Optional[List[str]]:
    """Return the first executable LSP command for file suffix, or None if unavailable."""
    ext_low = ext.lower()
    if custom_servers and ext_low in custom_servers:
        cmd = list(custom_servers[ext_low])
        if cmd and (Path(cmd[0]).exists() or shutil.which(cmd[0])):
            return cmd
    for candidate in DEFAULT_LSP_SERVERS.get(ext_low, []):
        if candidate and shutil.which(candidate[0]):
            return list(candidate)
    return None


class LspClient:
    """Minimal JSON-RPC 2.0 Content-Length LSP client over stdio."""

    def __init__(self, workspace: Path, command: List[str]):
        self.workspace = workspace.resolve()
        self.command = list(command)
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._next_id = 1
        self._responses: Dict[int, Dict[str, Any]] = {}
        self._resp_events: Dict[int, threading.Event] = {}
        self._diagnostics: Dict[str, List[Dict[str, Any]]] = {}
        self._diag_events: Dict[str, threading.Event] = {}
        self._opened_versions: Dict[str, int] = {}
        self._closed = False
        self._reader_thread: Optional[threading.Thread] = None

    def start(self, timeout: float = 4.0) -> bool:
        """Spawn the LSP server and perform JSON-RPC initialize handshake."""
        if self._closed:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return True
        try:
            self._proc = subprocess.Popen(
                self.command,
                cwd=str(self.workspace),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
            )
        except Exception:
            self._proc = None
            return False

        self._reader_thread = threading.Thread(target=self._read_loop, daemon=True)
        self._reader_thread.start()

        root_uri = self.workspace.as_uri()
        init_resp = self._send_request(
            "initialize",
            {
                "processId": None,
                "rootUri": root_uri,
                "workspaceFolders": [{"uri": root_uri, "name": self.workspace.name}],
                "capabilities": {
                    "textDocument": {
                        "publishDiagnostics": {"relatedInformation": True},
                        "synchronization": {"didSave": True, "dynamicRegistration": False},
                    }
                },
            },
            timeout=timeout,
        )
        if init_resp is None:
            self.shutdown()
            return False
        self._send_notification("initialized", {})
        return True

    def _send_message(self, payload: Dict[str, Any]) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            return
        body = json.dumps(payload).encode("utf-8")
        header = f"Content-Length: {len(body)}\r\n\r\n".encode("ascii")
        with self._write_lock:
            try:
                self._proc.stdin.write(header + body)
                self._proc.stdin.flush()
            except Exception:
                pass

    def _send_notification(self, method: str, params: Dict[str, Any]) -> None:
        self._send_message({"jsonrpc": "2.0", "method": method, "params": params})

    def _send_request(self, method: str, params: Dict[str, Any], timeout: float = 4.0) -> Optional[Dict[str, Any]]:
        with self._state_lock:
            req_id = self._next_id
            self._next_id += 1
            ev = threading.Event()
            self._resp_events[req_id] = ev
        self._send_message({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        if not ev.wait(timeout=timeout):
            with self._state_lock:
                self._resp_events.pop(req_id, None)
            return None
        with self._state_lock:
            self._resp_events.pop(req_id, None)
            return self._responses.pop(req_id, None)

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        stdout = proc.stdout
        while not self._closed:
            try:
                headers: Dict[str, str] = {}
                while True:
                    line = stdout.readline()
                    if not line:
                        return
                    line_s = line.decode("ascii", errors="replace").strip()
                    if not line_s:
                        break
                    if ":" in line_s:
                        k, v = line_s.split(":", 1)
                        headers[k.strip().lower()] = v.strip()

                length = int(headers.get("content-length", "0"))
                if length <= 0:
                    continue
                body = stdout.read(length)
                if not body or len(body) < length:
                    return
                msg = json.loads(body.decode("utf-8", errors="replace"))
            except Exception:
                return

            if not isinstance(msg, dict):
                continue

            if "id" in msg and ("result" in msg or "error" in msg):
                req_id = msg["id"]
                with self._state_lock:
                    self._responses[req_id] = msg
                    ev = self._resp_events.get(req_id)
                if ev is not None:
                    ev.set()
            elif msg.get("method") == "textDocument/publishDiagnostics":
                params = msg.get("params") or {}
                uri = str(params.get("uri") or "")
                diags = list(params.get("diagnostics") or [])
                if uri:
                    norm_uri = self._normalize_uri(uri)
                    with self._state_lock:
                        self._diagnostics[norm_uri] = diags
                        ev = self._diag_events.get(norm_uri)
                    if ev is not None:
                        ev.set()

    @staticmethod
    def _normalize_uri(uri: str) -> str:
        # Windows drive letter casing normalization inside file:/// URIs
        if uri.startswith("file:///") and len(uri) > 9 and uri[9] == ":":
            return uri[:8] + uri[8].lower() + uri[9:]
        return uri

    def notify_and_collect(
        self,
        file_path: Path,
        text: str,
        wait_timeout: float = 0.45,
    ) -> List[Dict[str, Any]]:
        """Sync file text to LSP and await published diagnostics up to wait_timeout."""
        if not self.start():
            return []

        resolved = file_path.resolve()
        uri = resolved.as_uri()
        norm_uri = self._normalize_uri(uri)
        lang_id = _LANGUAGE_IDS.get(resolved.suffix.lower(), "plaintext")

        ev = threading.Event()
        with self._state_lock:
            self._diag_events[norm_uri] = ev
            prev_ver = self._opened_versions.get(norm_uri)

        if prev_ver is None:
            with self._state_lock:
                self._opened_versions[norm_uri] = 1
            self._send_notification(
                "textDocument/didOpen",
                {
                    "textDocument": {
                        "uri": uri,
                        "languageId": lang_id,
                        "version": 1,
                        "text": text,
                    }
                },
            )
        else:
            next_ver = prev_ver + 1
            with self._state_lock:
                self._opened_versions[norm_uri] = next_ver
            self._send_notification(
                "textDocument/didChange",
                {
                    "textDocument": {"uri": uri, "version": next_ver},
                    "contentChanges": [{"text": text}],
                },
            )

        self._send_notification("textDocument/didSave", {"textDocument": {"uri": uri}})
        ev.wait(timeout=max(0.05, wait_timeout))
        with self._state_lock:
            self._diag_events.pop(norm_uri, None)
            return list(self._diagnostics.get(norm_uri, []))

    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    self._send_request("shutdown", {}, timeout=0.5)
                    self._send_notification("exit", {})
                except Exception:
                    pass
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except Exception:
                        pass
        self._proc = None


class LspManager:
    """Lazy multi-language LSP orchestrator tied to edit_file / write_file hooks."""

    def __init__(
        self,
        workspace: Path,
        wait_timeout: float = 0.45,
        custom_servers: Optional[Dict[str, List[str]]] = None,
        enabled: bool = True,
    ):
        self.workspace = Path(workspace).resolve()
        self.wait_timeout = wait_timeout
        self.custom_servers = custom_servers or {}
        self.enabled = enabled
        self._clients: Dict[Tuple[str, ...], LspClient] = {}
        self._lock = threading.Lock()
        atexit.register(self.close)

    def check_file(self, file_path: Path, max_items: int = 25) -> str:
        """Analyze an edited file with its language server and return formatted diagnostics."""
        if not self.enabled:
            return ""
        resolved = Path(file_path).resolve()
        if not resolved.exists() or not resolved.is_file():
            return ""
        cmd = resolve_lsp_command(resolved.suffix, custom_servers=self.custom_servers)
        if not cmd:
            return ""

        key = tuple(cmd)
        with self._lock:
            client = self._clients.get(key)
            if client is None:
                client = LspClient(workspace=self.workspace, command=cmd)
                self._clients[key] = client

        try:
            text = resolved.read_text(encoding="utf-8", errors="replace")
            raw_diags = client.notify_and_collect(resolved, text, wait_timeout=self.wait_timeout)
        except Exception:
            return ""

        relevant = [d for d in raw_diags if int(d.get("severity", 1)) in (1, 2)]
        if not relevant:
            return ""

        err_n = sum(1 for d in relevant if int(d.get("severity", 1)) == 1)
        warn_n = sum(1 for d in relevant if int(d.get("severity", 1)) == 2)
        try:
            rel_label = str(resolved.relative_to(self.workspace))
        except ValueError:
            rel_label = resolved.name

        lines = [f"[LSP Diagnostics for {rel_label} ({err_n} errors, {warn_n} warnings)]"]
        for d in relevant[:max_items]:
            pos = ((d.get("range") or {}).get("start") or {})
            line_no = int(pos.get("line", 0)) + 1
            col_no = int(pos.get("character", 0)) + 1
            sev = "Error" if int(d.get("severity", 1)) == 1 else "Warning"
            msg = " ".join(str(d.get("message") or "").split())
            code = f" ({d['code']})" if d.get("code") is not None else ""
            lines.append(f"L{line_no}:{col_no} [{sev}]{code}: {msg}")
        if len(relevant) > max_items:
            lines.append(f"... ({len(relevant) - max_items} additional diagnostics omitted)")
        return "\n".join(lines)

    def close(self) -> None:
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for c in clients:
            c.shutdown()
