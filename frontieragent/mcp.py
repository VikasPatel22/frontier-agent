"""Built-in pure-stdlib Model Context Protocol (MCP) client (Stdio & HTTP/SSE)."""

from __future__ import annotations

import atexit
import base64
import json
import os
import re
import subprocess
import threading
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .types import Attachment, AutonomyMode


_ENV_PATTERN = re.compile(r"\$\{([A-Za-z0-9_]+)\}")
_IMAGE_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "image/webp": ".webp",
    "image/gif": ".gif",
}


def _expand_env_value(val: Any) -> Any:
    if isinstance(val, str):
        return _ENV_PATTERN.sub(lambda m: os.environ.get(m.group(1), m.group(0)), val)
    if isinstance(val, list):
        return [_expand_env_value(v) for v in val]
    if isinstance(val, dict):
        return {k: _expand_env_value(v) for k, v in val.items()}
    return val


def _sanitize_ident(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", (raw or "").strip()).strip("_")
    return cleaned or "item"


@dataclass
class McpServerConfig:
    name: str
    command: str = ""
    args: List[str] = field(default_factory=list)
    env: Dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: Dict[str, str] = field(default_factory=dict)
    disabled: bool = False
    cwd: str = ""
    timeout: float = 30.0
    source: str = "global"


@dataclass
class McpToolBinding:
    namespaced_name: str
    server_name: str
    remote_name: str
    description: str
    input_schema: Dict[str, Any]
    read_only_hint: bool = False


def load_mcp_configs(home_dir: Path, workspace: Path) -> Dict[str, McpServerConfig]:
    """Load merged global (~/.frontier/mcp.json) and project (.frontier/mcp.json) MCP server definitions."""
    merged: Dict[str, McpServerConfig] = {}
    candidates = [
        ("global", Path(home_dir) / "mcp.json"),
        ("project", Path(workspace) / ".frontier" / "mcp.json"),
    ]
    for scope, cfg_path in candidates:
        if not cfg_path.exists():
            continue
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        servers = raw.get("mcpServers") if isinstance(raw, dict) else None
        if not isinstance(servers, dict):
            continue
        for name, entry in servers.items():
            if not isinstance(entry, dict) or not str(name).strip():
                continue
            exp = _expand_env_value(entry)
            merged[str(name)] = McpServerConfig(
                name=str(name),
                command=str(exp.get("command") or ""),
                args=[str(a) for a in (exp.get("args") or [])],
                env={str(k): str(v) for k, v in (exp.get("env") or {}).items()},
                url=str(exp.get("url") or ""),
                headers={str(k): str(v) for k, v in (exp.get("headers") or {}).items()},
                disabled=bool(exp.get("disabled", False)),
                cwd=str(exp.get("cwd") or ""),
                timeout=float(exp.get("timeout", 30.0)),
                source=scope,
            )
    return merged


def _mcp_config_path(home_dir: Path, workspace: Path, scope: str = "global") -> Path:
    if scope == "project":
        return Path(workspace) / ".frontier" / "mcp.json"
    return Path(home_dir) / "mcp.json"


def _read_raw_mcp_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {"mcpServers": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        if isinstance(data, dict):
            data.setdefault("mcpServers", {})
            return data
    except Exception:
        pass
    return {"mcpServers": {}}


def _write_raw_mcp_file(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def save_mcp_server(
    home_dir: Path,
    workspace: Path,
    name: str,
    command: str = "",
    args: Optional[List[str]] = None,
    url: str = "",
    env: Optional[Dict[str, str]] = None,
    headers: Optional[Dict[str, str]] = None,
    scope: str = "global",
) -> Path:
    cfg_path = _mcp_config_path(home_dir, workspace, scope=scope)
    data = _read_raw_mcp_file(cfg_path)
    entry: Dict[str, Any] = {}
    if url:
        entry["url"] = url
        if headers:
            entry["headers"] = dict(headers)
    else:
        entry["command"] = command
        entry["args"] = list(args or [])
        if env:
            entry["env"] = dict(env)
    data["mcpServers"][name] = entry
    _write_raw_mcp_file(cfg_path, data)
    return cfg_path


def remove_mcp_server(home_dir: Path, workspace: Path, name: str) -> bool:
    removed = False
    for scope in ("project", "global"):
        cfg_path = _mcp_config_path(home_dir, workspace, scope=scope)
        if not cfg_path.exists():
            continue
        data = _read_raw_mcp_file(cfg_path)
        if name in data.get("mcpServers", {}):
            data["mcpServers"].pop(name, None)
            _write_raw_mcp_file(cfg_path, data)
            removed = True
    return removed


def set_mcp_server_disabled(home_dir: Path, workspace: Path, name: str, disabled: bool) -> bool:
    for scope in ("project", "global"):
        cfg_path = _mcp_config_path(home_dir, workspace, scope=scope)
        if not cfg_path.exists():
            continue
        data = _read_raw_mcp_file(cfg_path)
        if name in data.get("mcpServers", {}):
            if disabled:
                data["mcpServers"][name]["disabled"] = True
            else:
                data["mcpServers"][name].pop("disabled", None)
            _write_raw_mcp_file(cfg_path, data)
            return True
    return False


class _StdioMcpTransport:
    """JSON-RPC 2.0 MCP transport over child process stdio (NDJSON or Content-Length)."""

    def __init__(self, cfg: McpServerConfig, workspace: Path):
        self.cfg = cfg
        self.workspace = workspace
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._write_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._next_id = 1
        self._responses: Dict[int, Dict[str, Any]] = {}
        self._events: Dict[int, threading.Event] = {}
        self._closed = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        env = os.environ.copy()
        env.update(self.cfg.env)
        cwd = self.cfg.cwd or str(self.workspace)
        self._proc = subprocess.Popen(
            [self.cfg.command, *self.cfg.args],
            cwd=cwd,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        self._thread = threading.Thread(target=self._read_loop, daemon=True)
        self._thread.start()

    def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        out = proc.stdout
        while not self._closed:
            try:
                line = out.readline()
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                if text.lower().startswith("content-length:"):
                    length = int(text.split(":", 1)[1].strip())
                    while True:
                        hline = out.readline()
                        if not hline or not hline.strip():
                            break
                    body = out.read(length)
                    msg = json.loads(body.decode("utf-8", errors="replace"))
                else:
                    msg = json.loads(text)
            except Exception:
                continue

            if isinstance(msg, dict) and "id" in msg and ("result" in msg or "error" in msg):
                rid = msg["id"]
                with self._state_lock:
                    self._responses[rid] = msg
                    ev = self._events.get(rid)
                if ev is not None:
                    ev.set()

    def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.start()
        with self._state_lock:
            rid = self._next_id
            self._next_id += 1
            ev = threading.Event()
            self._events[rid] = ev
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        raw = (json.dumps(payload) + "\n").encode("utf-8")
        with self._write_lock:
            assert self._proc is not None and self._proc.stdin is not None
            self._proc.stdin.write(raw)
            self._proc.stdin.flush()
        if not ev.wait(timeout=self.cfg.timeout):
            with self._state_lock:
                self._events.pop(rid, None)
            raise TimeoutError(f"MCP server '{self.cfg.name}' timed out on {method}")
        with self._state_lock:
            self._events.pop(rid, None)
            resp = self._responses.pop(rid, {})
        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(f"MCP error on {method}: {resp['error']}")
        return dict(resp.get("result") or {})

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        if self._proc is None or self._proc.stdin is None or self._proc.poll() is not None:
            return
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        with self._write_lock:
            try:
                self._proc.stdin.write((json.dumps(payload) + "\n").encode("utf-8"))
                self._proc.stdin.flush()
            except Exception:
                pass

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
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


class _HttpMcpTransport:
    """JSON-RPC 2.0 MCP transport over Streamable HTTP / SSE."""

    def __init__(self, cfg: McpServerConfig):
        self.cfg = cfg
        self._next_id = 1
        self._lock = threading.Lock()
        self._session_id: Optional[str] = None

    def _post(self, payload: Dict[str, Any], expect_id: Optional[int]) -> Dict[str, Any]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "User-Agent": "FrontierAgent-MCP/0.3.0",
        }
        headers.update(self.cfg.headers)
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
        req = urllib.request.Request(
            self.cfg.url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.cfg.timeout) as resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self._session_id = sid
            if expect_id is None:
                return {}
            ctype = (resp.headers.get("Content-Type") or "").lower()
            raw = resp.read().decode("utf-8", errors="replace")
            if "text/event-stream" in ctype or raw.lstrip().startswith("data:") or raw.lstrip().startswith("event:"):
                matched: Optional[Dict[str, Any]] = None
                for line in raw.splitlines():
                    s = line.strip()
                    if not s.startswith("data:"):
                        continue
                    chunk = s[5:].strip()
                    if not chunk or chunk == "[DONE]":
                        continue
                    try:
                        obj = json.loads(chunk)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(obj, dict) and obj.get("id") == expect_id:
                        matched = obj
                        break
                    if isinstance(obj, dict) and ("result" in obj or "error" in obj):
                        matched = obj
                msg = matched or {}
            else:
                msg = json.loads(raw) if raw.strip() else {}
            if isinstance(msg, dict) and "error" in msg and msg["error"] is not None:
                raise RuntimeError(f"MCP HTTP error: {msg['error']}")
            return dict(msg.get("result") or {}) if isinstance(msg, dict) else {}

    def request(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "id": rid, "method": method}
        if params is not None:
            payload["params"] = params
        return self._post(payload, expect_id=rid)

    def notify(self, method: str, params: Optional[Dict[str, Any]] = None) -> None:
        payload: Dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        try:
            self._post(payload, expect_id=None)
        except Exception:
            pass

    def close(self) -> None:
        pass


class _McpServerConn:
    def __init__(self, cfg: McpServerConfig, workspace: Path):
        self.cfg = cfg
        self.workspace = workspace
        self.transport: Any = _HttpMcpTransport(cfg) if cfg.url else _StdioMcpTransport(cfg, workspace)
        self.connected = False
        self.error = ""
        self.tools: List[McpToolBinding] = []

    def connect(self) -> None:
        self.transport.request(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "frontieragent", "version": "0.3.0"},
            },
        )
        self.transport.notify("notifications/initialized", {})
        cursor: Optional[str] = None
        bindings: List[McpToolBinding] = []
        safe_srv = _sanitize_ident(self.cfg.name)
        while True:
            params: Dict[str, Any] = {"cursor": cursor} if cursor else {}
            res = self.transport.request("tools/list", params)
            for item in res.get("tools") or []:
                r_name = str(item.get("name") or "").strip()
                if not r_name:
                    continue
                safe_tool = _sanitize_ident(r_name)
                ns = f"mcp__{safe_srv}__{safe_tool}"[:64]
                ann = item.get("annotations") or {}
                bindings.append(
                    McpToolBinding(
                        namespaced_name=ns,
                        server_name=self.cfg.name,
                        remote_name=r_name,
                        description=f"[MCP:{self.cfg.name}] {item.get('description') or r_name}",
                        input_schema=dict(item.get("inputSchema") or {"type": "object", "properties": {}}),
                        read_only_hint=bool(ann.get("readOnlyHint", False)),
                    )
                )
            cursor = res.get("nextCursor")
            if not cursor:
                break
        self.tools = bindings
        self.connected = True
        self.error = ""

    def close(self) -> None:
        self.connected = False
        self.transport.close()


class McpManager:
    """Coordinates configured MCP servers, tool schemas, execution, and image outputs."""

    def __init__(self, home_dir: Path, workspace: Path):
        self.home_dir = Path(home_dir)
        self.workspace = Path(workspace).resolve()
        self._lock = threading.Lock()
        self._configs: Dict[str, McpServerConfig] = {}
        self._conns: Dict[str, _McpServerConn] = {}
        self._tool_map: Dict[str, McpToolBinding] = {}
        self._initialized = False
        atexit.register(self.close)

    def ensure_connected(self) -> None:
        if not self._initialized:
            self.reload()

    def reload(self) -> Dict[str, str]:
        """Disconnect old clients, reload mcp.json files, and connect enabled servers."""
        self.close()
        configs = load_mcp_configs(self.home_dir, self.workspace)
        errors: Dict[str, str] = {}
        conns: Dict[str, _McpServerConn] = {}
        tmap: Dict[str, McpToolBinding] = {}

        for name, cfg in configs.items():
            if cfg.disabled:
                continue
            conn = _McpServerConn(cfg, self.workspace)
            try:
                conn.connect()
                conns[name] = conn
                for tb in conn.tools:
                    tmap[tb.namespaced_name] = tb
            except Exception as exc:
                conn.error = str(exc)
                conns[name] = conn
                errors[name] = str(exc)

        with self._lock:
            self._configs = configs
            self._conns = conns
            self._tool_map = tmap
            self._initialized = True
        return errors

    def is_mcp_tool(self, tool_name: str) -> bool:
        return tool_name in self._tool_map

    def is_read_only(self, tool_name: str) -> bool:
        tb = self._tool_map.get(tool_name)
        return bool(tb and tb.read_only_hint)

    def get_tool_schemas(self, mode: AutonomyMode) -> List[Dict[str, Any]]:
        schemas: List[Dict[str, Any]] = []
        for tb in self._tool_map.values():
            if mode == AutonomyMode.PLAN and not tb.read_only_hint:
                continue
            schemas.append(
                {
                    "type": "function",
                    "function": {
                        "name": tb.namespaced_name,
                        "description": tb.description,
                        "parameters": tb.input_schema,
                    },
                }
            )
        return schemas

    def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
    ) -> Tuple[bool, str, List[Attachment], Optional[str]]:
        tb = self._tool_map.get(tool_name)
        if tb is None:
            return False, "", [], f"Unknown MCP tool: {tool_name}"
        conn = self._conns.get(tb.server_name)
        if conn is None or not conn.connected:
            return False, "", [], f"MCP server '{tb.server_name}' is not connected."

        try:
            res = conn.transport.request(
                "tools/call",
                {"name": tb.remote_name, "arguments": arguments or {}},
            )
        except Exception as exc:
            return False, "", [], f"MCP call failed ({tb.server_name}.{tb.remote_name}): {exc}"

        text_parts: List[str] = []
        attachments: List[Attachment] = []
        for item in res.get("content") or []:
            if not isinstance(item, dict):
                continue
            ctype = item.get("type")
            if ctype == "text":
                text_parts.append(str(item.get("text") or ""))
            elif ctype == "image" and item.get("data"):
                mime = str(item.get("mimeType") or "image/png").lower()
                ext = _IMAGE_EXT.get(mime, ".png")
                tmp_dir = self.workspace / ".frontier" / "tmp"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                img_path = tmp_dir / f"mcp_{uuid.uuid4().hex[:10]}{ext}"
                img_path.write_bytes(base64.b64decode(str(item["data"])))
                attachments.append(Attachment.from_path(str(img_path)))
                text_parts.append(f"[MCP image saved & attached: {img_path.name} ({mime})]")
            else:
                text_parts.append(json.dumps(item))

        joined = "\n".join(p for p in text_parts if p).strip()
        if bool(res.get("isError")):
            return False, "", attachments, joined or "MCP tool returned isError=true."
        return True, joined or "(ok)", attachments, None

    def status_summary(self) -> List[Dict[str, Any]]:
        if not self._initialized:
            self._configs = load_mcp_configs(self.home_dir, self.workspace)
        out: List[Dict[str, Any]] = []
        for name, cfg in self._configs.items():
            conn = self._conns.get(name)
            out.append(
                {
                    "name": name,
                    "transport": "http" if cfg.url else "stdio",
                    "target": cfg.url or f"{cfg.command} {' '.join(cfg.args)}".strip(),
                    "disabled": cfg.disabled,
                    "connected": bool(conn and conn.connected),
                    "tools": len(conn.tools) if conn else 0,
                    "error": conn.error if conn else "",
                    "source": cfg.source,
                }
            )
        return out

    def close(self) -> None:
        with self._lock:
            conns = list(self._conns.values())
            self._conns.clear()
            self._tool_map.clear()
        for c in conns:
            c.close()
