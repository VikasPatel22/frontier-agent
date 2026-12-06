"""Persistent Chromium Browser Controller with CDP (:9222), system Chrome/Edge auto-detect, and [e1] refs."""

from __future__ import annotations

import atexit
import base64
import hashlib
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from ..types import Attachment, AutonomyMode


_SNAPSHOT_JS = r"""(maxItems) => {
  const sel = 'a[href],button,input,textarea,select,[role="button"],[role="link"],[role="textbox"],[role="checkbox"],[role="tab"],[tabindex]';
  const nodes = Array.from(document.querySelectorAll(sel));
  const lines = [];
  let idx = 1;
  for (const el of nodes) {
    if (idx > (maxItems || 80)) break;
    const style = window.getComputedStyle(el);
    if (style.display === 'none' || style.visibility === 'hidden') continue;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0) continue;
    const ref = 'e' + idx++;
    el.setAttribute('data-frontier-ref', ref);
    const tag = el.tagName.toLowerCase();
    const role = el.getAttribute('role') || (tag === 'a' ? 'link' : tag === 'input' ? ('input[' + (el.type || 'text') + ']') : tag);
    const label = (
      el.getAttribute('aria-label') ||
      el.innerText ||
      el.textContent ||
      el.getAttribute('placeholder') ||
      el.getAttribute('name') ||
      el.getAttribute('value') ||
      ''
    ).replace(/\s+/g, ' ').trim().slice(0, 80);
    let extra = '';
    if (tag === 'input' || tag === 'textarea' || tag === 'select') {
      extra = el.value ? (' value=' + JSON.stringify(String(el.value).slice(0, 60))) : '';
    } else if (tag === 'a' && el.getAttribute('href')) {
      extra = ' href=' + JSON.stringify(String(el.getAttribute('href')).slice(0, 80));
    }
    lines.push(`[${ref}] ${role} ${JSON.stringify(label)}${extra}`);
  }
  const bodyTxt = (document.body ? (document.body.innerText || '') : '').replace(/\s+/g, ' ').trim().slice(0, 600);
  return {
    title: document.title || '',
    url: location.href,
    count: lines.length,
    tree: lines.join('\n'),
    textPreview: bodyTxt
  };
}"""


def find_system_browser() -> Optional[str]:
    """Locate an installed Chrome, Edge, Chromium, or Brave executable cleanly."""
    candidates: List[str] = []
    if os.name == "nt":
        pf = os.environ.get("ProgramFiles", r"C:\Program Files")
        pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
        local = os.environ.get("LocalAppData", "")
        candidates.extend([
            os.path.join(pf, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(pf86, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(local, "Google", "Chrome", "Application", "chrome.exe"),
            os.path.join(pf, "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(pf86, "Microsoft", "Edge", "Application", "msedge.exe"),
            os.path.join(local, "BraveSoftware", "Brave-Browser", "Application", "brave.exe"),
        ])
    elif os.uname().sysname == "Darwin":
        candidates.extend([
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ])
    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge", "chrome", "msedge"):
        found = shutil.which(name)
        if found:
            candidates.append(found)

    for c in candidates:
        if c and Path(c).exists():
            return c
    return None


def is_local_url(url: str) -> bool:
    """True when URL targets localhost / loopback / about:blank / data:."""
    raw = (url or "").strip().lower()
    if not raw or raw == "about:blank" or raw.startswith("data:"):
        return True
    parsed = urllib.parse.urlparse(raw if "://" in raw else f"http://{raw}")
    host = (parsed.hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "::1", "[::1]")


def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _SimpleWebSocketClient:
    """Minimal pure-stdlib RFC 6455 WebSocket client for localhost CDP JSON-RPC."""

    def __init__(self, ws_url: str, timeout: float = 15.0):
        parsed = urllib.parse.urlparse(ws_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 80
        resource = parsed.path or "/"
        if parsed.query:
            resource += "?" + parsed.query
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.settimeout(timeout)
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        req = (
            f"GET {resource} HTTP/1.1\r\n"
            f"Host: {host}:{port}\r\n"
            f"Upgrade: websocket\r\n"
            f"Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {key}\r\n"
            f"Sec-WebSocket-Version: 13\r\n\r\n"
        ).encode("ascii")
        self._sock.sendall(req)

        buf = b""
        while b"\r\n\r\n" not in buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("WebSocket handshake closed cleanly before headers")
            buf += chunk
        head, rest = buf.split(b"\r\n\r\n", 1)
        if b"101" not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError(f"WebSocket handshake failed: {head.decode('ascii', 'replace')}")
        self._rx_buf = bytearray(rest)
        self._lock = threading.Lock()
        self._next_id = 1
        self._console_logs: List[str] = []

    def _recv_exact(self, n: int) -> bytes:
        while len(self._rx_buf) < n:
            chunk = self._sock.recv(max(4096, n - len(self._rx_buf)))
            if not chunk:
                raise ConnectionError("WebSocket connection closed")
            self._rx_buf.extend(chunk)
        out = bytes(self._rx_buf[:n])
        del self._rx_buf[:n]
        return out

    def _read_frame(self) -> Tuple[int, bytes]:
        b1, b2 = self._recv_exact(2)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            length = struct.unpack(">H", self._recv_exact(2))[0]
        elif length == 127:
            length = struct.unpack(">Q", self._recv_exact(8))[0]
        mask_key = self._recv_exact(4) if masked else b""
        payload = self._recv_exact(length)
        if masked:
            payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
        return opcode, payload

    def _send_text(self, text: str) -> None:
        raw = text.encode("utf-8")
        header = bytearray([0x81])
        n = len(raw)
        if n < 126:
            header.append(0x80 | n)
        elif n < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack(">H", n))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack(">Q", n))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(raw))
        self._sock.sendall(bytes(header) + masked)

    def _send_pong(self, data: bytes) -> None:
        header = bytearray([0x8A, 0x80 | min(125, len(data))])
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(data[:125]))
        self._sock.sendall(bytes(header) + masked)

    def send_cdp(self, method: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        with self._lock:
            rid = self._next_id
            self._next_id += 1
            self._send_text(json.dumps({"id": rid, "method": method, "params": params or {}}))
            while True:
                op, payload = self._read_frame()
                if op == 8:
                    raise ConnectionError("CDP WebSocket closed by browser")
                if op == 9:
                    self._send_pong(payload)
                    continue
                if op not in (1, 0):
                    continue
                msg = json.loads(payload.decode("utf-8", errors="replace"))
                if msg.get("method") == "Runtime.consoleAPICalled":
                    args = (msg.get("params") or {}).get("args") or []
                    txt = " ".join(str(a.get("value", a.get("description", ""))) for a in args)
                    if txt:
                        self._console_logs.append(txt[:200])
                        del self._console_logs[:-20]
                elif msg.get("id") == rid:
                    if "error" in msg and msg["error"]:
                        raise RuntimeError(f"CDP {method} error: {msg['error']}")
                    return dict(msg.get("result") or {})

    def drain_console(self) -> List[str]:
        logs = list(self._console_logs)
        self._console_logs.clear()
        return logs

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


class BrowserController:
    """
    Persistent Chromium controller with:
    1. Optional Playwright runtime (`frontieragent[browser]`) OR zero-dependency stdlib CDP WebSocket client
    2. CDP bridge (`--remote-debugging-port=9222`) + system Chrome/Edge auto-detection
    3. Accessibility-style `[e1]` element refs & multimodal screenshot forwarding
    """

    def __init__(self, workspace: Path, prefer_playwright: bool = True):
        self.workspace = Path(workspace).resolve()
        self.prefer_playwright = prefer_playwright
        self._lock = threading.Lock()
        self._ws: Optional[_SimpleWebSocketClient] = None
        self._pw: Any = None
        self._pw_browser: Any = None
        self._pw_page: Any = None
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._tmp_profile: Optional[str] = None
        self._console_logs: List[str] = []

    def _probe_cdp_ws(self, cdp_base: str) -> str:
        base = cdp_base.rstrip("/")
        with urllib.request.urlopen(f"{base}/json/list", timeout=2.0) as resp:
            targets = json.loads(resp.read().decode("utf-8"))
        for t in targets:
            if t.get("type") == "page" and t.get("webSocketDebuggerUrl"):
                return str(t["webSocketDebuggerUrl"])
        # Open a new page target cleanly if list was empty
        with urllib.request.urlopen(f"{base}/json/new?about:blank", timeout=2.0) as resp:
            created = json.loads(resp.read().decode("utf-8"))
        return str(created.get("webSocketDebuggerUrl") or "")

    def _ensure_session(self, headed: bool = False, cdp_url: str = "") -> str:
        """Ensure an active CDP or Playwright page session is connected and return backend tag."""
        if self._pw_page is not None:
            return "playwright"
        if self._ws is not None:
            return "cdp"

        # 1. Try Playwright if explicitly installed (`pip install frontieragent[browser]`)
        if self.prefer_playwright:
            try:
                from playwright.sync_api import sync_playwright  # type: ignore

                pw = sync_playwright().start()
                if cdp_url:
                    browser = pw.chromium.connect_over_cdp(cdp_url)
                    ctx = browser.contexts[0] if browser.contexts else browser.new_context()
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()
                else:
                    exe = find_system_browser()
                    launch_kwargs: Dict[str, Any] = {"headless": not headed}
                    if exe:
                        launch_kwargs["executable_path"] = exe
                    browser = pw.chromium.launch(**launch_kwargs)
                    page = browser.new_page()
                page.on("console", lambda m: self._console_logs.append(f"[{m.type}] {m.text}"[:200]))
                page.on("pageerror", lambda err: self._console_logs.append(f"[pageerror] {err}"[:200]))
                self._pw = pw
                self._pw_browser = browser
                self._pw_page = page
                return "playwright"
            except ImportError:
                pass

        # 2. Pure-stdlib CDP session (connects to --remote-debugging-port=9222 OR launches system Chrome/Edge)
        ws_url = ""
        if cdp_url:
            ws_url = self._probe_cdp_ws(cdp_url)
        else:
            # Auto-detect if 9222 is already open; otherwise spawn system Chrome/Edge with --remote-debugging-port
            exe = find_system_browser()
            if not exe:
                raise RuntimeError(
                    "No Chromium/Chrome/Edge found and Playwright is not installed. "
                    "Install optional `pip install frontieragent[browser]` or launch Chrome with `--remote-debugging-port=9222`."
                )
            port = _pick_free_port()
            self._tmp_profile = tempfile.mkdtemp(prefix="frontier-chrome-")
            flags = [
                exe,
                f"--remote-debugging-port={port}",
                f"--user-data-dir={self._tmp_profile}",
                "--no-first-run",
                "--no-default-browser-check",
                "about:blank",
            ]
            if not headed:
                flags.insert(1, "--headless=new")
            self._proc = subprocess.Popen(flags, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            deadline = time.monotonic() + 8.0
            last_err: Optional[Exception] = None
            while time.monotonic() < deadline:
                try:
                    ws_url = self._probe_cdp_ws(f"http://127.0.0.1:{port}")
                    if ws_url:
                        break
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.15)
            if not ws_url:
                raise RuntimeError(f"Timed out waiting for CDP on port {port}: {last_err}")

        ws = _SimpleWebSocketClient(ws_url)
        ws.send_cdp("Page.enable")
        ws.send_cdp("Runtime.enable")
        self._ws = ws
        return "cdp"

    def _eval_js(self, expr: str) -> Any:
        if self._pw_page is not None:
            return self._pw_page.evaluate(expr)
        assert self._ws is not None
        res = self._ws.send_cdp("Runtime.evaluate", {"expression": expr, "returnByValue": True, "awaitPromise": True})
        if res.get("exceptionDetails"):
            raise RuntimeError(str(res["exceptionDetails"]))
        return (res.get("result") or {}).get("value")

    def check_guardrail(
        self,
        url: str,
        mode: AutonomyMode,
        approval_gate: Optional[Any],
        action_desc: str,
    ) -> Optional[str]:
        """Enforce localhost allowlist in SAFE/AUTO mode; prompt before non-local domains."""
        if mode == AutonomyMode.YOLO:
            return None
        if not is_local_url(url) or mode == AutonomyMode.SAFE:
            if is_local_url(url) and mode != AutonomyMode.SAFE:
                return None
            if approval_gate is not None:
                approved = True
                req_args = {"url": url, "action": action_desc}
                if hasattr(approval_gate, "request_approval"):
                    approved = bool(approval_gate.request_approval("browser_open", req_args))
                elif callable(approval_gate):
                    approved = bool(approval_gate("browser_open", req_args))
                if approved:
                    return None
                return f"User denied browser access to non-local URL: {url}"
            if not is_local_url(url):
                return (
                    f"Blocked non-localhost URL '{url}' under AutonomyMode.{mode.value.upper()} guardrail "
                    "(localhost/127.0.0.1 only without interactive approval)."
                )
        return None

    def open_url(
        self,
        url: str,
        headed: bool = False,
        cdp_url: str = "",
        mode: AutonomyMode = AutonomyMode.AUTO,
        approval_gate: Optional[Any] = None,
    ) -> str:
        err = self.check_guardrail(url, mode, approval_gate, "navigate")
        if err:
            raise PermissionError(err)
        with self._lock:
            backend = self._ensure_session(headed=headed, cdp_url=cdp_url)
            if backend == "playwright":
                self._pw_page.goto(url, wait_until="domcontentloaded", timeout=20000)
                title = self._pw_page.title()
                cur_url = self._pw_page.url
            else:
                assert self._ws is not None
                self._ws.send_cdp("Page.navigate", {"url": url})
                time.sleep(0.35)
                info = self._eval_js("({title: document.title || '', url: location.href})") or {}
                title = str(info.get("title") or "")
                cur_url = str(info.get("url") or url)
        return json.dumps({"ok": True, "backend": backend, "url": cur_url, "title": title})

    def snapshot(self, max_elements: int = 80) -> str:
        with self._lock:
            if self._pw_page is None and self._ws is None:
                raise RuntimeError("No active browser session. Call browser_open(url) first.")
            data = self._eval_js(f"({_SNAPSHOT_JS})({int(max_elements)})") or {}
            logs = list(self._console_logs[-10:])
            self._console_logs.clear()
            if self._ws is not None:
                logs.extend(self._ws.drain_console())
        parts = [
            f"URL: {data.get('url', '')}",
            f"Title: {data.get('title', '')}",
            f"Interactive Elements ({data.get('count', 0)}):",
            data.get("tree") or "(none)",
        ]
        if data.get("textPreview"):
            parts.append(f"Visible Text Preview: {data['textPreview']}")
        if logs:
            parts.append("Console/Errors:\n" + "\n".join(logs[-10:]))
        return "\n".join(parts)

    def act(self, action: str, ref: str = "", value: str = "") -> str:
        act_l = (action or "").strip().lower()
        with self._lock:
            if self._pw_page is None and self._ws is None:
                raise RuntimeError("No active browser session. Call browser_open(url) first.")
            if self._pw_page is not None:
                page = self._pw_page
                loc = page.locator(f'[data-frontier-ref="{ref}"]').first if ref else None
                if act_l == "click" and loc is not None:
                    loc.click(timeout=5000)
                elif act_l in ("type", "fill") and loc is not None:
                    loc.fill(value, timeout=5000)
                elif act_l == "press_key":
                    page.keyboard.press(value or "Enter")
                elif act_l == "scroll":
                    dy = -500 if value.lower() == "up" else 500
                    page.mouse.wheel(0, dy)
                else:
                    raise ValueError(f"Unsupported browser_act action '{action}' (use click, type, scroll, press_key)")
                return json.dumps({"ok": True, "action": act_l, "ref": ref, "url": page.url})

            # Pure CDP action execution
            ref_json = json.dumps(ref)
            val_json = json.dumps(value)
            if act_l == "click":
                res = self._eval_js(
                    f"(() => {{ const el = document.querySelector('[data-frontier-ref=' + {ref_json} + ']'); "
                    f"if (!el) return {{ok: false, err: 'Ref not found'}}; el.click(); return {{ok: true}}; }})()"
                )
            elif act_l in ("type", "fill"):
                res = self._eval_js(
                    f"(() => {{ const el = document.querySelector('[data-frontier-ref=' + {ref_json} + ']'); "
                    f"if (!el) return {{ok: false, err: 'Ref not found'}}; el.focus(); el.value = {val_json}; "
                    f"el.dispatchEvent(new Event('input', {{bubbles: true}})); el.dispatchEvent(new Event('change', {{bubbles: true}})); "
                    f"return {{ok: true}}; }})()"
                )
            elif act_l == "scroll":
                dy = -500 if value.lower() == "up" else 500
                self._eval_js(f"window.scrollBy(0, {dy})")
                res = {"ok": True}
            elif act_l == "press_key":
                assert self._ws is not None
                self._ws.send_cdp("Input.dispatchKeyEvent", {"type": "keyDown", "key": value or "Enter"})
                self._ws.send_cdp("Input.dispatchKeyEvent", {"type": "keyUp", "key": value or "Enter"})
                res = {"ok": True}
            else:
                raise ValueError(f"Unsupported browser_act action '{action}'")
            if isinstance(res, dict) and not res.get("ok", True):
                raise RuntimeError(str(res.get("err") or "Action failed"))
            return json.dumps({"ok": True, "action": act_l, "ref": ref})

    def screenshot(self, full_page: bool = False) -> Tuple[str, Attachment]:
        with self._lock:
            if self._pw_page is None and self._ws is None:
                raise RuntimeError("No active browser session. Call browser_open(url) first.")
            tmp_dir = self.workspace / ".frontier" / "tmp"
            tmp_dir.mkdir(parents=True, exist_ok=True)
            img_path = tmp_dir / f"browser_{uuid.uuid4().hex[:10]}.png"
            if self._pw_page is not None:
                raw_bytes = self._pw_page.screenshot(full_page=full_page)
                img_path.write_bytes(raw_bytes)
            else:
                assert self._ws is not None
                res = self._ws.send_cdp("Page.captureScreenshot", {"format": "png", "captureBeyondViewport": bool(full_page)})
                img_path.write_bytes(base64.b64decode(str(res.get("data") or "")))
            att = Attachment.from_path(str(img_path))
            return f"Captured browser screenshot: {img_path.name} ({att.size_human}) [attached for visual inspection]", att

    def eval_js(self, js: str) -> str:
        with self._lock:
            if self._pw_page is None and self._ws is None:
                raise RuntimeError("No active browser session. Call browser_open(url) first.")
            val = self._eval_js(js)
        try:
            return json.dumps(val, ensure_ascii=False, indent=2)
        except TypeError:
            return str(val)

    def close(self) -> None:
        with self._lock:
            if self._ws is not None:
                self._ws.close()
                self._ws = None
            if self._pw_browser is not None:
                try:
                    self._pw_browser.close()
                except Exception:
                    pass
                self._pw_browser = None
                self._pw_page = None
            if self._pw is not None:
                try:
                    self._pw.stop()
                except Exception:
                    pass
                self._pw = None
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=1.5)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
            if self._tmp_profile:
                shutil.rmtree(self._tmp_profile, ignore_errors=True)
                self._tmp_profile = None
