"""End-to-end integration test suite for FrontierAgent using real localhost HTTP servers."""

from __future__ import annotations

import json
import queue
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List

from frontieragent import (
    AgentActionRecord,
    Attachment,
    AutonomyMode,
    ConfigManager,
    FrontierAgent,
    LLMMessage,
    ModelResponse,
    TaskDAGPlanner,
    ToolCallRequest,
    TurnResult,
    format_attachments_summary,
    initialize_frontier_md,
)
from frontieragent.cli import _parse_attachments_from_prompt, handle_slash_command
from frontieragent.config import (
    ensure_global_frontier_md,
    fetch_endpoint_models,
    get_frontier_home,
    load_global_frontier_md,
    mask_secret,
)
from frontieragent.models.anthropic import AnthropicAdapter
from frontieragent.models.base import ModelProviderError, split_think_tags
from frontieragent.models.gemini import GeminiAdapter
from frontieragent.models.ollama import OllamaAdapter
from frontieragent.models.openai_compat import OpenAICompatAdapter
from frontieragent.ui.coalescer import (
    coalesce_actions,
    render_turn_header,
    render_turn_trace,
    style_action_summary,
)
from frontieragent.ui.logo import render_halfblock_logo, render_welcome_header
from frontieragent.ui.markdown_plus import MarkdownPlusRenderer
from frontieragent.ui.prompt_bar import InteractivePromptBar


class _LocalLLMServer:
    """Real multi-protocol HTTP REST server on 127.0.0.1:0 testing real HTTP wire adapters."""

    def __init__(self, responder: Callable[[str, Dict[str, Any]], tuple[int, Dict[str, Any]]]):
        self.responder = responder
        self.requests: List[tuple[str, Dict[str, Any], Dict[str, str]]] = []
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, code: int, body: Dict[str, Any]) -> None:
                encoded = json.dumps(body).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def do_GET(self) -> None:
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append((self.path, {}, hdrs))
                code, resp_body = parent.responder(self.path, {})
                self._send(code, resp_body)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8", errors="replace") if length else "{}"
                payload = json.loads(raw)
                hdrs = {k.lower(): v for k, v in self.headers.items()}
                parent.requests.append((self.path, payload, hdrs))
                code, resp_body = parent.responder(self.path, payload)
                self._send(code, resp_body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()


class TestFrontierAgentSuite(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.workspace = Path(self._tmp.name) / "proj"
        self.workspace.mkdir(parents=True, exist_ok=True)
        self.home_dir = Path(self._tmp.name) / "home"
        self.home_dir.mkdir(parents=True, exist_ok=True)

        (self.workspace / "app.py").write_text(
            "def add(a: int, b: int) -> int:\n    return a - b  # BUG\n",
            encoding="utf-8",
        )
        (self.workspace / "report.txt").write_text(
            "Quarterly revenue reached $5.2 million with 18% net growth. Authentication is disabled by default.",
            encoding="utf-8",
        )
        self.cfg_mgr = ConfigManager(home_dir=self.home_dir)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _make_oai_server(self, turns: List[Dict[str, Any]]) -> _LocalLLMServer:
        idx = {"n": 0}

        def _respond(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            i = min(idx["n"], len(turns) - 1)
            idx["n"] += 1
            return 200, turns[i]

        return _LocalLLMServer(_respond)

    # 1. Config, Trust & Mode Cycle Tests
    def test_config_trust_and_mode_cycle(self) -> None:
        self.assertEqual(get_frontier_home().name, ".frontier")
        self.assertFalse(self.cfg_mgr.is_workspace_trusted(self.workspace))
        self.cfg_mgr.trust_workspace(self.workspace)
        self.assertTrue(self.cfg_mgr.is_workspace_trusted(self.workspace))

        m = AutonomyMode.SAFE
        for expected in (AutonomyMode.AUTO, AutonomyMode.PLAN, AutonomyMode.YOLO, AutonomyMode.SAFE):
            m = AutonomyMode.cycle(m)
            self.assertEqual(m, expected)

        md_path = initialize_frontier_md(self.workspace)
        self.assertTrue(md_path.exists())
        md_text = md_path.read_text(encoding="utf-8")
        self.assertIn("FRONTIER.md", md_text)
        self.assertLess(len(md_text.splitlines()), 10)

        global_md_path = self.cfg_mgr.home / "FRONTIER.md"
        self.assertTrue(global_md_path.exists())
        global_lines = global_md_path.read_text(encoding="utf-8").splitlines()
        self.assertGreaterEqual(len(global_lines), 5)
        self.assertIn("FRONTIER.md", global_md_path.read_text(encoding="utf-8"))

        # User customizations with multiple H1/H2 headings to ~/.frontier/FRONTIER.md are preserved and loaded inside <frontier_md>
        global_md_path.write_text(
            "# User Rules\n- Always use pytest fixtures.\n\n# Gravitas Protocol\n1. Verify before claiming.\n",
            encoding="utf-8",
        )
        self.assertEqual(ensure_global_frontier_md(self.cfg_mgr.home), global_md_path)
        self.assertIn("Always use pytest fixtures.", load_global_frontier_md(self.cfg_mgr.home))
        self.assertIn("# Gravitas Protocol", load_global_frontier_md(self.cfg_mgr.home))
        agent = FrontierAgent(workspace=self.workspace, config_mgr=self.cfg_mgr)
        sys_prompt = agent.memory.messages[0].content
        self.assertIn("<frontier_md", sys_prompt)
        self.assertIn("Verify before claiming.", sys_prompt)
        self.assertIn("</frontier_md>", sys_prompt)

        # Verify pure-Python DIB->PNG converter handles 32-bit GDI screenshot DIBs cleanly
        import struct
        from frontieragent.ui.prompt_bar import _dib_to_png_bytes

        dib32 = struct.pack("<IiiHHIIIIII", 40, 2, 2, 1, 32, 0, 16, 0, 0, 0, 0) + (b"\x10\x20\x30\x00" * 4)
        png32 = _dib_to_png_bytes(dib32)
        self.assertIsNotNone(png32)
        self.assertTrue(png32.startswith(b"\x89PNG\r\n\x1a\n"))

        dib24 = struct.pack("<IiiHHIIIIII", 40, 1, -1, 1, 24, 0, 4, 0, 0, 0, 0) + b"\x11\x22\x33\x00"
        png24 = _dib_to_png_bytes(dib24)
        self.assertIsNotNone(png24)
        self.assertTrue(png24.startswith(b"\x89PNG\r\n\x1a\n"))

    # 2. Unconfigured Provider Fails Clearly
    def test_unconfigured_provider_error(self) -> None:
        cfg = self.cfg_mgr.load_config({"provider": "unconfigured"})
        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
        with self.assertRaises(ModelProviderError) as ctx:
            agent.run("Hello")
        self.assertIn("No LLM provider configured", str(ctx.exception))

    # 3. Planner DAG & Dynamic Repair
    def test_planner_dag_and_repair(self) -> None:
        planner = TaskDAGPlanner()
        planner.set_plan([
            {"id": "explore", "title": "Inspect codebase", "role": "explorer"},
            {"id": "edit", "title": "Fix subtraction bug", "role": "implementer", "depends_on": ["explore"]},
        ])
        self.assertEqual(planner.next_ready().id, "explore")
        planner.mark_status("explore", "done")
        self.assertEqual(planner.next_ready().id, "edit")

        repair = planner.inject_repair_step("edit", "Syntax check failed")
        self.assertEqual(planner.next_ready().id, repair.id)
        self.assertIn("Diagnose & fix failure", planner.render_summary())

    # 4. Workspace Sandbox, Plan Guard & Time-Travel Undo
    def test_workspace_sandbox_plan_guard_and_undo(self) -> None:
        cfg = self.cfg_mgr.load_config({"provider": "openai", "api_key": "k", "mode": "plan"})
        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)

        plan_names = {s["function"]["name"] for s in agent.tools.get_schemas(AutonomyMode.PLAN)}
        self.assertNotIn("edit_file", plan_names)
        self.assertIn("read_file", plan_names)
        self.assertIn("web_search", plan_names)

        ok, _, err, _ = agent.tools.execute(
            "edit_file",
            {"path": "app.py", "target": "a - b", "replacement": "a + b"},
            mode=AutonomyMode.PLAN,
        )
        self.assertFalse(ok)
        self.assertIn("Blocked in PLAN mode", err or "")

        ok_esc, _, _, _ = agent.tools.execute("read_file", {"path": "../outside.txt"}, mode=AutonomyMode.AUTO)
        self.assertFalse(ok_esc)

        ok_edit, _, _, rec = agent.tools.execute(
            "edit_file",
            {"path": "app.py", "target": "a - b", "replacement": "a + b"},
            mode=AutonomyMode.AUTO,
        )
        self.assertTrue(ok_edit)
        self.assertGreaterEqual(rec.additions, 1)
        self.assertIn("a + b", (self.workspace / "app.py").read_text(encoding="utf-8"))

        undo_res = agent.undo()
        self.assertTrue(undo_res.get("success"))
        self.assertIn("a - b", (self.workspace / "app.py").read_text(encoding="utf-8"))

    # 5. Real HTTP End-to-End Autonomous Coding Turn (Read -> Edit -> Grounded Summary)
    def test_end_to_end_real_http_coding_turn(self) -> None:
        srv = self._make_oai_server([
            {
                "choices": [{
                    "message": {
                        "reasoning_content": "Reading app.py to locate bug.",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 110, "completion_tokens": 22},
            },
            {
                "choices": [{
                    "message": {
                        "reasoning_content": "Replacing subtraction with addition.",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "edit_file",
                                "arguments": json.dumps({
                                    "path": "app.py",
                                    "target": "return a - b  # BUG",
                                    "replacement": "return a + b",
                                }),
                            },
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
                "usage": {"prompt_tokens": 160, "completion_tokens": 28},
            },
            {
                "choices": [{
                    "message": {
                        "reasoning_content": "Verification complete.",
                        "content": "Updated add() in app.py to return a + b.",
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 210, "completion_tokens": 18},
            },
        ])
        try:
            cfg = self.cfg_mgr.load_config({
                "provider": "openai",
                "model": "gpt-4o",
                "api_key": "test-key",
                "api_base": f"{srv.base_url}/v1",
                "mode": "auto",
            })
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            turn = agent.run("Fix subtraction bug in app.py")

            self.assertEqual(turn.modified_files, ["app.py"])
            self.assertEqual(len(turn.actions), 2)
            self.assertEqual(len(srv.requests), 3)
            self.assertIn("return a + b", (self.workspace / "app.py").read_text(encoding="utf-8"))
        finally:
            srv.close()

    # 6. LoopCircuit Catching Identical Thrash Loops Over Real HTTP
    def test_loopcircuit_catches_repetition_thrash(self) -> None:
        repeated_turn = {
            "choices": [{
                "message": {
                    "content": "",
                    "tool_calls": [{
                        "id": "call_rep",
                        "type": "function",
                        "function": {"name": "read_file", "arguments": json.dumps({"path": "app.py"})},
                    }],
                },
                "finish_reason": "tool_calls",
            }],
            "usage": {"prompt_tokens": 50, "completion_tokens": 15},
        }
        srv = self._make_oai_server([repeated_turn] * 6 + [{
            "choices": [{"message": {"content": "Recovered after loop intervention."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 50, "completion_tokens": 15},
        }])
        try:
            cfg = self.cfg_mgr.load_config({
                "provider": "openai",
                "api_key": "k",
                "api_base": f"{srv.base_url}/v1",
                "mode": "auto",
                "max_steps": 12,
            })
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            turn = agent.run("Keep reading app.py")
            self.assertGreaterEqual(len(turn.interventions), 1)
        finally:
            srv.close()

    # 7. GroundAnchor Detecting Numerical & Polarity Hallucinations
    def test_groundanchor_catches_hallucination(self) -> None:
        srv = self._make_oai_server([
            {
                "choices": [{
                    "message": {
                        "content": "",
                        "tool_calls": [{
                            "id": "g1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": json.dumps({"path": "report.txt"})},
                        }],
                    },
                    "finish_reason": "tool_calls",
                }],
            },
            {
                "choices": [{
                    "message": {
                        "content": "Quarterly revenue was $52 million and authentication is enabled by default."
                    },
                    "finish_reason": "stop",
                }],
            },
        ])
        try:
            cfg = self.cfg_mgr.load_config({
                "provider": "openai",
                "api_key": "k",
                "api_base": f"{srv.base_url}/v1",
                "mode": "auto",
                "enable_grounding": True,
            })
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            turn = agent.run("Summarize report.txt")
            self.assertTrue(turn.grounding.checked)
            self.assertFalse(turn.grounding.is_grounded)
            self.assertGreaterEqual(len(turn.grounding.contradictions), 1)
        finally:
            srv.close()

    # 8. Live Steering Queue, Cancellation & /btw Ephemeral Side Answer
    def test_steering_queue_cancellation_and_btw(self) -> None:
        srv = self._make_oai_server([
            {"choices": [{"message": {"content": "Main turn complete."}, "finish_reason": "stop"}]},
            {"choices": [{"message": {"content": "Quick /btw side answer."}, "finish_reason": "stop"}]},
        ])
        try:
            cfg = self.cfg_mgr.load_config({
                "provider": "openai",
                "api_key": "k",
                "api_base": f"{srv.base_url}/v1",
                "mode": "auto",
            })
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)

            q: queue.Queue = queue.Queue()
            q.put("Also check report.txt!")
            turn = agent.run("Inspect workspace", steering_queue=q)
            self.assertFalse(turn.cancelled)
            self.assertTrue(any("Live user steering" in m.content for m in agent.memory.messages))

            pre_len = len(agent.memory.messages)
            btw_ans = agent.btw("Side check?")
            self.assertEqual(btw_ans, "Quick /btw side answer.")
            self.assertEqual(len(agent.memory.messages), pre_len)

            cancel_evt = threading.Event()
            cancel_evt.set()
            turn_cancelled = agent.run("Aborted", cancel_event=cancel_evt)
            self.assertTrue(turn_cancelled.cancelled)
        finally:
            srv.close()

    # 9. Real Multi-Protocol Wire Adapters (Gemini, Anthropic, Ollama, OpenAI) + 429 Failover
    def test_multi_protocol_http_wire_adapters_and_failover(self) -> None:
        thought, cleaned = split_think_tags("<think>step 1</think>Final Answer")
        self.assertEqual(thought, "step 1")
        self.assertEqual(cleaned, "Final Answer")

        def _multi_proto(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            if ":generateContent" in path:
                return 200, {
                    "candidates": [{"content": {"parts": [{"thought": True, "text": "gem-think"}, {"text": "Gemini OK"}]}, "finishReason": "STOP"}],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5},
                }
            if "/v1/messages" in path:
                return 200, {
                    "content": [{"type": "thinking", "thinking": "ant-think"}, {"type": "text", "text": "Claude OK"}],
                    "usage": {"input_tokens": 12, "output_tokens": 8},
                    "stop_reason": "end_turn",
                }
            if "/api/chat" in path:
                return 200, {
                    "message": {"content": "<think>local-think</think>Ollama OK"},
                    "prompt_eval_count": 7,
                    "eval_count": 6,
                }
            if "/v1/chat/completions" in path:
                return 200, {
                    "choices": [{"message": {"content": "OpenAI OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 4},
                }
            return 404, {"error": "unknown route"}

        srv = _LocalLLMServer(_multi_proto)
        try:
            gem = GeminiAdapter(api_key="g-key", api_base=f"{srv.base_url}/v1beta")
            r_gem = gem.chat([LLMMessage(role="user", content="hi")])
            self.assertEqual(r_gem.content, "Gemini OK")
            self.assertEqual(r_gem.thought, "gem-think")

            ant = AnthropicAdapter(api_key="a-key", api_base=f"{srv.base_url}/v1")
            r_ant = ant.chat([LLMMessage(role="user", content="hi")])
            self.assertEqual(r_ant.content, "Claude OK")
            self.assertEqual(r_ant.thought, "ant-think")

            oll = OllamaAdapter(api_base=srv.base_url)
            r_oll = oll.chat([LLMMessage(role="user", content="hi")])
            self.assertEqual(r_oll.content, "Ollama OK")
            self.assertEqual(r_oll.thought, "local-think")

            oai = OpenAICompatAdapter(provider_name="openai", api_key="o-key", api_base=f"{srv.base_url}/v1")
            r_oai = oai.chat([LLMMessage(role="user", content="hi")])
            self.assertEqual(r_oai.content, "OpenAI OK")

            # Verify HTTP 429 triggers ModelProviderError(retryable=True)
            def _rate_limited(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
                return 429, {"error": "rate limit exceeded"}

            srv_429 = _LocalLLMServer(_rate_limited)
            try:
                bad_oai = OpenAICompatAdapter(provider_name="openai", api_key="o-key", api_base=f"{srv_429.base_url}/v1")
                with self.assertRaises(ModelProviderError) as err_ctx:
                    bad_oai.chat([LLMMessage(role="user", content="hi")])
                self.assertEqual(err_ctx.exception.status_code, 429)
                self.assertTrue(err_ctx.exception.retryable)
            finally:
                srv_429.close()
        finally:
            srv.close()

    # 9b. Live Endpoint Model Discovery & Custom OpenAI-Compatible Endpoint
    def test_custom_endpoint_and_live_model_discovery(self) -> None:
        self.assertEqual(mask_secret("sk-1234567890abcdef"), "sk-1...cdef")
        self.assertEqual(mask_secret(None), "Not set")

        def _models_and_chat(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            if path.startswith("/v1beta/models"):
                return 200, {
                    "models": [
                        {
                            "name": "models/gemini-2.5-pro",
                            "displayName": "Gemini 2.5 Pro",
                            "inputTokenLimit": 1048576,
                            "supportedGenerationMethods": ["generateContent"],
                        },
                        {
                            "name": "models/embedding-001",
                            "supportedGenerationMethods": ["embedContent"],
                        },
                    ]
                }
            if path == "/v1/models":
                return 200, {
                    "data": [
                        {"id": "qwen2.5-coder-32b", "owned_by": "local-vllm", "context_length": 32768},
                        {"id": "llama-3.3-70b", "owned_by": "local-vllm", "context_length": 131072},
                    ]
                }
            if path == "/api/tags":
                return 200, {
                    "models": [{"name": "deepseek-r1:14b", "details": {"family": "qwen2", "parameter_size": "14B"}}]
                }
            if path == "/v1/chat/completions":
                return 200, {
                    "choices": [{"message": {"content": f"Custom model {payload.get('model')} OK"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 6},
                }
            return 404, {"error": "not found"}

        srv = _LocalLLMServer(_models_and_chat)
        try:
            # Query Gemini, Custom/OpenAI, and Ollama live models
            g_mods, g_err = fetch_endpoint_models("gemini", api_key="g-key", api_base=f"{srv.base_url}/v1beta")
            self.assertIsNone(g_err)
            self.assertEqual([m["id"] for m in g_mods], ["gemini-2.5-pro"])

            c_mods, c_err = fetch_endpoint_models("custom", api_base=f"{srv.base_url}/v1")
            self.assertIsNone(c_err)
            self.assertEqual([m["id"] for m in c_mods], ["llama-3.3-70b", "qwen2.5-coder-32b"])

            nv_mods, nv_err = fetch_endpoint_models("nvidia", api_key="nvapi-test", api_base=f"{srv.base_url}/v1")
            self.assertIsNone(nv_err)
            self.assertIn("qwen2.5-coder-32b", [m["id"] for m in nv_mods])

            # Malformed URL must return error string cleanly instead of raising ValueError
            bad_mods, bad_err = fetch_endpoint_models("nvidia", api_key="nvapi-test", api_base="not-a-valid-url")
            self.assertEqual(bad_mods, [])
            self.assertIn("http:// or https://", bad_err or "")

            o_mods, o_err = fetch_endpoint_models("ollama", api_base=srv.base_url)
            self.assertIsNone(o_err)
            self.assertEqual([m["id"] for m in o_mods], ["deepseek-r1:14b"])

            # Persist custom endpoint config without API key, verify FrontierAgent picks it up & switches models
            self.cfg_mgr.set_provider_config(
                provider="custom",
                api_base=f"{srv.base_url}/v1",
                model="qwen2.5-coder-32b",
                set_default=True,
            )
            cfg = self.cfg_mgr.load_config()
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            self.assertEqual(agent.router.active_provider, "custom")
            self.assertEqual(agent.router.active_model, "qwen2.5-coder-32b")

            turn1 = agent.run("Hello custom endpoint")
            self.assertEqual(turn1.final_answer, "Custom model qwen2.5-coder-32b OK")

            agent.router.switch_model("custom", model="llama-3.3-70b")
            turn2 = agent.run("Hello switched model")
            self.assertEqual(turn2.final_answer, "Custom model llama-3.3-70b OK")
        finally:
            srv.close()

    # 10. Memory Compaction
    def test_memory_compaction(self) -> None:
        cfg = self.cfg_mgr.load_config({"provider": "openai", "api_key": "k"})
        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)

        for i in range(15):
            agent.memory.add_message(LLMMessage(role="user", content=f"step {i}"))
            agent.memory.add_message(LLMMessage(role="assistant", content=f"reply {i}"))

        compacted = agent.compact()
        self.assertGreater(compacted, 0)
        self.assertLess(len(agent.memory.messages), 20)

        # Tool-call/tool pairs are never orphaned at compaction boundary, and reactive overflow compacts & retries
        from frontieragent.models.base import BaseModelAdapter, ModelProviderError
        from frontieragent.types import ModelResponse, ToolCallRequest

        agent2 = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
        for i in range(6):
            agent2.memory.add_message(LLMMessage(role="user", content=f"q{i}"))
            agent2.memory.add_message(
                LLMMessage(role="assistant", content="", tool_calls=[ToolCallRequest(id=f"c{i}", name="list_dir", arguments={})])
            )
            agent2.memory.add_message(LLMMessage(role="tool", content="ok", tool_call_id=f"c{i}", tool_name="list_dir"))
            agent2.memory.add_message(LLMMessage(role="assistant", content=f"done {i}"))

        agent2.memory.compact(keep_recent=6)
        # First message after system + summary_msg must NEVER be an orphan 'tool' role
        non_sys = [m for m in agent2.memory.messages if m.role != "system"]
        self.assertEqual(non_sys[0].content.splitlines()[0], "[Compacted Context Summary]")
        self.assertEqual(non_sys[1].role, "user")

        class _OverflowThenOkAdapter(BaseModelAdapter):
            provider_name = "custom"

            def __init__(self) -> None:
                super().__init__(model="m", api_key="k", api_base="http://localhost")
                self.calls = 0

            def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                self.calls += 1
                if self.calls == 1:
                    raise ModelProviderError("HTTP 400: maximum context length exceeded", status_code=400, retryable=False)
                return ModelResponse(content="Compacted and succeeded!")

        agent2.set_model_adapter(_OverflowThenOkAdapter())
        turn_ok = agent2.run("Final summarize")
        self.assertEqual(turn_ok.final_answer, "Compacted and succeeded!")

        # Per-model context limits persist in config.json and feed 80% threshold into LoopCircuit + auto-compact on budget hit
        from frontieragent.config import infer_model_context_limit, parse_context_length

        self.assertEqual(infer_model_context_limit("gemini", "gemini-3-flash"), 1_000_000)
        self.assertEqual(infer_model_context_limit("custom", "glm-5.3-flash"), 1_000_000)
        self.assertEqual(infer_model_context_limit("custom", "mistral-large-4"), 262_144)
        self.assertEqual(parse_context_length("256k"), 256_000)
        self.assertEqual(parse_context_length("1m"), 1_000_000)

        self.cfg_mgr.set_model_context_limit("custom", "glm-5.3-flash", 1_000_000)
        self.cfg_mgr.set_model_context_limit("custom", "mistral-large-4", 262_144)
        self.cfg_mgr.set_model_context_limit("ollama", "qwen2.5-coder:7b", 32_768)

        agent3 = FrontierAgent(
            workspace=self.workspace,
            config=self.cfg_mgr.load_config({"provider": "custom", "model": "glm-5.3-flash", "api_base": "http://localhost:8000/v1"}),
            config_mgr=self.cfg_mgr,
        )
        self.assertEqual(agent3.memory.session.budget.max_context_tokens, 1_000_000)
        self.assertEqual(agent3.loop.circuit.max_tokens, 800_000)

        agent3.router.switch_model("ollama", "qwen2.5-coder:7b", persist=False)
        agent3.sync_context_limit()
        self.assertEqual(agent3.memory.session.budget.max_context_tokens, 32_768)
        self.assertEqual(agent3.loop.circuit.max_tokens, int(32_768 * 0.80))

        # Trigger LoopCircuit 80% token budget on a 32K model -> auto-compacts cleanly without Token budget exceeded interventions
        (self.workspace / "sample.py").write_text("x = 1\n", encoding="utf8")
        for idx in range(5):
            agent3.memory.add_message(LLMMessage(role="user", content=f"prior user {idx} " + ("word " * 120)))
            agent3.memory.add_message(LLMMessage(role="assistant", content=f"prior reply {idx}"))

        class _BudgetTriggerAdapter(BaseModelAdapter):
            provider_name = "ollama"

            def __init__(self) -> None:
                super().__init__(model="qwen2.5-coder:7b", api_key="", api_base="http://localhost:11434")
                self.calls = 0

            def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                self.calls += 1
                if self.calls == 1:
                    return ModelResponse(
                        tool_calls=[
                            ToolCallRequest(id="tc_1", name="read_file", arguments={"path": "sample.py"}),
                            ToolCallRequest(id="tc_2", name="list_dir", arguments={}),
                        ],
                        prompt_tokens=28_000,
                        completion_tokens=200,
                    )
                return ModelResponse(content="Finished cleanly after compaction.", prompt_tokens=1_200, completion_tokens=50)

        statuses: List[str] = []
        agent3.set_model_adapter(_BudgetTriggerAdapter())
        turn_budget = agent3.run("Inspect sample", status_cb=lambda kind, msg: statuses.append(f"{kind}:{msg}"))
        self.assertEqual(turn_budget.final_answer, "Finished cleanly after compaction.")
        self.assertTrue(any("compact:" in s for s in statuses))
        self.assertEqual([i for i in turn_budget.interventions if "Token budget exceeded" in i], [])

    # 11. UI Rendering: Logo, MarkdownPlus Tables/Diagrams/Links, Action Coalescer & Middle Elision
    def test_ui_logo_markdown_plus_and_coalescer(self) -> None:
        logo = render_halfblock_logo()
        self.assertEqual(len(logo), 5)

        header = render_welcome_header(
            theme=MarkdownPlusRenderer().theme,
            version="0.1.0",
            provider="gemini",
            model="gemini-2.5-flash",
            effort="high",
            workspace=self.workspace,
        )
        self.assertIn("FrontierAgent CLI", header)

        md = MarkdownPlusRenderer(max_width=80)
        table_md = (
            "| Key | Long Behavior Description |\n"
            "| :--- | :--- |\n"
            "| `Shift + Tab` | Cycles `safe` -> `auto` -> `plan` -> `yolo` cleanly within width. |\n"
        )
        rendered_table = md.render(table_md)
        self.assertIn("│", rendered_table)
        self.assertIn("┼", rendered_table)

        diagram_md = "```\n┌──────┐\n│ CORE │\n└──────┘\n```"
        self.assertIn("┌──────┐", md.render(diagram_md))

        snake_md = "Run `web_search` inside file_name_v2 and click [Repo](https://github.com/VikasPatel22/FrontierAgent)"
        rendered_snake = md.render(snake_md)
        self.assertIn("file_name_v2", rendered_snake)
        self.assertIn("\033]8;;", rendered_snake)

        actions = [
            AgentActionRecord(1, "get_task_status", "task", "task-3325", "task-3325", True, 1.0),
            AgentActionRecord(2, "read_file", "read", "memory.py", "memory.py", True, 1.0),
            AgentActionRecord(3, "read_file", "read", "agent.py", "agent.py", True, 1.0),
            AgentActionRecord(4, "read_file", "read", "loop.py", "loop.py", True, 1.0),
            AgentActionRecord(5, "read_file", "read", "registry.py", "registry.py", True, 1.0),
            AgentActionRecord(6, "read_file", "read", "cli.py", "cli.py", True, 1.0),
            AgentActionRecord(7, "edit_file", "edit", "c.py (+1 -1)", "c.py", True, 2.0, "", 1, 1),
            AgentActionRecord(8, "web_search", "search", "fastapi", "fastapi", True, 30.0),
            AgentActionRecord(9, "run_command", "command", "pytest", "pytest", False, 50.0),
            AgentActionRecord(10, "edit_file", "edit", "test_frontieragent.py (+2 -0)", "test_frontieragent.py", True, 2.0, "", 2, 0),
            AgentActionRecord(11, "run_command", "command", "python -m unittest discover", "python -m unittest discover", False, 40.0),
        ]
        self.assertEqual(len(coalesce_actions(actions)), 7)

        turn = TurnResult(
            user_prompt="Build stack",
            thought_text="Reviewing test configuration reveals a potential initialization bug cleanly",
            thought_duration_s=194.0,
            actions=actions,
            final_answer="Done",
        )
        from tuiharness import strip_ansi
        collapsed = strip_ansi(render_turn_trace(turn, md.theme, expanded=False))
        self.assertIn("Thought for 3m 14s", collapsed)
        self.assertIn("Checked 1 task (task-3325)", collapsed)
        self.assertIn("Explored 5 files (memory.py, agent.py, loop.py, +2)", collapsed)
        self.assertIn("... 3 more actions (1 edit, 1 search, 1 command: 1 failed) ...", collapsed)
        self.assertIn("Edited 1 file (test_frontieragent.py)", collapsed)
        self.assertIn("Ran (python -m unittest discover) failed (ctrl+o to expand)", collapsed)

        expanded = strip_ansi(render_turn_trace(turn, md.theme, expanded=True))
        self.assertNotIn("more actions", expanded)
        self.assertIn("Reviewing test configuration", expanded)

        clip_att = Attachment(label="clip_abcd1234.png", mime_type="image/png", data_bytes=b"12345")
        hdr = strip_ansi(render_turn_header("Hi", [clip_att], md.theme))
        self.assertIn("▸  📎 1 media attached (clipboard, 1 KB, image/png)  (ctrl+o to expand)", hdr)
        self.assertLess(hdr.index("1 media attached"), hdr.index("> "))

        multi_hdr = strip_ansi(
            render_turn_header(
                "Hi",
                [clip_att, Attachment(label="shot2.png", mime_type="image/png", data_bytes=b"12345")],
                md.theme,
            )
        )
        self.assertIn("▸  📎 2 media attached  (ctrl+o to expand)", multi_hdr)

        # Prompt bar keeps hardware cursor anchored inside `> ` typing area (with attachment row above rule)
        import io
        from contextlib import redirect_stdout
        from frontieragent import EffortLevel
        bar = InteractivePromptBar(workspace=self.workspace, theme=md.theme)
        s_io = io.StringIO()
        with redirect_stdout(s_io):
            total_rows, cur_row = bar._draw_bar(
                buf="hello",
                cursor_pos=2,
                mode=AutonomyMode.AUTO,
                model="gpt-4o",
                effort=EffortLevel.HIGH,
                attachments=[clip_att],
            )
        raw_bar = s_io.getvalue()
        self.assertIn("1 media attached (clipboard, 1 KB, image/png)", strip_ansi(raw_bar))
        self.assertEqual(cur_row, 2)
        self.assertIn(f"\033[{total_rows - 2}A\033[5G", raw_bar)

        # Pending edit diff rendering with green/red background highlights & shimmer elapsed timer
        from frontieragent import AgentCockpit
        cockpit = AgentCockpit(workspace=self.workspace)
        diff_block = cockpit.render_pending_diff_block(
            "app.py",
            "return a - b\n",
            "return a + b\n",
            reason="fix math",
        )
        self.assertIn("Pending edit", diff_block)
        self.assertIn("\033[48;2;61;20;20m", diff_block)
        self.assertIn("\033[48;2;18;56;31m", diff_block)
        self.assertIn("Reason: fix math", diff_block)

        shim_line = cockpit._shimmer_line("Editing files...", offset=4.0, frame_idx=1, elapsed_s=2)
        self.assertIn("2s", shim_line)
        shim_min = strip_ansi(cockpit._shimmer_line("Reasoning...", offset=4.0, frame_idx=1, elapsed_s=158))
        self.assertIn("2m 38s", shim_min)
        shim_hr = strip_ansi(cockpit._shimmer_line("Working...", offset=4.0, frame_idx=1, elapsed_s=3665))
        self.assertIn("1h 1m 5s", shim_hr)

        # Typewriter preserves ANSI sequences & prints full answer cleanly
        tw_io = io.StringIO()
        with redirect_stdout(tw_io):
            cockpit.print_typewriter(md.render("Got it! Use `edit_file` now."))
        self.assertIn("Got it!", tw_io.getvalue())

    # 12. Multimedia Attachments (Image, Audio, Video, PDF, Text) & Wire Encoding
    def test_multimedia_attachments_and_wire_payloads(self) -> None:
        img_p = self.workspace / "shot.png"
        aud_p = self.workspace / "voice.wav"
        vid_p = self.workspace / "clip.mp4"
        pdf_p = self.workspace / "my spec.pdf"
        txt_p = self.workspace / "notes.txt"

        img_p.write_bytes(b"\x89PNG\r\n\x1a\nFAKEIMG")
        aud_p.write_bytes(b"RIFF0000WAVEfmt ")
        vid_p.write_bytes(b"\x00\x00\x00\x18ftypmp42")
        pdf_p.write_bytes(b"%PDF-1.4\n%test")
        txt_p.write_text("Debug trace log line 1", encoding="utf-8")

        atts = [
            Attachment.from_path(str(img_p)),
            Attachment.from_path(str(aud_p)),
            Attachment.from_path(str(vid_p)),
            Attachment.from_path(str(pdf_p)),
            Attachment.from_path(str(txt_p)),
        ]
        self.assertEqual([a.media_kind for a in atts], ["image", "audio", "video", "pdf", "file"])
        summary = format_attachments_summary(atts)
        self.assertIn("1 image(s)", summary)
        self.assertIn("1 audio", summary)
        self.assertIn("1 video", summary)
        self.assertIn("1 PDF", summary)

        # Prompt extraction handles @mentions, quoted filenames with spaces, and bare media paths
        _, extracted = _parse_attachments_from_prompt(
            f'Inspect @clip.mp4 and "{pdf_p}" plus voice.wav',
            self.workspace,
        )
        self.assertEqual({Path(a.path).name for a in extracted}, {"clip.mp4", "my spec.pdf", "voice.wav"})

        # Expanded header renders type tags
        hdr_exp = render_turn_header("Inspect media", atts, MarkdownPlusRenderer().theme, expanded=True)
        self.assertIn("[VIDEO]", hdr_exp)
        self.assertIn("[AUDIO]", hdr_exp)
        self.assertIn("[PDF]", hdr_exp)

        # /attach slash command stages files cleanly
        cfg = self.cfg_mgr.load_config({"provider": "openai", "api_key": "k"})
        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
        from frontieragent import AgentCockpit
        cockpit = AgentCockpit(workspace=self.workspace)
        staged: List[Attachment] = []
        handle_slash_command(f'/attach "{pdf_p}" voice.wav', agent, cockpit, staged_attachments=staged)
        self.assertEqual(len(staged), 2)

        # Verify wire payloads sent over real HTTP for Gemini, Anthropic, OpenAI & Ollama
        captured_payloads: Dict[str, Dict[str, Any]] = {}

        def _capture_wire(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            if ":generateContent" in path:
                captured_payloads["gemini"] = payload
                return 200, {"candidates": [{"content": {"parts": [{"text": "Gem multimedia ok"}]}}]}
            if "/v1/messages" in path:
                captured_payloads["anthropic"] = payload
                return 200, {"content": [{"type": "text", "text": "Ant multimedia ok"}]}
            if "/v1/chat/completions" in path:
                captured_payloads["openai"] = payload
                return 200, {"choices": [{"message": {"content": "OAI multimedia ok"}}]}
            if "/api/chat" in path:
                captured_payloads["ollama"] = payload
                return 200, {"message": {"content": "Oll multimedia ok"}}
            return 404, {}

        srv = _LocalLLMServer(_capture_wire)
        try:
            msg = LLMMessage(role="user", content="Analyze all media", attachments=atts)

            GeminiAdapter(api_key="g", api_base=f"{srv.base_url}/v1beta").chat([msg])
            gem_parts = captured_payloads["gemini"]["contents"][0]["parts"]
            inline_mimes = [p["inlineData"]["mimeType"] for p in gem_parts if "inlineData" in p]
            self.assertEqual(inline_mimes, ["image/png", "audio/wav", "video/mp4", "application/pdf"])

            AnthropicAdapter(api_key="a", api_base=f"{srv.base_url}/v1").chat([msg])
            ant_types = [b["type"] for b in captured_payloads["anthropic"]["messages"][0]["content"]]
            self.assertIn("image", ant_types)
            self.assertIn("document", ant_types)

            OpenAICompatAdapter(provider_name="openai", api_key="o", api_base=f"{srv.base_url}/v1").chat([msg])
            oai_types = [b["type"] for b in captured_payloads["openai"]["messages"][0]["content"]]
            self.assertIn("image_url", oai_types)
            self.assertIn("input_audio", oai_types)

            OllamaAdapter(api_base=srv.base_url).chat([msg])
            self.assertEqual(len(captured_payloads["ollama"]["messages"][0]["images"]), 1)
        finally:
            srv.close()

    # 13. Clean Approval UI Removal & Live Image/Media Paste Handling
    def test_approval_menu_erasure_and_media_paste_extraction(self) -> None:
        import io
        from contextlib import redirect_stdout
        from frontieragent import AgentCockpit
        import frontieragent.ui.cockpit as cockpit_mod
        from frontieragent.ui.prompt_bar import extract_media_attachments

        cockpit = AgentCockpit(workspace=self.workspace)

        # Wrapped long line row calculation accounts for terminal wrapping accurately
        wrapped_rows = cockpit_mod._count_printed_rows("A" * 25 + "\nB", cols=10)
        self.assertEqual(wrapped_rows, 4)  # 3 physical rows for 25 chars at width 10 + 1 row for 'B'

        # Verify command approval omits diff-only hints and erases the menu cleanly upon acceptance
        orig_poll = cockpit_mod.poll_key
        keys = iter(["DOWN", "ENTER"])
        cockpit_mod.poll_key = lambda non_blocking=False: next(keys, "ENTER")
        buf_io = io.StringIO()
        try:
            with redirect_stdout(buf_io):
                choice, _ = cockpit._run_approval_menu(
                    question="Execute this command?",
                    options=["1. Yes", "2. Auto", "3. No"],
                    render_preview_fn=lambda _: "Pending command\n  $ echo hello world",
                    extra_review_fn=None,
                    allow_diff_toggle=False,
                )
        finally:
            cockpit_mod.poll_key = orig_poll

        self.assertEqual(choice, 1)
        rendered = buf_io.getvalue()
        self.assertNotIn("full diff", rendered)
        self.assertNotIn("ctrl+r", rendered)
        # Final ANSI erase sequence clears from top of menu to end of screen (\033[{rows}A\r\033[J)
        self.assertRegex(rendered, r"\033\[\d+A\r\033\[J$")

        # Verify pasted / dragged media paths are extracted cleanly into Attachments
        shot = self.workspace / "ui bug.png"
        shot.write_bytes(b"\x89PNG\r\n\x1a\nIMG")
        prompt_text = f'Explain why "{shot}" fails here'
        cleaned_buf, pasted_atts = extract_media_attachments(prompt_text, self.workspace, strip_media_tokens=True)
        self.assertEqual(cleaned_buf, "Explain why fails here")
        self.assertEqual(len(pasted_atts), 1)
        self.assertEqual(pasted_atts[0].media_kind, "image")

        # Verify SGR Right-Click and Bracketed Paste CSI parsing in prompt_bar
        from frontieragent.ui.prompt_bar import _read_csi_sequence

        def _parse_csi(raw: str) -> str:
            it = iter(raw)
            buf: List[str] = []

            def _has() -> bool:
                if not buf:
                    try:
                        buf.append(next(it))
                    except StopIteration:
                        return False
                return True

            def _get() -> str:
                return buf.pop(0) if _has() else ""

            return _read_csi_sequence(_get, _has)

        self.assertEqual(_parse_csi("<2;15;4M"), "RIGHT_CLICK")
        self.assertEqual(_parse_csi("<2;15;4m"), "MOUSE_EVENT")
        self.assertEqual(_parse_csi("<0;15;4M"), "MOUSE_EVENT")
        self.assertEqual(_parse_csi("200~clip path\x1b[201~"), "PASTE:clip path")

        # Verify /paste slash command handles clipboard capture cleanly without error
        import frontieragent.cli as cli_mod
        orig_clip = cli_mod.capture_clipboard_attachment
        cli_mod.capture_clipboard_attachment = lambda ws: ([Attachment.from_path(str(shot))], None)
        staged_paste: List[Attachment] = []
        try:
            cfg = self.cfg_mgr.load_config({"provider": "openai", "api_key": "k"})
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            paste_io = io.StringIO()
            with redirect_stdout(paste_io):
                cont, inj = handle_slash_command("/paste", agent, cockpit, staged_attachments=staged_paste)
            self.assertTrue(cont)
            self.assertIsNone(inj)
            self.assertEqual(len(staged_paste), 1)
            self.assertEqual(paste_io.getvalue(), "")
        finally:
            cli_mod.capture_clipboard_attachment = orig_clip

    # 14. Tip Shuffling, /resume Past Sessions, /rewind Last-5-Prompts & New Slash Commands
    def test_tips_shuffle_resume_rewind_and_new_commands(self) -> None:
        import io
        from contextlib import redirect_stdout
        from tuiharness import strip_ansi
        from frontieragent import AgentCockpit

        cockpit = AgentCockpit(workspace=self.workspace)

        # Tips shuffle per turn and never immediately repeat the preceding starting tip
        first_tips = [cockpit._shuffled_tips_for_turn()[0] for _ in range(8)]
        for a, b in zip(first_tips, first_tips[1:]):
            self.assertNotEqual(a, b)
        self.assertGreater(len(set(first_tips)), 1)

        # Real 6-turn HTTP session with file edits in Turn 2 & Turn 4 to verify /rewind (last 5 prompts + +/- lines) & /resume
        srv = self._make_oai_server([
            # Turn 1: simple reply
            {"choices": [{"message": {"content": "Turn 1 done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            # Turn 2: edit app.py (+2 -1)
            {"choices": [{"message": {"content": "", "tool_calls": [{"id": "t2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "app.py", "target": "return a - b", "replacement": "res = a + b\nreturn res"})}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}},
            {"choices": [{"message": {"content": "Fixed app.py"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 15, "completion_tokens": 5}},
            # Turn 3: write created_by_t3.py
            {"choices": [{"message": {"content": "", "tool_calls": [{"id": "t3", "type": "function", "function": {"name": "write_file", "arguments": json.dumps({"path": "created_by_t3.py", "content": "x = 1\ny = 2\n"})}}]}, "finish_reason": "tool_calls"}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}},
            {"choices": [{"message": {"content": "Created file"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 15, "completion_tokens": 5}},
            # Turns 4, 5, 6
            {"choices": [{"message": {"content": "Turn 4 done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            {"choices": [{"message": {"content": "Turn 5 done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            {"choices": [{"message": {"content": "Turn 6 done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}},
            # /btw ephemeral reply
            {"choices": [{"message": {"content": "Side answer ok"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 8, "completion_tokens": 4}},
        ])
        try:
            cfg = self.cfg_mgr.load_config({
                "provider": "openai",
                "model": "gpt-4o",
                "api_key": "k",
                "api_base": f"{srv.base_url}/v1",
                "mode": "auto",
            })
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            agent.run("Prompt 1 inspect")
            agent.run("Prompt 2 fix add")
            agent.run("Prompt 3 add extra module")
            agent.run("Prompt 4 explain")
            agent.run("Prompt 5 summarize")
            agent.run("Prompt 6 final")

            self.assertEqual(len(agent.memory.rewind_points), 6)
            self.assertIn("res = a + b", (self.workspace / "app.py").read_text(encoding="utf-8"))
            self.assertTrue((self.workspace / "created_by_t3.py").exists())

            # Interactive /rewind menu shows ONLY last 5 prompts (#2..#6) + +/- line diff counts beside edited prompts
            import sys
            import frontieragent.ui.cockpit as cockpit_mod
            orig_poll = cockpit_mod.poll_key
            orig_isatty = sys.stdin.isatty
            # Cursor starts at last option (#6); UP x4 moves to index 0 (#2 "Prompt 2 fix add"), then ENTER
            rew_keys = iter(["UP", "UP", "UP", "UP", "ENTER"])
            cockpit_mod.poll_key = lambda non_blocking=False: next(rew_keys, "ENTER")
            sys.stdin.isatty = lambda: True  # type: ignore
            rew_io = io.StringIO()
            try:
                with redirect_stdout(rew_io):
                    handle_slash_command("/rewind", agent, cockpit)
            finally:
                cockpit_mod.poll_key = orig_poll
                sys.stdin.isatty = orig_isatty

            menu_out = strip_ansi(rew_io.getvalue())
            self.assertNotIn("Prompt 1 inspect", menu_out)  # only last 5 prompts shown
            self.assertIn("Prompt 2 fix add", menu_out)
            self.assertIn("Prompt 6 final", menu_out)
            self.assertIn("+2", menu_out)
            self.assertIn("-1", menu_out)

            # Both chat history (turns 2..6 undone -> 1 turn left) AND file edits (app.py reverted, created_by_t3.py deleted) rewound!
            self.assertEqual(len(agent.memory.completed_turns), 1)
            self.assertEqual(agent.memory.completed_turns[0].user_prompt, "Prompt 1 inspect")
            self.assertIn("return a - b", (self.workspace / "app.py").read_text(encoding="utf-8"))
            self.assertFalse((self.workspace / "created_by_t3.py").exists())

            # /run-command executes directly inside workspace
            cmd_io = io.StringIO()
            with redirect_stdout(cmd_io):
                handle_slash_command('/run-command python -c "print(12345)"', agent, cockpit)
            self.assertIn("12345", strip_ansi(cmd_io.getvalue()))

            # /btw works cleanly without adding to completed_turns
            btw_io = io.StringIO()
            with redirect_stdout(btw_io):
                handle_slash_command("/btw quick check", agent, cockpit)
            self.assertIn("Side answer ok", strip_ansi(btw_io.getvalue()))
            self.assertEqual(len(agent.memory.completed_turns), 1)

            # /mode, /context, /cost, /history, /export, /status, /doctor
            misc_io = io.StringIO()
            with redirect_stdout(misc_io):
                handle_slash_command("/mode plan", agent, cockpit)
                self.assertEqual(agent.config.mode, AutonomyMode.PLAN)
                handle_slash_command("/context", agent, cockpit)
                handle_slash_command("/cost", agent, cockpit)
                handle_slash_command("/history", agent, cockpit)
                handle_slash_command("/export out_session.md", agent, cockpit)
                handle_slash_command("/status", agent, cockpit)
                handle_slash_command("/doctor", agent, cockpit)
            misc_txt = strip_ansi(misc_io.getvalue())
            self.assertIn("Context Window Breakdown", misc_txt)
            self.assertIn("Session Token & Cost Breakdown", misc_txt)
            self.assertIn("Prompt & Edit History", misc_txt)
            self.assertIn("Active Session Status", misc_txt)
            self.assertIn("FrontierAgent System Health", misc_txt)
            self.assertTrue((self.workspace / "out_session.md").exists())

            # /resume lists saved sessions and restores into a brand-new agent instance
            saved_id = agent.memory.session_id
            fresh_agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            self.assertEqual(len(fresh_agent.memory.completed_turns), 0)
            sessions = fresh_agent.list_saved_sessions()
            self.assertTrue(any(s["session_id"] == saved_id for s in sessions))

            res_io = io.StringIO()
            with redirect_stdout(res_io):
                handle_slash_command(f"/resume {saved_id[:6]}", fresh_agent, cockpit)
            self.assertEqual(fresh_agent.memory.session_id, saved_id)
            self.assertEqual(len(fresh_agent.memory.completed_turns), 1)
            self.assertIn("Resumed session", strip_ansi(res_io.getvalue()))

            # Interactive /resume menu lets user pick among listed sessions cleanly
            fresh_agent2 = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            orig_poll2 = cockpit_mod.poll_key
            orig_isatty2 = sys.stdin.isatty
            cockpit_mod.poll_key = lambda non_blocking=False: "ENTER"
            sys.stdin.isatty = lambda: True  # type: ignore
            res_menu_io = io.StringIO()
            try:
                with redirect_stdout(res_menu_io):
                    handle_slash_command("/resume", fresh_agent2, cockpit)
            finally:
                cockpit_mod.poll_key = orig_poll2
                sys.stdin.isatty = orig_isatty2
            self.assertIn("Resume Past Session", strip_ansi(res_menu_io.getvalue()))
            self.assertEqual(len(fresh_agent2.memory.completed_turns), 1)
        finally:
            srv.close()

    # 15. Custom Endpoint Isolation (No Silent Nvidia Failover) & CSS-Responsive Resize Layout
    def test_custom_endpoint_error_isolation_and_responsive_tui(self) -> None:
        import io
        import os
        import shutil
        from contextlib import redirect_stdout
        from tuiharness import strip_ansi
        from frontieragent import EffortLevel
        from frontieragent.ui.prompt_bar import InteractivePromptBar
        from frontieragent.ui.markdown_plus import clear_reflowed_block, vis_len

        # Save both an nvidia key and a broken custom endpoint URL
        self.cfg_mgr.set_provider_config("nvidia", api_key="nvapi-fake", set_default=False)

        def _custom_404(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            return 404, {"error": {"message": "custom model not found on gateway"}}

        srv = _LocalLLMServer(_custom_404)
        try:
            cfg = self.cfg_mgr.load_config({
                "provider": "custom",
                "model": "nvidia/nemotron-3.5-super-vl-120b-a12b",
                "api_base": f"{srv.base_url}/v1",
                "api_key": "sk-master-test",
            })
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            with self.assertRaises(ModelProviderError) as ctx:
                agent.run("hi")
            # Must surface the exact error from the custom endpoint, NOT fall over to integrate.api.nvidia.com
            self.assertEqual(ctx.exception.status_code, 404)
            self.assertIn("127.0.0.1", str(ctx.exception))
            self.assertNotIn("integrate.api.nvidia.com", str(ctx.exception))
        finally:
            srv.close()

        # Verify OpenAICompatAdapter parses list content blocks & reasoning cleanly
        def _list_content_srv(path: str, payload: Dict[str, Any]) -> tuple[int, Dict[str, Any]]:
            return 200, {
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "reasoning": "checked gateway",
                        "content": [{"type": "text", "text": "Gateway JSON ok"}],
                    },
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 5, "completion_tokens": 3},
            }

        srv_ok = _LocalLLMServer(_list_content_srv)
        try:
            oai = OpenAICompatAdapter(
                provider_name="custom",
                model="nvidia/nemotron-3.5-super-vl-120b-a12b",
                api_key="k",
                api_base=f"{srv_ok.base_url}/v1",
            )
            resp = oai.chat([LLMMessage(role="user", content="hi")])
            self.assertEqual(resp.content, "Gateway JSON ok")
            self.assertEqual(resp.thought, "checked gateway")
        finally:
            srv_ok.close()

        # Verify CSS-responsive breakpoints on narrow (38 cols) and wide (140 cols) terminals
        orig_term_sz = shutil.get_terminal_size
        md = MarkdownPlusRenderer()
        bar = InteractivePromptBar(workspace=self.workspace, theme=md.theme)
        try:
            shutil.get_terminal_size = lambda fallback=(100, 30): os.terminal_size((38, 24))  # type: ignore
            narrow_hdr = strip_ansi(
                render_welcome_header(md.theme, "0.1.0", "custom", "nvidia/nemotron-3.5-super-vl", "high", self.workspace)
            )
            for ln in narrow_hdr.splitlines():
                self.assertLessEqual(len(ln), 38)

            s_narrow = io.StringIO()
            with redirect_stdout(s_narrow):
                bar._draw_bar("test", 4, AutonomyMode.AUTO, "nvidia/nemotron-3.5-super-vl", EffortLevel.HIGH, [])
            for drawn_ln in bar._last_lines:
                self.assertLessEqual(vis_len(drawn_ln), 38)

            # Atomic synchronized redraw overwrites in place without blanking frame
            from frontieragent.ui.markdown_plus import write_frame_atomic
            atomic_io = io.StringIO()
            with redirect_stdout(atomic_io):
                write_frame_atomic(
                    prev_lines=["───", "> a", "───"],
                    prev_cursor_idx=1,
                    prev_cursor_pos=3,
                    new_lines=["───", "> ab", "───"],
                    new_cursor_idx=1,
                    new_cursor_col=5,
                    cols=80,
                )
            atomic_seq = atomic_io.getvalue()
            self.assertTrue(atomic_seq.startswith("\033[?2026h\033[?25l"))
            self.assertTrue(atomic_seq.endswith("\033[?25h\033[?2026l"))
            self.assertIn("\033[2K> ab\n", atomic_seq)

            # Narrowed reflow clear calculates wrapped rows accurately (e.g. 76-char line reflowed at 38 cols = 2 rows)
            reflow_io = io.StringIO()
            with redirect_stdout(reflow_io):
                clear_reflowed_block(["─" * 76, "> hello", "─" * 76], cursor_line_idx=1, cursor_pos_in_line=7, current_cols=38)
            self.assertIn("\033[2A\r\033[J", reflow_io.getvalue())

            shutil.get_terminal_size = lambda fallback=(100, 30): os.terminal_size((140, 40))  # type: ignore
            s_wide = io.StringIO()
            with redirect_stdout(s_wide):
                bar._draw_bar("test", 4, AutonomyMode.AUTO, "models/gemini-3.5-flash-lite", EffortLevel.HIGH, [])
            self.assertTrue(any("─" * 138 in strip_ansi(ln) for ln in bar._last_lines))
        finally:
            shutil.get_terminal_size = orig_term_sz

    # 16. Double-ESC to Exit & Zero-Traceback Clean Error / Ctrl+C Handling
    def test_double_esc_exit_and_clean_error_handling(self) -> None:
        import io
        import sys
        from contextlib import redirect_stdout
        from tuiharness import strip_ansi
        import frontieragent.cli as cli_mod
        import frontieragent.ui.prompt_bar as pb_mod
        from frontieragent import EffortLevel

        # Double-ESC on empty prompt shows "Press esc again to exit" on 1st ESC, returns "/exit" on 2nd ESC
        bar = pb_mod.InteractivePromptBar(workspace=self.workspace, theme=MarkdownPlusRenderer().theme)
        orig_poll = pb_mod.poll_key
        orig_isatty_in = sys.stdin.isatty
        orig_isatty_out = sys.stdout.isatty
        seq = iter(["ESC", "ESC"])
        pb_mod.poll_key = lambda non_blocking=False: next(seq, None)
        sys.stdin.isatty = lambda: True  # type: ignore
        sys.stdout.isatty = lambda: True  # type: ignore
        esc_io = io.StringIO()
        try:
            with redirect_stdout(esc_io):
                out_cmd, out_atts = bar.read_prompt(
                    mode=AutonomyMode.AUTO,
                    model="gpt-4o",
                    effort=EffortLevel.HIGH,
                    on_cycle_mode=lambda: AutonomyMode.AUTO,
                    on_dismiss_tip=lambda: None,
                )
            self.assertEqual(out_cmd, "/exit")
            self.assertEqual(out_atts, [])
            self.assertIn("Press esc again to exit", strip_ansi(esc_io.getvalue()))
        finally:
            pb_mod.poll_key = orig_poll
            sys.stdin.isatty = orig_isatty_in
            sys.stdout.isatty = orig_isatty_out

        # Top-level cli.main catches KeyboardInterrupt & arbitrary UI exceptions cleanly without Traceback spam
        orig_interactive = cli_mod.cmd_interactive
        try:
            def _raise_kbi(_args):
                raise KeyboardInterrupt()

            cli_mod.cmd_interactive = _raise_kbi  # type: ignore
            kbi_io = io.StringIO()
            with redirect_stdout(kbi_io):
                rc_kbi = cli_mod.main(["-w", str(self.workspace)])
            self.assertEqual(rc_kbi, 130)
            self.assertNotIn("Traceback", kbi_io.getvalue())
            self.assertIn("Cancelled cleanly", strip_ansi(kbi_io.getvalue()))

            def _raise_ui_err(_args):
                raise RuntimeError("tuiharness selector failed gracefully")

            cli_mod.cmd_interactive = _raise_ui_err  # type: ignore
            err_io = io.StringIO()
            with redirect_stdout(err_io):
                rc_err = cli_mod.main(["-w", str(self.workspace)])
            self.assertEqual(rc_err, 1)
            self.assertNotIn("Traceback", err_io.getvalue())
            self.assertIn("RuntimeError: tuiharness selector failed gracefully", strip_ansi(err_io.getvalue()))
        finally:
            cli_mod.cmd_interactive = orig_interactive

    # 17. Interactive Menu Hiding (Alt-Screen, Trust Gate, Scrolling Selector, Model/Provider Wizards)
    def test_interactive_menus_hide_after_selection(self) -> None:
        import io
        import os
        import sys
        from contextlib import redirect_stdout
        from tuiharness import strip_ansi
        from frontieragent import cli as cli_mod
        from frontieragent.ui import cockpit as cockpit_mod

        cockpit = cockpit_mod.AgentCockpit(self.workspace)
        orig_in_tty = sys.stdin.isatty
        orig_out_tty = sys.stdout.isatty
        orig_poll = cockpit_mod.poll_key
        orig_erase = cockpit_mod._erase_printed_rows
        orig_ts = cockpit_mod.shutil.get_terminal_size
        orig_fetch = cli_mod.fetch_endpoint_models

        try:
            sys.stdin.isatty = lambda: True  # type: ignore
            sys.stdout.isatty = lambda: True  # type: ignore

            class _TTYStringIO(io.StringIO):
                def isatty(self) -> bool:
                    return True

            # A. Alt-screen nesting safety
            alt_io = _TTYStringIO()
            with redirect_stdout(alt_io):
                with cockpit.alt_screen():
                    self.assertEqual(cockpit._alt_screen_depth, 1)
                    with cockpit.alt_screen():
                        self.assertEqual(cockpit._alt_screen_depth, 2)
                        print("inside wizard")
                    self.assertEqual(cockpit._alt_screen_depth, 1)
                    # Nested exit must NOT close main alt-screen yet
                    self.assertNotIn("\033[?1049l", alt_io.getvalue())
                self.assertEqual(cockpit._alt_screen_depth, 0)
            alt_out = alt_io.getvalue()
            self.assertEqual(alt_out.count("\033[?1049h\033[2J\033[H"), 1)
            self.assertEqual(alt_out.count("\033[?1049l"), 1)

            # B. Trust gate erases full intro + options after selection
            erased_counts: List[int] = []
            cockpit_mod._erase_printed_rows = lambda n: erased_counts.append(n)  # type: ignore
            seq = iter(["DOWN", "ENTER"])
            cockpit_mod.poll_key = lambda non_blocking=False: next(seq, "ESC")
            with redirect_stdout(_TTYStringIO()):
                trusted = cockpit.show_trust_gate()
            self.assertFalse(trusted)
            self.assertTrue(any(c >= 8 for c in erased_counts), f"Expected full trust gate erase >=8 rows, got {erased_counts}")

            # C. Scrolling select_menu on >20 options & clean erase on ENTER / ESC
            erased_counts.clear()
            cockpit_mod.shutil.get_terminal_size = lambda fallback=(100, 30): os.terminal_size((100, 15))  # type: ignore
            many_opts = [f"option-{i}" for i in range(30)]
            keys = iter(["DOWN"] * 7 + ["ENTER"])
            cockpit_mod.poll_key = lambda non_blocking=False: next(keys, None)
            sel_io = _TTYStringIO()
            with redirect_stdout(sel_io):
                picked_idx = cockpit.select_menu("Choose item", many_opts)
            self.assertEqual(picked_idx, 7)
            plain_sel = strip_ansi(sel_io.getvalue())
            self.assertIn("more below", plain_sel)
            self.assertIn("more above", plain_sel)
            self.assertGreaterEqual(len(erased_counts), 8)

            erased_counts.clear()
            esc_keys = iter(["ESC"])
            cockpit_mod.poll_key = lambda non_blocking=False: next(esc_keys, None)
            with redirect_stdout(_TTYStringIO()):
                cancelled = cockpit.select_menu("Cancel test", ["one", "two"])
            self.assertIsNone(cancelled)
            self.assertGreaterEqual(len(erased_counts), 1)

            # D. _fetch_and_pick_model runs table + filter + selector strictly inside alt_screen
            models_20 = [{"id": f"nvidia/model-{i}", "info": "nvidia"} for i in range(20)]
            cli_mod.fetch_endpoint_models = lambda **kw: (models_20, "")  # type: ignore
            orig_input = cockpit.tui.input
            orig_select = cockpit.select_menu
            try:
                cockpit.tui.input = lambda *a, **kw: "model-12"  # type: ignore
                cockpit.select_menu = lambda title, opts, default_index=0, **kw: 0  # type: ignore
                pick_io = _TTYStringIO()
                with redirect_stdout(pick_io):
                    chosen = cli_mod._fetch_and_pick_model(
                        cfg_mgr=self.cfg_mgr,
                        cockpit=cockpit,
                        provider="custom",
                        api_key="k",
                        api_base="https://example.invalid/v1",
                    )
                self.assertEqual(chosen, "nvidia/model-12")
                pick_raw = pick_io.getvalue()
                start_alt = pick_raw.find("\033[?1049h")
                end_alt = pick_raw.find("\033[?1049l")
                self.assertGreaterEqual(start_alt, 0)
                self.assertGreater(end_alt, start_alt)
                # Ensure table & querying output sit strictly inside alt-screen buffer
                self.assertGreater(pick_raw.find("Available Models"), start_alt)
                self.assertLess(pick_raw.find("Available Models"), end_alt)
            finally:
                cockpit.tui.input = orig_input
                cockpit.select_menu = orig_select

            # E. Ensure no lingering tui.select calls remain anywhere in frontieragent/
            pkg_root = Path(cli_mod.__file__).resolve().parent
            for py_path in pkg_root.rglob("*.py"):
                text = py_path.read_text(encoding="utf-8")
                self.assertNotIn(".tui.select(", text, f"Found unmigrated .tui.select( in {py_path}")
        finally:
            sys.stdin.isatty = orig_in_tty
            sys.stdout.isatty = orig_out_tty
            cockpit_mod.poll_key = orig_poll
            cockpit_mod._erase_printed_rows = orig_erase
            cockpit_mod.shutil.get_terminal_size = orig_ts
            cli_mod.fetch_endpoint_models = orig_fetch

    # 18. ~/.frontier/skills Discovery, Prompt Matching & AI Skill Tool Use
    def test_frontier_skills_discovery_matching_and_tool_execution(self) -> None:
        import json
        import tempfile
        from frontieragent import FrontierAgent
        from frontieragent.config import ConfigManager, get_frontier_skills_dir
        from frontieragent.models.base import BaseModelAdapter
        from frontieragent.types import AutonomyMode, ModelResponse, ToolCallRequest
        from frontieragent.ui.coalescer import coalesce_actions
        from frontieragent.ui.markdown_plus import MarkdownPlusRenderer
        from tuiharness import strip_ansi

        # A. Verify global ~/.frontier/skills exists and received copied D:\agent-skills folders
        real_skills_dir = Path.home() / ".frontier" / "skills"
        self.assertTrue(real_skills_dir.exists())
        expected = [
            "chaos-breaker",
            "frontend-design",
            "frontier-harness",
            "grounding-verifier",
            "loop-governor",
            "search-harness",
            "tui-harness",
        ]
        for s_name in expected:
            self.assertTrue((real_skills_dir / s_name / "SKILL.md").exists(), f"Missing copied skill: {s_name}")

        # B. Isolated FrontierAgent discovers nested skills, scripts, and newly added skills automatically
        with tempfile.TemporaryDirectory() as tmp_home:
            cfg_mgr = ConfigManager(home_dir=Path(tmp_home))
            self.assertEqual(cfg_mgr.skills_dir, (Path(tmp_home) / "skills").resolve())
            self.assertEqual(get_frontier_skills_dir(Path(tmp_home)), cfg_mgr.skills_dir)

            # Create a nested skill under tmp_home/skills/web/ui-architect/
            sk_dir = cfg_mgr.skills_dir / "web" / "ui-architect"
            (sk_dir / "scripts").mkdir(parents=True, exist_ok=True)
            (sk_dir / "examples").mkdir(parents=True, exist_ok=True)
            (sk_dir / "SKILL.md").write_text(
                "---\nname: ui-architect\ndescription: Responsive CSS dashboard layout, landing page design, and typography audit.\n---\n\nAlways enforce WCAG contrast and fluid grids.\n",
                encoding="utf-8",
            )
            (sk_dir / "examples" / "grid.css").write_text(".grid { display: grid; }", encoding="utf-8")
            (sk_dir / "scripts" / "check_ui.py").write_text("import sys\nprint('UI_OK:' + ' '.join(sys.argv[1:]))\n", encoding="utf-8")

            agent = FrontierAgent(
                workspace=self.workspace,
                config=self.cfg_mgr.load_config({"mode": "auto"}),
                config_mgr=cfg_mgr,
            )
            discovered_names = {s.name for s in agent.skills.list_skills()}
            self.assertIn("ui-architect", discovered_names)
            self.assertIn("examples/grid.css", agent.skills.skill_resources["ui-architect"])

            # C. Prompt matching & schema exposure
            matches = agent.skills.match_skills_for_prompt("Please design a responsive landing page layout for this dashboard")
            self.assertTrue(matches and matches[0][0].name == "ui-architect")
            self.assertEqual(agent.skills.match_skills_for_prompt("2 + 2"), [])

            plan_tool_names = {s["function"]["name"] for s in agent.tools.get_schemas(mode=AutonomyMode.PLAN)}
            self.assertIn("list_skills", plan_tool_names)
            self.assertIn("use_skill", plan_tool_names)
            self.assertNotIn("run_skill_script", plan_tool_names)

            auto_tool_names = {s["function"]["name"] for s in agent.tools.get_schemas(mode=AutonomyMode.AUTO)}
            self.assertIn("run_skill_script", auto_tool_names)

            # D. Direct AI tool execution: list_skills, use_skill (with resource + traversal block), and run_skill_script
            ok_ls, out_ls, _, rec_ls = agent.tools.execute("list_skills", {"query": "landing"}, AutonomyMode.PLAN, step_index=1)
            self.assertTrue(ok_ls)
            self.assertIn("ui-architect", out_ls)
            self.assertEqual(rec_ls.category, "skill")

            ok_use, out_use, _, rec_use = agent.tools.execute("use_skill", {"name": "ui-architect"}, AutonomyMode.PLAN, step_index=2)
            self.assertTrue(ok_use)
            self.assertIn("WCAG contrast", out_use)

            ok_res, out_res, _, _ = agent.tools.execute("use_skill", {"name": "ui-architect", "resource": "examples/grid.css"}, AutonomyMode.PLAN, step_index=3)
            self.assertTrue(ok_res)
            self.assertIn("display: grid", out_res)

            ok_trav, out_trav, _, _ = agent.tools.execute("use_skill", {"name": "ui-architect", "resource": "../../config.json"}, AutonomyMode.PLAN, step_index=4)
            self.assertTrue(ok_trav)
            self.assertIn("Blocked resource traversal", out_trav)

            groups = coalesce_actions([rec_use])
            rendered_grp = strip_ansi("\n".join(groups[0].render_summary(MarkdownPlusRenderer().theme)))
            self.assertIn("Loaded", rendered_grp)
            self.assertIn("ui-architect", rendered_grp)

            ok_blk, _, err_blk, _ = agent.tools.execute("run_skill_script", {"skill_name": "ui-architect", "script_name": "check_ui.py"}, AutonomyMode.PLAN, step_index=5)
            self.assertFalse(ok_blk)
            self.assertIn("PLAN mode", err_blk or "")

            ok_scr, out_scr, err_scr, rec_scr = agent.tools.execute(
                "run_skill_script",
                {"skill_name": "ui-architect", "script_name": "check_ui.py", "args": "--strict"},
                AutonomyMode.YOLO,
                step_index=6,
            )
            self.assertTrue(ok_scr, f"Skill script failed: {err_scr}")
            self.assertIn("UI_OK:--strict", out_scr)
            self.assertEqual(rec_scr.target, "ui-architect/check_ui.py")

            # E. Drop a brand-new skill AFTER agent init; turn run auto-discovers it & sends transient skill guidance
            late_dir = cfg_mgr.skills_dir / "chaos-audit"
            late_dir.mkdir(parents=True, exist_ok=True)
            (late_dir / "SKILL.md").write_text(
                "---\nname: chaos-audit\ndescription: Mutational chaos fuzzing stress test for endpoints.\n---\n\nAlways fuzz null bytes and extreme concurrency.\n",
                encoding="utf-8",
            )

            seen_system_prompts: List[str] = []

            class _SkillTestAdapter(BaseModelAdapter):
                provider_name = "custom"

                def __init__(self) -> None:
                    super().__init__(model="mock-skill", api_key="k", api_base="http://localhost")
                    self.step = 0

                def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                    self.step += 1
                    seen_system_prompts.append(messages[0].content)
                    if self.step == 1:
                        return ModelResponse(
                            content="",
                            tool_calls=[ToolCallRequest(id="call_sk", name="use_skill", arguments={"name": "chaos-audit"})],
                        )
                    tool_msgs = [m.content for m in messages if m.role == "tool"]
                    return ModelResponse(content=f"Loaded skill instructions ok ({len(tool_msgs)} tool call).")

            agent.set_model_adapter(_SkillTestAdapter())
            turn = agent.run("Run chaos fuzzing stress test on our API endpoints")
            self.assertIn("Loaded skill instructions ok", turn.final_answer)
            self.assertIn("Always fuzz null bytes", seen_system_prompts[0])
            # Saved history system message stays clean (transient auto-match context is not permanently baked in)
            self.assertNotIn("Auto-Matched Skills for This Request", agent.memory.messages[0].content)
            # Late-added skill was discovered live in system catalog
            self.assertIn("chaos-audit", agent.memory.messages[0].content)

    # 19. Live Retry Countdown & Compact Pasted-Text Placeholder Chips
    def test_retry_countdown_and_compact_pasted_text_chips(self) -> None:
        import io
        import sys
        import threading
        import time
        from contextlib import redirect_stdout
        from frontieragent.models.base import BaseModelAdapter, ModelProviderError
        from frontieragent.models.router import CognitiveModelRouter
        from frontieragent.types import AutonomyMode, EffortLevel, LLMMessage, ModelResponse
        from frontieragent.ui import prompt_bar as pb_mod
        from frontieragent.ui.markdown_plus import MarkdownPlusRenderer
        from tuiharness import strip_ansi

        # A. Router retries retryable 503/429 errors with countdown status_cb & instant ESC cancel
        router = CognitiveModelRouter(config=self.cfg_mgr.load_config({"provider": "custom", "model": "m"}), config_mgr=self.cfg_mgr)

        class _FlakyAdapter(BaseModelAdapter):
            provider_name = "custom"

            def __init__(self) -> None:
                super().__init__(model="m", api_key="k", api_base="http://localhost")
                self.calls = 0

            def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                self.calls += 1
                if self.calls <= 2:
                    raise ModelProviderError("HTTP 503: overloaded", status_code=503, retryable=True)
                return ModelResponse(content="Recovered cleanly!")

        router.set_custom_adapter(_FlakyAdapter())
        statuses: List[tuple[str, str]] = []
        resp = router.chat(
            [LLMMessage(role="user", content="hello")],
            max_retries=9,
            status_cb=lambda st, msg: statuses.append((st, msg)),
            retry_delays=[0.05, 0.05, 0.05],
        )
        self.assertEqual(resp.content, "Recovered cleanly!")
        self.assertEqual(statuses[0][0], "retry")
        self.assertIn("Model unavailable (attempt 1/9), retrying in", statuses[0][1])
        self.assertIn("Model unavailable (attempt 2/9), retrying in", statuses[1][1])

        # Verify cancel_event aborts a long retry countdown immediately
        class _AlwaysBusyAdapter(BaseModelAdapter):
            provider_name = "custom"

            def __init__(self) -> None:
                super().__init__(model="m", api_key="k", api_base="http://localhost")

            def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                raise ModelProviderError("HTTP 429", status_code=429, retryable=True)

        router.set_custom_adapter(_AlwaysBusyAdapter())
        cancel_ev = threading.Event()
        threading.Timer(0.15, cancel_ev.set).start()
        t0 = time.perf_counter()
        with self.assertRaises(ModelProviderError):
            router.chat(
                [LLMMessage(role="user", content="hello")],
                max_retries=5,
                cancel_event=cancel_ev,
                retry_delays=[10.0, 10.0],
            )
        self.assertLess(time.perf_counter() - t0, 1.5)

        # B. Pasted multi-line text collapses into [Pasted text #1 +40 lines] & expands cleanly on ENTER
        bar = pb_mod.InteractivePromptBar(workspace=self.workspace, theme=MarkdownPlusRenderer().theme)
        orig_poll = pb_mod.poll_key
        orig_in_tty = sys.stdin.isatty
        orig_out_tty = sys.stdout.isatty
        try:
            class _TTYOut(io.StringIO):
                def isatty(self) -> bool:
                    return True

            sys.stdin.isatty = lambda: True  # type: ignore
            sys.stdout.isatty = lambda: True  # type: ignore

            pasted_41_lines = "\n".join(f"line-{i}" for i in range(1, 42))
            seq = iter(["t", "e", "l", "l", "PASTE:" + pasted_41_lines, "ENTER"])
            pb_mod.poll_key = lambda non_blocking=False: next(seq, None)
            draw_io = _TTYOut()
            with redirect_stdout(draw_io):
                cmd, atts = bar.read_prompt(
                    mode=AutonomyMode.AUTO,
                    model="gpt-4o",
                    effort=EffortLevel.HIGH,
                    on_cycle_mode=lambda: AutonomyMode.AUTO,
                )
            self.assertEqual(atts, [])
            self.assertEqual(bar.last_display_prompt, "tell [Pasted text #1 +40 lines]")
            self.assertIn("tell [Pasted text #1 +40 lines]", strip_ansi(draw_io.getvalue()))
            self.assertIn("line-1\nline-2", cmd)
            self.assertIn("line-41", cmd)

            # Single Backspace right after chip removes the entire [Pasted text #1 +2 lines] token atomically
            seq2 = iter(["PASTE:a\nb\nc", "BACKSPACE", "o", "k", "ENTER"])
            pb_mod.poll_key = lambda non_blocking=False: next(seq2, None)
            with redirect_stdout(_TTYOut()):
                cmd2, _ = bar.read_prompt(
                    mode=AutonomyMode.AUTO,
                    model="gpt-4o",
                    effort=EffortLevel.HIGH,
                    on_cycle_mode=lambda: AutonomyMode.AUTO,
                )
            self.assertEqual(cmd2, "ok")
        finally:
            pb_mod.poll_key = orig_poll
            sys.stdin.isatty = orig_in_tty
            sys.stdout.isatty = orig_out_tty

    # 30. v0.2.0: Green/Red Diffs, Max Steps 60, SSE Phase Stream & Harness Verbs
    def test_v020_diff_colors_max_steps_and_sse_streaming_phases(self) -> None:
        from frontieragent import AgentCockpit
        from frontieragent.types import AgentConfig
        from tuiharness import strip_ansi

        # A. Default max_steps = 60 and /steps slash configuration
        self.assertEqual(AgentConfig().max_steps, 60)
        cfg = self.cfg_mgr.load_config(overrides={"provider": "openai"})
        self.assertEqual(cfg.max_steps, 60)

        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
        self.assertEqual(agent.config.max_steps, 60)
        cockpit = AgentCockpit(workspace=self.workspace)
        cont_cmd, _ = handle_slash_command("/steps 48", agent, cockpit)
        self.assertTrue(cont_cmd)
        self.assertEqual(agent.config.max_steps, 48)
        self.assertEqual(self.cfg_mgr.load_config(overrides={"provider": "openai"}).max_steps, 48)

        # B. Green +lines / Red -lines ANSI coloring in style_action_summary
        from tuiharness import style
        theme = MarkdownPlusRenderer().theme
        rec = AgentActionRecord(
            step_index=1,
            tool_name="write_file",
            category="edit",
            target="README.md",
            summary="write_file README.md (+90 -0)",
            additions=90,
            deletions=0,
        )
        colored = style_action_summary(rec, theme)
        self.assertEqual(strip_ansi(colored), "write_file README.md (+90 -0)")
        self.assertIn(style("+90", fg=theme.success, bold=True), colored)
        self.assertIn(style("-0", fg=theme.error, bold=True), colored)

        # C. Real SSE streaming phase detection (Connecting -> Reasoning -> Drafting -> Generating)
        class _SSEHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.end_headers()
                chunks = [
                    {"choices": [{"delta": {"reasoning_content": "Thinking deeply..."}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "call_1", "function": {"name": "read_file", "arguments": "{\"path\":"}}]}}]},
                    {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": "\"sample.txt\"}"}}]}}]},
                    {"choices": [{"delta": {"content": "Final streamed answer."}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 120, "completion_tokens": 35}},
                ]
                for c in chunks:
                    self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _SSEHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            adapter = OpenAICompatAdapter(
                provider_name="openai",
                model="nvidia/nemotron-test",
                api_key="test-key",
                api_base=f"http://127.0.0.1:{port}/v1",
            )
            sse_statuses: List[tuple[str, str]] = []
            resp = adapter.chat(
                [LLMMessage(role="user", content="hi")],
                status_cb=lambda ph, msg: sse_statuses.append((ph, msg)),
            )
            self.assertEqual(resp.thought, "Thinking deeply...")
            self.assertEqual(resp.content, "Final streamed answer.")
            self.assertEqual(len(resp.tool_calls), 1)
            self.assertEqual(resp.tool_calls[0].name, "read_file")
            self.assertEqual(resp.tool_calls[0].arguments.get("path"), "sample.txt")
            self.assertEqual(resp.prompt_tokens, 120)
            self.assertEqual(resp.completion_tokens, 35)
            self.assertEqual(sse_statuses[0], ("thinking", "Reasoning (nvidia/nemotron-test)..."))
            self.assertEqual(sse_statuses[1], ("drafting", "Drafting tool call..."))
            self.assertEqual(sse_statuses[2], ("generating", "Generating..."))
        finally:
            srv.shutdown()
            srv.server_close()

        # D. Full FrontierAgent.run() lifecycle phase verbs + GroundAnchor verb
        from frontieragent.models.base import BaseModelAdapter
        (self.workspace / "app.py").write_text("VALUE = 42\n", encoding="utf8")

        class _LifecycleAdapter(BaseModelAdapter):
            provider_name = "custom"
            supports_stream_callbacks = True

            def __init__(self) -> None:
                super().__init__(model="glm-5.3-flash", api_key="k", api_base="http://localhost")
                self.step = 0

            def chat(self, messages, tools=None, effort=None, temperature=0.2, status_cb=None, cancel_event=None) -> ModelResponse:
                self.step += 1
                if status_cb:
                    status_cb("thinking", f"Reasoning ({self.model})...")
                if self.step == 1:
                    if status_cb:
                        status_cb("drafting", "Drafting tool call...")
                    return ModelResponse(
                        tool_calls=[
                            ToolCallRequest(id="t1", name="read_file", arguments={"path": "app.py"}),
                            ToolCallRequest(id="t2", name="write_file", arguments={"path": "note.md", "content": "hi"}),
                        ]
                    )
                if status_cb:
                    status_cb("generating", "Generating...")
                return ModelResponse(content="Read app.py where VALUE is 42 and wrote note.md.")

        agent.set_model_adapter(_LifecycleAdapter())
        run_phases: List[tuple[str, str]] = []
        turn = agent.run("Inspect app and write note", status_cb=lambda k, m: run_phases.append((k, m)))
        self.assertEqual(turn.final_answer, "Read app.py where VALUE is 42 and wrote note.md.")
        labels = [m for _, m in run_phases]
        self.assertIn("Loading workspace & skills...", labels)
        self.assertIn("Connecting to glm-5.3-flash...", labels)
        self.assertIn("Inspecting app.py...", labels)
        self.assertIn("Patching note.md...", labels)
        self.assertIn("Auditing with GroundAnchor...", labels)

    # 31. Stage 1: Built-in Lazy Stdio LSP Diagnostics Hook
    def test_stage1_lsp_stdio_diagnostics_after_edit(self) -> None:
        import sys
        from frontieragent.lsp import LspManager
        from frontieragent.models.base import BaseModelAdapter

        mock_lsp = self.workspace / "_mock_lsp.py"
        mock_lsp.write_text(
            "import json, sys\n"
            "def read_msg():\n"
            "    headers = {}\n"
            "    while True:\n"
            "        line = sys.stdin.buffer.readline()\n"
            "        if not line: return None\n"
            "        s = line.decode('ascii', 'replace').strip()\n"
            "        if not s: break\n"
            "        if ':' in s:\n"
            "            k, v = s.split(':', 1)\n"
            "            headers[k.strip().lower()] = v.strip()\n"
            "    n = int(headers.get('content-length', '0'))\n"
            "    if n <= 0: return None\n"
            "    return json.loads(sys.stdin.buffer.read(n).decode('utf-8'))\n"
            "def send_msg(obj):\n"
            "    b = json.dumps(obj).encode('utf-8')\n"
            "    sys.stdout.buffer.write(f'Content-Length: {len(b)}\\r\\n\\r\\n'.encode('ascii') + b)\n"
            "    sys.stdout.buffer.flush()\n"
            "while True:\n"
            "    m = read_msg()\n"
            "    if m is None: break\n"
            "    method = m.get('method')\n"
            "    if method == 'initialize':\n"
            "        send_msg({'jsonrpc': '2.0', 'id': m['id'], 'result': {'capabilities': {}}})\n"
            "    elif method == 'shutdown':\n"
            "        send_msg({'jsonrpc': '2.0', 'id': m['id'], 'result': None})\n"
            "    elif method == 'exit':\n"
            "        break\n"
            "    elif method == 'textDocument/didOpen':\n"
            "        td = m['params']['textDocument']\n"
            "        diags = [{'range': {'start': {'line': 0, 'character': 4}}, 'severity': 1, 'code': 'F821', 'message': 'Undefined name BAD_SYMBOL'}] if 'BAD_SYMBOL' in td['text'] else []\n"
            "        send_msg({'jsonrpc': '2.0', 'method': 'textDocument/publishDiagnostics', 'params': {'uri': td['uri'], 'diagnostics': diags}})\n"
            "    elif method == 'textDocument/didChange':\n"
            "        td = m['params']['textDocument']\n"
            "        txt = m['params']['contentChanges'][0]['text']\n"
            "        diags = [{'range': {'start': {'line': 0, 'character': 4}}, 'severity': 1, 'code': 'F821', 'message': 'Undefined name BAD_SYMBOL'}] if 'BAD_SYMBOL' in txt else []\n"
            "        send_msg({'jsonrpc': '2.0', 'method': 'textDocument/publishDiagnostics', 'params': {'uri': td['uri'], 'diagnostics': diags}})\n",
            encoding="utf-8",
        )

        lsp_mgr = LspManager(
            workspace=self.workspace,
            wait_timeout=2.0,
            custom_servers={".py": [sys.executable, str(mock_lsp)]},
        )
        cfg = self.cfg_mgr.load_config(overrides={"provider": "openai", "mode": "auto"})
        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
        agent.tools.lsp.close()
        agent.tools.lsp = lsp_mgr

        seen_tool_outputs: List[str] = []

        class _LspAwareAdapter(BaseModelAdapter):
            provider_name = "custom"

            def __init__(self) -> None:
                super().__init__(model="gpt-4o", api_key="k", api_base="http://localhost")
                self.step = 0

            def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                self.step += 1
                for msg in messages:
                    if msg.role == "tool" and msg.content:
                        seen_tool_outputs.append(msg.content)
                if self.step == 1:
                    return ModelResponse(tool_calls=[
                        ToolCallRequest(id="c1", name="write_file", arguments={"path": "broken.py", "content": "x = BAD_SYMBOL\n"})
                    ])
                if self.step == 2:
                    return ModelResponse(tool_calls=[
                        ToolCallRequest(id="c2", name="edit_file", arguments={"path": "broken.py", "target": "BAD_SYMBOL", "replacement": "42"})
                    ])
                return ModelResponse(content="Fixed broken.py to x = 42 cleanly.")

        try:
            agent.set_model_adapter(_LspAwareAdapter())
            turn = agent.run("Create broken.py and fix any diagnostics")
            self.assertEqual(turn.final_answer, "Fixed broken.py to x = 42 cleanly.")
            self.assertTrue(any("[LSP Diagnostics for broken.py (1 errors, 0 warnings)]" in s for s in seen_tool_outputs))
            self.assertTrue(any("L1:5 [Error] (F821): Undefined name BAD_SYMBOL" in s for s in seen_tool_outputs))
            # After step 2's edit fixes BAD_SYMBOL, the edit_file tool output must have no diagnostics
            edit_outs = [s for s in seen_tool_outputs if "Edited" in s or "replaced" in s.lower() or "broken.py" in s]
            self.assertTrue(all("Undefined name BAD_SYMBOL" not in s for s in edit_outs[-1:]))
        finally:
            agent.close()

    # 32. Stage 2: Core MCP Stdio + HTTP/SSE Client, /mcp CLI Commands & Image Forwarding
    def test_stage2_mcp_stdio_http_cli_and_image_forwarding(self) -> None:
        import base64
        import sys
        from contextlib import redirect_stdout
        from frontieragent import AgentCockpit
        from frontieragent.mcp import load_mcp_configs, save_mcp_server
        from frontieragent.models.base import BaseModelAdapter

        # 1x1 valid PNG
        tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        mock_stdio = self.workspace / "_mock_mcp_stdio.py"
        mock_stdio.write_text(
            "import json, sys\n"
            f"PNG_B64 = {tiny_png_b64!r}\n"
            "for raw in sys.stdin:\n"
            "    raw = raw.strip()\n"
            "    if not raw: continue\n"
            "    m = json.loads(raw)\n"
            "    method = m.get('method')\n"
            "    if method == 'initialize':\n"
            "        res = {'protocolVersion': '2024-11-05', 'serverInfo': {'name': 'demo'}, 'capabilities': {'tools': {}}}\n"
            "    elif method == 'tools/list':\n"
            "        res = {'tools': [\n"
            "            {'name': 'ping', 'description': 'Read-only ping', 'inputSchema': {'type': 'object', 'properties': {}}, 'annotations': {'readOnlyHint': True}},\n"
            "            {'name': 'render_shot', 'description': 'Capture image', 'inputSchema': {'type': 'object', 'properties': {'label': {'type': 'string'}}}, 'annotations': {'readOnlyHint': False}},\n"
            "        ]}\n"
            "    elif method == 'tools/call':\n"
            "        tc = (m.get('params') or {}).get('name')\n"
            "        if tc == 'ping':\n"
            "            res = {'content': [{'type': 'text', 'text': 'pong-ok'}]}\n"
            "        else:\n"
            "            res = {'content': [{'type': 'text', 'text': 'Captured demo shot.'}, {'type': 'image', 'data': PNG_B64, 'mimeType': 'image/png'}]}\n"
            "    else:\n"
            "        continue\n"
            "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': m['id'], 'result': res}) + '\\n')\n"
            "    sys.stdout.flush()\n",
            encoding="utf-8",
        )

        # Real HTTP/SSE MCP server
        class _McpHttpHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                req_obj = json.loads(self.rfile.read(n).decode("utf-8"))
                method = req_obj.get("method")
                if "id" not in req_obj:
                    self.send_response(202)
                    self.end_headers()
                    return
                if method == "initialize":
                    res = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}}
                elif method == "tools/list":
                    res = {"tools": [{"name": "remote_lookup", "description": "SSE lookup", "inputSchema": {"type": "object", "properties": {}}, "annotations": {"readOnlyHint": True}}]}
                elif method == "tools/call":
                    res = {"content": [{"type": "text", "text": "http-sse-ok"}]}
                else:
                    res = {}
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Mcp-Session-Id", "sess-030")
                self.end_headers()
                self.wfile.write(f"data: {json.dumps({'jsonrpc': '2.0', 'id': req_obj['id'], 'result': res})}\n\n".encode("utf-8"))

        srv = ThreadingHTTPServer(("127.0.0.1", 0), _McpHttpHandler)
        srv_t = threading.Thread(target=srv.serve_forever, daemon=True)
        srv_t.start()

        try:
            save_mcp_server(self.cfg_mgr.home, self.workspace, "stdio_demo", command=sys.executable, args=[str(mock_stdio)], scope="global")
            save_mcp_server(self.cfg_mgr.home, self.workspace, "http_demo", url=f"http://127.0.0.1:{srv.server_address[1]}/mcp", scope="project")
            merged = load_mcp_configs(self.workspace and self.cfg_mgr.home, self.workspace)
            self.assertIn("stdio_demo", merged)
            self.assertIn("http_demo", merged)

            cfg = self.cfg_mgr.load_config(overrides={"provider": "openai", "mode": "auto"})
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            cockpit = AgentCockpit(workspace=self.workspace)

            # Check PLAN mode filters non-readonly MCP tool cleanly
            agent.mcp.ensure_connected()
            plan_names = {s["function"]["name"] for s in agent.tools.get_schemas(AutonomyMode.PLAN)}
            self.assertIn("mcp__stdio_demo__ping", plan_names)
            self.assertIn("mcp__http_demo__remote_lookup", plan_names)
            self.assertNotIn("mcp__stdio_demo__render_shot", plan_names)

            observed_image_counts: List[int] = []

            class _McpModelAdapter(BaseModelAdapter):
                provider_name = "custom"

                def __init__(self) -> None:
                    super().__init__(model="gpt-4o", api_key="k", api_base="http://localhost")
                    self.step = 0

                def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                    self.step += 1
                    imgs = sum(len(m.attachments) for m in messages if m.role == "user")
                    observed_image_counts.append(imgs)
                    if self.step == 1:
                        return ModelResponse(tool_calls=[
                            ToolCallRequest(id="m1", name="mcp__stdio_demo__render_shot", arguments={"label": "ui"}),
                            ToolCallRequest(id="m2", name="mcp__http_demo__remote_lookup", arguments={}),
                        ])
                    return ModelResponse(content="Observed captured screenshot and http-sse-ok cleanly.")

            agent.set_model_adapter(_McpModelAdapter())
            turn = agent.run("Capture demo shot and verify remote lookup")
            self.assertEqual(turn.final_answer, "Observed captured screenshot and http-sse-ok cleanly.")
            # Step 1 had 0 user images; Step 2 received the forwarded PNG attachment!
            self.assertEqual(observed_image_counts, [0, 1])

            # Verify /mcp slash commands work cleanly
            import io
            buf = io.StringIO()
            with redirect_stdout(buf):
                handle_slash_command("/mcp", agent, cockpit)
                handle_slash_command("/mcp disable http_demo", agent, cockpit)
                handle_slash_command("/mcp enable http_demo", agent, cockpit)
                handle_slash_command("/mcp remove http_demo", agent, cockpit)
            out_txt = buf.getvalue()
            self.assertIn("stdio_demo", out_txt)
            self.assertIn("http_demo", out_txt)
            self.assertEqual(len(load_mcp_configs(self.cfg_mgr.home, self.workspace)), 1)
            agent.close()
        finally:
            srv.shutdown()
            srv.server_close()

    # 33. Stage 3: Native browser_* Tools, CDP Bridge, [e1] Refs, Screenshot Forwarding, Guardrails & pyproject Extras
    def test_stage3_browser_cdp_refs_screenshot_guardrails_and_extras(self) -> None:
        import base64
        import hashlib
        import socket
        import struct
        from frontieragent.models.base import BaseModelAdapter
        from frontieragent.tools.browser import find_system_browser, is_local_url

        # Verify pyproject.toml extras & zero required third-party runtime deps
        pyproj = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn("browser = [", pyproj)
        self.assertIn('"playwright>=1.45"', pyproj)
        self.assertIn('"frontieragent[docs,browser]"', pyproj)

        # System Chrome/Edge helper & URL allowlist helpers
        _ = find_system_browser()
        self.assertTrue(is_local_url("http://localhost:3000/app"))
        self.assertTrue(is_local_url("http://127.0.0.1:8000"))
        self.assertFalse(is_local_url("https://example.com"))

        tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
        cdp_actions: List[str] = []

        # Pure stdlib HTTP (/json/list) + RFC 6455 WebSocket CDP test server
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(5)
        port = srv_sock.getsockname()[1]
        stop_ev = threading.Event()

        def _send_ws_text(conn: socket.socket, txt: str) -> None:
            raw = txt.encode("utf-8")
            hdr = bytearray([0x81])
            n = len(raw)
            if n < 126:
                hdr.append(n)
            elif n < 65536:
                hdr.append(126)
                hdr.extend(struct.pack(">H", n))
            else:
                hdr.append(127)
                hdr.extend(struct.pack(">Q", n))
            conn.sendall(bytes(hdr) + raw)

        def _recv_ws_frame(conn: socket.socket, rx: bytearray) -> Optional[str]:
            def _exact(k: int) -> bytes:
                while len(rx) < k:
                    c = conn.recv(4096)
                    if not c:
                        raise EOFError
                    rx.extend(c)
                out = bytes(rx[:k])
                del rx[:k]
                return out

            b1, b2 = _exact(2)
            op = b1 & 0x0F
            if op == 8:
                return None
            masked = bool(b2 & 0x80)
            length = b2 & 0x7F
            if length == 126:
                length = struct.unpack(">H", _exact(2))[0]
            elif length == 127:
                length = struct.unpack(">Q", _exact(8))[0]
            mkey = _exact(4) if masked else b""
            payload = _exact(length)
            if masked:
                payload = bytes(b ^ mkey[i % 4] for i, b in enumerate(payload))
            return payload.decode("utf-8", errors="replace")

        def _serve_cdp() -> None:
            while not stop_ev.is_set():
                try:
                    srv_sock.settimeout(0.2)
                    conn, _ = srv_sock.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break

                def _handle(c: socket.socket) -> None:
                    try:
                        buf = b""
                        while b"\r\n\r\n" not in buf:
                            chunk = c.recv(4096)
                            if not chunk:
                                return
                            buf += chunk
                        head, rest = buf.split(b"\r\n\r\n", 1)
                        head_txt = head.decode("utf-8", errors="replace")
                        req_line = head_txt.splitlines()[0]
                        if "Upgrade: websocket" in head_txt or "upgrade: websocket" in head_txt.lower():
                            ws_key = ""
                            for ln in head_txt.splitlines():
                                if ln.lower().startswith("sec-websocket-key:"):
                                    ws_key = ln.split(":", 1)[1].strip()
                            acc = base64.b64encode(
                                hashlib.sha1((ws_key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
                            ).decode("ascii")
                            c.sendall(
                                (
                                    "HTTP/1.1 101 Switching Protocols\r\n"
                                    "Upgrade: websocket\r\n"
                                    "Connection: Upgrade\r\n"
                                    f"Sec-WebSocket-Accept: {acc}\r\n\r\n"
                                ).encode("ascii")
                            )
                            rx = bytearray(rest)
                            while not stop_ev.is_set():
                                msg_s = _recv_ws_frame(c, rx)
                                if msg_s is None:
                                    break
                                req_obj = json.loads(msg_s)
                                mid = req_obj["id"]
                                method = req_obj["method"]
                                params = req_obj.get("params") or {}
                                cdp_actions.append(method)
                                if method in ("Page.enable", "Runtime.enable", "Page.navigate"):
                                    res = {"frameId": "1"} if method == "Page.navigate" else {}
                                elif method == "Runtime.evaluate":
                                    expr = str(params.get("expression") or "")
                                    if "data-frontier-ref" in expr and "el.click()" in expr:
                                        res = {"result": {"value": {"ok": True}}}
                                    elif "maxItems" in expr or "SNAPSHOT" in expr or "visible" in expr.lower() or "document.querySelectorAll" in expr:
                                        res = {"result": {"value": {"title": "Local App", "url": f"http://127.0.0.1:{port}/", "count": 1, "tree": '[e1] button "Submit"', "textPreview": "Welcome"}}}
                                    elif "document.title" in expr:
                                        res = {"result": {"value": {"title": "Local App", "url": f"http://127.0.0.1:{port}/"}}}
                                    else:
                                        res = {"result": {"value": "eval-ok"}}
                                elif method == "Page.captureScreenshot":
                                    res = {"data": tiny_png_b64}
                                else:
                                    res = {}
                                _send_ws_text(c, json.dumps({"id": mid, "result": res}))
                        elif "/json/list" in req_line:
                            body = json.dumps([{"type": "page", "webSocketDebuggerUrl": f"ws://127.0.0.1:{port}/devtools/page/1"}]).encode("utf-8")
                            c.sendall(f"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii") + body)
                    except Exception:
                        pass
                    finally:
                        try:
                            c.close()
                        except Exception:
                            pass

                threading.Thread(target=_handle, args=(conn,), daemon=True).start()

        cdp_t = threading.Thread(target=_serve_cdp, daemon=True)
        cdp_t.start()

        try:
            cfg = self.cfg_mgr.load_config(overrides={"provider": "openai", "mode": "auto"})
            agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
            agent.tools.browser.prefer_playwright = False

            # Guardrail: external non-localhost URL blocked in AUTO without approval
            ok_ext, _, err_ext, _ = agent.tools.execute(
                "browser_open",
                {"url": "https://example.com", "cdp_url": f"http://127.0.0.1:{port}"},
                AutonomyMode.AUTO,
            )
            self.assertFalse(ok_ext)
            self.assertIn("guardrail", (err_ext or "").lower())

            # Guardrail: PLAN mode blocks browser_act / browser_eval
            ok_plan, _, err_plan, _ = agent.tools.execute(
                "browser_act",
                {"action": "click", "ref": "e1"},
                AutonomyMode.PLAN,
            )
            self.assertFalse(ok_plan)
            self.assertIn("Blocked in PLAN mode", err_plan or "")

            # End-to-end turn: open localhost CDP -> snapshot ([e1]) -> click e1 -> screenshot -> multimodal attachment on step 3!
            seen_imgs: List[int] = []

            class _BrowserAdapter(BaseModelAdapter):
                provider_name = "custom"

                def __init__(self) -> None:
                    super().__init__(model="gpt-4o", api_key="k", api_base="http://localhost")
                    self.step = 0

                def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                    self.step += 1
                    seen_imgs.append(sum(len(m.attachments) for m in messages if m.role == "user"))
                    if self.step == 1:
                        return ModelResponse(tool_calls=[
                            ToolCallRequest(id="b1", name="browser_open", arguments={"url": f"http://127.0.0.1:{port}/", "cdp_url": f"http://127.0.0.1:{port}"}),
                            ToolCallRequest(id="b2", name="browser_snapshot", arguments={}),
                        ])
                    if self.step == 2:
                        return ModelResponse(tool_calls=[
                            ToolCallRequest(id="b3", name="browser_act", arguments={"action": "click", "ref": "e1"}),
                            ToolCallRequest(id="b4", name="browser_screenshot", arguments={}),
                        ])
                    return ModelResponse(content="Opened Local App, clicked [e1], and captured screenshot cleanly.")

            agent.set_model_adapter(_BrowserAdapter())
            turn = agent.run("Test local web app and inspect screenshot")
            self.assertEqual(turn.final_answer, "Opened Local App, clicked [e1], and captured screenshot cleanly.")
            self.assertEqual(seen_imgs, [0, 0, 1])
            self.assertIn("Page.navigate", cdp_actions)
            self.assertIn("Page.captureScreenshot", cdp_actions)
            agent.close()
        finally:
            stop_ev.set()
            try:
                srv_sock.close()
            except Exception:
                pass

    # 34. Stage 1: ask_user, update_tasks, --non-interactive & fnr CLI alias
    def test_stage1_ask_user_update_tasks_and_fnr_alias(self) -> None:
        from frontieragent.cli import build_parser, _collect_cli_overrides
        from frontieragent.models.base import BaseModelAdapter
        from frontieragent.ui.cockpit import AgentCockpit

        # Verify fnr entry point exists in pyproject.toml alongside frontier & frontieragent
        pyproj = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('frontier = "frontieragent.cli:main"', pyproj)
        self.assertIn('frontieragent = "frontieragent.cli:main"', pyproj)
        self.assertIn('fnr = "frontieragent.cli:main"', pyproj)

        # Verify --non-interactive CLI override propagates
        parsed = build_parser().parse_args(["--non-interactive", "run", "hi"])
        self.assertTrue(_collect_cli_overrides(parsed).get("non_interactive"))

        # Interactive prompt_ask_user arrow navigation & hotkey
        import io, sys
        from contextlib import redirect_stdout
        import frontieragent.ui.cockpit as ck_mod
        cockpit = AgentCockpit(workspace=self.workspace)
        orig_poll = ck_mod.poll_key
        orig_tty = sys.stdin.isatty
        try:
            keys = iter(["DOWN", "ENTER"])
            ck_mod.poll_key = lambda non_blocking=False: next(keys, "ENTER")
            sys.stdin.isatty = lambda: True  # type: ignore
            with redirect_stdout(io.StringIO()):
                choice = cockpit.prompt_ask_user("Select DB engine", ["SQLite", "PostgreSQL", "DuckDB"], allow_custom=True)
            self.assertEqual(choice, "PostgreSQL")
        finally:
            ck_mod.poll_key = orig_poll
            sys.stdin.isatty = orig_tty

        # Non-interactive ask_user + update_tasks end-to-end inside PLAN mode
        cfg = self.cfg_mgr.load_config(overrides={"provider": "openai", "mode": "plan", "non_interactive": True})
        agent = FrontierAgent(workspace=self.workspace, config=cfg, config_mgr=self.cfg_mgr)
        task_updates: List[List[Dict[str, str]]] = []

        class _Stage1Adapter(BaseModelAdapter):
            provider_name = "custom"

            def __init__(self) -> None:
                super().__init__(model="gpt-4o", api_key="k", api_base="http://localhost")
                self.step = 0

            def chat(self, messages, tools=None, effort=None, temperature=0.2) -> ModelResponse:
                self.step += 1
                if self.step == 1:
                    return ModelResponse(tool_calls=[
                        ToolCallRequest(id="u1", name="ask_user", arguments={"question": "Pick stack?", "options": ["FastAPI", "Flask"]}),
                        ToolCallRequest(id="u2", name="update_tasks", arguments={"tasks": [{"id": "1", "title": "Inspect layout", "status": "in_progress"}]}),
                    ])
                if self.step == 2:
                    return ModelResponse(tool_calls=[
                        ToolCallRequest(id="u3", name="update_tasks", arguments={"tasks": [{"id": "1", "title": "Inspect layout", "status": "completed"}]}),
                    ])
                return ModelResponse(content="Selected FastAPI cleanly and completed checklist.")

        try:
            agent.set_model_adapter(_Stage1Adapter())
            turn = agent.run("Plan backend cleanly", tasks_cb=lambda tl: task_updates.append(tl))
            self.assertEqual(turn.final_answer, "Selected FastAPI cleanly and completed checklist.")
            self.assertTrue(any("non-interactive" in (a.detail or "").lower() or "FastAPI" in (a.detail or "") for a in turn.actions if a.tool_name == "ask_user"))
            self.assertEqual(len(task_updates), 2)
            self.assertEqual(turn.tasks[0]["status"], "completed")
        finally:
            agent.close()

    # 35. Stage 2 Release Bundle: Offline Hydration of skills.zip & FRONTIER.md While Preserving Configs
    def test_stage2_offline_bundle_hydration_preserves_configs(self) -> None:
        import shutil
        from frontieragent.config import get_bundled_resource_dir, hydrate_frontier_home

        bdir = get_bundled_resource_dir()
        self.assertTrue((bdir / "skills.zip").exists())
        self.assertTrue((bdir / "FRONTIER.md").exists())

        fresh_home = Path(tempfile.mkdtemp(prefix="frontier-hydrate-"))
        try:
            cfg_file = fresh_home / "config.json"
            mcp_file = fresh_home / "mcp.json"
            cfg_file.write_text('{"provider":"custom","model":"glm-5.3-flash"}', encoding="utf-8")
            mcp_file.write_text('{"mcpServers":{"demo":{"url":"http://127.0.0.1:9999"}}}', encoding="utf-8")

            # Initial auto-hydration populates missing FRONTIER.md and extracts skills.zip offline
            rep = hydrate_frontier_home(fresh_home, force=False)
            self.assertTrue(rep["frontier_md_updated"])
            self.assertGreater(rep["skills_extracted"], 0)
            self.assertTrue((fresh_home / "FRONTIER.md").exists())
            self.assertTrue(any((fresh_home / "skills").rglob("SKILL.md")))
            # Existing config.json & mcp.json are completely untouched
            self.assertIn("glm-5.3-flash", cfg_file.read_text(encoding="utf-8"))
            self.assertIn("demo", mcp_file.read_text(encoding="utf-8"))

            # Force re-hydrate creates FRONTIER.md.bak backup while still preserving config.json & mcp.json
            (fresh_home / "FRONTIER.md").write_text("# Old Custom", encoding="utf-8")
            rep2 = hydrate_frontier_home(fresh_home, force=True)
            self.assertTrue(rep2["frontier_md_updated"])
            self.assertEqual((fresh_home / "FRONTIER.md.bak").read_text(encoding="utf-8"), "# Old Custom")
            self.assertIn("Gravitas", (fresh_home / "FRONTIER.md").read_text(encoding="utf-8"))
        finally:
            shutil.rmtree(fresh_home, ignore_errors=True)

    # 36. v0.4.0: Validated subdir cwd in run_command, workspace-safe cd unwrapping & pinned Checklist
    def test_v040_subdir_cwd_validation_loop_error_context_and_pinned_checklist(self) -> None:
        import shutil
        from frontieragent.ui.cockpit import AgentCockpit, CockpitApprovalGate

        ws = Path(tempfile.mkdtemp(prefix="fa_v040_"))
        try:
            sub = ws / "api-sub"
            sub.mkdir(parents=True, exist_ok=True)
            cfg_home = Path(tempfile.mkdtemp(prefix="fa_home_v040_"))
            cfg_mgr = ConfigManager(home_dir=cfg_home)
            agent = FrontierAgent(workspace=ws, config_mgr=cfg_mgr)

            # Live OS runtime & subdir guidance present in system prompt
            sys_txt = agent.memory.messages[0].content
            self.assertIn("Runtime Environment", sys_txt)
            self.assertIn('cwd="subdir"', sys_txt)

            # Valid subdir cwd runs inside api-sub
            ok, out, err, rec = agent.tools.execute(
                tool_name="run_command",
                args={"command": "python -c \"import os; print(os.path.basename(os.getcwd()))\"", "cwd": "api-sub"},
                mode=AutonomyMode.YOLO,
                step_index=1,
            )
            self.assertTrue(ok, f"Expected subdir run_command to pass, got err={err}, out={out}")
            self.assertIn("api-sub", out)

            # Traversal cwd outside workspace is rejected
            ok_esc, _, err_esc, _ = agent.tools.execute(
                tool_name="run_command",
                args={"command": "echo hi", "cwd": ".."},
                mode=AutonomyMode.YOLO,
                step_index=2,
            )
            self.assertFalse(ok_esc)
            self.assertIn("Security violation", err_esc or "")

            # CockpitApprovalGate allows workspace-internal cd + safe test command in AUTO mode, blocks escape
            cockpit = AgentCockpit(workspace=ws)
            gate = CockpitApprovalGate(
                cockpit=cockpit,
                mode_getter=lambda: AutonomyMode.AUTO,
                mode_setter=lambda m: None,
                workspace=ws,
            )
            self.assertTrue(gate.request_command("cd api-sub && python -m unittest tests/test_app.py", cwd=str(ws)))
            self.assertFalse(gate.request_command("cd .. && python -m unittest", cwd=str(ws)))

            # Pinned Checklist appears cleanly in render_turn_trace even with many actions
            from frontieragent.ui.coalescer import render_turn_trace
            t_res = TurnResult(
                user_prompt="build",
                tasks=[
                    {"id": "1", "title": "Build API", "status": "completed"},
                    {"id": "2", "title": "Run tests", "status": "in_progress"},
                ],
                final_answer="Done",
            )
            rendered = render_turn_trace(t_res, cockpit.theme)
            self.assertIn("Checklist:", rendered)
            self.assertIn("Build API", rendered)
            self.assertIn("Run tests", rendered)
            agent.close()
        finally:
            shutil.rmtree(ws, ignore_errors=True)
            if "cfg_home" in locals():
                shutil.rmtree(cfg_home, ignore_errors=True)

    # 37. v0.4.1: Regression check that run_repl initializes gate & agent cleanly without UnboundLocalError
    def test_v041_cmd_interactive_startup_smoke(self) -> None:
        import argparse
        import shutil
        from unittest.mock import patch
        from frontieragent.cli import cmd_interactive

        ws = Path(tempfile.mkdtemp(prefix="fa_repl_"))
        home = Path(tempfile.mkdtemp(prefix="fa_repl_home_"))
        try:
            args = argparse.Namespace(
                workspace=str(ws),
                mode=None,
                model=None,
                provider=None,
                base_url=None,
                theme=None,
                yes=True,
                attach=[],
                non_interactive=True,
                sandbox="local",
                max_steps=None,
            )
            with patch("frontieragent.cli.ConfigManager", return_value=ConfigManager(home_dir=home)):
                with patch("frontieragent.ui.prompt_bar.InteractivePromptBar.read_prompt", return_value=("/exit", [])):
                    rc = cmd_interactive(args)
            self.assertEqual(rc, 0)
        finally:
            shutil.rmtree(ws, ignore_errors=True)
            shutil.rmtree(home, ignore_errors=True)

    # 38. v0.4.2: Gemini thoughtSignature round-trip, parallel functionResponse coalescing & API key redaction
    def test_v042_gemini_thought_signature_and_key_redaction(self) -> None:
        from unittest.mock import patch
        from frontieragent.models.gemini import GeminiAdapter
        from frontieragent.models.base import _redact_url_secret

        self.assertEqual(
            _redact_url_secret("https://generativelanguage.googleapis.com/v1beta/models/g:generateContent?key=SECRET123&alt=sse"),
            "https://generativelanguage.googleapis.com/v1beta/models/g:generateContent?key=***&alt=sse",
        )

        adapter = GeminiAdapter(model="gemini-4-hydrogen", api_key="SECRET_KEY_XYZ")
        seen_payloads: List[Dict[str, Any]] = []

        def _fake_post(url: str, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
            seen_payloads.append(payload)
            if len(seen_payloads) == 1:
                return {
                    "candidates": [{
                        "content": {
                            "parts": [
                                {"functionCall": {"name": "list_dir", "args": {"path": "."}}, "thoughtSignature": "sig_abc_999"},
                                {"functionCall": {"name": "read_file", "args": {"path": "a.py"}}},
                            ]
                        },
                        "finishReason": "STOP",
                    }]
                }
            return {"candidates": [{"content": {"parts": [{"text": "Done"}]}, "finishReason": "STOP"}]}

        with patch("frontieragent.models.gemini.post_json", side_effect=_fake_post):
            r1 = adapter.chat([LLMMessage(role="user", content="check")])
            self.assertEqual(len(r1.tool_calls), 2)
            self.assertEqual(r1.tool_calls[0].thought_signature, "sig_abc_999")
            self.assertIsNone(r1.tool_calls[1].thought_signature)

            msgs = [
                LLMMessage(role="user", content="check"),
                LLMMessage(role="assistant", content="", tool_calls=r1.tool_calls),
                LLMMessage(role="tool", tool_call_id=r1.tool_calls[0].id, tool_name="list_dir", content="['a.py']"),
                LLMMessage(role="tool", tool_call_id=r1.tool_calls[1].id, tool_name="read_file", content="print(1)"),
            ]
            r2 = adapter.chat(msgs)
            self.assertEqual(r2.content, "Done")
            sent_contents = seen_payloads[1]["contents"]
            # Assistant turn preserves exact thoughtSignature on first functionCall
            self.assertEqual(sent_contents[1]["role"], "model")
            self.assertEqual(sent_contents[1]["parts"][0]["thoughtSignature"], "sig_abc_999")
            # Consecutive tool results are coalesced into a single user turn matching parallel call count
            self.assertEqual(sent_contents[2]["role"], "user")
            self.assertEqual(len(sent_contents[2]["parts"]), 2)

            # Missing signature fallback on Gemini 4 injects skip_thought_signature_validator cleanly
            seen_payloads.clear()
            fallback_tc = ToolCallRequest(id="old_1", name="list_dir", arguments={"path": "."})
            adapter.chat([
                LLMMessage(role="user", content="hi"),
                LLMMessage(role="assistant", content="", tool_calls=[fallback_tc]),
                LLMMessage(role="tool", tool_call_id="old_1", tool_name="list_dir", content="ok"),
            ])
            self.assertEqual(seen_payloads[0]["contents"][1]["parts"][0]["thoughtSignature"], "skip_thought_signature_validator")

    # 39. v0.4.3: Background server tools exposed + cooperative ESC cancel aborts active command fast
    def test_v043_background_tools_and_fast_cancel_active(self) -> None:
        import ast
        import shutil
        import threading
        import time

        ws = Path(tempfile.mkdtemp(prefix="fa_v043_"))
        home = Path(tempfile.mkdtemp(prefix="fa_v043_home_"))
        try:
            agent = FrontierAgent(workspace=ws, config_mgr=ConfigManager(home_dir=home))
            schema_names = {s["function"]["name"] for s in agent.tools.get_schemas(AutonomyMode.AUTO)}
            self.assertIn("start_background", schema_names)
            self.assertIn("get_task_status", schema_names)
            self.assertIn("kill_task", schema_names)
            self.assertIn("start_background", agent.memory.messages[0].content)

            ok_bg, out_bg, _, _ = agent.tools.execute(
                tool_name="start_background",
                args={"command": "python -c \"import time; time.sleep(20)\""},
                mode=AutonomyMode.YOLO,
                step_index=1,
            )
            self.assertTrue(ok_bg, out_bg)
            tid = ast.literal_eval(out_bg)["task_id"]

            t0 = time.perf_counter()
            timer = threading.Timer(0.25, agent.tools.cancel_active)
            timer.start()
            try:
                ok_fg, _, err_fg, _ = agent.tools.execute(
                    tool_name="run_command",
                    args={"command": "python -c \"import time; time.sleep(20)\"", "timeout_seconds": 15.0},
                    mode=AutonomyMode.YOLO,
                    step_index=2,
                )
            finally:
                timer.cancel()
            self.assertFalse(ok_fg)
            self.assertLess(time.perf_counter() - t0, 2.5)

            ok_st, out_st, _, _ = agent.tools.execute(
                tool_name="get_task_status",
                args={"task_id": tid},
                mode=AutonomyMode.PLAN,
                step_index=3,
            )
            self.assertTrue(ok_st)
            self.assertNotEqual(ast.literal_eval(out_st)["status"], "running")
            agent.close()
        finally:
            shutil.rmtree(ws, ignore_errors=True)
            shutil.rmtree(home, ignore_errors=True)

    # 40. v0.4.4: OpenAICompatAdapter preserves extra_content.google.thought_signature across custom Gemini gateways
    def test_v044_openai_compat_gemini_extra_content_thought_signature(self) -> None:
        from unittest.mock import patch
        from frontieragent.models.openai_compat import OpenAICompatAdapter

        adapter = OpenAICompatAdapter(
            provider_name="custom",
            model="gemini-4-hydrogen",
            api_key="gw-key",
            api_base="https://apifrontiergateway.example.workers.dev/v1",
        )
        seen_bodies: List[Dict[str, Any]] = []

        def _fake_post(url: str, payload: Dict[str, Any], **kwargs: Any) -> Dict[str, Any]:
            seen_bodies.append(payload)
            if len(seen_bodies) == 1:
                return {
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{
                                "id": "call_gw_1",
                                "type": "function",
                                "function": {"name": "ask_user", "arguments": "{\"question\":\"Stack?\"}"},
                                "extra_content": {"google": {"thought_signature": "sig_custom_gw_777"}},
                            }],
                        },
                        "finish_reason": "tool_calls",
                    }]
                }
            return {"choices": [{"message": {"role": "assistant", "content": "Done"}, "finish_reason": "stop"}]}

        with patch("frontieragent.models.openai_compat.post_json", side_effect=_fake_post):
            r1 = adapter.chat([LLMMessage(role="user", content="start")])
            self.assertEqual(r1.tool_calls[0].thought_signature, "sig_custom_gw_777")

            r2 = adapter.chat([
                LLMMessage(role="user", content="start"),
                LLMMessage(role="assistant", content="", tool_calls=r1.tool_calls),
                LLMMessage(role="tool", tool_call_id="call_gw_1", tool_name="ask_user", content="Python"),
            ])
            self.assertEqual(r2.content, "Done")
            sent_tc = seen_bodies[1]["messages"][1]["tool_calls"][0]
            self.assertEqual(sent_tc["extra_content"]["google"]["thought_signature"], "sig_custom_gw_777")

            # Missing signature fallback on Gemini model over OpenAI compat uses skip_thought_signature_validator
            seen_bodies.clear()
            adapter.chat([
                LLMMessage(role="user", content="resume"),
                LLMMessage(role="assistant", content="", tool_calls=[ToolCallRequest(id="c0", name="list_dir", arguments={})]),
                LLMMessage(role="tool", tool_call_id="c0", tool_name="list_dir", content="[]"),
            ])
            self.assertEqual(
                seen_bodies[0]["messages"][1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
                "skip_thought_signature_validator",
            )


if __name__ == "__main__":
    unittest.main()
