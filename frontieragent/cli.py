"""Unified CLI and Interactive Antigravity-Grade Terminal REPL for FrontierAgent."""

from __future__ import annotations

import argparse
import json
import queue
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from searchharnes import SearchHarnes
from tuiharness import THEMES, style

from . import __version__
from .config import (
    ALL_PROVIDERS,
    ConfigManager,
    DEFAULT_BASES,
    DEFAULT_MODELS,
    fetch_endpoint_models,
    format_context_length,
    hydrate_frontier_home,
    initialize_frontier_md,
    list_ollama_models,
    mask_secret,
    parse_context_length,
    probe_ollama,
)
from .core.agent import FrontierAgent
from .mcp import remove_mcp_server, save_mcp_server, set_mcp_server_disabled
from .types import Attachment, AutonomyMode, EffortLevel, MEDIA_EXTENSIONS, format_attachments_summary
from .ui.cockpit import AgentCockpit, CockpitApprovalGate
from .ui.markdown_plus import MUTED_GREY, erase_terminal_rows
from .ui.prompt_bar import (
    capture_clipboard_attachment,
    copy_text_to_clipboard,
    extract_media_attachments,
    read_masked_secret,
    resolve_media_path,
)


def _read_secret_or_line(prompt_text: str, allow_empty: bool = True) -> str:
    """Prompt securely for API keys with masked bullets and Ctrl+V clipboard paste support."""
    return read_masked_secret(prompt_text)


def _render_models_table(
    cockpit: AgentCockpit,
    provider: str,
    base_url: str,
    models: List[Dict[str, str]],
    active_model: str = "",
    filter_text: str = "",
) -> None:
    filtered = [
        m for m in models
        if not filter_text or filter_text.lower() in m["id"].lower() or filter_text.lower() in m.get("info", "").lower()
    ]
    title = f"### Available Models on `{provider}` (`{base_url or 'default'}`)"
    if not filtered:
        print(cockpit.md.render(f"{title}\n\nNo models matched filter `{filter_text}` ({len(models)} total fetched)."))
        return

    rows = ["| # | Model ID | Info | Active |", "| :--- | :--- | :--- | :--- |"]
    for idx, m in enumerate(filtered, 1):
        mark = "`ACTIVE`" if m["id"] == active_model else ""
        info = m.get("info", "")[:45]
        rows.append(f"| {idx} | `{m['id']}` | {info} | {mark} |")
    print(cockpit.md.render(f"{title}\n\n" + "\n".join(rows)))


def _fetch_and_pick_model(
    cfg_mgr: ConfigManager,
    cockpit: AgentCockpit,
    provider: str,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    current_model: str = "",
    filter_text: str = "",
) -> Optional[str]:
    """Query live endpoint models and present interactive selector (or custom fallback input)."""
    key = api_key if api_key is not None else cfg_mgr.resolve_api_key(provider)
    base = api_base or cfg_mgr.resolve_api_base(provider)

    def _query_and_filter() -> List[Dict[str, Any]]:
        print(style(f"  Querying models from {provider} ({base or 'default'})...", fg=cockpit.theme.info))
        models, err = fetch_endpoint_models(provider=provider, api_key=key, api_base=base)
        if models:
            cfg_mgr.save_discovered_context_limits(provider, models)
        if err:
            print(style(f"  ! Could not list models from endpoint: {err}", fg=cockpit.theme.warning))
        elif not models:
            print(style("  ! Endpoint returned zero models.", fg=cockpit.theme.warning))
        return [
            m for m in models
            if not filter_text or filter_text.lower() in m["id"].lower()
        ]

    if sys.stdin.isatty():
        with cockpit.alt_screen():
            filtered = _query_and_filter()
            if filtered:
                if len(filtered) > 18:
                    _render_models_table(cockpit, provider, base or "", filtered, active_model=current_model)
                    sub_filter = cockpit.tui.input("Filter model name (or press Enter to browse top 18)")
                    if sub_filter:
                        narrowed = [m for m in filtered if sub_filter.lower() in m["id"].lower()]
                        if narrowed:
                            filtered = narrowed

                display_opts = []
                for m in filtered[:25]:
                    label = style(m["id"], fg=cockpit.theme.subheads)
                    if m.get("info"):
                        label += "  " + style(f"({m['info']})", fg=MUTED_GREY)
                    if m["id"] == current_model:
                        label += "  " + style("[active]", fg=cockpit.theme.success)
                    display_opts.append(label)
                custom_opt = style("[Type a custom model ID manually]", fg=cockpit.theme.dim)
                display_opts.append(custom_opt)
                idx = cockpit.select_menu(f"Choose model ({len(filtered)} available)", display_opts, default_index=0)
                if idx is None:
                    return None
                if idx == len(display_opts) - 1:
                    manual = cockpit.tui.input("Enter Model ID", default=current_model or DEFAULT_MODELS.get(provider, ""))
                    return manual.strip() or None
                return filtered[idx]["id"]

            default_id = current_model or DEFAULT_MODELS.get(provider, "")
            manual = cockpit.tui.input("Enter Model ID", default=default_id)
            return manual.strip() or None

    filtered = _query_and_filter()
    default_id = current_model or (filtered[0]["id"] if filtered else DEFAULT_MODELS.get(provider, ""))
    return default_id or None


def _choose_model_context_length(
    cfg_mgr: ConfigManager,
    cockpit: AgentCockpit,
    provider: str,
    model: str,
    only_if_unset: bool = False,
) -> int:
    """Let user pick or confirm per-model context length (32K/64K/128K/256K/512K/1M/Custom)."""
    saved_user = cfg_mgr.get_model_context_limit(provider, model, include_discovered=False)
    if only_if_unset and saved_user:
        return saved_user

    default_ctx = cfg_mgr.resolve_model_context_limit(provider, model)
    if not sys.stdin.isatty():
        return default_ctx

    presets: List[Tuple[str, Optional[int]]] = [
        (f"Auto / Detected ({format_context_length(default_ctx)})", default_ctx),
        ("32K   (32,768 tokens)", 32_768),
        ("64K   (65,536 tokens)", 65_536),
        ("128K  (131,072 tokens)", 131_072),
        ("256K  (262,144 tokens)", 262_144),
        ("512K  (524,288 tokens)", 524_288),
        ("1M    (1,000,000 tokens)", 1_000_000),
        ("Custom (enter exact token count, e.g. 200k or 2000000)", None),
    ]
    labels = [style(lbl, fg=cockpit.theme.subheads if val is not None else cockpit.theme.dim) for lbl, val in presets]
    with cockpit.alt_screen():
        idx = cockpit.select_menu(f"Context Length for {model} (80% auto-compaction trigger)", labels, default_index=0)
        if idx is None:
            return default_ctx
        chosen_val = presets[idx][1]
        if chosen_val is None:
            raw_in = cockpit.tui.input("Enter context length (e.g. 32k, 256k, 1m, 262144)", default=str(default_ctx))
            parsed = parse_context_length(raw_in)
            chosen_val = parsed if parsed else default_ctx

    cfg_mgr.set_model_context_limit(provider, model, chosen_val)
    return chosen_val


def _run_provider_wizard(
    cfg_mgr: ConfigManager,
    cockpit: AgentCockpit,
    agent: Optional[FrontierAgent] = None,
    preset_provider: Optional[str] = None,
    preset_base: Optional[str] = None,
) -> bool:
    """Interactive provider, custom endpoint URL, API key & live model selection wizard."""
    provider_labels = [
        "gemini       Google Gemini API",
        "openai       OpenAI Platform",
        "anthropic    Anthropic Claude API",
        "openrouter   OpenRouter Multi-Model Gateway",
        "deepseek     DeepSeek API",
        "groq         Groq Fast Inference",
        "nvidia       NVIDIA NIM API (integrate.api.nvidia.com)",
        "ollama       Local Ollama (Offline / No Key)",
        "custom       Custom Endpoint URL (vLLM / LM Studio / Proxy / Mistral / Together)",
    ]

    with cockpit.alt_screen():
        if preset_provider:
            prov = preset_provider.strip().lower()
        else:
            default_idx = 0
            if agent and agent.router.active_provider in ALL_PROVIDERS:
                default_idx = ALL_PROVIDERS.index(agent.router.active_provider)
            chosen = cockpit.select_menu("Choose LLM Provider", [style(p, fg=cockpit.theme.subheads) for p in provider_labels], default_index=default_idx)
            if chosen is None:
                print(style("  Cancelled provider setup.\n", fg=cockpit.theme.warning))
                return False
            prov = provider_labels[chosen].split()[0]

        existing_base = preset_base or cfg_mgr.resolve_api_base(prov) or DEFAULT_BASES.get(prov, "")
        new_base: Optional[str] = preset_base
        if prov in ("custom", "ollama") and not preset_base:
            hint_ex = "http://localhost:11434" if prov == "ollama" else "http://localhost:8000/v1"
            while True:
                url_in = cockpit.tui.input(f"Endpoint Base URL (e.g. {hint_ex})", default=existing_base)
                candidate = url_in.strip() or existing_base
                if candidate.startswith(("http://", "https://")):
                    new_base = candidate.rstrip("/")
                    break
                print(style("  ! URL must start with http:// or https:// (use the next prompt for API keys).", fg=cockpit.theme.warning))
        elif new_base and not new_base.startswith(("http://", "https://")):
            print(style(f"  ! Invalid endpoint URL '{new_base}' — must begin with http:// or https://.\n", fg=cockpit.theme.error))
            return False

        existing_key = cfg_mgr.resolve_api_key(prov)
        new_key: Optional[str] = None
        if prov != "ollama":
            cur_hint = f" [current: {mask_secret(existing_key)} — Enter to keep]" if existing_key else (" [optional for local]" if prov == "custom" else " [Ctrl+V to paste]")
            entered_key = _read_secret_or_line(f"  {style('❯', fg=cockpit.theme.info, bold=True)} API Key for {prov}{cur_hint}: ")
            if entered_key:
                new_key = entered_key

        chosen_model = _fetch_and_pick_model(
            cfg_mgr=cfg_mgr,
            cockpit=cockpit,
            provider=prov,
            api_key=new_key if new_key is not None else existing_key,
            api_base=new_base or existing_base,
            current_model=agent.router.active_model if (agent and agent.router.active_provider == prov) else "",
        )

    if not chosen_model:
        print(style("  Cancelled provider setup.\n", fg=cockpit.theme.warning))
        return False

    chosen_ctx = _choose_model_context_length(cfg_mgr, cockpit, prov, chosen_model, only_if_unset=False)
    cfg_mgr.set_provider_config(
        provider=prov,
        api_key=new_key,
        api_base=new_base,
        model=chosen_model,
        set_default=True,
    )
    if agent is not None:
        agent.router.switch_model(
            provider=prov,
            model=chosen_model,
            api_base=new_base,
            api_key=new_key,
            persist=True,
        )
        agent.sync_context_limit()

    eff_base = cfg_mgr.resolve_api_base(prov, new_base)
    print(style(f"\n  ✓ Active Provider: {prov} ({eff_base or 'default'})", fg=cockpit.theme.success, bold=True))
    print(style(f"  ✓ Active Model:    {chosen_model}", fg=cockpit.theme.success, bold=True))
    print(style(f"  ✓ Context Limit:   {format_context_length(chosen_ctx)} (auto-compact @ 80%)\n", fg=cockpit.theme.success, bold=True))
    return True


def _resolve_media_path(raw_path: str, workspace: Path) -> Optional[Path]:
    return resolve_media_path(raw_path, workspace)


def _parse_attachments_from_prompt(prompt: str, workspace: Path) -> tuple[str, List[Attachment]]:
    """Extract @mentions and dragged/quoted local image, audio, video, PDF, or file paths."""
    return extract_media_attachments(prompt, workspace, strip_media_tokens=False, keep_at_mentions=True)


def handle_slash_command(
    raw_cmd: str,
    agent: FrontierAgent,
    cockpit: AgentCockpit,
    staged_attachments: Optional[List[Attachment]] = None,
) -> tuple[bool, Optional[str]]:
    """
    Execute interactive slash command cleanly.
    Returns (should_continue_repl, optional_prompt_to_send_to_agent).
    """
    parts = raw_cmd.strip().split(maxsplit=1)
    cmd = parts[0].lower()
    arg = parts[1].strip() if len(parts) > 1 else ""

    if cmd in ("/exit", "/quit", "/q"):
        print(style("\nSaving session trace and exiting FrontierAgent. Goodbye!\n", fg=cockpit.theme.dim))
        return False, None

    if cmd in ("/help", "/?"):
        cockpit.show_shortcuts_help()
        return True, None

    if cmd == "/paste":
        if staged_attachments is None:
            print(style("  ! Clipboard staging is only available in interactive mode.\n", fg=cockpit.theme.warning))
            return True, None
        atts, clip_txt = capture_clipboard_attachment(agent.workspace)
        candidates = list(atts)
        if not candidates and clip_txt:
            _, candidates = extract_media_attachments(clip_txt, agent.workspace, strip_media_tokens=False)
        seen_p = {a.path for a in staged_attachments if a.path}
        added = 0
        for att in candidates:
            if not att.path or att.path not in seen_p:
                staged_attachments.append(att)
                added += 1
                if att.path:
                    seen_p.add(att.path)
        if not added:
            if clip_txt:
                print(style("  ! Clipboard contains text rather than an image/media file. Type your message directly or pass `/attach <path>`.\n", fg=cockpit.theme.dim))
            else:
                print(style("  ! Clipboard does not currently contain a screenshot or media file.\n", fg=cockpit.theme.dim))
        return True, None

    if cmd in ("/attach", "/media"):
        if staged_attachments is None:
            print(style("  ! Attachment staging is only available in interactive mode.\n", fg=cockpit.theme.warning))
            return True, None
        if not arg or arg.lower() == "list":
            if not staged_attachments:
                print(style("  Usage: /attach <file_or_media_path> [more files...] (supports images, audio, video, PDF, text)\n", fg=cockpit.theme.dim))
            else:
                print(style(f"  Staged: {format_attachments_summary(staged_attachments)}", fg=cockpit.theme.info))
                for att in staged_attachments:
                    print(f"    • [{att.media_kind.upper()}] {att.label} ({att.mime_type}, {att.size_human})")
                print()
            return True, None
        if arg.lower() == "clear":
            staged_attachments.clear()
            print(style("  ✓ Cleared staged attachments.\n", fg=cockpit.theme.success))
            return True, None
        import shlex
        try:
            tokens = shlex.split(arg, posix=False)
        except ValueError:
            tokens = arg.split()
        seen_p = {a.path for a in staged_attachments if a.path}
        for tok in tokens:
            cand = _resolve_media_path(tok, agent.workspace)
            if cand:
                if str(cand) not in seen_p:
                    staged_attachments.append(Attachment.from_path(str(cand)))
                    seen_p.add(str(cand))
            else:
                print(style(f"  ! File not found: {tok}", fg=cockpit.theme.warning))
        return True, None

    if cmd == "/clear":
        agent.clear()
        print(style("  ✓ Conversation context cleared (FRONTIER.md & episodic memory retained).\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/init":
        hydrate_frontier_home(agent.config_mgr.home, force=False)
        fpath = initialize_frontier_md(agent.workspace)
        agent.skills.discover()
        agent.refresh_system_prompt()
        print(style(f"  ✓ Created {fpath.name} and hydrated ~/.frontier defaults cleanly.\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/compact":
        n = agent.compact()
        print(style(f"  ✓ Compacted {n} historical messages. Context usage: {int(agent.memory.context_usage_ratio * 100)}%\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/undo":
        res = agent.undo()
        if res.get("success"):
            reverted = res.get("reverted_files", [])
            deleted = res.get("deleted_files", [])
            print(style(f"  ✓ Reverted checkpoint {res.get('checkpoint_id')} ({len(reverted)} restored, {len(deleted)} removed).\n", fg=cockpit.theme.success))
        else:
            print(style(f"  ! {res.get('error', 'No checkpoints to revert.')}\n", fg=cockpit.theme.warning))
        return True, None

    if cmd == "/checkpoints":
        cps = agent.list_checkpoints()
        if not cps:
            print(style("  (No checkpoints saved yet in this session.)\n", fg=cockpit.theme.dim))
        else:
            print(cockpit.md.render("### Saved Session Checkpoints\n"))
            for cp in cps[-10:]:
                print(f"  • {style(cp['checkpoint_id'], fg=cockpit.theme.info, bold=True)} — {cp['label']} ({cp['file_count']} files)")
            print()
        return True, None

    if cmd == "/diff":
        diff_txt = agent.tools.ws_tools.git_diff()
        print(cockpit.md.render(f"```diff\n{diff_txt}\n```"))
        return True, None

    if cmd == "/verify":
        test_cmd = arg or agent.tools.detect_test_command()
        print(style(f"  Running verification gate ({test_cmd or 'syntax check only'})...", fg=cockpit.theme.info))
        report = agent.tools.verifier.verify_change(
            modified_files=agent.memory.session.modified_files,
            test_command=test_cmd,
            cwd=str(agent.workspace),
        )
        badge = style("PASSED", fg=cockpit.theme.success, bold=True) if report.passed else style("FAILED", fg=cockpit.theme.error, bold=True)
        print(f"  Verification: {badge}")
        if report.diagnostics:
            print(style(report.diagnostics[:1000], fg=cockpit.theme.warning))
        print()
        return True, None

    if cmd == "/search":
        if not arg:
            print(style("  Usage: /search <query>\n", fg=cockpit.theme.warning))
            return True, None
        print(style(f"  Searching live web via SearchHarnes: {arg}...", fg=cockpit.theme.info))
        results = agent.tools.search_engine.search(arg, max_results=4)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] {style(r.title, fg=cockpit.theme.subheads, bold=True)}")
            print(f"      {style(r.url, fg=cockpit.theme.info)}")
            print(f"      {style(r.snippet[:160], fg=cockpit.theme.dim)}")
        if results:
            summary_src = "\n".join(f"[{r.title}] {r.snippet} ({r.url})" for r in results)
            agent.memory.add_evidence(f"search:{arg}", summary_src)
        print()
        return True, None

    if cmd == "/ground":
        if arg.lower() in ("on", "true", "1"):
            agent.config.enable_grounding = True
        elif arg.lower() in ("off", "false", "0"):
            agent.config.enable_grounding = False
        else:
            agent.config.enable_grounding = not agent.config.enable_grounding
        state = "ON" if agent.config.enable_grounding else "OFF"
        print(style(f"  ✓ GroundAnchor auto-verification: {state}\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/effort":
        if arg:
            try:
                agent.config.effort = EffortLevel(arg.lower())
            except ValueError:
                print(style("  Valid effort tiers: low, medium, high, xhigh\n", fg=cockpit.theme.warning))
                return True, None
        else:
            agent.config.effort = EffortLevel.cycle(agent.config.effort)
        print(style(f"  ✓ Reasoning effort set to: {agent.config.effort.value}\n", fg=cockpit.theme.success))
        return True, None

    if cmd in ("/provider", "/setup"):
        _run_provider_wizard(agent.config_mgr, cockpit, agent=agent, preset_provider=arg or None)
        return True, None

    if cmd in ("/key", "/apikey"):
        parts_k = arg.split(maxsplit=1) if arg else []
        if len(parts_k) == 2:
            prov_k, secret_k = parts_k[0].lower(), parts_k[1].strip()
            agent.config_mgr.set_provider_config(provider=prov_k, api_key=secret_k, set_default=True)
            agent.router.switch_model(prov_k, api_key=secret_k)
            print(style(f"  ✓ Saved API key ({mask_secret(secret_k)}) for '{prov_k}' -> model '{agent.router.active_model}'.\n", fg=cockpit.theme.success))
            return True, None

        if len(parts_k) == 1 and parts_k[0].lower() in ALL_PROVIDERS:
            prov_k = parts_k[0].lower()
            sec = _read_secret_or_line(f"  🔑 Enter API Key for {prov_k}: ")
            if sec:
                agent.config_mgr.set_provider_config(provider=prov_k, api_key=sec, set_default=True)
                agent.router.switch_model(prov_k, api_key=sec)
                print(style(f"  ✓ Saved API key ({mask_secret(sec)}) for '{prov_k}'.\n", fg=cockpit.theme.success))
            return True, None

        # No valid args: run clean alternate-screen key manager so scrollback stays spotless
        if sys.stdin.isatty():
            updated_msg: Optional[str] = None
            with cockpit.alt_screen():
                rows = ["| Provider | API Key | Endpoint Base |", "| :--- | :--- | :--- |"]
                for p_name in ALL_PROVIDERS:
                    k_val = agent.config_mgr.resolve_api_key(p_name)
                    b_val = agent.config_mgr.resolve_api_base(p_name) or "(not set)"
                    rows.append(f"| `{p_name}` | {mask_secret(k_val)} | {b_val} |")
                print(cockpit.md.render("### Configured Providers & Keys\n\n" + "\n".join(rows)))
                opts = [style(p, fg=cockpit.theme.subheads) for p in ALL_PROVIDERS] + [style("Cancel", fg=MUTED_GREY)]
                pick = cockpit.select_menu("Select provider to enter/update API key", opts, default_index=0)
                if pick is not None and pick < len(ALL_PROVIDERS):
                    prov_k = ALL_PROVIDERS[pick]
                    sec = _read_secret_or_line(f"  🔑 Enter API Key for {prov_k}: ")
                    if sec:
                        agent.config_mgr.set_provider_config(provider=prov_k, api_key=sec, set_default=True)
                        agent.router.switch_model(prov_k, api_key=sec)
                        updated_msg = f"  ✓ Updated key for '{prov_k}' and activated {agent.router.active_model}.\n"
            if updated_msg:
                print(style(updated_msg, fg=cockpit.theme.success))
        else:
            rows = ["| Provider | API Key | Endpoint Base |", "| :--- | :--- | :--- |"]
            for p_name in ALL_PROVIDERS:
                k_val = agent.config_mgr.resolve_api_key(p_name)
                b_val = agent.config_mgr.resolve_api_base(p_name) or "(not set)"
                rows.append(f"| `{p_name}` | {mask_secret(k_val)} | {b_val} |")
            print(cockpit.md.render("### Configured Providers & Keys\n\n" + "\n".join(rows)))
        return True, None

    if cmd in ("/endpoint", "/custom"):
        ep_parts = arg.split(maxsplit=1) if arg else []
        ep_url = ep_parts[0] if ep_parts else None
        ep_key = ep_parts[1].strip() if len(ep_parts) == 2 else None
        if ep_key:
            agent.config_mgr.set_provider_config("custom", api_key=ep_key, api_base=ep_url, set_default=False)
        _run_provider_wizard(agent.config_mgr, cockpit, agent=agent, preset_provider="custom", preset_base=ep_url)
        return True, None

    if cmd == "/models":
        prov = agent.router.active_provider
        if prov == "unconfigured":
            print(style("  ! No active provider configured yet. Run `/provider` or `/endpoint` first.\n", fg=cockpit.theme.warning))
            return True, None
        key = agent.config_mgr.resolve_api_key(prov, agent.config.api_key)
        base = agent.config_mgr.resolve_api_base(prov, agent.config.api_base)
        print(style(f"  Fetching live model catalog from {prov} ({base or 'default'})...", fg=cockpit.theme.info))
        models, err = fetch_endpoint_models(prov, api_key=key, api_base=base)
        if models:
            agent.config_mgr.save_discovered_context_limits(prov, models)
        if err:
            print(style(f"  ! {err}\n", fg=cockpit.theme.warning))
        else:
            _render_models_table(cockpit, prov, base or "", models, active_model=agent.router.active_model, filter_text=arg)
        return True, None

    if cmd == "/model":
        if not arg:
            prov = agent.router.active_provider
            if prov == "unconfigured":
                _run_provider_wizard(agent.config_mgr, cockpit, agent=agent)
                return True, None
            if prov not in ("ollama", "custom") and not agent.config_mgr.resolve_api_key(prov, agent.config.api_key) and sys.stdin.isatty():
                sec = _read_secret_or_line(f"  {style('❯', fg=cockpit.theme.info, bold=True)} API Key for {prov} [Ctrl+V to paste]: ")
                if sec:
                    agent.config_mgr.set_provider_config(provider=prov, api_key=sec, set_default=False)
            picked = _fetch_and_pick_model(
                cfg_mgr=agent.config_mgr,
                cockpit=cockpit,
                provider=prov,
                api_key=agent.config.api_key,
                api_base=agent.config.api_base,
                current_model=agent.router.active_model,
            )
            if picked:
                _choose_model_context_length(agent.config_mgr, cockpit, prov, picked, only_if_unset=False)
                agent.router.switch_model(prov, model=picked)
                ctx_lim = agent.sync_context_limit()
                print(style(f"  ✓ Switched to {agent.router.active_provider}:{agent.router.active_model} ({format_context_length(ctx_lim)}, auto-compact @ 80%)\n", fg=cockpit.theme.success))
        elif ":" in arg:
            # Handle both `provider:model` and Ollama tags like `qwen2.5:14b` when left half is a known provider
            head, tail = arg.split(":", 1)
            if head.lower() in ALL_PROVIDERS:
                agent.router.switch_model(head.lower(), tail)
            else:
                agent.router.switch_model(agent.router.active_provider, arg)
            _choose_model_context_length(agent.config_mgr, cockpit, agent.router.active_provider, agent.router.active_model, only_if_unset=True)
            ctx_lim = agent.sync_context_limit()
            print(style(f"  ✓ Switched to {agent.router.active_provider}:{agent.router.active_model} ({format_context_length(ctx_lim)})\n", fg=cockpit.theme.success))
        elif arg.lower() in ALL_PROVIDERS:
            prov_t = arg.lower()
            if prov_t not in ("ollama", "custom") and not agent.config_mgr.resolve_api_key(prov_t) and sys.stdin.isatty():
                sec = _read_secret_or_line(f"  {style('❯', fg=cockpit.theme.info, bold=True)} API Key for {prov_t} [Ctrl+V to paste]: ")
                if sec:
                    agent.config_mgr.set_provider_config(provider=prov_t, api_key=sec, set_default=False)
            picked = _fetch_and_pick_model(cfg_mgr=agent.config_mgr, cockpit=cockpit, provider=prov_t)
            if picked:
                _choose_model_context_length(agent.config_mgr, cockpit, prov_t, picked, only_if_unset=False)
            agent.router.switch_model(prov_t, model=picked)
            ctx_lim = agent.sync_context_limit()
            print(style(f"  ✓ Switched to {agent.router.active_provider}:{agent.router.active_model} ({format_context_length(ctx_lim)})\n", fg=cockpit.theme.success))
        else:
            prov = agent.router.active_provider
            if prov == "unconfigured":
                print(style("  ! Choose provider first with `/provider` or pass `/model provider:model_id`.\n", fg=cockpit.theme.warning))
                return True, None
            agent.router.switch_model(prov, model=arg)
            _choose_model_context_length(agent.config_mgr, cockpit, prov, agent.router.active_model, only_if_unset=True)
            ctx_lim = agent.sync_context_limit()
            print(style(f"  ✓ Switched to {agent.router.active_provider}:{agent.router.active_model} ({format_context_length(ctx_lim)})\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/skills":
        skills = agent.skills.list_skills()
        if arg.startswith("pin "):
            sk_name = arg[4:].strip()
            if agent.skills.pin_skill(sk_name):
                agent.refresh_system_prompt()
                print(style(f"  ✓ Pinned skill '{sk_name}' into active instructions.\n", fg=cockpit.theme.success))
            else:
                print(style(f"  ! Skill '{sk_name}' not found.\n", fg=cockpit.theme.warning))
            return True, None
        if arg.startswith("unpin "):
            sk_name = arg[6:].strip()
            if agent.skills.unpin_skill(sk_name):
                agent.refresh_system_prompt()
                print(style(f"  ✓ Unpinned skill '{sk_name}'.\n", fg=cockpit.theme.success))
            else:
                print(style(f"  ! Skill '{sk_name}' is not pinned.\n", fg=cockpit.theme.warning))
            return True, None
        if arg.startswith("install "):
            src_raw = arg[8:].strip().strip("\"'")
            if not src_raw:
                print(style("  Usage: /skills install <path-to-skill-dir>\n", fg=cockpit.theme.warning))
                return True, None
            try:
                installed = agent.skills.install_skill(Path(src_raw).expanduser())
                agent.refresh_system_prompt()
                print(style(f"  ✓ Installed skill '{installed.name}' into {agent.skills.frontier_skills_dir}\n", fg=cockpit.theme.success))
            except Exception as exc:
                print(style(f"  ! Failed to install skill: {exc}\n", fg=cockpit.theme.error))
            return True, None
        if arg.startswith("show "):
            sk_name = arg[5:].strip()
            data = agent.skills.load_skill_content(sk_name)
            if not data.get("success"):
                print(style(f"  ! {data.get('error', 'Skill not found.')}\n", fg=cockpit.theme.warning))
            else:
                print(cockpit.md.render(f"### Skill: `{data['name']}`\n\n`{data['path']}`\n\n{data['instructions'][:4000]}"))
            return True, None
        print(style(f"  Skills root: {agent.skills.frontier_skills_dir}", fg=MUTED_GREY))
        if not skills:
            print(style("  (No SKILL.md modules found.)\n", fg=cockpit.theme.dim))
        else:
            rows = ["| Skill | Status | Scripts | Description |", "| :--- | :--- | :--- | :--- |"]
            for sk in skills:
                status_tag = "`PINNED`" if sk.name in agent.skills.pinned_skills else (
                    "auto-used" if sk.name in agent.skills.used_skills else "discovered"
                )
                scr = str(len(sk.scripts)) if sk.scripts else "-"
                rows.append(f"| `{sk.name}` | {status_tag} | {scr} | {' '.join(sk.description.split())[:62]} |")
            print(cockpit.md.render("\n".join(rows)))
        return True, None

    if cmd == "/mcp":
        sub_arg = arg.strip()
        if sub_arg == "reload":
            errs = agent.mcp.reload()
            summary = agent.mcp.status_summary()
            print(style(f"  ✓ Reloaded {len(summary)} MCP server(s).\n", fg=cockpit.theme.success))
            for k, v in errs.items():
                print(style(f"  ! {k}: {v}", fg=cockpit.theme.warning))
            return True, None
        if sub_arg.startswith("add "):
            import shlex
            parts = shlex.split(sub_arg[4:].strip())
            if len(parts) < 2:
                print(style("  Usage: /mcp add <name> <url-or-command> [args...]\n", fg=cockpit.theme.warning))
                return True, None
            srv_name, first_target, *rest_args = parts
            if first_target.startswith(("http://", "https://")):
                cfg_p = save_mcp_server(agent.config_mgr.home, agent.workspace, srv_name, url=first_target)
            else:
                cfg_p = save_mcp_server(agent.config_mgr.home, agent.workspace, srv_name, command=first_target, args=rest_args)
            errs = agent.mcp.reload()
            print(style(f"  ✓ Saved MCP server '{srv_name}' to {cfg_p}\n", fg=cockpit.theme.success))
            if srv_name in errs:
                print(style(f"  ! Connection warning: {errs[srv_name]}\n", fg=cockpit.theme.warning))
            return True, None
        if sub_arg.startswith(("remove ", "rm ")):
            srv_name = sub_arg.split(None, 1)[1].strip()
            ok = remove_mcp_server(agent.config_mgr.home, agent.workspace, srv_name)
            agent.mcp.reload()
            msg_col = cockpit.theme.success if ok else cockpit.theme.warning
            print(style(f"  {'✓ Removed' if ok else '! Not found:'} '{srv_name}'\n", fg=msg_col))
            return True, None
        if sub_arg.startswith(("disable ", "enable ")):
            act, srv_name = sub_arg.split(None, 1)
            ok = set_mcp_server_disabled(agent.config_mgr.home, agent.workspace, srv_name.strip(), disabled=(act == "disable"))
            agent.mcp.reload()
            msg_col = cockpit.theme.success if ok else cockpit.theme.warning
            print(style(f"  {'✓ Updated' if ok else '! Not found:'} '{srv_name.strip()}'\n", fg=msg_col))
            return True, None

        agent.mcp.ensure_connected()
        summary = agent.mcp.status_summary()
        cfg_file = agent.config_mgr.home / "mcp.json"
        print(style(f"  MCP config: {cfg_file}", fg=MUTED_GREY))
        if not summary:
            print(style("  (No MCP servers configured. Add one with `/mcp add <name> <command-or-url>`.)\n", fg=cockpit.theme.dim))
        else:
            rows = ["| Server | Transport | Status | Tools | Target |", "| :--- | :--- | :--- | :--- | :--- |"]
            for s in summary:
                st = "disabled" if s["disabled"] else ("connected" if s["connected"] else "error")
                rows.append(f"| `{s['name']}` | `{s['transport']}` | {st} | {s['tools']} | `{str(s['target'])[:44]}` |")
            print(cockpit.md.render("\n".join(rows)))
        return True, None

    if cmd == "/steps":
        if not arg:
            print(style(f"  Current max steps per turn: {agent.config.max_steps} (usage: /steps <n>)\n", fg=cockpit.theme.info))
            return True, None
        try:
            n_steps = max(1, min(500, int(arg.strip())))
        except ValueError:
            print(style(f"  ! Invalid step count '{arg}'. Pass an integer like `/steps 60`.\n", fg=cockpit.theme.warning))
            return True, None
        agent.config.max_steps = n_steps
        agent.loop.circuit.max_steps = n_steps
        agent.config_mgr.set_max_steps(n_steps)
        print(style(f"  ✓ Max steps per turn set to {n_steps} (saved).\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/theme":
        if arg in THEMES:
            cockpit.set_theme(arg)
            print(style(f"  ✓ Theme switched to '{arg}'.\n", fg=cockpit.theme.success))
        else:
            print(style(f"  Available themes: {', '.join(THEMES.keys())}\n", fg=cockpit.theme.warning))
        return True, None

    if cmd == "/stats":
        last_turn = agent.memory.completed_turns[-1] if agent.memory.completed_turns else None
        ctx_pct = int(agent.memory.context_usage_ratio * 100)
        card = cockpit.tui.metrics(
            model=f"{agent.router.active_provider}:{agent.router.active_model}",
            latency_s=last_turn.duration_s if last_turn else 0.0,
            prompt_tokens=last_turn.prompt_tokens if last_turn else 0,
            completion_tokens=last_turn.completion_tokens if last_turn else 0,
            cost_usd=agent.total_cost_usd,
        )
        print(card)
        from loopcircuit import CircuitState
        c_label = "NORMAL" if agent.loop.circuit.state == CircuitState.CLOSED else agent.loop.circuit.state.value.upper()
        print(
            cockpit.tui.hud(
                steps=str(len(agent.memory.completed_turns)),
                cost=f"${agent.total_cost_usd:.4f}",
                memory=f"{ctx_pct}%",
                circuit=c_label,
                grounded="ON" if agent.config.enable_grounding else "OFF",
            )
        )
        print()
        return True, None

    if cmd == "/btw":
        question = arg
        if not question and sys.stdin.isatty():
            question = cockpit.tui.input("Quick /btw side question").strip()
            if sys.stdout.isatty():
                erase_terminal_rows(1)
        if not question:
            print(style("  Usage: /btw <quick side question>\n", fg=cockpit.theme.warning))
            return True, None
        ans = agent.btw(question)
        print(cockpit.md.render(f"### /btw Side Answer\n\n{ans}"))
        return True, None

    if cmd in ("/resume", "/sessions"):
        sessions = agent.list_saved_sessions()
        if not sessions:
            print(style("  (No previous sessions saved yet. Complete at least one turn first.)\n", fg=MUTED_GREY))
            return True, None

        picked: Optional[Dict[str, Any]] = None
        if arg:
            # Allow `/resume <id_prefix>` or `/resume <1-based-index>`
            if arg.isdigit() and 1 <= int(arg) <= len(sessions):
                picked = sessions[int(arg) - 1]
            else:
                for s in sessions:
                    if s["session_id"].startswith(arg) or arg in s["session_id"]:
                        picked = s
                        break
            if picked is None:
                print(style(f"  ! No saved session matching '{arg}'.\n", fg=cockpit.theme.warning))
                return True, None
        elif sys.stdin.isatty():
            opts: List[str] = []
            for idx_s, s in enumerate(sessions[:12], 1):
                ts_str = time.strftime("%Y-%m-%d %H:%M", time.localtime(s["updated_at"]))
                prev = (s["preview"] or "").replace("\n", " ")[:44]
                if len(s["preview"] or "") > 44:
                    prev += "..."
                meta = f"{s['turn_count']} turns · {s['model'] or s['provider'] or 'model'}"
                opts.append(
                    f"{style(f'{idx_s}.', fg=cockpit.theme.info, bold=True)} "
                    f"{style(ts_str, fg=MUTED_GREY)}  {style(prev, fg=cockpit.theme.subheads)}  "
                    f"{style(f'({meta})', fg=MUTED_GREY)}"
                )
            opts.append(style("Cancel", fg=MUTED_GREY))
            sel = cockpit.select_menu(f"Resume Past Session ({len(sessions)} available)", opts, default_index=0)
            if sel is None or sel >= min(len(sessions), 12):
                return True, None
            picked = sessions[sel]
        else:
            picked = sessions[0]

        meta = agent.resume_session(Path(picked["path"]))
        if meta.get("provider") in ALL_PROVIDERS and meta.get("model"):
            try:
                agent.router.switch_model(meta["provider"], model=meta["model"])
            except Exception:
                pass
        print(
            style(
                f"  ✓ Resumed session {agent.memory.session_id} "
                f"({len(agent.memory.completed_turns)} turns, {len(agent.memory.messages) - 1} messages · \"{picked['preview'][:50]}\")\n",
                fg=cockpit.theme.success,
            )
        )
        return True, None

    if cmd == "/rewind":
        rps = agent.memory.rewind_points
        if not rps:
            print(style("  (No completed prompts in this session yet to rewind.)\n", fg=MUTED_GREY))
            return True, None

        recent = rps[-5:]
        target_rp = None
        if arg and arg.isdigit():
            t_num = int(arg)
            for rp in rps:
                if rp.turn_number == t_num:
                    target_rp = rp
                    break
            if target_rp is None and 1 <= t_num <= len(recent):
                target_rp = recent[t_num - 1]
            if target_rp is None:
                print(style(f"  ! Turn #{t_num} not found in recent prompts.\n", fg=cockpit.theme.warning))
                return True, None
        elif sys.stdin.isatty():
            opts = []
            for rp in recent:
                preview = " ".join(rp.user_prompt.split())[:48]
                if len(rp.user_prompt.strip()) > 48:
                    preview += "..."
                if rp.lines_added or rp.lines_removed:
                    diff_badge = (
                        f"{style(f'+{rp.lines_added}', fg=cockpit.theme.success, bold=True)} "
                        f"{style(f'-{rp.lines_removed}', fg=cockpit.theme.error, bold=True)}"
                    )
                    if rp.files_touched:
                        diff_badge += f" {style(f'({len(rp.files_touched)} file)', fg=MUTED_GREY)}"
                elif rp.commands_run:
                    diff_badge = style(f"({len(rp.commands_run)} cmd)", fg=cockpit.theme.warning)
                else:
                    diff_badge = style("(no file changes)", fg=MUTED_GREY)

                opts.append(
                    f"{style(f'#{rp.turn_number}', fg=cockpit.theme.info, bold=True)}  "
                    f"{style(preview, fg=cockpit.theme.subheads)}   {diff_badge}"
                )
            opts.append(style("Cancel (keep current state)", fg=MUTED_GREY))
            sel = cockpit.select_menu(
                "Rewind chat & workspace edits to BEFORE which prompt? (last 5 prompts)",
                opts,
                default_index=max(0, len(recent) - 1),
            )
            if sel is None or sel >= len(recent):
                return True, None
            target_rp = recent[sel]
        else:
            target_rp = recent[-1]

        res = agent.rewind_to(target_rp.turn_number)
        if not res.get("success"):
            print(style(f"  ! {res.get('error', 'Rewind failed.')}\n", fg=cockpit.theme.warning))
            return True, None

        rev_n = len(res.get("reverted_files", []))
        del_n = len(res.get("deleted_files", []))
        print(
            style(
                f"  ✓ Rewound {res['rewound_turns']} prompt(s) back to before #{res['target_turn_number']} "
                f"({rev_n} file(s) restored, {del_n} deleted · "
                f"+{res['lines_reverted_added']}/-{res['lines_reverted_removed']} lines undone)\n",
                fg=cockpit.theme.success,
            )
        )
        cmds_ran = res.get("commands_that_ran") or []
        if cmds_ran:
            print(style(f"  ! Note: {len(cmds_ran)} shell command(s) ran during rewound turns ({', '.join(cmds_ran[:3])}); external side effects outside tracked files are not auto-undone.\n", fg=cockpit.theme.warning))
        return True, None

    if cmd in ("/run-command", "/run", "/sh"):
        shell_cmd = arg
        if not shell_cmd and sys.stdin.isatty():
            shell_cmd = cockpit.tui.input("Command to execute in workspace").strip()
            if sys.stdout.isatty():
                erase_terminal_rows(1)
        if not shell_cmd:
            print(style("  Usage: /run-command <shell command> (or `!command`)\n", fg=cockpit.theme.warning))
            return True, None
        ok, out, err, rec = agent.run_direct_command(shell_cmd)
        badge = style("✓", fg=cockpit.theme.success, bold=True) if ok else style("✗", fg=cockpit.theme.error, bold=True)
        print(f"  {badge} {style('$ ' + shell_cmd, fg=cockpit.theme.subheads, bold=True)} {style(f'[{rec.duration_ms:.0f}ms]', fg=MUTED_GREY)}")
        body = (out or err or "").strip()
        if body:
            print(body)
        print()
        return True, None

    if cmd == "/mode":
        if not arg:
            print(style(f"  Current autonomy mode: {agent.config.mode.value} — {agent.config.mode.description}\n", fg=cockpit.theme.info))
            return True, None
        try:
            agent.config.mode = AutonomyMode(arg.lower())
            print(style(f"  ✓ Switched mode to: {agent.config.mode.value}\n", fg=cockpit.theme.success))
        except ValueError:
            print(style("  Valid modes: safe, auto, plan, yolo\n", fg=cockpit.theme.warning))
        return True, None

    if cmd == "/copy":
        ans = next((t.final_answer for t in reversed(agent.memory.completed_turns) if t.final_answer), "")
        if not ans:
            print(style("  (No assistant response in this session yet to copy.)\n", fg=MUTED_GREY))
            return True, None
        if copy_text_to_clipboard(ans):
            print(style(f"  ✓ Copied latest response ({len(ans)} chars) to clipboard.\n", fg=cockpit.theme.success))
        else:
            print(style("  ! Could not access OS clipboard cleanly.\n", fg=cockpit.theme.warning))
        return True, None

    if cmd == "/export":
        exp_dir = agent.workspace / ".frontier" / "exports"
        exp_dir.mkdir(parents=True, exist_ok=True)
        out_path = Path(arg) if arg else (exp_dir / f"{agent.memory.session_id}.md")
        if not out_path.is_absolute():
            out_path = (agent.workspace / out_path).resolve()
        md_lines = [
            f"# FrontierAgent Session `{agent.memory.session_id}`",
            f"- Model: `{agent.router.active_provider}:{agent.router.active_model}`",
            f"- Workspace: `{agent.workspace}`",
            f"- Total Cost: `${agent.total_cost_usd:.4f}` | Turns: `{len(agent.memory.completed_turns)}`",
            "",
        ]
        for idx_t, t in enumerate(agent.memory.completed_turns, 1):
            md_lines.append(f"## Turn {idx_t}: {t.user_prompt}")
            if t.actions:
                md_lines.append("**Actions:** " + ", ".join(f"`{a.tool_name}` ({a.summary})" for a in t.actions))
            if t.final_answer:
                md_lines.append("\n" + t.final_answer + "\n")
        out_path.write_text("\n".join(md_lines), encoding="utf-8")
        print(style(f"  ✓ Exported {len(agent.memory.completed_turns)} turn(s) to {out_path}\n", fg=cockpit.theme.success))
        return True, None

    if cmd == "/context":
        if arg:
            parsed = parse_context_length(arg)
            if parsed:
                agent.config_mgr.set_model_context_limit(agent.router.active_provider, agent.router.active_model, parsed)
                new_lim = agent.sync_context_limit()
                print(style(f"  ✓ Set context limit for {agent.router.active_model} to {format_context_length(new_lim)} (auto-compact @ {int(new_lim * 0.80):,}).\n", fg=cockpit.theme.success))
            else:
                print(style(f"  ! Invalid context limit '{arg}'. Try 32k, 64k, 128k, 256k, 512k, 1m, or exact tokens.\n", fg=cockpit.theme.warning))
            return True, None
        from frontierharness import TokenBudget
        sys_len = len(agent.memory.messages[0].content) if agent.memory.messages else 0
        conv_len = sum(len(m.content) + len(m.thought or "") for m in agent.memory.messages[1:])
        max_tok = max(1, agent.memory.session.budget.max_context_tokens)
        est_sys = TokenBudget.estimate_tokens("x" * sys_len)
        est_conv = TokenBudget.estimate_tokens("x" * conv_len)
        pct = min(100, int(((est_sys + est_conv) / max_tok) * 100))
        files = agent.memory.session.modified_files
        rows = [
            "| Segment | Count / Size | Est. Tokens |",
            "| :--- | :--- | :--- |",
            f"| Active model ceiling | `{agent.router.active_model}` | {format_context_length(max_tok)} (compact @ {int(max_tok * 0.80):,}) |",
            f"| System prompt + skills | {sys_len:,} chars | ~{est_sys:,} |",
            f"| Conversation history | {max(0, len(agent.memory.messages) - 1)} messages | ~{est_conv:,} |",
            f"| Total budget usage | {pct}% of {max_tok:,} | ~{est_sys + est_conv:,} |",
            f"| Tracked modified files | {len(files)} file(s) | {', '.join(files[-4:]) or '-'} |",
        ]
        print(cockpit.md.render("### Context Window Breakdown\n\n" + "\n".join(rows)))
        return True, None

    if cmd == "/cost":
        turns = agent.memory.completed_turns
        if not turns:
            print(style("  (No completed turns yet — cost is $0.0000.)\n", fg=MUTED_GREY))
            return True, None
        rows = ["| Turn | Prompt | Tokens | Duration | Cost |", "| :--- | :--- | :--- | :--- | :--- |"]
        for i, t in enumerate(turns, 1):
            p_prev = " ".join(t.user_prompt.split())[:34].replace("|", "/")
            toks = t.prompt_tokens + t.completion_tokens
            rows.append(f"| #{i} | {p_prev} | {toks:,} | {t.duration_s:.2f}s | ${t.cost_usd:.4f} |")
        rows.append(f"| **Total** | **{len(turns)} turns** | **{agent.total_tokens:,}** | - | **${agent.total_cost_usd:.4f}** |")
        print(cockpit.md.render("### Session Token & Cost Breakdown\n\n" + "\n".join(rows)))
        return True, None

    if cmd == "/history":
        rps = agent.memory.rewind_points
        if not rps:
            print(style("  (No prompts recorded in this session yet.)\n", fg=MUTED_GREY))
            return True, None
        limit = int(arg) if arg.isdigit() and int(arg) > 0 else 15
        rows = ["| # | Prompt | File Changes | Commands |", "| :--- | :--- | :--- | :--- |"]
        for rp in rps[-limit:]:
            prev = " ".join(rp.user_prompt.split())[:48].replace("|", "/")
            chg = f"+{rp.lines_added} / -{rp.lines_removed}" if (rp.lines_added or rp.lines_removed) else "-"
            cmds_s = ", ".join(rp.commands_run[:2]) or "-"
            rows.append(f"| #{rp.turn_number} | {prev} | `{chg}` | `{cmds_s}` |")
        print(cockpit.md.render("### Prompt & Edit History\n\n" + "\n".join(rows)))
        return True, None

    if cmd == "/status":
        prov = agent.router.active_provider
        mod = agent.router.active_model
        base = agent.config_mgr.resolve_api_base(prov, agent.config.api_base) or "default"
        rows = [
            "| Setting | Active Value |",
            "| :--- | :--- |",
            f"| Session ID | `{agent.memory.session_id}` |",
            f"| Provider / Model | `{prov}` : `{mod}` |",
            f"| Endpoint Base | `{base}` |",
            f"| Mode / Effort | `{agent.config.mode.value}` / `{agent.config.effort.value}` |",
            f"| GroundAnchor | `{'ON' if agent.config.enable_grounding else 'OFF'}` |",
            f"| Turns / Checkpoints | {len(agent.memory.completed_turns)} turn(s) / {len(agent.list_checkpoints())} checkpoint(s) |",
        ]
        print(cockpit.md.render("### Active Session Status\n\n" + "\n".join(rows)))
        return True, None

    if cmd == "/doctor":
        ns = argparse.Namespace(workspace=str(agent.workspace))
        cmd_doctor(ns)
        return True, None

    if cmd == "/plan":
        agent.config.mode = AutonomyMode.PLAN
        if arg:
            return True, f"Create a read-only architectural execution plan for: {arg}"
        print(style("  ✓ Switched to PLAN (read-only) mode. Enter your goal below.\n", fg=cockpit.theme.info))
        return True, None

    print(style(f"  Unknown command: {cmd}. Type /help for available commands.\n", fg=cockpit.theme.warning))
    return True, None


def _collect_cli_overrides(args: argparse.Namespace, default_mode: Optional[str] = None) -> Dict[str, Any]:
    overrides: Dict[str, Any] = {}
    if default_mode:
        overrides["mode"] = default_mode
    if getattr(args, "provider", None):
        overrides["provider"] = args.provider
    if getattr(args, "model", None):
        overrides["model"] = args.model
    if getattr(args, "base_url", None):
        overrides["api_base"] = args.base_url
    if getattr(args, "theme", None):
        overrides["theme"] = args.theme
    if getattr(args, "mode", None):
        overrides["mode"] = args.mode
    if getattr(args, "max_steps", None):
        overrides["max_steps"] = max(1, int(args.max_steps))
    if getattr(args, "sandbox", None) == "docker":
        overrides["use_docker"] = True
    if getattr(args, "non_interactive", False):
        overrides["non_interactive"] = True
    return overrides


def cmd_interactive(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    cfg_mgr = ConfigManager()
    overrides = _collect_cli_overrides(args)

    cfg = cfg_mgr.load_config(overrides=overrides)
    cockpit = AgentCockpit(workspace=workspace, theme_name=cfg.theme)

    # Workspace trust prompt on first run (Screenshot 2)
    if not args.yes and not cfg_mgr.is_workspace_trusted(workspace):
        if not cockpit.show_trust_gate():
            print(style("\nExited without granting workspace access.", fg=cockpit.theme.dim))
            return 1
        cfg_mgr.trust_workspace(workspace)

    ui_queue: queue.Queue = queue.Queue()
    steering_queue: queue.Queue = queue.Queue()
    agent_holder: Dict[str, Any] = {}

    def _mode_getter() -> AutonomyMode:
        return agent_holder["agent"].config.mode

    def _mode_setter(new_m: AutonomyMode) -> None:
        agent_holder["agent"].config.mode = new_m

    gate = CockpitApprovalGate(
        cockpit=cockpit,
        mode_getter=_mode_getter,
        mode_setter=_mode_setter,
        ui_queue=ui_queue,
        workspace=agent.workspace,
    )
    agent = FrontierAgent(workspace=workspace, config=cfg, config_mgr=cfg_mgr, approval_gate=gate)
    agent_holder["agent"] = agent

    cockpit.show_welcome(
        version=__version__,
        provider=agent.router.active_provider,
        model=agent.router.active_model,
        effort=agent.config.effort,
        grounding_enabled=agent.config.enable_grounding,
    )

    queued_prompts: List[str] = []
    staged_attachments: List[Attachment] = []
    for fpath in getattr(args, "attach", None) or []:
        cand = _resolve_media_path(fpath, workspace)
        if cand:
            staged_attachments.append(Attachment.from_path(str(cand)))

    while True:
        try:
            if queued_prompts:
                raw_input_text = queued_prompts.pop(0)
                display_prompt: Optional[str] = None
                attachments: List[Attachment] = []
            else:
                def _cycle_mode() -> AutonomyMode:
                    agent.config.mode = AutonomyMode.cycle(agent.config.mode)
                    return agent.config.mode

                def _dismiss_tip() -> None:
                    cockpit.tip_dismissed = True

                raw_input_text, prompt_atts = cockpit.prompt_bar.read_prompt(
                    mode=agent.config.mode,
                    model=agent.router.active_model,
                    effort=agent.config.effort,
                    on_cycle_mode=_cycle_mode,
                    on_toggle_expand=cockpit.toggle_expand_and_redraw,
                    on_dismiss_tip=_dismiss_tip,
                    on_show_shortcuts=cockpit.show_shortcuts_help,
                    initial_attachments=staged_attachments,
                )
                display_prompt = cockpit.prompt_bar.last_display_prompt or None
                cockpit.prompt_bar.last_display_prompt = ""
                attachments = list(prompt_atts)
                staged_attachments.clear()

            if not raw_input_text:
                staged_attachments.extend(attachments)
                continue

            if raw_input_text.startswith("!"):
                raw_input_text = f"/run-command {raw_input_text[1:].strip()}"
                display_prompt = None

            if raw_input_text.startswith("/"):
                staged_attachments.extend(attachments)
                cont, injected = handle_slash_command(
                    raw_input_text, agent, cockpit, staged_attachments=staged_attachments
                )
                if not cont:
                    break
                if not injected:
                    continue
                raw_input_text = injected
                display_prompt = None
                attachments = list(staged_attachments)
                staged_attachments.clear()

            clean_prompt, extra_atts = _parse_attachments_from_prompt(raw_input_text, workspace)
            seen_ids = {a.path for a in attachments if a.path}
            all_atts = list(attachments) + [a for a in extra_atts if a.path not in seen_ids]

            _, leftover = cockpit.execute_turn_interactive(
                agent=agent,
                user_prompt=clean_prompt,
                attachments=all_atts,
                ui_queue=ui_queue,
                steering_queue=steering_queue,
                btw_handler=agent.btw,
                display_prompt=display_prompt,
            )
            if leftover:
                queued_prompts.extend(leftover)
        except KeyboardInterrupt:
            _reset_terminal_modes()
            print(style("\n  Interrupted cleanly — press Esc twice or type /exit to quit.\n", fg=MUTED_GREY))
        except Exception as exc:
            _reset_terminal_modes()
            _print_clean_error(exc, theme=cockpit.theme)

    return 0


def cmd_run(args: argparse.Namespace) -> int:
    workspace = Path(args.workspace).resolve()
    cfg_mgr = ConfigManager()
    overrides = _collect_cli_overrides(args, default_mode="yolo")

    cfg = cfg_mgr.load_config(overrides=overrides)
    cockpit = AgentCockpit(workspace=workspace, theme_name=cfg.theme)
    agent = FrontierAgent(workspace=workspace, config=cfg, config_mgr=cfg_mgr)

    _, extra_atts = _parse_attachments_from_prompt(args.task, workspace)
    cli_atts: List[Attachment] = []
    for fp in getattr(args, "attach", None) or []:
        cand = _resolve_media_path(fp, workspace)
        if cand:
            cli_atts.append(Attachment.from_path(str(cand)))
    all_atts = cli_atts + [a for a in extra_atts if a.path not in {c.path for c in cli_atts if c.path}]

    turn = agent.run(prompt=args.task, attachments=all_atts)
    cockpit._print_turn_completion(args.task, all_atts, turn)

    if args.trace:
        Path(args.trace).write_text(
            json.dumps(
                {
                    "session_id": agent.memory.session_id,
                    "provider": agent.router.active_provider,
                    "model": agent.router.active_model,
                    "modified_files": turn.modified_files,
                    "grounding": turn.grounding.__dict__,
                    "cost_usd": turn.cost_usd,
                    "duration_s": turn.duration_s,
                    "final_answer": turn.final_answer,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    return 0 if not turn.error else 1


def cmd_ask(args: argparse.Namespace) -> int:
    search = SearchHarnes()
    cockpit = AgentCockpit(workspace=Path(args.workspace).resolve())
    results = search.search(args.query, max_results=args.max_results)
    lines = [f"### SearchHarnes Results for: `{args.query}`\n"]
    for i, r in enumerate(results, 1):
        lines.append(f"{i}. **[{r.title}]({r.url})** (`{r.source_engine}`)\n   {r.snippet}")
    md_out = "\n".join(lines)
    print(cockpit.md.render(md_out))
    return 0


def cmd_config(args: argparse.Namespace) -> int:
    cfg_mgr = ConfigManager()
    cockpit = AgentCockpit(workspace=Path(args.workspace).resolve())

    if getattr(args, "show", False):
        cfg = cfg_mgr.load_config()
        prov, mod = cfg_mgr.detect_active_provider(cfg)
        rows = ["| Provider | Key | Custom Base URL | Saved Model |", "| :--- | :--- | :--- | :--- |"]
        for p in ALL_PROVIDERS:
            k = mask_secret(cfg_mgr.resolve_api_key(p))
            b = cfg_mgr.resolve_api_base(p) or "-"
            m = cfg_mgr.resolve_provider_model(p)
            mark = " **" if p == prov else ""
            rows.append(f"| `{p}`{mark} | {k} | {b} | `{m}` |")
        print(cockpit.md.render(f"### FrontierAgent Configuration (`active: {prov}:{mod}`)\n\n" + "\n".join(rows)))
        return 0

    if getattr(args, "provider", None) or getattr(args, "key", None) or getattr(args, "base_url", None) or getattr(args, "model", None):
        prov = getattr(args, "provider", "").lower()
        if not prov:
            cfg = cfg_mgr.load_config()
            prov, _ = cfg_mgr.detect_active_provider(cfg)
            if prov == "unconfigured":
                prov = "custom" if getattr(args, "base_url", None) else "openai"
        cfg_mgr.set_provider_config(
            provider=prov,
            api_key=getattr(args, "key", None),
            api_base=getattr(args, "base_url", None),
            model=getattr(args, "model", None),
            set_default=True,
        )
        eff_base = cfg_mgr.resolve_api_base(prov, getattr(args, "base_url", None))
        eff_mod = cfg_mgr.resolve_provider_model(prov, getattr(args, "model", None))
        print(f"Configured provider '{prov}' (base: {eff_base or 'default'}, model: {eff_mod}).")
        return 0

    if sys.stdin.isatty():
        ok = _run_provider_wizard(cfg_mgr, cockpit)
        return 0 if ok else 1

    print("Configure FrontierAgent providers & custom endpoints (~/.frontier/config.json):")
    print("  Interactive wizard: frontier config")
    print("  Set provider key:   frontier config --provider gemini --key AIza...")
    print("  Custom endpoint:    frontier config --provider custom --base-url http://localhost:8000/v1 --key sk-... --model qwen2.5")
    print("  List live models:   frontier models --provider gemini")
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    cfg_mgr = ConfigManager()
    cfg = cfg_mgr.load_config()
    cockpit = AgentCockpit(workspace=Path(args.workspace).resolve(), theme_name=cfg.theme)

    prov = (args.provider or "").lower()
    if not prov:
        prov, active_mod = cfg_mgr.detect_active_provider(cfg)
    else:
        active_mod = cfg_mgr.resolve_provider_model(prov)

    if prov == "unconfigured":
        print(style("No active provider configured. Pass `--provider` / `--base-url` / `--key`, or run `frontier config`.", fg=cockpit.theme.warning))
        return 1

    key = cfg_mgr.resolve_api_key(prov, getattr(args, "key", None))
    base = cfg_mgr.resolve_api_base(prov, getattr(args, "base_url", None))
    models, err = fetch_endpoint_models(provider=prov, api_key=key, api_base=base)
    if err:
        print(style(f"Error listing models from {prov}: {err}", fg=cockpit.theme.error))
        return 1

    _render_models_table(cockpit, prov, base or "", models, active_model=active_mod, filter_text=getattr(args, "filter", "") or "")
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    import importlib
    cockpit = AgentCockpit(workspace=Path(args.workspace).resolve())
    rows = ["| Component | Status | Details |", "| :--- | :--- | :--- |"]
    for pkg in ("frontierharness", "loopcircuit", "groundanchor", "searchharnes", "tuiharness"):
        try:
            m = importlib.import_module(pkg)
            rows.append(f"| `{pkg}` | OK | v{getattr(m, '__version__', '?')} |")
        except ImportError as e:
            rows.append(f"| `{pkg}` | MISSING | {e} |")

    cfg_mgr = ConfigManager()
    for prov in ("gemini", "anthropic", "openai", "openrouter", "deepseek", "groq", "nvidia"):
        has_k = bool(cfg_mgr.resolve_api_key(prov))
        rows.append(f"| API `{prov}` | {'Configured' if has_k else 'Not set'} | Key resolved cleanly |")

    ollama_up = probe_ollama()
    ollama_models = list_ollama_models() if ollama_up else []
    rows.append(f"| Local `ollama` | {'ONLINE' if ollama_up else 'Offline'} | {len(ollama_models)} model(s) |")

    print(cockpit.md.render("### FrontierAgent System Health (`doctor`)\n\n" + "\n".join(rows)))
    return 0


def cmd_init(args: argparse.Namespace) -> int:
    ws = Path(args.workspace).resolve()
    cfg_mgr = ConfigManager()
    rep = hydrate_frontier_home(cfg_mgr.home, force=bool(getattr(args, "force", False)))
    ws_md = initialize_frontier_md(ws)
    print(
        f"Hydrated {cfg_mgr.home} (FRONTIER.md={'updated' if rep['frontier_md_updated'] else 'kept'}, "
        f"skills_files={rep['skills_extracted']}) and initialized {ws_md}"
    )
    return 0


def cmd_mcp(args: argparse.Namespace) -> int:
    from .mcp import McpManager
    cfg_mgr = ConfigManager()
    ws = Path(args.workspace).resolve()
    cockpit = AgentCockpit(workspace=ws)
    act = getattr(args, "mcp_action", None) or "list"

    if act == "add":
        name = args.name
        if getattr(args, "url", None):
            cfg_p = save_mcp_server(cfg_mgr.home, ws, name, url=args.url, scope=args.scope)
        else:
            if not args.command:
                print(style("Pass either `--url <endpoint>` or `<command> [args...]`.", fg=cockpit.theme.warning))
                return 1
            cfg_p = save_mcp_server(cfg_mgr.home, ws, name, command=args.command[0], args=args.command[1:], scope=args.scope)
        print(f"Saved MCP server '{name}' in {cfg_p}")
        return 0
    if act == "remove":
        ok = remove_mcp_server(cfg_mgr.home, ws, args.name)
        print(f"Removed '{args.name}'" if ok else f"Server '{args.name}' not found.")
        return 0 if ok else 1
    if act in ("enable", "disable"):
        ok = set_mcp_server_disabled(cfg_mgr.home, ws, args.name, disabled=(act == "disable"))
        print(f"Updated '{args.name}'" if ok else f"Server '{args.name}' not found.")
        return 0 if ok else 1

    mgr = McpManager(home_dir=cfg_mgr.home, workspace=ws)
    try:
        mgr.reload()
        summary = mgr.status_summary()
    finally:
        mgr.close()
    if not summary:
        print("No MCP servers configured. Add one via: frontier mcp add <name> -- npx -y <pkg>")
        return 0
    rows = ["| Server | Transport | Status | Tools | Target |", "| :--- | :--- | :--- | :--- | :--- |"]
    for s in summary:
        st = "disabled" if s["disabled"] else ("connected" if s["connected"] else f"error: {s['error']}")
        rows.append(f"| `{s['name']}` | `{s['transport']}` | {st} | {s['tools']} | `{str(s['target'])[:48]}` |")
    print(cockpit.md.render("### Configured MCP Servers\n\n" + "\n".join(rows)))
    return 0


def cmd_benchmark(args: argparse.Namespace) -> int:
    from groundanchor import Verifier
    from loopcircuit import CircuitBreaker
    from searchharnes.scraper import FastScraper
    from .ui.markdown_plus import MarkdownPlusRenderer

    iterations = args.iterations
    html = "<html><body><h1>Test</h1><script>bad()</script><p>FastAPI lifespan v0.93.0 latency is 12ms.</p></body></html>"
    src = "FastAPI lifespan handler was introduced in version 0.93.0 with 12ms boot latency."
    claim = "FastAPI lifespan was added in 0.93.0."

    t0 = time.perf_counter()
    for _ in range(iterations):
        FastScraper.scrape_html(html)
    scrape_ms = ((time.perf_counter() - t0) * 1000.0) / iterations

    cb = CircuitBreaker(on_trip="silent")
    t0 = time.perf_counter()
    for i in range(iterations):
        cb.record("read_file", {"path": f"file_{i % 50}.py"})
    loop_us = ((time.perf_counter() - t0) * 1_000_000.0) / iterations

    v = Verifier()
    t0 = time.perf_counter()
    for _ in range(min(200, iterations)):
        v.verify(sources=src, response=claim)
    ground_ms = ((time.perf_counter() - t0) * 1000.0) / min(200, iterations)

    md = MarkdownPlusRenderer()
    t0 = time.perf_counter()
    for _ in range(iterations):
        md.render("### Result\n\n| A | B |\n| :--- | :--- |\n| `ok` | `fast` |\n")
    render_ms = ((time.perf_counter() - t0) * 1000.0) / iterations

    print(
        md.render(
            "### FrontierAgent Full-Stack Empirical Benchmark\n\n"
            "| Subsystem | Metric | Latency |\n"
            "| :--- | :--- | :--- |\n"
            f"| `searchharnes` Scraper | HTML to Markdown | `{scrape_ms:.3f} ms` |\n"
            f"| `loopcircuit` Governor | Step check overhead | `{loop_us:.1f} us` |\n"
            f"| `groundanchor` Verifier | Claim audit | `{ground_ms:.2f} ms` |\n"
            f"| `MarkdownPlusRenderer` | Table & pill render | `{render_ms:.3f} ms` |\n"
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="frontier",
        description="FrontierAgent — Sovereign, Hallucination-Verified Autonomous Coding & Research CLI",
    )
    parser.add_argument("-v", "--version", action="version", version=f"frontieragent {__version__}")
    parser.add_argument("-w", "--workspace", default=".", help="Workspace root directory (default: current directory)")
    parser.add_argument("--provider", help="LLM provider: gemini, anthropic, openai, openrouter, deepseek, groq, nvidia, ollama, custom")
    parser.add_argument("--model", help="Explicit model identifier")
    parser.add_argument("--base-url", help="Custom API base URL override")
    parser.add_argument("--mode", choices=["safe", "auto", "plan", "yolo"], help="Autonomy mode")
    parser.add_argument("--max-steps", type=int, default=argparse.SUPPRESS, help="Maximum steps per turn (default: 60)")
    parser.add_argument("--non-interactive", action="store_true", help="Skip interactive ask_user prompts using defaults")
    parser.add_argument("--theme", choices=list(THEMES.keys()), help="Cockpit color theme")
    parser.add_argument("--sandbox", choices=["local", "docker"], default="local", help="Shell sandbox target")
    parser.add_argument("--attach", nargs="+", default=argparse.SUPPRESS, help="Attach image, audio, video, or PDF files")
    parser.add_argument("-y", "--yes", action="store_true", help="Auto-trust workspace directory without prompt")

    sub = parser.add_subparsers(dest="subcommand")

    p_run = sub.add_parser("run", help="Execute a one-shot autonomous agent task")
    p_run.add_argument("task", help="Task prompt string")
    p_run.add_argument("--attach", nargs="+", default=argparse.SUPPRESS, help="Attach image, audio, video, or PDF files")
    p_run.add_argument("--trace", help="Write structured JSON execution trace to path")

    p_ask = sub.add_parser("ask", help="Run live free web search via SearchHarnes")
    p_ask.add_argument("query", help="Search query")
    p_ask.add_argument("--max-results", type=int, default=5)
    p_ask.add_argument("--grounded", action="store_true", help="Enable strict GroundAnchor audit")

    p_cfg = sub.add_parser("config", help="Configure provider, API key, custom endpoint & default model (interactive wizard if empty)")
    p_cfg.add_argument("--provider", default=argparse.SUPPRESS, help="Provider name (gemini, openai, anthropic, openrouter, deepseek, groq, nvidia, ollama, custom)")
    p_cfg.add_argument("--key", default=argparse.SUPPRESS, help="API key")
    p_cfg.add_argument("--base-url", default=argparse.SUPPRESS, help="Custom OpenAI-compatible or proxy base URL")
    p_cfg.add_argument("--model", default=argparse.SUPPRESS, help="Default model name")
    p_cfg.add_argument("--show", action="store_true", help="Show sanitized provider configuration summary")

    p_mods = sub.add_parser("models", help="List all models live from configured or target endpoint")
    p_mods.add_argument("--provider", default=argparse.SUPPRESS, help="Target provider to query")
    p_mods.add_argument("--base-url", default=argparse.SUPPRESS, help="Custom endpoint base URL to query")
    p_mods.add_argument("--key", default=argparse.SUPPRESS, help="API key override")
    p_mods.add_argument("--filter", help="Substring filter for model IDs")

    sub.add_parser("doctor", help="Inspect stack health, API keys, Ollama, and package versions")

    p_init = sub.add_parser("init", help="Hydrate ~/.frontier/FRONTIER.md + skills.zip offline & initialize workspace FRONTIER.md")
    p_init.add_argument("--force", action="store_true", help="Overwrite ~/.frontier/FRONTIER.md (after .bak backup) and re-extract skills.zip")

    p_bench = sub.add_parser("benchmark", help="Run full-stack micro-benchmarks")
    p_bench.add_argument("--iterations", type=int, default=200)

    p_mcp = sub.add_parser("mcp", help="Manage MCP servers (~/.frontier/mcp.json & .frontier/mcp.json)")
    mcp_sub = p_mcp.add_subparsers(dest="mcp_action")
    mcp_sub.add_parser("list", help="List configured MCP servers and connect to discover tools")
    p_mcp_add = mcp_sub.add_parser("add", help="Add an MCP server (stdio command or --url)")
    p_mcp_add.add_argument("name", help="Server identifier (e.g. github, postgres)")
    p_mcp_add.add_argument("--url", help="Streamable HTTP / SSE MCP server URL")
    p_mcp_add.add_argument("--scope", choices=["global", "project"], default="global")
    p_mcp_add.add_argument("command", nargs=argparse.REMAINDER, help="Stdio executable and arguments")
    p_mcp_rm = mcp_sub.add_parser("remove", help="Remove an MCP server")
    p_mcp_rm.add_argument("name")
    p_mcp_en = mcp_sub.add_parser("enable", help="Enable a disabled MCP server")
    p_mcp_en.add_argument("name")
    p_mcp_dis = mcp_sub.add_parser("disable", help="Disable an MCP server")
    p_mcp_dis.add_argument("name")

    return parser


def _reset_terminal_modes() -> None:
    """Restore terminal mouse/paste tracking and reset styles if interrupted mid-UI."""
    try:
        if sys.stdout.isatty():
            sys.stdout.write("\033[?1000l\033[?1006l\033[?2004l\033[0m")
            sys.stdout.flush()
    except Exception:
        pass


def _print_clean_error(exc: BaseException, theme: Optional[Any] = None) -> None:
    """Format exceptions cleanly without dumping raw Python tracebacks to users."""
    import os
    err_fg = getattr(theme, "error", "#f43f5e")
    detail = " ".join(str(exc).split()) or type(exc).__name__
    msg = f"\n  ! {type(exc).__name__}: {detail}\n"
    try:
        print(style(msg, fg=err_fg))
    except Exception:
        sys.stderr.write(msg)
    if os.environ.get("FRONTIER_DEBUG") == "1":
        import traceback
        traceback.print_exc()


def main(argv: Optional[List[str]] = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
        if args.subcommand == "run":
            return cmd_run(args)
        if args.subcommand == "ask":
            return cmd_ask(args)
        if args.subcommand == "config":
            return cmd_config(args)
        if args.subcommand == "models":
            return cmd_models(args)
        if args.subcommand == "doctor":
            return cmd_doctor(args)
        if args.subcommand == "init":
            return cmd_init(args)
        if args.subcommand == "benchmark":
            return cmd_benchmark(args)
        if args.subcommand == "mcp":
            return cmd_mcp(args)
        return cmd_interactive(args)
    except KeyboardInterrupt:
        _reset_terminal_modes()
        print(style("\nCancelled cleanly. Goodbye!\n", fg=MUTED_GREY))
        return 130
    except SystemExit as e:
        _reset_terminal_modes()
        return int(e.code) if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Exception as exc:
        _reset_terminal_modes()
        _print_clean_error(exc)
        return 1
