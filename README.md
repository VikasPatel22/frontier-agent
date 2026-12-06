# FrontierAgent

> Sovereign, hallucination-verified, multi-model autonomous coding & research AI agent built on the complete Frontier stack (`frontierharness`, `loopcircuit`, `groundanchor`, `searchharnes`, `tuiharness`, `agent-skills`).

[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                              FRONTIERAGENT                                   │
│                  The Sovereign Autonomous Agent Runtime                      │
└──────────────────────────────────────┬───────────────────────────────────────┘
                                       │
      ┌────────────────────────────────┼───────────────────────────────┐
      ▼                                ▼                               ▼
┌───────────────┐            ┌──────────────────┐            ┌─────────────────┐
│  UI COCKPIT   │            │ COGNITIVE ENGINE │            │ EXECUTION STACK │
├───────────────┤            ├──────────────────┤            ├─────────────────┤
│ • tuiharness  │            │ • Multi-Model    │            │ • frontierharness│
│   Shimmer +   │            │   Router (Gemini │            │   AST diffs &   │
│   Braille HUD │            │   Claude, OpenAI │            │   Checkpoints   │
│ • Shift+Tab   │            │   Local Ollama)  │            │ • searchharnes  │
│   Mode Cycler │            │ • loopcircuit    │            │   Free Search & │
│ • Ctrl+V      │            │   Anti-Thrash    │            │   0.37ms Scrape │
│   Image Paste │            │ • groundanchor   │            │ • agent-skills  │
│ • Live Queue  │            │   Fact Verifier  │            │   7 SKILL.md    │
│   & /btw      │            │ • L1/L2 Memory   │            │   Modules       │
└───────────────┘            └──────────────────┘            └─────────────────┘
```

---

## Highlights

- **Antigravity-Grade Terminal UI (`tuiharness`)**: Workspace trust gate, TrueColor half-block pixel logo, synchronized Braille spinner + 24-bit TrueColor sweeping shimmer waves, live `attempt X/9` retry countdowns, compact `[Pasted text #1 +K lines]` paste chips, native mouse-wheel scroll, zero empty-Enter blink, live message queuing & steering (`Up` to edit queued turns), `/btw`, `Shift+Tab` mode cycling (`safe` / `auto` / `plan` / `yolo`), `Ctrl+V` / `Alt+V` image & media paste, and `ctrl+o` expand/collapse.
- **Zero-Subscription Live Web Intelligence (`searchharnes`)**: DuckDuckGo + SearXNG + Wikipedia search cascade and in-memory HTML-to-Markdown scraping with zero paid API keys.
- **Sub-10ms Hallucination Verification (`groundanchor`)**: Every read file & web snippet feeds into a deterministic GroundAnchor audit verifying numbers, entities, and claims before outputting answers.
- **Autonomous Safety & Loop Governance (`frontierharness` + `loopcircuit`)**: Workspace path-traversal sandboxing, optional `DockerSandbox`, pre-mutation snapshots with instant `/undo` & `/rewind`, automatic 3-tier context compaction, and microsecond loop cycle detection (`on_trip="intervene"`).
- **Modular `~/.frontier/skills/` Engine**: Recursive auto-discovery of `SKILL.md` modules, per-prompt relevance matching, on-demand `list_skills` / `use_skill` / `run_skill_script` tools, and `/skills [pin|unpin|show|install]`.
- **Multi-Provider & Offline Sovereign Gateway**: Pure-stdlib HTTP adapters for Google Gemini, Anthropic Claude, OpenAI, OpenRouter, DeepSeek, Groq, NVIDIA NIM, Local Ollama, and custom endpoints with strict custom error isolation and automatic retry.

---

## Quickstart & Download Sources

### Zero-Setup Universal One-Line Installers (Recommended)

Automatically installs or upgrades `frontier` + `fnr` (standalone `frontier.exe` on Windows / `frontieragent[all]` + Chromium on macOS & Linux), syncs `FRONTIER.md` + `skills.zip` into `~/.frontier/`, preserves `config.json` & `mcp.json`, installs `git` & `node` if missing, and asks `[y/N]` whether you also want to install the `FrontierAgent Cockpit` VS Code extension:

**Windows (PowerShell):**
```powershell
irm https://builtbyvikas.pages.dev/install.ps1 | iex
```

**Windows (CMD):**
```bat
curl -fsSL https://builtbyvikas.pages.dev/install.bat -o %TEMP%\install.bat && %TEMP%\install.bat
```

**macOS / Linux / Git Bash / WSL (Bash / Zsh):**
```bash
curl -fsSL https://builtbyvikas.pages.dev/install.sh | bash
```

### Standalone Release Binaries & Offline Bundles

Download standalone single-file Windows executables (`frontier.exe`, `fnr.exe`) and bundled workspace assets (`skills.zip`, `FRONTIER.md`) directly from [GitHub Releases](https://github.com/VikasPatel22/frontier-agent/releases/latest):

```powershell
frontier --version    # or shorter alias: fnr --version
frontier init         # offline extraction of bundled skills.zip + FRONTIER.md into ~/.frontier/
frontier doctor       # verify engines, packages & environment health
```

### PyPI (`pip`) Installs

**Minimal Core (Zero-Bloat, System Chrome/Edge CDP):**
```bash
pip install frontieragent
frontier   # or: fnr
```

**Full Everything (`[docs]` + `[browser]` Playwright + Chromium Binary):**
```bash
# macOS / Linux / Git Bash
pip install --upgrade "frontieragent[all]" && python -m playwright install chromium
```
```powershell
# Windows (PowerShell)
pip install --upgrade "frontieragent[all]"; if ($?) { python -m playwright install chromium }
```

### Direct GitHub & Editable Source Install

```bash
# Direct install from GitHub main
pip install "frontieragent[all] @ git+https://github.com/VikasPatel22/frontier-agent.git"

# Editable source checkout
git clone https://github.com/VikasPatel22/frontier-agent.git
cd frontier-agent
pip install -e ".[all]"
python -m playwright install chromium
```

### Full Stack + VS Code Extension (`VikasPatel22.frontieragent-cockpit` v0.4.0)

- **VS Code Extension ID:** `VikasPatel22.frontieragent-cockpit` (install from Marketplace UI, [GitHub Releases](https://github.com/VikasPatel22/frontier-agent-vscode/releases/latest) `frontieragent-cockpit-0.4.0.vsix`, or build from source):

```bash
git clone https://github.com/VikasPatel22/frontier-agent-vscode.git && cd frontier-agent-vscode && npm install && npm test && npx @vscode/vsce package --no-dependencies && code --install-extension ./frontieragent-cockpit-0.4.0.vsix --force
```

All provider configs, MCP server manifests (`~/.frontier/mcp.json`), sessions, and modular skills are saved cleanly under `~/.frontier/` (`~/.frontier/skills/`).

### Launch Interactive Terminal Cockpit

### Configure Providers, API Keys, Custom Endpoints & Models

```bash
# Interactive wizard (choose provider, enter API key / custom URL, pick live model)
frontier config

# Set provider + API key cleanly via CLI
frontier config --provider gemini --key YOUR_API_KEY

# Configure ANY custom OpenAI-compatible endpoint (vLLM, LM Studio, Together, Mistral, Proxy)
frontier config --provider custom --base-url http://localhost:8000/v1 --model qwen2.5-coder

# List ALL models available live on configured or custom endpoint
frontier models
frontier models --provider custom --base-url http://localhost:8000/v1 --filter coder

# View sanitized config summary (keys redacted)
frontier config --show

# Launch interactive terminal agent in current workspace
frontier
```

### One-Shot Automation & Research Commands

```bash
# Autonomous coding task with JSON trace
frontier run "Add unit tests for parser.py and run pytest" --mode auto --trace trace.json

# Free live web search
frontier ask "FastAPI lifespan context manager"

# Manage MCP servers (~/.frontier/mcp.json & .frontier/mcp.json)
frontier mcp add postgres -- npx -y @modelcontextprotocol/server-postgres postgresql://localhost/db
frontier mcp add docs --url https://mcp.example.com/mcp
frontier mcp list
frontier mcp disable docs
frontier mcp enable docs
frontier mcp remove docs
```

### Interactive Shortcuts & Slash Commands

| Key / Command | Action |
| :--- | :--- |
| `Shift + Tab` | Cycle approval mode live: `safe` -> `auto` -> `plan` -> `yolo` |
| `/` | Interactive slash command autocomplete menu |
| `@` | Workspace file autocomplete & image attachment |
| `Ctrl + V` / `Alt + V` | Paste clipboard screenshot (`Win+Shift+S`), Explorer media files, or multi-line text (`[Pasted text #1 +N lines]`) |
| `/attach <path>` | Stage images, audio, video, PDFs, or text files (or pass `--attach`) |
| `ctrl + o` | Expand / collapse thought traces, tool outputs & attachments |
| `ESC × 2` | Press `Esc` twice on empty prompt to exit cleanly (`ESC` mid-turn cancels run) |
| `/btw <question>` | Ask quick side question even while agent turn is running |
| `/skills` | Browse, pin, preview, or install modular `SKILL.md` skills into `~/.frontier/skills/` |
| `/mcp` | List, add, reload, enable/disable, or remove stdio/HTTP MCP servers (`/mcp add <name> <cmd-or-url>`) |
| `/steps [n]` | View or set `max_steps` per turn (default `60`) |
| `/resume` / `/rewind` | Restore saved sessions or roll back conversation + file edits to any recent prompt |
| `/provider`, `/key`, `/endpoint` | Guided setup for Gemini/OpenAI/Anthropic/OpenRouter/Ollama or custom URLs |
| `/models`, `/model` | Fetch & display live endpoint models and hot-switch active model |
| `/run-command`, `/undo`, `/compact`, `/stats` | Direct workspace shell execution (`!<cmd>`), rollback, compaction & telemetry |

---

## License

MIT License
