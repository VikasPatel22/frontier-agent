"""Configuration store, trusted workspace manager, API key resolver, and FRONTIER.md loader."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .types import AgentConfig, AutonomyMode, EffortLevel


DEFAULT_MODELS: Dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o",
    "openrouter": "anthropic/claude-3.5-sonnet",
    "anthropic": "claude-3-7-sonnet-latest",
    "deepseek": "deepseek-chat",
    "groq": "llama-3.3-70b-versatile",
    "nvidia": "nvidia/nemotron-3.5-super-vl-120b-a12b",
    "ollama": "qwen2.5-coder:latest",
    "custom": "default",
}

DEFAULT_BASES: Dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "anthropic": "https://api.anthropic.com/v1",
    "openai": "https://api.openai.com/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "deepseek": "https://api.deepseek.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "nvidia": "https://integrate.api.nvidia.com/v1",
    "ollama": "http://localhost:11434",
}

ALL_PROVIDERS: Tuple[str, ...] = (
    "gemini",
    "openai",
    "anthropic",
    "openrouter",
    "deepseek",
    "groq",
    "nvidia",
    "ollama",
    "custom",
)

PROVIDER_ENV_VARS: Dict[str, Tuple[str, ...]] = {
    "gemini": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openai": ("OPENAI_API_KEY",),
    "openrouter": ("OPENROUTER_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "deepseek": ("DEEPSEEK_API_KEY",),
    "groq": ("GROQ_API_KEY",),
    "nvidia": ("NVIDIA_API_KEY", "NGC_API_KEY"),
}


def parse_context_length(raw_value: Any) -> Optional[int]:
    """Parse shorthand/numeric context token limits such as '256k', '1m', '262,144', or 1000000."""
    if isinstance(raw_value, bool) or raw_value is None:
        return None
    if isinstance(raw_value, (int, float)):
        val = int(raw_value)
        return val if val >= 1024 else None
    text = str(raw_value).strip().lower().replace(",", "").replace("_", "").replace(" ", "")
    if not text:
        return None
    if text.endswith("tokens"):
        text = text[:-6]
    elif text.endswith("tok"):
        text = text[:-3]
    mult = 1
    if text.endswith("m"):
        mult = 1_000_000
        text = text[:-1]
    elif text.endswith("k"):
        mult = 1_000
        text = text[:-1]
    try:
        val = int(float(text) * mult)
        return val if val >= 1024 else None
    except ValueError:
        return None


def format_context_length(tokens: int) -> str:
    """Format token counts cleanly for interactive display (e.g., 262,144 -> '256k (262,144)')."""
    if tokens >= 1_000_000 and tokens % 1_000_000 == 0:
        return f"{tokens // 1_000_000}M ({tokens:,})"
    if tokens == 262_144:
        return "256k (262,144)"
    if tokens == 131_072:
        return "128k (131,072)"
    if tokens == 524_288:
        return "512k (524,288)"
    if tokens >= 1_000 and tokens % 1_000 == 0:
        return f"{tokens // 1_000}k ({tokens:,})"
    return f"{tokens:,}"


def infer_model_context_limit(provider: str, model: str) -> int:
    """Infer model's native context length: 1M Gemini/GLM-5, 262K Mistral Large 4/Nemotron, 128K fallback."""
    p = (provider or "").strip().lower()
    m = (model or "").strip().lower()
    if "gemini" in m or p == "gemini":
        return 2_000_000 if "1.5-pro" in m else 1_000_000
    if "glm-5" in m or "glm5" in m:
        return 1_000_000
    if "gpt-4.1" in m:
        return 1_000_000
    if "claude" in m or p == "anthropic":
        return 1_000_000 if "1m" in m else 200_000
    if "gpt-5" in m:
        return 400_000
    if m.startswith(("o1", "o3", "o4")) or any(tok in m for tok in ("/o1", "/o3", "/o4")):
        return 200_000
    if "mistral" in m or "codestral" in m or "nemotron" in m or "qwen3" in m:
        return 262_144
    if "llama-4" in m or "scout" in m or "maverick" in m:
        return 512_000
    if "qwen2.5" in m or "grok" in m:
        return 131_072
    if p == "ollama":
        return 32_768
    return 128_000


def get_frontier_home() -> Path:
    """Return global configuration directory (~/.frontier)."""
    override = os.environ.get("FRONTIER_HOME") or os.environ.get("FRONTIERAGENT_HOME")
    home = Path(override) if override else (Path.home() / ".frontier")
    home.mkdir(parents=True, exist_ok=True)

    # Migrate legacy ~/.frontieragent config files seamlessly if present
    if not override:
        legacy = Path.home() / ".frontieragent"
        if legacy.exists() and legacy.is_dir():
            for fname in ("config.json", "trusted.json", "FRONTIER.md"):
                src = legacy / fname
                dst = home / fname
                if src.exists() and not dst.exists():
                    try:
                        dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                    except OSError:
                        pass
    return home


DEFAULT_GLOBAL_FRONTIER_MD = (
    "# FRONTIER.md — Global User Instructions\n"
    "\n"
    "- Keep replies concise and report only verified files, symbols, and outputs.\n"
    "- Prefer surgical `edit_file` diffs and run checks/tests after edits.\n"
    "\n"
    "<!-- Add your personal preferences, workflows, or custom rules below -->\n"
)


def get_bundled_resource_dir() -> Path:
    """Resolve embedded bundle directory across source tree, installed wheel, and PyInstaller _MEIPASS."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "frontieragent" / "bundle"
        if cand.exists():
            return cand
    return Path(__file__).resolve().parent / "bundle"


def _has_any_skill_md(skills_dir: Path) -> bool:
    if not skills_dir.exists():
        return False
    return any(True for _ in skills_dir.rglob("SKILL.md"))


def hydrate_frontier_home(home_dir: Optional[Path] = None, force: bool = False) -> Dict[str, Any]:
    """
    Offline-first hydration of ~/.frontier/FRONTIER.md and ~/.frontier/skills/
    from embedded release bundle without touching config.json or mcp.json.
    """
    import zipfile

    home = Path(home_dir) if home_dir else get_frontier_home()
    home.mkdir(parents=True, exist_ok=True)
    bundle = get_bundled_resource_dir()
    report: Dict[str, Any] = {"frontier_md_updated": False, "skills_extracted": 0}

    bundled_md = bundle / "FRONTIER.md"
    target_md = home / "FRONTIER.md"
    if bundled_md.exists() and (force or not target_md.exists()):
        try:
            if force and target_md.exists():
                (home / "FRONTIER.md.bak").write_text(
                    target_md.read_text(encoding="utf-8", errors="replace"),
                    encoding="utf-8",
                )
            target_md.write_text(bundled_md.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
            report["frontier_md_updated"] = True
        except OSError:
            pass

    skills_dir = home / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    bundled_zip = bundle / "skills.zip"
    if bundled_zip.exists() and (force or not _has_any_skill_md(skills_dir)):
        try:
            root_resolved = skills_dir.resolve()
            with zipfile.ZipFile(bundled_zip, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    dest = (root_resolved / member.filename).resolve()
                    try:
                        dest.relative_to(root_resolved)
                    except ValueError:
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src_f:
                        dest.write_bytes(src_f.read())
                    report["skills_extracted"] = int(report["skills_extracted"]) + 1
        except Exception:
            pass
    return report


def ensure_global_frontier_md(home_dir: Optional[Path] = None) -> Path:
    """Ensure ~/.frontier/FRONTIER.md exists (preferring embedded release bundle)."""
    home = Path(home_dir) if home_dir else get_frontier_home()
    home.mkdir(parents=True, exist_ok=True)
    target = home / "FRONTIER.md"
    if not target.exists():
        bundled_md = get_bundled_resource_dir() / "FRONTIER.md"
        if bundled_md.exists():
            try:
                target.write_text(bundled_md.read_text(encoding="utf-8", errors="replace"), encoding="utf-8")
                return target
            except OSError:
                pass
        try:
            target.write_text(DEFAULT_GLOBAL_FRONTIER_MD, encoding="utf-8")
        except OSError:
            pass
    return target


def load_global_frontier_md(home_dir: Optional[Path] = None, max_chars: int = 12000) -> str:
    """Create (if missing) and read ~/.frontier/FRONTIER.md user instructions."""
    target = ensure_global_frontier_md(home_dir)
    if not target.exists() or not target.is_file():
        return ""
    try:
        return target.read_text(encoding="utf-8", errors="replace").strip()[:max_chars]
    except OSError:
        return ""


def get_frontier_skills_dir(home_dir: Optional[Path] = None) -> Path:
    """Return global FrontierAgent skills directory (~/.frontier/skills)."""
    base = Path(home_dir) if home_dir else get_frontier_home()
    skills_dir = base / "skills"
    skills_dir.mkdir(parents=True, exist_ok=True)
    return skills_dir


class ConfigManager:
    """Reads/writes global config, trusted directories, and detects local providers."""

    def __init__(self, home_dir: Optional[Path] = None):
        self.home = Path(home_dir) if home_dir else get_frontier_home()
        self.home.mkdir(parents=True, exist_ok=True)
        if home_dir is None:
            hydrate_frontier_home(self.home, force=False)
        self.skills_dir = get_frontier_skills_dir(self.home)
        self.config_path = self.home / "config.json"
        self.trusted_path = self.home / "trusted.json"
        self.global_frontier_md = ensure_global_frontier_md(self.home)

    def load_raw(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {}
        try:
            return json.loads(self.config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}

    def save_raw(self, data: Dict[str, Any]) -> None:
        self.config_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load_config(self, overrides: Optional[Dict[str, Any]] = None) -> AgentConfig:
        raw = self.load_raw()
        merged = {**raw, **(overrides or {})}

        mode_val = merged.get("mode", "auto")
        effort_val = merged.get("effort", "high")
        try:
            mode = AutonomyMode(mode_val)
        except ValueError:
            mode = AutonomyMode.AUTO
        try:
            effort = EffortLevel(effort_val)
        except ValueError:
            effort = EffortLevel.HIGH

        return AgentConfig(
            provider=str(merged.get("provider", "auto")),
            model=str(merged.get("model", "")),
            fast_model=str(merged.get("fast_model", "")),
            effort=effort,
            mode=mode,
            theme=str(merged.get("theme", "cyberpunk")),
            use_docker=bool(merged.get("use_docker", False)),
            enable_grounding=bool(merged.get("enable_grounding", True)),
            grounding_threshold=float(merged.get("grounding_threshold", 0.65)),
            auto_compact=bool(merged.get("auto_compact", True)),
            max_steps=int(merged.get("max_steps", 60)),
            non_interactive=bool(merged.get("non_interactive", False)),
            max_cost_usd=float(merged.get("max_cost_usd", 5.00)),
            max_context_tokens=int(merged.get("max_context_tokens") or 0),
            custom_skills_path=merged.get("custom_skills_path"),
            api_base=merged.get("api_base"),
            api_key=merged.get("api_key"),
            ollama_host=str(merged.get("ollama_host") or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"),
            temperature=float(merged.get("temperature", 0.2)),
        )

    def resolve_api_key(self, provider: str, explicit_key: Optional[str] = None) -> Optional[str]:
        if explicit_key:
            return explicit_key
        raw = self.load_raw()
        stored_keys = raw.get("api_keys", {})
        if isinstance(stored_keys, dict) and stored_keys.get(provider):
            return str(stored_keys[provider])
        for env_name in PROVIDER_ENV_VARS.get(provider, ()):
            val = os.environ.get(env_name)
            if val:
                return val.strip()
        return None

    def resolve_api_base(self, provider: str, explicit_base: Optional[str] = None) -> Optional[str]:
        if explicit_base:
            return explicit_base.strip().rstrip("/")
        raw = self.load_raw()
        stored_bases = raw.get("api_bases", {})
        if isinstance(stored_bases, dict) and stored_bases.get(provider):
            return str(stored_bases[provider]).strip().rstrip("/")
        return DEFAULT_BASES.get(provider)

    def resolve_provider_model(self, provider: str, explicit_model: Optional[str] = None) -> str:
        if explicit_model:
            return explicit_model
        raw = self.load_raw()
        stored_models = raw.get("provider_models", {})
        if isinstance(stored_models, dict) and stored_models.get(provider):
            return str(stored_models[provider])
        return DEFAULT_MODELS.get(provider, "")

    def get_model_context_limit(self, provider: str, model: str, include_discovered: bool = True) -> Optional[int]:
        raw = self.load_raw()
        prov = (provider or "").strip().lower()
        mod = (model or "").strip()
        user_map = raw.get("model_context_limits", {})
        if isinstance(user_map, dict):
            for key in (f"{prov}:{mod}", mod):
                val = parse_context_length(user_map.get(key))
                if val:
                    return val
        if include_discovered:
            disc_map = raw.get("discovered_context_limits", {})
            if isinstance(disc_map, dict):
                for key in (f"{prov}:{mod}", mod):
                    val = parse_context_length(disc_map.get(key))
                    if val:
                        return val
        return None

    def set_model_context_limit(self, provider: str, model: str, context_length: int) -> None:
        prov = (provider or "").strip().lower()
        mod = (model or "").strip()
        if not mod or context_length < 1024:
            return
        raw = self.load_raw()
        limits = raw.get("model_context_limits", {})
        if not isinstance(limits, dict):
            limits = {}
        limits[f"{prov}:{mod}"] = int(context_length)
        limits[mod] = int(context_length)
        raw["model_context_limits"] = limits
        self.save_raw(raw)

    def set_max_steps(self, max_steps: int) -> None:
        val = max(1, int(max_steps))
        raw = self.load_raw()
        raw["max_steps"] = val
        self.save_raw(raw)

    def save_discovered_context_limits(self, provider: str, models: List[Dict[str, Any]]) -> None:
        prov = (provider or "").strip().lower()
        updates: Dict[str, int] = {}
        for m in models:
            mid = str(m.get("id") or "").strip()
            ctx = parse_context_length(m.get("context_length"))
            if mid and ctx:
                updates[f"{prov}:{mid}"] = ctx
                updates[mid] = ctx
        if not updates:
            return
        raw = self.load_raw()
        disc = raw.get("discovered_context_limits", {})
        if not isinstance(disc, dict):
            disc = {}
        disc.update(updates)
        raw["discovered_context_limits"] = disc
        self.save_raw(raw)

    def resolve_model_context_limit(self, provider: str, model: str, explicit_limit: int = 0) -> int:
        if explicit_limit and explicit_limit >= 1024:
            return int(explicit_limit)
        saved = self.get_model_context_limit(provider, model, include_discovered=True)
        if saved:
            return saved
        return infer_model_context_limit(provider, model)

    def set_provider_config(
        self,
        provider: str,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: Optional[str] = None,
        set_default: bool = True,
    ) -> None:
        prov = provider.strip().lower()
        raw = self.load_raw()

        if api_key is not None and api_key.strip():
            keys = raw.get("api_keys", {})
            if not isinstance(keys, dict):
                keys = {}
            keys[prov] = api_key.strip()
            raw["api_keys"] = keys

        if api_base is not None and api_base.strip():
            bases = raw.get("api_bases", {})
            if not isinstance(bases, dict):
                bases = {}
            bases[prov] = api_base.strip().rstrip("/")
            raw["api_bases"] = bases

        if model is not None and model.strip():
            pmodels = raw.get("provider_models", {})
            if not isinstance(pmodels, dict):
                pmodels = {}
            pmodels[prov] = model.strip()
            raw["provider_models"] = pmodels
            if set_default:
                raw["model"] = model.strip()

        if set_default:
            raw["provider"] = prov
            if model and model.strip():
                raw["model"] = model.strip()
            else:
                # Sync top-level model cleanly when changing active provider
                pmodels = raw.get("provider_models", {})
                raw["model"] = (pmodels.get(prov) if isinstance(pmodels, dict) else None) or DEFAULT_MODELS.get(prov, "")

        self.save_raw(raw)

    def set_provider_key(self, provider: str, key: str, set_default: bool = True) -> None:
        self.set_provider_config(provider=provider, api_key=key, set_default=set_default)

    def detect_active_provider(self, config: AgentConfig) -> Tuple[str, str]:
        """Determine active (provider, model) cleanly without hard crashes."""
        if config.provider not in ("", "auto"):
            prov = config.provider.lower()
            model = self.resolve_provider_model(prov, config.model or None)
            return prov, model

        for prov in ("gemini", "anthropic", "openai", "openrouter", "deepseek", "groq", "nvidia"):
            if self.resolve_api_key(prov, config.api_key):
                return prov, self.resolve_provider_model(prov, config.model or None)

        if self.resolve_api_base("custom", config.api_base):
            return "custom", self.resolve_provider_model("custom", config.model or None)

        # Check local Ollama daemon quickly (300ms timeout)
        if probe_ollama(config.ollama_host):
            models = list_ollama_models(config.ollama_host)
            chosen = config.model or (models[0] if models else DEFAULT_MODELS["ollama"])
            return "ollama", chosen

        return "unconfigured", "no-model-configured"

    # --- Workspace Trust Store ---

    def _load_trusted(self) -> List[str]:
        if not self.trusted_path.exists():
            return []
        try:
            data = json.loads(self.trusted_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def is_workspace_trusted(self, workspace: Path) -> bool:
        resolved = str(workspace.resolve())
        trusted = self._load_trusted()
        return any(resolved == t or resolved.startswith(t + os.sep) for t in trusted)

    def trust_workspace(self, workspace: Path) -> None:
        resolved = str(workspace.resolve())
        trusted = self._load_trusted()
        if resolved not in trusted:
            trusted.append(resolved)
            self.trusted_path.write_text(json.dumps(trusted, indent=2), encoding="utf-8")


def probe_ollama(host: str = "http://localhost:11434") -> bool:
    """Fast local ping to see if Ollama daemon is active."""
    import urllib.request
    import urllib.error

    url = f"{host.rstrip('/')}/api/tags"
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=0.35) as resp:
            return resp.status == 200
    except Exception:
        return False


def list_ollama_models(host: str = "http://localhost:11434") -> List[str]:
    """Fetch installed local Ollama model tags."""
    import urllib.request

    url = f"{host.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=1.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        return [m["name"] for m in payload.get("models", []) if "name" in m]
    except Exception:
        return []


def mask_secret(secret: Optional[str]) -> str:
    """Return safely redacted API key preview (e.g., sk-...abcd)."""
    if not secret:
        return "Not set"
    s = secret.strip()
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}...{s[-4:]}"


def fetch_endpoint_models(
    provider: str,
    api_key: Optional[str] = None,
    api_base: Optional[str] = None,
    timeout: float = 8.0,
) -> Tuple[List[Dict[str, str]], Optional[str]]:
    """
    Live-query an LLM provider or custom endpoint for all available models.
    Returns (list_of_{'id': ..., 'info': ...}, optional_error_message).
    """
    import urllib.error
    import urllib.request

    prov = provider.strip().lower()
    base = (api_base or DEFAULT_BASES.get(prov) or "").strip().rstrip("/")
    if not base:
        return [], f"No endpoint base URL configured for provider '{prov}'."

    headers = {"User-Agent": "FrontierAgent/0.1.0", "Accept": "application/json"}

    if prov == "gemini":
        if not api_key:
            return [], "GEMINI_API_KEY is required to query Gemini /models."
        url = f"{base}/models?key={api_key}&pageSize=100"
    elif prov == "anthropic":
        if not api_key:
            return [], "ANTHROPIC_API_KEY is required to query Anthropic /models."
        url = f"{base}/models"
        headers["x-api-key"] = api_key
        headers["anthropic-version"] = "2023-06-01"
    elif prov == "ollama":
        url = f"{base}/api/tags"
    else:
        # OpenAI, OpenRouter, DeepSeek, Groq, NVIDIA NIM, and any custom OpenAI-compatible gateway
        if prov in ("openai", "openrouter", "deepseek", "groq") and not api_key:
            return [], f"API key is required for '{prov}'."
        if prov == "nvidia" and "nvidia.com" in base and not api_key:
            return [], "NVIDIA_API_KEY is required for hosted NVIDIA NIM (integrate.api.nvidia.com)."
        url = base if base.endswith("/models") else f"{base}/models"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

    url = url.strip()
    if not url.startswith(("http://", "https://")):
        return [], f"Invalid endpoint URL '{url}' — must begin with http:// or https://."

    try:
        req = urllib.request.Request(url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            payload = json.loads(raw)
    except urllib.error.HTTPError as e:
        err_txt = ""
        try:
            err_txt = e.read().decode("utf-8", errors="replace")[:240]
        except Exception:
            pass
        return [], f"HTTP {e.code} querying {url}: {err_txt or e.reason}"
    except Exception as e:
        return [], f"Request failed querying {url}: {e}"

    models: List[Dict[str, Any]] = []
    if prov == "gemini":
        for item in payload.get("models", []):
            methods = item.get("supportedGenerationMethods", [])
            if methods and "generateContent" not in methods:
                continue
            mid = str(item.get("name", "")).removeprefix("models/")
            if mid:
                in_lim = item.get("inputTokenLimit")
                disp = item.get("displayName", "")
                info = f"{disp}" + (f" · {in_lim // 1000}k ctx" if isinstance(in_lim, int) and in_lim >= 1000 else "")
                entry: Dict[str, Any] = {"id": mid, "info": info.strip(" ·")}
                if isinstance(in_lim, int) and in_lim >= 1024:
                    entry["context_length"] = in_lim
                models.append(entry)
    elif prov == "ollama":
        for item in payload.get("models", []):
            mid = str(item.get("name", ""))
            if mid:
                det = item.get("details", {})
                info = " · ".join(str(x) for x in (det.get("family"), det.get("parameter_size")) if x)
                entry = {"id": mid, "info": info}
                ctx = parse_context_length(item.get("context_length") or det.get("context_length"))
                if ctx:
                    entry["context_length"] = ctx
                models.append(entry)
    else:
        items = payload.get("data", payload) if isinstance(payload, dict) else payload
        if isinstance(items, list):
            for item in items:
                if not isinstance(item, dict):
                    continue
                mid = str(item.get("id") or item.get("name") or "")
                if mid:
                    top_prov = item.get("top_provider") if isinstance(item.get("top_provider"), dict) else {}
                    ctx = parse_context_length(
                        item.get("context_length")
                        or item.get("max_context_length")
                        or item.get("max_model_len")
                        or item.get("context_window")
                        or top_prov.get("context_length")
                    )
                    owner = item.get("owned_by") or item.get("display_name") or ""
                    info = str(owner) + (f" · {ctx // 1000}k ctx" if ctx and ctx >= 1000 else "")
                    entry = {"id": mid, "info": info.strip(" ·")}
                    if ctx:
                        entry["context_length"] = ctx
                    models.append(entry)

    # Deduplicate while sorting predictably
    seen = set()
    unique: List[Dict[str, Any]] = []
    for m in models:
        if m["id"] not in seen:
            seen.add(m["id"])
            unique.append(m)
    unique.sort(key=lambda x: x["id"])
    return unique, None


def shorten_path(path: Path) -> str:
    """Render ~/... style display path like modern developer CLIs."""
    try:
        rel = path.resolve().relative_to(Path.home().resolve())
        return "~/" + rel.as_posix()
    except ValueError:
        return str(path.resolve())


def discover_project_context(workspace: Path, skip_frontier_md: bool = False) -> str:
    """Build concise repository context from FRONTIER.md / AGENTS.md / directory layout & git."""
    sections: List[str] = []

    mem_names = ("AGENTS.md", "CLAUDE.md") if skip_frontier_md else ("FRONTIER.md", "AGENTS.md", "CLAUDE.md")
    for mem_name in mem_names:
        mem_file = workspace / mem_name
        if mem_file.exists() and mem_file.is_file():
            try:
                text = mem_file.read_text(encoding="utf-8", errors="replace")[:8000]
                sections.append(
                    f"### Project Instructions ({mem_name})\n"
                    f"<project_instructions file=\"{mem_name}\">\n{text}\n</project_instructions>"
                )
            except OSError:
                pass

    # Detect git branch & modified summary without blocking
    try:
        branch_proc = subprocess.run(
            ["git", "-C", str(workspace), "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True,
            text=True,
            timeout=1.5,
        )
        if branch_proc.returncode == 0:
            branch = branch_proc.stdout.strip()
            status_proc = subprocess.run(
                ["git", "-C", str(workspace), "status", "--short"],
                capture_output=True,
                text=True,
                timeout=1.5,
            )
            status_lines = status_proc.stdout.strip().splitlines()[:15]
            sections.append(
                f"### Git State\nBranch: {branch}\n"
                + ("\n".join(status_lines) if status_lines else "Clean working tree.")
            )
    except Exception:
        pass

    # Top-level files
    try:
        entries = sorted(
            [f"{e.name}/" if e.is_dir() else e.name for e in workspace.iterdir() if not e.name.startswith(".git")][:40]
        )
        if entries:
            sections.append("### Top-Level Entries\n" + ", ".join(entries))
    except OSError:
        pass

    return "\n\n".join(sections)


def initialize_frontier_md(workspace: Path) -> Path:
    """Scan workspace and synthesize a concise (<10 lines) FRONTIER.md project memory guide."""
    entries = [e.name for e in workspace.iterdir() if not e.name.startswith(".")]
    test_cmd = "pytest"
    if (workspace / "package.json").exists():
        test_cmd = "npm test"
    elif (workspace / "Cargo.toml").exists():
        test_cmd = "cargo test"
    elif (workspace / "go.mod").exists():
        test_cmd = "go test ./..."

    content = (
        f"# FRONTIER.md — {workspace.name}\n"
        f"\n"
        f"- Test command: `{test_cmd}`\n"
        f"- Entries: {', '.join(sorted(entries)[:15])}\n"
        f"- Use surgical `edit_file` diffs and run tests after edits.\n"
        f"\n"
        f"<!-- Add project notes or custom agent rules below -->\n"
    )
    target = workspace / "FRONTIER.md"
    target.write_text(content, encoding="utf-8")
    return target
