"""Runtime settings.

Everything defaults to local mock backends so the platform runs with no cloud
resources. Set the Azure variables (see .env.example) and flip the *_MODE
switches to "azure" to use Azure AI Foundry / Azure OpenAI, Azure AI Search,
Azure AI Speech and Microsoft Entra ID.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parent.parent


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


def _float(name: str, default: float) -> float:
    try:
        return float(_env(name, str(default)))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # --- backend switches: "mock" | "azure" -------------------------------
    llm_mode: str = field(default_factory=lambda: _env("LLM_MODE", "mock"))
    search_mode: str = field(default_factory=lambda: _env("SEARCH_MODE", "mock"))
    auth_mode: str = field(default_factory=lambda: _env("AUTH_MODE", "mock"))
    speech_mode: str = field(default_factory=lambda: _env("SPEECH_MODE", "mock"))
    agents_mode: str = field(default_factory=lambda: _env("AGENTS_MODE", "builtin"))  # builtin | autogen

    # --- Azure AI Foundry / Azure OpenAI ----------------------------------
    azure_openai_endpoint: str = field(default_factory=lambda: _env("AZURE_OPENAI_ENDPOINT"))
    azure_openai_api_key: str = field(default_factory=lambda: _env("AZURE_OPENAI_API_KEY"))
    azure_openai_api_version: str = field(default_factory=lambda: _env("AZURE_OPENAI_API_VERSION", "2024-10-21"))
    chat_deployment: str = field(default_factory=lambda: _env("AZURE_OPENAI_CHAT_DEPLOYMENT", "gpt-4o-mini"))
    embedding_deployment: str = field(default_factory=lambda: _env("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "text-embedding-3-small"))

    # --- Azure AI Search ---------------------------------------------------
    search_endpoint: str = field(default_factory=lambda: _env("AZURE_SEARCH_ENDPOINT"))
    search_api_key: str = field(default_factory=lambda: _env("AZURE_SEARCH_API_KEY"))
    search_index: str = field(default_factory=lambda: _env("AZURE_SEARCH_INDEX", "fieldforce-kb"))

    # --- Microsoft Entra ID -----------------------------------------------
    entra_tenant_id: str = field(default_factory=lambda: _env("ENTRA_TENANT_ID"))
    entra_client_id: str = field(default_factory=lambda: _env("ENTRA_CLIENT_ID"))  # API app registration (audience)

    # --- Azure AI Speech ---------------------------------------------------
    speech_key: str = field(default_factory=lambda: _env("AZURE_SPEECH_KEY"))
    speech_region: str = field(default_factory=lambda: _env("AZURE_SPEECH_REGION"))

    # --- GPT-4o Realtime (speech-to-speech) -------------------------------
    realtime_mode: str = field(default_factory=lambda: _env("REALTIME_MODE", "mock"))  # mock | azure
    realtime_deployment: str = field(default_factory=lambda: _env("AZURE_OPENAI_REALTIME_DEPLOYMENT", "gpt-4o-realtime-preview"))
    realtime_api_version: str = field(default_factory=lambda: _env("AZURE_OPENAI_REALTIME_API_VERSION", "2024-10-01-preview"))
    realtime_voice: str = field(default_factory=lambda: _env("REALTIME_VOICE", "alloy"))
    realtime_first_audio_budget_ms: float = field(default_factory=lambda: _float("REALTIME_FIRST_AUDIO_BUDGET_MS", 1000))

    # --- Quality bar ---------------------------------------------------------
    min_retrieval_score: float = field(default_factory=lambda: _float("MIN_RETRIEVAL_SCORE", 0.12))
    min_grounding: float = field(default_factory=lambda: _float("MIN_GROUNDING", 0.6))
    top_k: int = field(default_factory=lambda: int(_float("TOP_K", 4)))

    # --- Latency / caching ---------------------------------------------------
    latency_budget_ms: float = field(default_factory=lambda: _float("LATENCY_BUDGET_MS", 2500))
    voice_latency_budget_ms: float = field(default_factory=lambda: _float("VOICE_LATENCY_BUDGET_MS", 1500))
    cache_similarity: float = field(default_factory=lambda: _float("CACHE_SIMILARITY", 0.92))
    cache_ttl_s: float = field(default_factory=lambda: _float("CACHE_TTL_S", 3600))
    cache_size: int = field(default_factory=lambda: int(_float("CACHE_SIZE", 512)))

    # Knowledge-base profile: "voltara" (bundled demo, data/) or e.g. "cummins"
    # (data/cummins, filled by `python -m scripts.fetch_sources`). DATA_DIR overrides.
    kb_profile: str = field(default_factory=lambda: _env("KB_PROFILE", "voltara"))
    data_dir: Path = field(default_factory=lambda: Path(
        _env("DATA_DIR") or str(ROOT / "data" if _env("KB_PROFILE", "voltara") == "voltara"
                                else ROOT / "data" / _env("KB_PROFILE"))))


settings = Settings()


def load_profile(data_dir: Path | None = None) -> dict:
    """UI title, disclaimer, example questions and offline FAQ for the active KB."""
    import json

    path = (data_dir or settings.data_dir) / "profile.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"name": "custom", "app_title": "AI Field Force Assistant", "disclaimer": "", "examples": {}, "offline_faq": []}
