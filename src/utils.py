"""
utils.py

Helpers for configuration and Claude API access.

- Reads settings from a local .env file (if present) and from environment variables.
- Returns the Claude API key and the Claude model name used by the agent.

Never hard-code your API key in source files. Keep it in .env (which is git-ignored)
or in your shell environment.
"""

import os
from pathlib import Path

DEFAULT_PROVIDER = "anthropic"
DEFAULT_ANTHROPIC_MODEL = "claude-sonnet-4-5"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def load_env_file(path: Path = ENV_FILE) -> None:
    """Load KEY=VALUE pairs from a .env file into os.environ.

    Existing environment variables are never overwritten.
    """
    if not path.exists():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


# Load settings as soon as this module is imported, so other modules
# can read os.environ safely after importing utils.
load_env_file()


def get_llm_provider() -> str:
    """Return the configured provider: anthropic or openai."""
    provider = os.environ.get("LLM_PROVIDER", DEFAULT_PROVIDER).strip().lower()
    if provider not in {"anthropic", "openai"}:
        raise RuntimeError(
            f"Unknown LLM_PROVIDER '{provider}'. Use 'anthropic' or 'openai'."
        )
    return provider


def get_model() -> str:
    """Return the configured model, with a provider-specific default."""
    provider = get_llm_provider()
    value = os.environ.get("MODEL", "").strip()
    if value:
        return value

    legacy = os.environ.get("CLAUDE_MODEL", "").strip()
    if provider == "anthropic" and legacy:
        return legacy
    return DEFAULT_ANTHROPIC_MODEL if provider == "anthropic" else DEFAULT_OPENAI_MODEL


def get_api_key() -> str:
    """Return the API key for the selected provider."""
    provider = get_llm_provider()
    if provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        env_name = "ANTHROPIC_API_KEY"
    else:
        key = os.environ.get("OPENAI_API_KEY", "").strip()
        env_name = "OPENAI_API_KEY"
    if not key:
        raise RuntimeError(f"{env_name} is not set. Add it to .env or export it in your shell.")
    return key


# Backward-compatible names used by existing code.
def get_claude_api_key() -> str:
    return get_api_key()


def get_claude_model() -> str:
    return get_model()
