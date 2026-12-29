"""Configuração central e leitura de variáveis de ambiente."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

VALID_PROVIDERS = frozenset({"google", "lmstudio"})
VALID_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high", "xhigh"})
PLACEHOLDER_GOOGLE_KEY = "sua_chave_aqui"


@dataclass(frozen=True)
class Settings:
    """Parâmetros de configuração imutáveis do AccountingAgent."""

    llm_provider: str = "google"
    google_api_key: Optional[str] = None
    google_model: str = "gemini-helium"
    google_thinking_level: Optional[str] = "minimal"
    lmstudio_base_url: str = "http://localhost:1234/v1"
    lmstudio_api_key: str = "lm-studio"
    lmstudio_model: str = "gemma-4-12b-it-qat"
    llm_temperature: Optional[float] = None
    llm_max_retries: int = 3
    llm_retry_base_delay: float = 1.0
    max_iterations: int = 8
    max_consecutive_errors: int = 3
    tool_max_retries: int = 3
    tool_retry_base_delay: float = 0.2


def _parse_optional_float(raw: Optional[str]) -> Optional[float]:
    if raw is None or not raw.strip():
        return None
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Valor numérico inválido para LLM_TEMPERATURE: {raw!r}") from exc


def _parse_int(name: str, raw: Optional[str], default: int) -> int:
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Valor inteiro inválido para {name}: {raw!r}") from exc


def _parse_float(name: str, raw: Optional[str], default: float) -> float:
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError as exc:
        raise ValueError(f"Valor numérico inválido para {name}: {raw!r}") from exc


def load_settings(provider_override: Optional[str] = None) -> Settings:
    """Carrega configurações do `.env`/ambiente validando o provedor efetivo."""
    load_dotenv()

    raw_provider = (
        provider_override
        if provider_override is not None
        else os.getenv("LLM_PROVIDER", "google")
    )
    llm_provider = raw_provider.strip().lower()
    if llm_provider not in VALID_PROVIDERS:
        validos = ", ".join(sorted(VALID_PROVIDERS))
        raise ValueError(
            f"Provedor LLM inválido: {llm_provider!r}. Valores aceitos: {validos}."
        )

    google_api_key_raw = os.getenv("GOOGLE_API_KEY")
    google_api_key = google_api_key_raw.strip() if google_api_key_raw is not None else None
    if llm_provider == "google":
        if not google_api_key or google_api_key == PLACEHOLDER_GOOGLE_KEY:
            raise ValueError(
                "GOOGLE_API_KEY não configurada ou ainda está com o placeholder "
                "'sua_chave_aqui'. Defina sua chave no arquivo .env ou use "
                "LLM_PROVIDER=lmstudio / --provider lmstudio."
            )

    google_model = os.getenv("GOOGLE_MODEL", "gemini-helium").strip() or "gemini-helium"

    raw_thinking = os.getenv("GOOGLE_THINKING_LEVEL")
    if raw_thinking is None:
        google_thinking_level: Optional[str] = "minimal"
    elif not raw_thinking.strip():
        google_thinking_level = None
    else:
        google_thinking_level = raw_thinking.strip().lower()
        if google_thinking_level not in VALID_THINKING_LEVELS:
            validos = ", ".join(sorted(VALID_THINKING_LEVELS))
            raise ValueError(
                f"GOOGLE_THINKING_LEVEL inválido: {google_thinking_level!r}. "
                f"Valores aceitos: {validos}."
            )

    lmstudio_base_url = (
        os.getenv("LMSTUDIO_BASE_URL", "http://localhost:1234/v1").strip()
        or "http://localhost:1234/v1"
    )
    lmstudio_api_key = os.getenv("LMSTUDIO_API_KEY", "lm-studio").strip() or "lm-studio"
    lmstudio_model = (
        os.getenv("LMSTUDIO_MODEL", "gemma-4-12b-it-qat").strip()
        or "gemma-4-12b-it-qat"
    )

    return Settings(
        llm_provider=llm_provider,
        google_api_key=google_api_key or None,
        google_model=google_model,
        google_thinking_level=google_thinking_level,
        lmstudio_base_url=lmstudio_base_url,
        lmstudio_api_key=lmstudio_api_key,
        lmstudio_model=lmstudio_model,
        llm_temperature=_parse_optional_float(os.getenv("LLM_TEMPERATURE")),
        llm_max_retries=_parse_int("LLM_MAX_RETRIES", os.getenv("LLM_MAX_RETRIES"), 3),
        llm_retry_base_delay=_parse_float(
            "LLM_RETRY_BASE_DELAY", os.getenv("LLM_RETRY_BASE_DELAY"), 1.0
        ),
        max_iterations=_parse_int("MAX_ITERATIONS", os.getenv("MAX_ITERATIONS"), 8),
        max_consecutive_errors=_parse_int(
            "MAX_CONSECUTIVE_ERRORS", os.getenv("MAX_CONSECUTIVE_ERRORS"), 3
        ),
        tool_max_retries=_parse_int(
            "TOOL_MAX_RETRIES", os.getenv("TOOL_MAX_RETRIES"), 3
        ),
        tool_retry_base_delay=_parse_float(
            "TOOL_RETRY_BASE_DELAY", os.getenv("TOOL_RETRY_BASE_DELAY"), 0.2
        ),
    )
