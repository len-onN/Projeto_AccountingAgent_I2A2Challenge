"""Strategy/Adapter por provedor, sanitização de texto/JSON e retry para LLMs."""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timedelta
from typing import Any, Callable, Optional, Protocol, TypeVar

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from accounting_agent.config import Settings

T = TypeVar("T")

_THINKING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|channel>thought.*?<channel\|>", re.DOTALL | re.IGNORECASE),
    re.compile(r"<\|thought\|>.*?<\|/thought\|>", re.DOTALL | re.IGNORECASE),
)
_MARKDOWN_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)

_NON_RETRYABLE_TOKENS = (
    "401",
    "403",
    "429",
    "unauthorized",
    "forbidden",
    "permission_denied",
    "invalid_api_key",
    "api key not valid",
    "resource_exhausted",
    "rate limit",
    "ratelimit",
    "quota exceeded",
    "too many requests",
)
_QUOTA_TOKENS = (
    "429",
    "resource_exhausted",
    "rate limit",
    "ratelimit",
    "quota exceeded",
    "too many requests",
)
_RETRYABLE_TOKENS = (
    "500",
    "502",
    "503",
    "504",
    "internal server error",
    "bad gateway",
    "service unavailable",
    "gateway timeout",
    "overloaded",
    "temporarily unavailable",
    "timeout",
    "timed out",
    "connection reset",
    "connection aborted",
    "connection refused",
)
_RETRYABLE_STATUS_CODES = frozenset({500, 502, 503, 504})
_NON_RETRYABLE_STATUS_CODES = frozenset({400, 401, 403, 404, 429})

_QUOTA_RETRY_DELAY_SECONDS_RE = re.compile(
    r"['\"]retryDelay['\"]\s*:\s*['\"](\d+(?:\.\d+)?)s['\"]", re.IGNORECASE
)
_QUOTA_RETRY_IN_RE = re.compile(
    r"retry\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(\d+(?:\.\d+)?)s", re.IGNORECASE
)
_QUOTA_VALUE_RE = re.compile(
    r"['\"]quotaValue['\"]\s*:\s*['\"]?(\d+)['\"]?", re.IGNORECASE
)
_QUOTA_ID_RE = re.compile(
    r"['\"]quotaId['\"]\s*:\s*['\"]([^'\"]+)['\"]", re.IGNORECASE
)
_QUOTA_MODEL_RE = re.compile(
    r"(?:calling model\s+|['\"]model['\"]\s*:\s*)['\"]([^'\"]+)['\"]", re.IGNORECASE
)


def _formatar_duracao(segundos: float) -> str:
    total = max(0, int(round(segundos)))
    horas, resto = divmod(total, 3600)
    minutos, segs = divmod(resto, 60)
    partes: list[str] = []
    if horas:
        partes.append(f"{horas}h")
    if minutos:
        partes.append(f"{minutos}min")
    if segs or not partes:
        partes.append(f"{segs}s")
    return " ".join(partes)


class QuotaExceededError(RuntimeError):
    """Erro de cota/rate limit (HTTP 429 / RESOURCE_EXHAUSTED) sem retry automático."""

    def __init__(
        self,
        *,
        original_error: str,
        model: Optional[str] = None,
        quota_value: Optional[str] = None,
        quota_id: Optional[str] = None,
        retry_delay_seconds: Optional[float] = None,
        estimated_reset_at: Optional[datetime] = None,
    ) -> None:
        self.original_error = original_error
        self.model = model
        self.quota_value = quota_value
        self.quota_id = quota_id
        self.retry_delay_seconds = retry_delay_seconds
        self.estimated_reset_at = estimated_reset_at
        super().__init__(self.formatar_mensagem())

    def formatar_mensagem(self) -> str:
        linhas = ["Cota da API esgotada (HTTP 429 / RESOURCE_EXHAUSTED)."]
        detalhes: list[str] = []
        if self.model:
            detalhes.append(f"Modelo: {self.model}")
        if self.quota_value and self.quota_id:
            detalhes.append(
                f"Limite informado: {self.quota_value} requisições ({self.quota_id})"
            )
        elif self.quota_value:
            detalhes.append(f"Limite informado: {self.quota_value} requisições")
        elif self.quota_id:
            detalhes.append(f"Métrica: {self.quota_id}")
        if detalhes:
            linhas.append(" | ".join(detalhes) + ".")

        if self.retry_delay_seconds is not None and self.estimated_reset_at is not None:
            duracao = _formatar_duracao(self.retry_delay_seconds)
            previsao = self.estimated_reset_at.strftime("%d/%m/%Y %H:%M:%S")
            linhas.append(
                f"Tempo informado para liberação: ~{duracao} "
                f"(renovação estimada em {previsao}, horário local)."
            )
        else:
            linhas.append("A API não informou o prazo de renovação.")

        linhas.append("Consulte uso e limites em: https://aistudio.google.com/rate-limit")
        linhas.append("Execução encerrada sem novas tentativas (retries).")
        return "\n".join(linhas)


class LLMProviderStrategy(Protocol):
    """Contrato de criação e structured output para provedores de LLM."""

    def create_chat_model(self, settings: Settings) -> BaseChatModel:
        ...

    def bind_structured_output(
        self, llm: BaseChatModel, schema: type[BaseModel]
    ) -> Runnable:
        ...


class GoogleGeminiStrategy:
    """Estratégia para Google Gemini Developer API (AI Studio)."""

    def create_chat_model(self, settings: Settings) -> BaseChatModel:
        from langchain_google_genai import ChatGoogleGenerativeAI

        kwargs: dict[str, Any] = {
            "model": settings.google_model,
            "api_key": settings.google_api_key,
            # Desabilita retries internos do SDK para que invoke_with_retry
            # controle o comportamento (ex.: fail-fast imediato em HTTP 429).
            "max_retries": 0,
        }
        if settings.google_thinking_level is not None:
            kwargs["thinking_level"] = settings.google_thinking_level
        if settings.llm_temperature is not None:
            kwargs["temperature"] = settings.llm_temperature
        return ChatGoogleGenerativeAI(**kwargs)

    def bind_structured_output(
        self, llm: BaseChatModel, schema: type[BaseModel]
    ) -> Runnable:
        return llm.with_structured_output(schema)


class LMStudioStrategy:
    """Estratégia para LM Studio local (endpoint OpenAI-compatible)."""

    def create_chat_model(self, settings: Settings) -> BaseChatModel:
        from langchain_openai import ChatOpenAI

        temperature = (
            settings.llm_temperature if settings.llm_temperature is not None else 0.0
        )
        return ChatOpenAI(
            model=settings.lmstudio_model,
            base_url=settings.lmstudio_base_url,
            api_key=settings.lmstudio_api_key,
            temperature=temperature,
            streaming=False,
        )

    def bind_structured_output(
        self, llm: BaseChatModel, schema: type[BaseModel]
    ) -> Runnable:
        try:
            return llm.with_structured_output(schema, method="json_schema")
        except TypeError:
            return llm.with_structured_output(schema)


def get_provider_strategy(settings: Settings) -> LLMProviderStrategy:
    """Seleciona a estratégia correspondente ao provedor configurado."""
    provider = settings.llm_provider.strip().lower()
    if provider == "google":
        return GoogleGeminiStrategy()
    if provider == "lmstudio":
        return LMStudioStrategy()
    raise ValueError(
        f"Provedor LLM não suportado: {settings.llm_provider!r}. "
        "Use 'google' ou 'lmstudio'."
    )


def create_chat_model(settings: Settings) -> BaseChatModel:
    """Cria o modelo de chat usando a estratégia do provedor."""
    return get_provider_strategy(settings).create_chat_model(settings)


def build_structured_llm(
    llm: BaseChatModel, schema: type[BaseModel], settings: Settings
) -> Runnable:
    """Aplica structured output respeitando a estratégia do provedor."""
    return get_provider_strategy(settings).bind_structured_output(llm, schema)


def _strip_thinking_tags(text: str) -> str:
    cleaned = text
    for pattern in _THINKING_PATTERNS:
        cleaned = pattern.sub("", cleaned)
    return cleaned.strip()


def extract_text(message: AIMessage) -> str:
    """Extrai apenas texto visível de AIMessage, removendo blocos de pensamento."""
    content = message.content
    if isinstance(content, list):
        partes: list[str] = []
        for item in content:
            if isinstance(item, str):
                partes.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                texto = item.get("text")
                if isinstance(texto, str):
                    partes.append(texto)
        raw_text = "".join(partes)
    elif isinstance(content, str):
        raw_text = content
    elif content is None:
        raw_text = ""
    else:
        raw_text = str(content)

    return _strip_thinking_tags(raw_text)


def _find_balanced_json_object(text: str) -> str:
    start = text.find("{")
    while start != -1:
        depth = 0
        in_string = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue

            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : idx + 1]
                    try:
                        parsed = json.loads(candidate)
                    except json.JSONDecodeError:
                        break
                    if isinstance(parsed, dict):
                        return candidate
                    break
        start = text.find("{", start + 1)

    raise ValueError("Nenhum objeto JSON válido encontrado na resposta.")


def extract_json_object(text: str) -> str:
    """Remove cercas Markdown e extrai o objeto JSON `{...}` externo válido."""
    cleaned = _strip_thinking_tags(text)
    fence_match = _MARKDOWN_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif "```" in cleaned:
        cleaned = re.sub(r"```(?:json)?", "", cleaned, flags=re.IGNORECASE).strip()

    return _find_balanced_json_object(cleaned)


def _extract_status_code(exc: BaseException) -> int | None:
    for attr in ("status_code", "code", "http_status"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    if response is not None:
        status_code = getattr(response, "status_code", None)
        if isinstance(status_code, int):
            return status_code
    return None


def is_quota_exceeded_error(exc: BaseException) -> bool:
    """Detecta erros de cota/rate limit (HTTP 429 / RESOURCE_EXHAUSTED)."""
    if isinstance(exc, QuotaExceededError):
        return True
    if _extract_status_code(exc) == 429:
        return True
    exc_type_name = type(exc).__name__.lower()
    if any(tok in exc_type_name for tok in ("ratelimit", "resourceexhausted")):
        return True
    message = str(exc).lower()
    return any(tok in message for tok in _QUOTA_TOKENS)


def _extrair_retry_delay_segundos(message: str) -> Optional[float]:
    match_delay = _QUOTA_RETRY_DELAY_SECONDS_RE.search(message)
    if match_delay:
        return float(match_delay.group(1))
    match_in = _QUOTA_RETRY_IN_RE.search(message)
    if match_in:
        horas = int(match_in.group(1) or 0)
        minutos = int(match_in.group(2) or 0)
        segundos = float(match_in.group(3))
        return horas * 3600 + minutos * 60 + segundos
    return None


def build_quota_exceeded_error(
    exc: BaseException, agora: Optional[datetime] = None
) -> QuotaExceededError:
    """Constrói `QuotaExceededError` extraindo metadados úteis da resposta da API."""
    if isinstance(exc, QuotaExceededError):
        return exc
    message = str(exc)
    retry_delay = _extrair_retry_delay_segundos(message)
    referencia = agora or datetime.now()
    estimated_reset = (
        referencia + timedelta(seconds=retry_delay)
        if retry_delay is not None
        else None
    )
    match_model = _QUOTA_MODEL_RE.search(message)
    match_value = _QUOTA_VALUE_RE.search(message)
    match_id = _QUOTA_ID_RE.search(message)
    return QuotaExceededError(
        original_error=message,
        model=match_model.group(1) if match_model else None,
        quota_value=match_value.group(1) if match_value else None,
        quota_id=match_id.group(1) if match_id else None,
        retry_delay_seconds=retry_delay,
        estimated_reset_at=estimated_reset,
    )


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (ValueError, ValidationError, TypeError, KeyError)):
        return False

    if is_quota_exceeded_error(exc):
        return False

    status_code = _extract_status_code(exc)
    if status_code in _NON_RETRYABLE_STATUS_CODES:
        return False
    if status_code in _RETRYABLE_STATUS_CODES:
        return True

    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True

    exc_type_name = type(exc).__name__.lower()
    if any(tok in exc_type_name for tok in ("timeout", "connection")):
        return True

    message = str(exc).lower()
    if any(tok in message for tok in _NON_RETRYABLE_TOKENS):
        return False
    if any(tok in message for tok in _RETRYABLE_TOKENS):
        return True

    return False


def invoke_with_retry(
    callable_fn: Callable[[], T],
    max_retries: int = 3,
    base_delay: float = 1.0,
) -> T:
    """Executa `callable_fn` com backoff exponencial em erros transitórios.

    Erros de cota/rate limit (HTTP 429 / RESOURCE_EXHAUSTED) interrompem
    imediatamente sem retry, levantando `QuotaExceededError`.
    """
    if max_retries < 0:
        raise ValueError("max_retries deve ser maior ou igual a zero.")

    tentativa = 0
    while True:
        try:
            return callable_fn()
        except Exception as exc:
            if is_quota_exceeded_error(exc):
                raise build_quota_exceeded_error(exc) from exc
            if not _is_transient_error(exc) or tentativa >= max_retries:
                raise
            delay = base_delay * (2**tentativa)
            time.sleep(delay)
            tentativa += 1
