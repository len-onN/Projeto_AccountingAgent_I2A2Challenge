"""Testes offline de configuração, LLM helpers, ferramentas e executor seguro."""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from accounting_agent.config import Settings, load_settings
from accounting_agent.llm.factory import (
    GoogleGeminiStrategy,
    LMStudioStrategy,
    QuotaExceededError,
    build_quota_exceeded_error,
    build_structured_llm,
    extract_json_object,
    extract_text,
    get_provider_strategy,
    invoke_with_retry,
    is_quota_exceeded_error,
)
from accounting_agent.tools import (
    ErroFerramenta,
    InMemoryLedger,
    InMemoryPlanoDeContasRepo,
    build_accounting_tools,
    executar_com_seguranca,
)


def _tools_map(
    falhas_transitorias_simuladas: int = 0,
    operacao_texto: str | None = None,
):
    ledger = InMemoryLedger()
    plano_repo = InMemoryPlanoDeContasRepo()
    tools = build_accounting_tools(
        ledger=ledger,
        plano_repo=plano_repo,
        falhas_transitorias_simuladas=falhas_transitorias_simuladas,
        operacao_texto=operacao_texto,
    )
    return ledger, plano_repo, {t.name: t for t in tools}


# --- Configuração (config.py) ---


def test_settings_instanciacao_direta_sem_env() -> None:
    cfg = Settings(llm_provider="lmstudio")
    assert cfg.llm_provider == "lmstudio"
    assert cfg.lmstudio_model == "gemma-4-12b-it-qat"


def test_load_settings_provider_override_lmstudio_ignora_google_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("GOOGLE_API_KEY", "sua_chave_aqui")
    monkeypatch.setenv("LLM_TEMPERATURE", "")
    monkeypatch.setattr("accounting_agent.config.load_dotenv", lambda: False)

    cfg = load_settings(provider_override="lmstudio")
    assert cfg.llm_provider == "lmstudio"
    assert cfg.llm_temperature is None


def test_load_settings_google_rejeita_placeholder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("GOOGLE_API_KEY", "sua_chave_aqui")
    monkeypatch.setattr("accounting_agent.config.load_dotenv", lambda: False)

    with pytest.raises(ValueError, match="GOOGLE_API_KEY"):
        load_settings()


# --- Ferramentas (accounting_tools.py) ---


def test_consultar_plano_todas_as_contas() -> None:
    _, _, ferramentas = _tools_map()
    tool = ferramentas["consultar_plano_de_contas"]

    for arg in ({}, {"termo": ""}, {"termo": "todos"}, {"termo": "*"}):
        saida = tool.invoke(arg)
        linhas = saida.strip().splitlines()
        assert len(linhas) == 7
        assert "1.1.1 | Caixa | Ativo" in saida
        assert "4.1.2 | Despesa com aluguel | Despesa" in saida


def test_consultar_plano_termo_parcial_e_sem_acento() -> None:
    _, _, ferramentas = _tools_map()
    tool = ferramentas["consultar_plano_de_contas"]

    assert "4.1.1" in tool.invoke({"termo": "escritorio"})
    assert "3.1.1" in tool.invoke({"termo": "servicos"})
    assert "1.1.2" in tool.invoke({"termo": "banco"})
    assert "2.1.1" in tool.invoke({"termo": "passivo"})


def test_consultar_plano_termo_inexistente_lanca_erro_ferramenta() -> None:
    _, _, ferramentas = _tools_map()
    tool = ferramentas["consultar_plano_de_contas"]

    with pytest.raises(ErroFerramenta, match="Nenhuma conta encontrada"):
        tool.invoke({"termo": "criptomoeda"})


def test_registrar_lancamento_valido_persiste_no_ledger() -> None:
    ledger, _, ferramentas = _tools_map()
    tool = ferramentas["registrar_lancamento"]

    saida = tool.invoke(
        {
            "debito": "4.1.2",
            "credito": "1.1.2",
            "valor_debito": 2500.0,
            "valor_credito": 2500.0,
            "historico": "Pagamento de aluguel de novembro de 2026",
            "justificativa": "Despesa com aluguel paga via transferência bancária.",
        }
    )
    assert "Lançamento #1 registrado com sucesso" in saida
    assert "R$ 2.500,00" in saida
    assert ledger.contar() == 1
    salvo = ledger.obter(1)
    assert salvo is not None
    assert salvo.total_debitos == Decimal("2500.0")


@pytest.mark.parametrize(
    "payload,esperado",
    [
        (
            {
                "debito": "4.1.2",
                "credito": "1.1.2",
                "valor_debito": 2500.0,
                "valor_credito": 2400.0,
                "historico": "Pagamento divergente",
                "justificativa": "Teste de desbalanceamento.",
            },
            "desbalanceadas",
        ),
        (
            {
                "debito": "9.9.9",
                "credito": "1.1.2",
                "valor_debito": 100.0,
                "valor_credito": 100.0,
                "historico": "Pagamento com conta inválida",
                "justificativa": "Conta não existe no plano.",
            },
            "9.9.9",
        ),
        (
            {
                "debito": "4.1.2",
                "credito": "1.1.2",
                "valor_debito": 2500.005,
                "valor_credito": 2500.005,
                "historico": "Pagamento com milésimos",
                "justificativa": "Mais de duas casas decimais.",
            },
            "2 casas",
        ),
    ],
)
def test_registrar_lancamento_rejeita_dados_invalidos(
    payload: dict, esperado: str
) -> None:
    ledger, _, ferramentas = _tools_map()
    tool = ferramentas["registrar_lancamento"]

    with pytest.raises(ErroFerramenta) as exc_info:
        tool.invoke(payload)

    assert esperado in str(exc_info.value).lower()
    assert ledger.contar() == 0


def test_registrar_lancamento_schema_nao_expoe_operacao_texto() -> None:
    _, _, ferramentas = _tools_map(operacao_texto="Pagamento de aluguel de R$ 2.500,00.")
    tool = ferramentas["registrar_lancamento"]
    assert tool.args_schema is not None
    assert "operacao_texto" not in tool.args_schema.model_fields


def test_registrar_lancamento_rejeita_valor_divergente_da_operacao() -> None:
    ledger, _, ferramentas = _tools_map(
        operacao_texto="Pagamento de aluguel no valor de R$ 2.500,00 via banco."
    )
    tool = ferramentas["registrar_lancamento"]

    with pytest.raises(ErroFerramenta) as exc_info:
        tool.invoke(
            {
                "debito": "4.1.2",
                "credito": "1.1.2",
                "valor_debito": 250.0,
                "valor_credito": 250.0,
                "historico": "Pagamento de aluguel via transferência",
                "justificativa": "Despesa de aluguel debitada e banco creditado.",
            }
        )

    mensagem = str(exc_info.value)
    assert "R$ 2.500,00" in mensagem
    assert "R$ 250,00" in mensagem
    assert ledger.contar() == 0


# --- Executor Seguro (executor.py) ---


def test_executor_ferramenta_inexistente() -> None:
    _, _, ferramentas = _tools_map()
    msg = executar_com_seguranca(
        {"id": "c1", "name": "ferramenta_fantasma", "args": {}},
        ferramentas,
    )
    assert msg.status == "error"
    assert msg.tool_call_id == "c1"
    assert msg.name == "ferramenta_fantasma"
    assert "inexistente" in msg.content.lower()


def test_executor_pre_validacao_pydantic() -> None:
    _, _, ferramentas = _tools_map()
    msg = executar_com_seguranca(
        {
            "id": "c2",
            "name": "registrar_lancamento",
            "args": {
                "debito": "4.1.09",
                "credito": "1.1.2",
                "valor_debito": -50,
                "valor_credito": 50,
                "historico": "ok",
                "justificativa": "curta",
            },
        },
        ferramentas,
    )
    assert msg.status == "error"
    assert "argumentos inválidos" in msg.content.lower()
    assert "debito" in msg.content
    assert "valor_debito" in msg.content


def test_executor_captura_erro_ferramenta() -> None:
    _, _, ferramentas = _tools_map()
    msg = executar_com_seguranca(
        {
            "id": "c3",
            "name": "consultar_plano_de_contas",
            "args": {"termo": "inexistente_xyz"},
        },
        ferramentas,
    )
    assert msg.status == "error"
    assert msg.content.startswith("ERRO:")


def test_executor_retry_transitorio_recupera_e_chama_callback() -> None:
    _, _, ferramentas = _tools_map(falhas_transitorias_simuladas=2)
    retries_registrados: list[tuple[int, int, str, float]] = []

    def on_retry(tentativa: int, max_tentativas: int, exc: Exception, atraso: float) -> None:
        retries_registrados.append((tentativa, max_tentativas, str(exc), atraso))

    with patch("accounting_agent.tools.executor.time.sleep") as mock_sleep:
        msg = executar_com_seguranca(
            {"id": "c4", "name": "consultar_plano_de_contas", "args": {}},
            ferramentas,
            max_tentativas=3,
            espera_base=0.1,
            on_retry=on_retry,
        )

    assert msg.status == "success"
    assert "4.1.2 | Despesa com aluguel | Despesa" in msg.content
    assert len(retries_registrados) == 2
    assert retries_registrados[0][0] == 1
    assert retries_registrados[0][3] == pytest.approx(0.1)
    assert retries_registrados[1][0] == 2
    assert retries_registrados[1][3] == pytest.approx(0.2)
    assert mock_sleep.call_count == 2


def test_executor_esgota_tentativas_em_erro_transitorio() -> None:
    _, _, ferramentas = _tools_map(falhas_transitorias_simuladas=5)
    with patch("accounting_agent.tools.executor.time.sleep") as mock_sleep:
        msg = executar_com_seguranca(
            {"id": "c5", "name": "consultar_plano_de_contas", "args": {}},
            ferramentas,
            max_tentativas=3,
            espera_base=0.05,
        )

    assert msg.status == "error"
    assert "indisponível após 3 tentativas" in msg.content.lower()
    assert mock_sleep.call_count == 2


# --- Normalização e Strategy LLM (llm/factory.py) ---


def test_extract_text_filtra_blocos_thinking_gemini() -> None:
    msg = AIMessage(
        content=[
            {"type": "thinking", "thinking": "raciocínio interno secreto"},
            {"type": "text", "text": "Lançamento "},
            "concluído.",
        ]
    )
    assert extract_text(msg) == "Lançamento concluído."


def test_extract_text_remove_tags_brutas_gemma4() -> None:
    msg_think = AIMessage(content="<think>calculando saldo</think>\nResposta final.")
    assert extract_text(msg_think) == "Resposta final."

    msg_channel = AIMessage(
        content="<|channel>thought\nanalisando contas\n<channel|>Confirmado."
    )
    assert extract_text(msg_channel) == "Confirmado."

    msg_thought = AIMessage(
        content="<|thought|>etapa interna<|/thought|>Tudo certo."
    )
    assert extract_text(msg_thought) == "Tudo certo."


def test_extract_json_object_remove_cercas_e_preambulo() -> None:
    bruto = """
    <think>vou montar o json</think>
    Segue o plano solicitado:
    ```json
    {"objetivo_resumido": "Pagar aluguel", "etapas": []}
    ```
    Espero que ajude!
    """
    extraido = extract_json_object(bruto)
    assert json.loads(extraido) == {"objetivo_resumido": "Pagar aluguel", "etapas": []}

    with pytest.raises(ValueError):
        extract_json_object("sem objeto json aqui")


def test_strategy_selection_e_fallback_structured_output() -> None:
    class _Schema(BaseModel):
        nome: str = Field(...)

    class _FakeLLM:
        def with_structured_output(self, schema):
            return ("fallback", schema)

    assert isinstance(get_provider_strategy(Settings(llm_provider="google")), GoogleGeminiStrategy)
    assert isinstance(get_provider_strategy(Settings(llm_provider="lmstudio")), LMStudioStrategy)

    resultado = build_structured_llm(_FakeLLM(), _Schema, Settings(llm_provider="lmstudio"))
    assert resultado == ("fallback", _Schema)


def test_invoke_with_retry_apenas_em_falhas_transitorias() -> None:
    chamadas = 0

    def falha_duas_vezes() -> str:
        nonlocal chamadas
        chamadas += 1
        if chamadas < 3:
            raise TimeoutError("timed out")
        return "ok"

    with patch("accounting_agent.llm.factory.time.sleep") as mock_sleep:
        assert invoke_with_retry(falha_duas_vezes, max_retries=3, base_delay=0.1) == "ok"
    assert chamadas == 3
    assert mock_sleep.call_count == 2

    chamadas_401 = 0

    def erro_auth() -> str:
        nonlocal chamadas_401
        chamadas_401 += 1
        raise RuntimeError("HTTP 401 Unauthorized")

    with patch("accounting_agent.llm.factory.time.sleep") as mock_sleep:
        with pytest.raises(RuntimeError, match="401"):
            invoke_with_retry(erro_auth, max_retries=3, base_delay=0.1)
    assert chamadas_401 == 1
    assert mock_sleep.call_count == 0

    chamadas_val = 0

    def erro_value() -> str:
        nonlocal chamadas_val
        chamadas_val += 1
        raise ValueError("erro de validação")

    with pytest.raises(ValueError):
        invoke_with_retry(erro_value, max_retries=3, base_delay=0.1)
    assert chamadas_val == 1


def test_invoke_with_retry_fail_fast_em_429_sem_sleep() -> None:
    erro_real = (
        "Error calling model 'gemini-helium' (RESOURCE_EXHAUSTED): 429 RESOURCE_EXHAUSTED. "
        "{'error': {'code': 429, 'message': 'Please retry in 7h24m11.297s.', "
        "'status': 'RESOURCE_EXHAUSTED', 'details': ["
        "{'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
        "'quotaDimensions': {'location': 'global', 'model': 'gemini-helium'}, "
        "'quotaValue': '20'}, {'retryDelay': '26651s'}]}}"
    )
    chamadas = 0

    def erro_quota() -> str:
        nonlocal chamadas
        chamadas += 1
        raise RuntimeError(erro_real)

    assert is_quota_exceeded_error(RuntimeError(erro_real)) is True

    with patch("accounting_agent.llm.factory.time.sleep") as mock_sleep:
        with pytest.raises(QuotaExceededError) as exc_info:
            invoke_with_retry(erro_quota, max_retries=3, base_delay=1.0)

    assert chamadas == 1
    assert mock_sleep.call_count == 0
    exc = exc_info.value
    assert exc.model == "gemini-helium"
    assert exc.quota_value == "20"
    assert exc.quota_id == "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
    assert exc.retry_delay_seconds == 26651.0
    assert "7h 24min 11s" in str(exc)
    assert "https://aistudio.google.com/rate-limit" in str(exc)


def test_build_quota_exceeded_error_parse_fallback_retry_in_e_sem_prazo() -> None:
    agora = datetime(2026, 12, 30, 21, 30, 0)
    exc_retry_in = RuntimeError(
        "429 RESOURCE_EXHAUSTED Please retry in 2h5m30s."
    )
    parsed = build_quota_exceeded_error(exc_retry_in, agora=agora)
    assert parsed.retry_delay_seconds == 2 * 3600 + 5 * 60 + 30
    assert parsed.estimated_reset_at == datetime(2026, 12, 30, 23, 35, 30)
    assert "30/12/2026 23:35:30" in str(parsed)

    exc_sem_prazo = RuntimeError("HTTP 429 Too Many Requests")
    parsed_sem = build_quota_exceeded_error(exc_sem_prazo, agora=agora)
    assert parsed_sem.retry_delay_seconds is None
    assert parsed_sem.estimated_reset_at is None
    assert "não informou o prazo de renovação" in str(parsed_sem)


def test_google_strategy_desabilita_retries_internos_sdk() -> None:
    settings = Settings(llm_provider="google", google_api_key="fake-key")
    with patch("langchain_google_genai.ChatGoogleGenerativeAI") as mock_cls:
        GoogleGeminiStrategy().create_chat_model(settings)
    assert mock_cls.call_args.kwargs["max_retries"] == 0
