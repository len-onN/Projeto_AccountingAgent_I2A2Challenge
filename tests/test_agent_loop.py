"""Testes 100% offline do planner, agent loop, observabilidade e CLI."""

from __future__ import annotations

from collections import deque
from decimal import Decimal
from pathlib import Path
from typing import Any, Optional

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

import accounting_agent.__main__ as cli_module
from accounting_agent.agents.accounting_agent import AccountingAgent
from accounting_agent.agents.planner import gerar_plano
from accounting_agent.agents.prompts import PROMPT_EXECUTOR, PROMPT_PLANEJADOR
from accounting_agent.agents.schemas import (
    EtapaPlanejada,
    EventoLog,
    PlanoExecucao,
    PlanoGerado,
)
from accounting_agent.config import Settings
from accounting_agent.tools.chart_of_accounts import (
    PLANO_DE_CONTAS_OFICIAL,
    InMemoryLedger,
    InMemoryPlanoDeContasRepo,
)


def _plano_padrao() -> PlanoGerado:
    return PlanoGerado(
        objetivo_resumido="Registrar pagamento de aluguel por transferência bancária",
        etapas=[
            EtapaPlanejada(
                ordem=1,
                descricao="Consultar o plano de contas completo",
                ferramenta_prevista="consultar_plano_de_contas",
            ),
            EtapaPlanejada(
                ordem=2,
                descricao="Registrar o lançamento contábil em partidas dobradas",
                ferramenta_prevista="registrar_lancamento",
            ),
            EtapaPlanejada(
                ordem=3,
                descricao="Apresentar confirmação final com justificativa",
                ferramenta_prevista=None,
            ),
        ],
    )


class _StructuredStub:
    def __init__(self, resultado: Any = None, erro: Optional[Exception] = None) -> None:
        self._resultado = resultado
        self._erro = erro

    def invoke(self, msgs: list[BaseMessage]) -> Any:
        if self._erro is not None:
            raise self._erro
        return self._resultado


class ModeloSimulado:
    """Dublê determinístico de LLM compatível com structured output e tool calling."""

    def __init__(
        self,
        respostas: list[AIMessage],
        plano: Optional[PlanoGerado] = None,
        erro_structured: Optional[Exception] = None,
        respostas_fallback: Optional[list[AIMessage]] = None,
    ) -> None:
        self._fila: deque[AIMessage] = deque(respostas)
        self._fila_fallback: deque[AIMessage] = deque(respostas_fallback or [])
        self._plano = plano if plano is not None else _plano_padrao()
        self._erro_structured = erro_structured
        self.historico_chamadas: list[list[BaseMessage]] = []
        self.tools_vinculadas: list[Any] = []
        self.kwargs_structured: list[dict[str, Any]] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _StructuredStub:
        self.kwargs_structured.append(dict(kwargs))
        if self._erro_structured is not None:
            return _StructuredStub(erro=self._erro_structured)
        return _StructuredStub(resultado=self._plano)

    def bind_tools(self, tools: Any, **kwargs: Any) -> ModeloSimulado:
        self.tools_vinculadas = list(tools)
        return self

    def invoke(self, msgs: list[BaseMessage]) -> AIMessage:
        self.historico_chamadas.append(list(msgs))
        if self._fila_fallback:
            return self._fila_fallback.popleft()
        if not self._fila:
            raise AssertionError("ModeloSimulado ficou sem respostas roteirizadas.")
        return self._fila.popleft()


def _settings_teste(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "llm_provider": "google",
        "google_api_key": "fake-key-for-tests",
        "google_model": "gemini-helium",
        "google_thinking_level": "minimal",
        "llm_max_retries": 1,
        "llm_retry_base_delay": 0.0,
        "max_iterations": 8,
        "max_consecutive_errors": 3,
        "tool_max_retries": 3,
        "tool_retry_base_delay": 0.0,
    }
    base.update(overrides)
    return Settings(**base)


def _call_consulta(call_id: str = "c1", args: Optional[dict[str, Any]] = None) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "name": "consultar_plano_de_contas",
                "args": {} if args is None else args,
            }
        ],
    )


def _call_registro(
    call_id: str = "c2",
    debito: str = "4.1.2",
    credito: str = "1.1.2",
    valor_debito: float = 2500.0,
    valor_credito: float = 2500.0,
    historico: str = "Pagamento de aluguel de novembro de 2026 via transferência bancária.",
    justificativa: str = "Despesa com aluguel aumenta a débito e saída bancária reduz o ativo a crédito.",
) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {
                "id": call_id,
                "name": "registrar_lancamento",
                "args": {
                    "debito": debito,
                    "credito": credito,
                    "valor_debito": valor_debito,
                    "valor_credito": valor_credito,
                    "historico": historico,
                    "justificativa": justificativa,
                },
            }
        ],
    )


def test_prompts_nao_vazam_plano_de_contas() -> None:
    for prompt in (PROMPT_PLANEJADOR, PROMPT_EXECUTOR):
        assert "<operacao>" in prompt
        assert "consultar_plano_de_contas" in prompt
        for conta in PLANO_DE_CONTAS_OFICIAL:
            assert conta.codigo not in prompt
            assert conta.nome.lower() not in prompt.lower()


@pytest.mark.parametrize(
    ("entrada", "esperado"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("nenhuma", None),
        ("NENHUMA", None),
        ("null", None),
        ("finalizar", None),
        ("resposta_final", None),
        ("outra_ferramenta", None),
        ("consultar_plano_de_contas", "consultar_plano_de_contas"),
        ("  REGISTRAR_LANCAMENTO  ", "registrar_lancamento"),
    ],
)
def test_etapa_planejada_normaliza_ferramenta_prevista(
    entrada: Any, esperado: Optional[str]
) -> None:
    etapa = EtapaPlanejada(
        ordem=10,
        descricao="Etapa de teste",
        ferramenta_prevista=entrada,
    )
    assert etapa.ferramenta_prevista == esperado


def test_plano_execucao_from_gerado_renumera_e_forca_pendente() -> None:
    gerado = PlanoGerado(
        objetivo_resumido="  Executar lançamento  ",
        etapas=[
            EtapaPlanejada(
                ordem=5,
                descricao="Consultar catálogo",
                ferramenta_prevista="consultar_plano_de_contas",
            ),
            EtapaPlanejada(
                ordem=99,
                descricao="Responder usuário",
                ferramenta_prevista="nenhuma",
            ),
        ],
    )
    plano = PlanoExecucao.from_gerado(gerado)
    assert [e.ordem for e in plano.etapas] == [1, 2]
    assert all(e.status == "pendente" for e in plano.etapas)
    assert plano.etapas[1].ferramenta_prevista is None
    assert plano.objetivo_resumido == "Executar lançamento"


def test_planner_fallback_json_limpa_think_e_markdown() -> None:
    resposta_suja = AIMessage(
        content=(
            "<think>Vou planejar cuidadosamente as três etapas.</think>\n"
            "```json\n"
            "{\n"
            '  "objetivo_resumido": "Registrar operação contábil",\n'
            '  "etapas": [\n'
            '    {"ordem": 9, "descricao": "Consultar plano completo", "ferramenta_prevista": "consultar_plano_de_contas"},\n'
            '    {"ordem": 3, "descricao": "Registrar partidas dobradas", "ferramenta_prevista": "registrar_lancamento"},\n'
            '    {"ordem": 7, "descricao": "Confirmar resultado final", "ferramenta_prevista": "nenhuma"}\n'
            "  ]\n"
            "}\n"
            "```"
        )
    )
    modelo = ModeloSimulado(
        respostas=[],
        erro_structured=RuntimeError("endpoint local não suporta structured output"),
        respostas_fallback=[resposta_suja],
    )
    plano = gerar_plano("Pagamento teste", modelo, _settings_teste(llm_provider="lmstudio"))
    assert [e.ordem for e in plano.etapas] == [1, 2, 3]
    assert [e.status for e in plano.etapas] == ["pendente", "pendente", "pendente"]
    assert plano.etapas[2].ferramenta_prevista is None


def test_fluxo_completo_com_sucesso_e_logs_sem_truncamento() -> None:
    historico_longo = "Pagamento de aluguel de novembro de 2026 " + ("detalhe " * 30)
    justificativa_longa = "Classificação contábil validada conforme catálogo " + ("motivo " * 30)
    eventos_stream: list[EventoLog] = []

    modelo = ModeloSimulado(
        respostas=[
            _call_consulta("c1"),
            _call_registro(
                "c2",
                historico=historico_longo,
                justificativa=justificativa_longa,
            ),
            AIMessage(content="Lançamento #1 concluído: D 4.1.2 / C 1.1.2 R$ 2.500,00."),
        ]
    )
    agent = AccountingAgent(
        llm=modelo,
        settings=_settings_teste(),
        on_event=eventos_stream.append,
    )
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "concluido"
    assert resultado.motivo_parada == "lancamento_registrado_e_validado"
    assert resultado.iteracoes == 3
    assert resultado.plano is not None
    assert [e.status for e in resultado.plano.etapas] == [
        "concluida",
        "concluida",
        "concluida",
    ]
    assert resultado.lancamento is not None
    assert resultado.lancamento.total_debitos == Decimal("2500.0")
    assert resultado.lancamento.total_creditos == Decimal("2500.0")
    assert resultado.logs == eventos_stream

    fases = [e.fase for e in resultado.logs]
    for fase_obrigatoria in ("PLANNING", "LOOP", "TOOL", "VALIDATION", "FINISH"):
        assert fase_obrigatoria in fases

    # Verifica que argumentos e retornos não foram truncados nos eventos TOOL.
    logs_tool = "\n".join(e.mensagem for e in resultado.logs if e.fase == "TOOL")
    assert historico_longo.strip() in logs_tool
    assert justificativa_longa.strip() in logs_tool


def test_autocorrecao_com_replan_apos_conta_inexistente() -> None:
    modelo = ModeloSimulado(
        respostas=[
            _call_registro("c1", debito="9.9.9", credito="1.1.2"),
            _call_consulta("c2"),
            _call_registro("c3", debito="4.1.2", credito="1.1.2"),
            AIMessage(content="Corrigido e registrado: D 4.1.2 / C 1.1.2."),
        ]
    )
    agent = AccountingAgent(llm=modelo, settings=_settings_teste())
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "concluido"
    assert resultado.motivo_parada == "lancamento_registrado_e_validado"
    assert resultado.iteracoes == 4
    assert resultado.plano is not None
    assert all(e.status == "concluida" for e in resultado.plano.etapas)
    assert any(e.fase == "REPLAN" for e in resultado.logs)
    assert any("9.9.9" in e.mensagem for e in resultado.logs if e.fase == "TOOL")


def test_bloqueio_encerramento_prematuro_sem_ai_message_vazia() -> None:
    modelo = ModeloSimulado(
        respostas=[
            AIMessage(content=""),
            _call_consulta("c1"),
            _call_registro("c2"),
            AIMessage(content="Agora sim, lançamento registrado e validado."),
        ]
    )
    agent = AccountingAgent(llm=modelo, settings=_settings_teste())
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "concluido"
    assert resultado.iteracoes == 4
    assert any(
        "Encerramento prematuro bloqueado" in e.mensagem
        for e in resultado.logs
        if e.fase == "VALIDATION"
    )

    # Garante proteção anti-HTTP-400 do Gemini: nenhuma AIMessage vazia sem tool_calls.
    msgs_volta_2 = modelo.historico_chamadas[1]
    for msg in msgs_volta_2:
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            assert msg.content != ""
    assert any(
        isinstance(msg, AIMessage)
        and "(tentativa de encerramento sem chamada de ferramenta)" in str(msg.content)
        for msg in msgs_volta_2
    )
    assert any(
        isinstance(msg, HumanMessage) and "ERRO: nenhum lançamento contábil válido" in str(msg.content)
        for msg in msgs_volta_2
    )


def test_isolamento_entre_duas_execucoes_no_mesmo_ledger() -> None:
    ledger = InMemoryLedger()
    plano_repo = InMemoryPlanoDeContasRepo()

    modelo_1 = ModeloSimulado(
        respostas=[
            _call_consulta("c1"),
            _call_registro("c2"),
            AIMessage(content="Primeiro lançamento ok."),
        ]
    )
    agent_1 = AccountingAgent(
        llm=modelo_1,
        settings=_settings_teste(),
        plano_repo=plano_repo,
        ledger=ledger,
    )
    res_1 = agent_1.executar(cli_module.CASOS_DESAFIO["A"])
    assert res_1.status == "concluido"
    assert ledger.contar() == 1

    # Segunda execução tenta responder direto usando o mesmo ledger já populado.
    modelo_2 = ModeloSimulado(
        respostas=[
            AIMessage(content="Já existe um lançamento no razão."),
            AIMessage(content="Insisto em encerrar sem registrar."),
            AIMessage(content="Terceira tentativa sem registrar."),
        ]
    )
    agent_2 = AccountingAgent(
        llm=modelo_2,
        settings=_settings_teste(max_consecutive_errors=3),
        plano_repo=plano_repo,
        ledger=ledger,
    )
    res_2 = agent_2.executar(cli_module.CASOS_DESAFIO["B"])

    assert res_2.status == "interrompido"
    assert res_2.motivo_parada == "erros_repetidos"
    assert res_2.lancamento is None
    assert ledger.contar() == 1
    assert res_2.plano is not None
    assert all(e.status == "falhou" for e in res_2.plano.etapas)
    assert not any("Lançamento #1" in e.mensagem for e in res_2.logs)


def test_interrupcao_por_erros_repetidos() -> None:
    modelo = ModeloSimulado(
        respostas=[
            _call_registro("c1", debito="9.9.1", credito="1.1.2"),
            _call_registro("c2", debito="9.9.2", credito="1.1.2"),
            _call_registro("c3", debito="9.9.3", credito="1.1.2"),
        ]
    )
    agent = AccountingAgent(
        llm=modelo,
        settings=_settings_teste(max_consecutive_errors=3),
    )
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "interrompido"
    assert resultado.motivo_parada == "erros_repetidos"
    assert resultado.iteracoes == 3
    assert resultado.lancamento is None
    assert resultado.plano is not None
    assert all(e.status == "falhou" for e in resultado.plano.etapas)


def test_interrupcao_por_limite_de_iteracoes() -> None:
    modelo = ModeloSimulado(
        respostas=[
            _call_consulta("c1", {"termo": "aluguel"}),
            _call_consulta("c2", {"termo": "banco"}),
        ]
    )
    agent = AccountingAgent(
        llm=modelo,
        settings=_settings_teste(max_iterations=2),
    )
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "interrompido"
    assert resultado.motivo_parada == "limite_de_iteracoes"
    assert resultado.iteracoes == 2
    assert resultado.lancamento is None
    assert resultado.plano is not None
    assert resultado.plano.etapas[0].status == "concluida"
    assert resultado.plano.etapas[1].status == "falhou"
    assert resultado.plano.etapas[2].status == "falhou"


def test_interrupcao_por_sem_progresso_ignora_ordem_das_chaves() -> None:
    modelo = ModeloSimulado(
        respostas=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c1",
                        "name": "registrar_lancamento",
                        "args": {
                            "justificativa": "Teste ordem chaves 1",
                            "historico": "Fato contábil para teste",
                            "valor_credito": 100.0,
                            "valor_debito": 100.0,
                            "credito": "1.1.2",
                            "debito": "9.9.9",
                        },
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "c2",
                        "name": "registrar_lancamento",
                        "args": {
                            "debito": "9.9.9",
                            "credito": "1.1.2",
                            "valor_debito": 100.0,
                            "valor_credito": 100.0,
                            "historico": "Fato contábil para teste",
                            "justificativa": "Teste ordem chaves 1",
                        },
                    }
                ],
            ),
        ]
    )
    agent = AccountingAgent(llm=modelo, settings=_settings_teste())
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "interrompido"
    assert resultado.motivo_parada == "sem_progresso"
    assert resultado.iteracoes == 2
    assert resultado.plano is not None
    assert all(e.status == "falhou" for e in resultado.plano.etapas)


def test_tratamento_de_invalid_tool_calls_com_recuperacao() -> None:
    invalida = AIMessage(
        content="",
        tool_calls=[],
        invalid_tool_calls=[
            {
                "name": "registrar_lancamento",
                "args": "{debito: quebrado",
                "id": "inv-1",
                "error": "JSON inválido",
            }
        ],
    )
    modelo = ModeloSimulado(
        respostas=[
            invalida,
            _call_consulta("c1"),
            _call_registro("c2"),
            AIMessage(content="Recuperado após chamada inválida."),
        ]
    )
    agent = AccountingAgent(llm=modelo, settings=_settings_teste())
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "concluido"
    assert any(
        "argumentos não formam um JSON válido" in e.mensagem
        for e in resultado.logs
        if e.fase == "TOOL"
    )
    assert any(e.fase == "REPLAN" for e in resultado.logs)


def test_retry_transitorio_registrado_no_log() -> None:
    modelo = ModeloSimulado(
        respostas=[
            _call_consulta("c1"),
            _call_registro("c2"),
            AIMessage(content="Concluído após falha transitória."),
        ]
    )
    agent = AccountingAgent(
        llm=modelo,
        settings=_settings_teste(),
        falhas_transitorias_simuladas=1,
    )
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "concluido"
    assert any(
        "Retry 1/3" in e.mensagem
        for e in resultado.logs
        if e.fase == "TOOL"
    )


def test_cli_salva_log_unico_e_diretorio_em_utf8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings_teste()
    modelo_unico = ModeloSimulado(
        respostas=[
            _call_consulta("c1"),
            _call_registro("c2"),
            AIMessage(content="Caso A finalizado."),
        ]
    )
    monkeypatch.setattr(cli_module, "load_settings", lambda provider_override=None: settings)
    monkeypatch.setattr(cli_module, "create_chat_model", lambda _settings: modelo_unico)

    log_unico = tmp_path / "logs" / "caso_a.log"
    exit_code = cli_module.main(
        ["--caso", "A", "--salvar-log", str(log_unico), "--simular-erro-transitorio"]
    )
    assert exit_code == 0
    conteudo = log_unico.read_text(encoding="utf-8")
    assert "Caso A" in conteudo
    assert "gemini-helium" in conteudo
    assert "[pendente -> concluida]" in conteudo
    assert "Retry 1/3" in conteudo
    assert "4.1.2" in conteudo
    assert "1.1.2" in conteudo

    # Testa --caso todos gravando arquivos separados em diretório.
    modelo_todos = ModeloSimulado(
        respostas=[
            _call_consulta("a1"),
            _call_registro("a2", debito="4.1.2", credito="1.1.2", valor_debito=2500.0, valor_credito=2500.0),
            AIMessage(content="A ok"),
            _call_consulta("b1"),
            _call_registro("b2", debito="4.1.1", credito="1.1.1", valor_debito=480.0, valor_credito=480.0),
            AIMessage(content="B ok"),
            _call_consulta("c1"),
            _call_registro("c2", debito="1.1.2", credito="1.1.3", valor_debito=1200.0, valor_credito=1200.0),
            AIMessage(content="C ok"),
        ]
    )
    monkeypatch.setattr(cli_module, "create_chat_model", lambda _settings: modelo_todos)

    pasta_logs = tmp_path / "todos_logs"
    exit_code_todos = cli_module.main(
        ["--caso", "todos", "--salvar-logs-dir", str(pasta_logs)]
    )
    assert exit_code_todos == 0
    for nome in ("operacao_a.log", "operacao_b.log", "operacao_c.log"):
        arquivo = pasta_logs / nome
        assert arquivo.exists()
        assert "LANÇAMENTO VALIDADO EM PARTIDAS DOBRADAS" in arquivo.read_text(encoding="utf-8")

    # Testa --caso todos gravando arquivo único consolidado.
    modelo_consolidado = ModeloSimulado(
        respostas=[
            _call_consulta("a1"),
            _call_registro("a2", debito="4.1.2", credito="1.1.2", valor_debito=2500.0, valor_credito=2500.0),
            AIMessage(content="A ok"),
            _call_consulta("b1"),
            _call_registro("b2", debito="4.1.1", credito="1.1.1", valor_debito=480.0, valor_credito=480.0),
            AIMessage(content="B ok"),
            _call_consulta("c1"),
            _call_registro("c2", debito="1.1.2", credito="1.1.3", valor_debito=1200.0, valor_credito=1200.0),
            AIMessage(content="C ok"),
        ]
    )
    monkeypatch.setattr(cli_module, "create_chat_model", lambda _settings: modelo_consolidado)

    arquivo_consolidado = tmp_path / "consolidado.log"
    exit_code_cons = cli_module.main(
        ["--caso", "todos", "--salvar-log", str(arquivo_consolidado)]
    )
    assert exit_code_cons == 0
    texto_cons = arquivo_consolidado.read_text(encoding="utf-8")
    assert "(Caso A)" in texto_cons
    assert "(Caso B)" in texto_cons
    assert "(Caso C)" in texto_cons


def test_cli_salvar_logs_dir_padrao_custom_e_validacoes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = _settings_teste()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli_module, "load_settings", lambda provider_override=None: settings)

    # 1. Caso único com --salvar-logs-dir sem argumento usa o diretório padrão.
    monkeypatch.setattr(
        cli_module,
        "create_chat_model",
        lambda _settings: ModeloSimulado(
            respostas=[_call_consulta("c1"), _call_registro("c2"), AIMessage(content="ok")]
        ),
    )
    assert cli_module.main(["--caso", "A", "--salvar-logs-dir"]) == 0
    log_padrao = tmp_path / cli_module.DIRETORIO_LOGS_PADRAO / "operacao_a.log"
    assert log_padrao.exists()
    assert "Caso A" in log_padrao.read_text(encoding="utf-8")

    # 2. Caso único com --salvar-logs-dir customizado.
    pasta_custom = tmp_path / "custom_dir"
    monkeypatch.setattr(
        cli_module,
        "create_chat_model",
        lambda _settings: ModeloSimulado(
            respostas=[_call_consulta("c1"), _call_registro("c2"), AIMessage(content="ok")]
        ),
    )
    assert cli_module.main(["--caso", "A", "--salvar-logs-dir", str(pasta_custom)]) == 0
    assert (pasta_custom / "operacao_a.log").exists()

    # 3. --salvar-log aceita extensão .md (nova ou já existente) sem tratar como pasta.
    arquivo_md = tmp_path / "relatorio.md"
    arquivo_md.write_text("antigo", encoding="utf-8")
    monkeypatch.setattr(
        cli_module,
        "create_chat_model",
        lambda _settings: ModeloSimulado(
            respostas=[
                _call_consulta("a1"),
                _call_registro("a2", debito="4.1.2", credito="1.1.2", valor_debito=2500.0, valor_credito=2500.0),
                AIMessage(content="A ok"),
                _call_consulta("b1"),
                _call_registro("b2", debito="4.1.1", credito="1.1.1", valor_debito=480.0, valor_credito=480.0),
                AIMessage(content="B ok"),
                _call_consulta("c1"),
                _call_registro("c2", debito="1.1.2", credito="1.1.3", valor_debito=1200.0, valor_credito=1200.0),
                AIMessage(content="C ok"),
            ]
        ),
    )
    assert cli_module.main(["--caso", "todos", "--salvar-log", str(arquivo_md)]) == 0
    assert arquivo_md.is_file()
    texto_md = arquivo_md.read_text(encoding="utf-8")
    assert "(Caso A)" in texto_md and "(Caso C)" in texto_md

    # 4. Validação fail-fast de tipo de caminho e exclusão mútua.
    assert cli_module.main(["--caso", "A", "--salvar-log", str(pasta_custom)]) == 1
    assert "--salvar-logs-dir" in capsys.readouterr().err

    assert cli_module.main(["--caso", "A", "--salvar-logs-dir", str(arquivo_md)]) == 1
    assert "--salvar-log" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        cli_module.main(
            ["--caso", "A", "--salvar-log", str(arquivo_md), "--salvar-logs-dir", str(pasta_custom)]
        )
    assert exc_info.value.code == 2


def test_autocorrecao_com_replan_apos_valor_divergente_do_texto() -> None:
    modelo = ModeloSimulado(
        respostas=[
            _call_consulta("c1"),
            _call_registro("c2", valor_debito=250.0, valor_credito=250.0),
            _call_registro("c3", valor_debito=2500.0, valor_credito=2500.0),
            AIMessage(content="Valor corrigido e registrado: R$ 2.500,00."),
        ]
    )
    agent = AccountingAgent(llm=modelo, settings=_settings_teste())
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "concluido"
    assert resultado.motivo_parada == "lancamento_registrado_e_validado"
    assert resultado.iteracoes == 4
    assert resultado.lancamento is not None
    assert resultado.lancamento.total_debitos == Decimal("2500.0")
    assert resultado.lancamento.total_creditos == Decimal("2500.0")
    assert any(e.fase == "REPLAN" for e in resultado.logs)
    assert any(
        "ERRO:" in e.mensagem and "R$ 2.500,00" in e.mensagem and "R$ 250,00" in e.mensagem
        for e in resultado.logs
        if e.fase == "TOOL"
    )


def test_multiplos_valores_brl_emite_aviso_e_conclui_normalmente() -> None:
    operacao = (
        "Pagamento de aluguel de R$ 2.500,00 com multa de R$ 50,00 "
        "via transferência bancária."
    )
    modelo = ModeloSimulado(
        respostas=[
            _call_consulta("c1"),
            _call_registro("c2", valor_debito=2550.0, valor_credito=2550.0),
            AIMessage(content="Lançamento total de R$ 2.550,00 concluído."),
        ]
    )
    agent = AccountingAgent(llm=modelo, settings=_settings_teste())
    resultado = agent.executar(operacao)

    assert resultado.status == "concluido"
    assert resultado.motivo_parada == "lancamento_registrado_e_validado"
    assert resultado.lancamento is not None
    assert resultado.lancamento.total_debitos == Decimal("2550.0")
    assert any(
        "múltiplos valores 'R$'" in e.mensagem
        and "R$ 2.500,00" in e.mensagem
        and "R$ 50,00" in e.mensagem
        for e in resultado.logs
        if e.fase == "VALIDATION"
    )


def test_interrupcao_por_erros_repetidos_de_grounding() -> None:
    modelo = ModeloSimulado(
        respostas=[
            _call_registro("c1", valor_debito=250.0, valor_credito=250.0),
            _call_registro("c2", valor_debito=25.0, valor_credito=25.0),
            _call_registro("c3", valor_debito=25000.0, valor_credito=25000.0),
        ]
    )
    agent = AccountingAgent(
        llm=modelo,
        settings=_settings_teste(max_consecutive_errors=3),
    )
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "interrompido"
    assert resultado.motivo_parada == "erros_repetidos"
    assert resultado.iteracoes == 3
    assert resultado.lancamento is None
    assert all(
        "R$ 2.500,00" in e.mensagem
        for e in resultado.logs
        if e.fase == "TOOL" and "registrar_lancamento" in e.mensagem
    )


def test_quota_429_no_planning_nao_executa_fallback_e_aborta_lote_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    chamadas_llm = 0

    class ModeloCotaEsgotada:
        def with_structured_output(self, schema: object, **_kwargs: object) -> object:
            return self

        def bind_tools(self, _tools: object) -> object:
            return self

        def invoke(self, _messages: object) -> object:
            nonlocal chamadas_llm
            chamadas_llm += 1
            raise RuntimeError(
                "Error calling model 'gemini-helium' (RESOURCE_EXHAUSTED): "
                "429 RESOURCE_EXHAUSTED {'retryDelay': '3600s', 'quotaValue': '20'}"
            )

    settings = _settings_teste()
    monkeypatch.setattr(cli_module, "load_settings", lambda provider_override=None: settings)
    monkeypatch.setattr(
        cli_module, "create_chat_model", lambda _settings: ModeloCotaEsgotada()
    )

    arquivo_md = tmp_path / "cota.md"
    exit_code = cli_module.main(
        ["--caso", "todos", "--salvar-log", str(arquivo_md)]
    )

    assert exit_code == 1
    # 1 única chamada: sem retry e sem fallback JSON no planner, e sem tentar B ou C.
    assert chamadas_llm == 1
    err = capsys.readouterr().err
    assert "2 caso(s) restante(s) não executado(s)" in err
    conteudo = arquivo_md.read_text(encoding="utf-8")
    assert "Motivo de parada: cota_esgotada" in conteudo
    assert "Cota da API esgotada (HTTP 429 / RESOURCE_EXHAUSTED)." in conteudo
    assert "1h" in conteudo
    assert "(Caso B)" not in conteudo
    assert "(Caso C)" not in conteudo


def test_quota_429_durante_loop_encerra_com_cota_esgotada() -> None:
    chamadas_loop = 0

    class ModeloFalhaLoopCota(ModeloSimulado):
        def invoke(self, msgs: list[BaseMessage]) -> AIMessage:
            nonlocal chamadas_loop
            chamadas_loop += 1
            raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED {'retryDelay': '60s'}")

    agent = AccountingAgent(llm=ModeloFalhaLoopCota(respostas=[]), settings=_settings_teste())
    resultado = agent.executar(cli_module.CASOS_DESAFIO["A"])

    assert resultado.status == "erro"
    assert resultado.motivo_parada == "cota_esgotada"
    assert resultado.iteracoes == 1
    assert chamadas_loop == 1
    assert any(
        e.fase == "ERROR" and "Cota da API esgotada" in e.mensagem
        for e in resultado.logs
    )
    assert resultado.plano is not None
    assert all(etapa.status == "falhou" for etapa in resultado.plano.etapas)
