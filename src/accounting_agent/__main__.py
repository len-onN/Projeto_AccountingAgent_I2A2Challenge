"""Interface de linha de comando do AccountingAgent 0.4.1."""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Optional

from accounting_agent.agents.accounting_agent import AccountingAgent
from accounting_agent.agents.schemas import EventoLog, ResultadoExecucao
from accounting_agent.config import Settings, load_settings
from accounting_agent.llm.factory import create_chat_model
from accounting_agent.tools.chart_of_accounts import (
    InMemoryLedger,
    InMemoryPlanoDeContasRepo,
    PlanoDeContasRepo,
)

CASOS_DESAFIO: dict[str, str] = {
    "A": (
        "Pagamento do aluguel do escritório referente a novembro de 2026, "
        "no valor de R$ 2.500,00, por transferência bancária."
    ),
    "B": (
        "Compra de material de escritório à vista, no valor de R$ 480,00, "
        "paga em dinheiro."
    ),
    "C": (
        "Recebimento de R$ 1.200,00 de um cliente, referente a uma duplicata, "
        "depositado na conta bancária."
    ),
}


def _configurar_utf8_terminal() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                pass


def _formatar_reais(valor: Decimal) -> str:
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def _nome_modelo_ativo(settings: Settings) -> str:
    if settings.llm_provider == "google":
        return settings.google_model
    return settings.lmstudio_model


def _eh_caminho_diretorio(caminho_str: str) -> bool:
    if caminho_str.endswith(("/", "\\")):
        return True
    caminho = Path(caminho_str)
    if caminho.exists() and caminho.is_dir():
        return True
    return caminho.suffix.lower() not in {".txt", ".log"}


def formatar_relatorio_execucao(
    resultado: ResultadoExecucao,
    settings: Settings,
    plano_repo: PlanoDeContasRepo,
    rotulo: Optional[str] = None,
) -> str:
    """Formata um log limpo e autoexplicativo pronto para anexar ao relatório."""
    modelo = _nome_modelo_ativo(settings)
    titulo = "RELATÓRIO DE EXECUÇÃO — AccountingAgent 0.4.1"
    if rotulo:
        titulo += f" ({rotulo})"

    linhas: list[str] = [
        "=" * 78,
        titulo,
        "=" * 78,
        f"Data/Hora: {datetime.now().isoformat(timespec='seconds')}",
        f"Provedor: {settings.llm_provider}",
        f"Modelo: {modelo}",
    ]
    if settings.llm_provider == "google" and settings.google_thinking_level:
        linhas.append(f"Thinking Level: {settings.google_thinking_level}")
    linhas.extend(
        [
            f"Operação: {resultado.operacao}",
            f"Status: {resultado.status}",
            f"Motivo de parada: {resultado.motivo_parada}",
            f"Iterações: {resultado.iteracoes}",
            "",
            "--- PLANO DE EXECUÇÃO (status inicial -> final) ---",
        ]
    )

    if resultado.plano is not None:
        linhas.append(f"Objetivo resumido: {resultado.plano.objetivo_resumido}")
        for etapa in resultado.plano.etapas:
            ferramenta = etapa.ferramenta_prevista or "nenhuma (resposta final)"
            linhas.append(
                f"{etapa.ordem}. [pendente -> {etapa.status}] {etapa.descricao} "
                f"(ferramenta: {ferramenta})"
            )
    else:
        linhas.append("(Plano não gerado.)")

    linhas.extend(["", "--- TRILHA CRONOLÓGICA DE EVENTOS ---"])
    if resultado.logs:
        for evento in resultado.logs:
            linhas.append(f"[{evento.timestamp}] [{evento.fase}] {evento.mensagem}")
    else:
        linhas.append("(Nenhum evento registrado.)")

    linhas.extend(["", "--- LANÇAMENTO VALIDADO EM PARTIDAS DOBRADAS ---"])
    if resultado.lancamento is not None:
        lanc = resultado.lancamento
        linhas.append(f"ID: #{lanc.id}")
        for partida in lanc.debitos:
            conta = plano_repo.obter(partida.conta)
            nome = conta.nome if conta else partida.conta
            linhas.append(
                f"Débito: {partida.conta} — {nome} | {_formatar_reais(partida.valor)}"
            )
        for partida in lanc.creditos:
            conta = plano_repo.obter(partida.conta)
            nome = conta.nome if conta else partida.conta
            linhas.append(
                f"Crédito: {partida.conta} — {nome} | {_formatar_reais(partida.valor)}"
            )
        linhas.append(f"Total débitos: {_formatar_reais(lanc.total_debitos)}")
        linhas.append(f"Total créditos: {_formatar_reais(lanc.total_creditos)}")
        linhas.append(f"Histórico: {lanc.historico}")
        linhas.append(f"Justificativa: {lanc.justificativa}")
    else:
        linhas.append("Nenhum lançamento contábil foi validado nesta execução.")

    linhas.extend(
        [
            "",
            "--- RESPOSTA FINAL ---",
            resultado.resposta_final,
            "=" * 78,
        ]
    )
    return "\n".join(linhas)


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="accounting_agent",
        description=(
            "AccountingAgent 0.4.1 — Planejamento, function calling e validação "
            "determinística em partidas dobradas."
        ),
    )
    grupo_entrada = parser.add_mutually_exclusive_group()
    grupo_entrada.add_argument(
        "--caso",
        choices=("A", "B", "C", "todos"),
        default=None,
        help="Caso oficial do desafio a executar (padrão: A).",
    )
    grupo_entrada.add_argument(
        "--operacao",
        type=str,
        default=None,
        help="Operação contábil em texto livre.",
    )
    parser.add_argument(
        "--provider",
        choices=("google", "lmstudio"),
        default=None,
        help="Sobrescreve LLM_PROVIDER do ambiente/.env.",
    )
    parser.add_argument(
        "--salvar-log",
        type=str,
        default=None,
        help=(
            "Caminho do arquivo (ou diretório em '--caso todos') para salvar o "
            "relatório completo de execução em UTF-8."
        ),
    )
    parser.add_argument(
        "--simular-erro-transitorio",
        action="store_true",
        help="Injeta 1 falha transitória simulada na primeira consulta ao plano.",
    )
    return parser


def _imprimir_evento(evento: EventoLog) -> None:
    print(f"[{evento.timestamp}] [{evento.fase}] {evento.mensagem}", flush=True)


def _salvar_arquivo_utf8(caminho: Path, conteudo: str) -> None:
    caminho.parent.mkdir(parents=True, exist_ok=True)
    caminho.write_text(conteudo, encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    """Ponto de entrada do CLI do AccountingAgent."""
    _configurar_utf8_terminal()
    parser = _construir_parser()
    args = parser.parse_args(argv)

    try:
        settings = load_settings(provider_override=args.provider)
        llm = create_chat_model(settings)
    except Exception as exc:
        print(f"ERRO de inicialização: {exc}", file=sys.stderr, flush=True)
        return 1

    plano_repo = InMemoryPlanoDeContasRepo()
    ledger = InMemoryLedger()
    falhas_simuladas = 1 if args.simular_erro_transitorio else 0

    if args.operacao is not None:
        execucoes: list[tuple[Optional[str], str, str]] = [
            ("Operação livre", args.operacao, "operacao_livre.log")
        ]
        modo_todos = False
    else:
        caso = args.caso or "A"
        if caso == "todos":
            execucoes = [
                (f"Caso {k}", CASOS_DESAFIO[k], f"operacao_{k.lower()}.log")
                for k in ("A", "B", "C")
            ]
            modo_todos = True
        else:
            execucoes = [
                (f"Caso {caso}", CASOS_DESAFIO[caso], f"operacao_{caso.lower()}.log")
            ]
            modo_todos = False

    relatorios: list[tuple[str, str]] = []
    todos_ok = True

    for rotulo, operacao, nome_arquivo in execucoes:
        print(f"\n=== Executando {rotulo} ===", flush=True)
        print(f"Operação: {operacao}", flush=True)
        print(
            f"Provedor: {settings.llm_provider} | Modelo: {_nome_modelo_ativo(settings)}",
            flush=True,
        )

        agent = AccountingAgent(
            llm=llm,
            settings=settings,
            plano_repo=plano_repo,
            ledger=ledger,
            on_event=_imprimir_evento,
            falhas_transitorias_simuladas=falhas_simuladas,
        )
        resultado = agent.executar(operacao)
        if resultado.status != "concluido":
            todos_ok = False

        relatorio = formatar_relatorio_execucao(
            resultado=resultado,
            settings=settings,
            plano_repo=plano_repo,
            rotulo=rotulo,
        )
        relatorios.append((nome_arquivo, relatorio))

        print("\n--- RESPOSTA FINAL ---", flush=True)
        print(resultado.resposta_final, flush=True)

    if args.salvar_log:
        if modo_todos and _eh_caminho_diretorio(args.salvar_log):
            pasta = Path(args.salvar_log)
            for nome_arquivo, relatorio in relatorios:
                destino = pasta / nome_arquivo
                _salvar_arquivo_utf8(destino, relatorio)
                print(f"Log salvo em: {destino}", flush=True)
        else:
            destino = Path(args.salvar_log)
            conteudo = "\n\n".join(rel for _, rel in relatorios)
            _salvar_arquivo_utf8(destino, conteudo)
            print(f"Log salvo em: {destino}", flush=True)

    return 0 if todos_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
