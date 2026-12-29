"""Exceções de domínio e ferramentas LangChain para operações contábeis."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Optional

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

from accounting_agent.tools.chart_of_accounts import (
    ContaContabil,
    LedgerRepo,
    PlanoDeContasRepo,
)
from accounting_agent.tools.validator import Partida, validar_lancamento


class ErroFerramenta(Exception):
    """Falha previsível e corrigível pelo agente."""


class ErroTransitorio(Exception):
    """Falha temporária (rede, timeout, indisponibilidade) sujeita a retry."""


class ConsultarPlanoArgs(BaseModel):
    """Argumentos para consulta ao plano de contas."""

    termo: Optional[str] = Field(
        default=None,
        description=(
            "Opcional. Parte do nome, código ou grupo da conta (ex.: 'aluguel', 'banco'). "
            "Omita ou envie vazio para listar todas as contas do plano de uma só vez (recomendado)."
        ),
    )


class RegistrarLancamentoArgs(BaseModel):
    """Argumentos para registro de lançamento contábil em partidas dobradas."""

    debito: str = Field(
        pattern=r"^\d\.\d\.\d$",
        description="Código da conta debitada no formato X.X.X (ex.: '4.1.2').",
    )
    credito: str = Field(
        pattern=r"^\d\.\d\.\d$",
        description="Código da conta creditada no formato X.X.X (ex.: '1.1.2').",
    )
    valor_debito: float = Field(
        gt=0,
        description="Valor debitado em reais (positivo, até 2 casas decimais).",
    )
    valor_credito: float = Field(
        gt=0,
        description="Valor creditado em reais (positivo, até 2 casas decimais).",
    )
    historico: str = Field(
        min_length=5,
        description="Descrição objetiva do fato contábil.",
    )
    justificativa: str = Field(
        min_length=5,
        description="Justificativa curta da escolha das contas de débito e crédito.",
    )


def _formatar_contas(contas: list[ContaContabil]) -> str:
    return "\n".join(f"{c.codigo} | {c.nome} | {c.grupo}" for c in contas)


def _formatar_reais(valor: Decimal) -> str:
    return f"R$ {valor:,.2f}".replace(",", "X").replace(".", ",").replace("X", ".")


def build_accounting_tools(
    ledger: LedgerRepo,
    plano_repo: PlanoDeContasRepo,
    falhas_transitorias_simuladas: int = 0,
    operacao_texto: Optional[str] = None,
) -> list[BaseTool]:
    """Constrói as ferramentas contábeis com tratamento explícito de erros."""
    falhas_restantes = max(0, falhas_transitorias_simuladas)

    def consultar_plano_de_contas(termo: Optional[str] = None) -> str:
        nonlocal falhas_restantes
        if falhas_restantes > 0:
            falhas_restantes -= 1
            raise ErroTransitorio(
                "Serviço do plano de contas temporariamente indisponível "
                "(falha transitória simulada)"
            )

        termo_limpo = termo.strip() if termo is not None else ""
        if not termo_limpo or termo_limpo.lower() in {"todos", "*"}:
            return _formatar_contas(plano_repo.listar())

        encontradas = plano_repo.buscar(termo_limpo)
        if not encontradas:
            raise ErroFerramenta(
                f"Nenhuma conta encontrada para o termo '{termo_limpo}'. "
                "Tente um termo mais curto ou chame consultar_plano_de_contas sem "
                "'termo' para listar o plano completo."
            )
        return _formatar_contas(encontradas)

    def registrar_lancamento(
        debito: str,
        credito: str,
        valor_debito: float,
        valor_credito: float,
        historico: str,
        justificativa: str,
    ) -> str:
        try:
            dec_debito = Decimal(str(valor_debito))
            dec_credito = Decimal(str(valor_credito))
        except InvalidOperation as exc:
            raise ErroFerramenta(
                "Valores monetários inválidos. Informe números com até 2 casas decimais."
            ) from exc

        partidas = [
            Partida(conta=debito.strip(), tipo="debito", valor=dec_debito),
            Partida(conta=credito.strip(), tipo="credito", valor=dec_credito),
        ]

        erros = validar_lancamento(
            partidas=partidas,
            historico=historico,
            justificativa=justificativa,
            plano_repo=plano_repo,
            operacao_texto=operacao_texto,
        )
        if erros:
            detalhes = "; ".join(erros)
            raise ErroFerramenta(
                f"Lançamento inválido: {detalhes} "
                "Corrija os argumentos (consulte o plano de contas se necessário) e tente novamente."
            )

        lancamento = ledger.registrar(
            partidas=partidas,
            historico=historico,
            justificativa=justificativa,
        )
        conta_d = plano_repo.obter(debito.strip())
        conta_c = plano_repo.obter(credito.strip())
        nome_d = conta_d.nome if conta_d else debito.strip()
        nome_c = conta_c.nome if conta_c else credito.strip()
        return (
            f"Lançamento #{lancamento.id} registrado com sucesso.\n"
            f"Débito: {debito.strip()} ({nome_d}) | {_formatar_reais(dec_debito)}\n"
            f"Crédito: {credito.strip()} ({nome_c}) | {_formatar_reais(dec_credito)}\n"
            f"Histórico: {lancamento.historico}\n"
            f"Justificativa: {lancamento.justificativa}"
        )

    tool_consultar = StructuredTool.from_function(
        func=consultar_plano_de_contas,
        name="consultar_plano_de_contas",
        description=(
            "Consulta as contas oficiais do plano de contas (código | nome | grupo). "
            "Chame sem termo para listar todas as contas de uma só vez."
        ),
        args_schema=ConsultarPlanoArgs,
        handle_tool_error=False,
        handle_validation_error=False,
    )
    tool_registrar = StructuredTool.from_function(
        func=registrar_lancamento,
        name="registrar_lancamento",
        description=(
            "Valida deterministicamente e registra um lançamento contábil em "
            "partidas dobradas no livro razão."
        ),
        args_schema=RegistrarLancamentoArgs,
        handle_tool_error=False,
        handle_validation_error=False,
    )

    return [tool_consultar, tool_registrar]
