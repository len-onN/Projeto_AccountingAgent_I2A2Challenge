"""Modelos de partidas dobradas e validador contábil 100% determinístico."""

from __future__ import annotations

from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel

if TYPE_CHECKING:
    from accounting_agent.tools.chart_of_accounts import PlanoDeContasRepo


class Partida(BaseModel):
    """Uma linha de débito ou crédito em um lançamento contábil."""

    conta: str
    tipo: Literal["debito", "credito"]
    valor: Decimal


class LancamentoContabil(BaseModel):
    """Lançamento contábil suportando partidas simples ou compostas."""

    id: int
    partidas: list[Partida]
    historico: str
    justificativa: str

    @property
    def debitos(self) -> list[Partida]:
        return [p for p in self.partidas if p.tipo == "debito"]

    @property
    def creditos(self) -> list[Partida]:
        return [p for p in self.partidas if p.tipo == "credito"]

    @property
    def total_debitos(self) -> Decimal:
        return sum((p.valor for p in self.debitos), Decimal("0"))

    @property
    def total_creditos(self) -> Decimal:
        return sum((p.valor for p in self.creditos), Decimal("0"))

    @property
    def eh_simples(self) -> bool:
        return len(self.debitos) == 1 and len(self.creditos) == 1


def validar_lancamento(
    partidas: list[Partida],
    historico: str,
    justificativa: str,
    plano_repo: PlanoDeContasRepo,
) -> list[str]:
    """Valida regras de partidas dobradas usando aritmética exata `Decimal`.

    Retorna uma lista de mensagens de erro (lista vazia indica lançamento válido).
    """
    erros: list[str] = []

    debitos = [p for p in partidas if p.tipo == "debito"]
    creditos = [p for p in partidas if p.tipo == "credito"]

    if not debitos:
        erros.append("O lançamento deve possuir pelo menos uma partida de débito.")
    if not creditos:
        erros.append("O lançamento deve possuir pelo menos uma partida de crédito.")

    contas_debito: set[str] = set()
    contas_credito: set[str] = set()

    for partida in partidas:
        codigo = partida.conta.strip()
        if plano_repo.obter(codigo) is None:
            erros.append(f"Conta inexistente no plano de contas: '{codigo}'.")

        valor = partida.valor
        if not valor.is_finite() or valor <= Decimal("0"):
            erros.append(
                f"A partida na conta '{codigo}' ({partida.tipo}) deve ter valor maior que zero "
                f"(recebido: {valor})."
            )
        else:
            exp = valor.as_tuple().exponent
            if not (isinstance(exp, int) and exp >= -2):
                erros.append(
                    f"A partida na conta '{codigo}' ({partida.tipo}) possui mais de 2 casas "
                    f"decimais (recebido: {valor})."
                )

        if partida.tipo == "debito":
            contas_debito.add(codigo)
        else:
            contas_credito.add(codigo)

    conflito = sorted(contas_debito & contas_credito)
    if conflito:
        codigos = ", ".join(conflito)
        erros.append(
            f"Não é permitido débito e crédito simultâneos na mesma conta: {codigos}."
        )

    if debitos and creditos:
        total_debitos = sum((p.valor for p in debitos), Decimal("0"))
        total_creditos = sum((p.valor for p in creditos), Decimal("0"))
        if total_debitos.is_finite() and total_creditos.is_finite() and total_debitos != total_creditos:
            erros.append(
                f"Partidas desbalanceadas: total de débitos ({total_debitos}) difere do "
                f"total de créditos ({total_creditos})."
            )

    if len(historico.strip()) < 5:
        erros.append("O histórico deve ter pelo menos 5 caracteres úteis.")
    if len(justificativa.strip()) < 5:
        erros.append("A justificativa deve ter pelo menos 5 caracteres úteis.")

    return erros
