"""Plano de contas oficial e contratos de repositório (Dependency Inversion)."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Optional, Protocol

from accounting_agent.tools.validator import LancamentoContabil, Partida


@dataclass(frozen=True)
class ContaContabil:
    """Representa uma conta do plano de contas oficial."""

    codigo: str
    nome: str
    grupo: str


def normalizar_texto(texto: str) -> str:
    """Normaliza texto com NFKD, sem acentos, em minúsculas e sem espaços nas pontas."""
    decomposed = unicodedata.normalize("NFKD", texto)
    sem_acentos = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return sem_acentos.lower().strip()


PLANO_DE_CONTAS_OFICIAL: tuple[ContaContabil, ...] = (
    ContaContabil(codigo="1.1.1", nome="Caixa", grupo="Ativo"),
    ContaContabil(codigo="1.1.2", nome="Bancos conta movimento", grupo="Ativo"),
    ContaContabil(
        codigo="1.1.3", nome="Clientes (duplicatas a receber)", grupo="Ativo"
    ),
    ContaContabil(codigo="2.1.1", nome="Fornecedores", grupo="Passivo"),
    ContaContabil(codigo="3.1.1", nome="Receita de serviços", grupo="Receita"),
    ContaContabil(
        codigo="4.1.1", nome="Despesa com material de escritório", grupo="Despesa"
    ),
    ContaContabil(codigo="4.1.2", nome="Despesa com aluguel", grupo="Despesa"),
)


class PlanoDeContasRepo(Protocol):
    """Contrato de leitura do plano de contas."""

    def obter(self, codigo: str) -> Optional[ContaContabil]:
        ...

    def listar(self) -> list[ContaContabil]:
        ...

    def buscar(self, termo: str) -> list[ContaContabil]:
        ...


class LedgerRepo(Protocol):
    """Contrato de persistência do livro razão (ledger)."""

    def registrar(
        self, partidas: list[Partida], historico: str, justificativa: str
    ) -> LancamentoContabil:
        ...

    def obter(self, lancamento_id: int) -> Optional[LancamentoContabil]:
        ...

    def listar(self) -> list[LancamentoContabil]:
        ...

    def contar(self) -> int:
        ...


class InMemoryPlanoDeContasRepo:
    """Implementação em memória do repositório do plano de contas."""

    def __init__(
        self, contas: tuple[ContaContabil, ...] | list[ContaContabil] = PLANO_DE_CONTAS_OFICIAL
    ) -> None:
        self._contas: list[ContaContabil] = list(contas)
        self._por_codigo: dict[str, ContaContabil] = {
            conta.codigo: conta for conta in self._contas
        }

    def obter(self, codigo: str) -> Optional[ContaContabil]:
        return self._por_codigo.get(codigo.strip())

    def listar(self) -> list[ContaContabil]:
        return list(self._contas)

    def buscar(self, termo: str) -> list[ContaContabil]:
        alvo = normalizar_texto(termo)
        if not alvo:
            return self.listar()
        return [
            conta
            for conta in self._contas
            if alvo in normalizar_texto(conta.codigo)
            or alvo in normalizar_texto(conta.nome)
            or alvo in normalizar_texto(conta.grupo)
        ]


class InMemoryLedger:
    """Implementação em memória do livro razão."""

    def __init__(self) -> None:
        self._lancamentos: list[LancamentoContabil] = []
        self._proximo_id: int = 1

    def registrar(
        self, partidas: list[Partida], historico: str, justificativa: str
    ) -> LancamentoContabil:
        lancamento = LancamentoContabil(
            id=self._proximo_id,
            partidas=list(partidas),
            historico=historico.strip(),
            justificativa=justificativa.strip(),
        )
        self._proximo_id += 1
        self._lancamentos.append(lancamento)
        return lancamento

    def obter(self, lancamento_id: int) -> Optional[LancamentoContabil]:
        for lancamento in self._lancamentos:
            if lancamento.id == lancamento_id:
                return lancamento
        return None

    def listar(self) -> list[LancamentoContabil]:
        return list(self._lancamentos)

    def contar(self) -> int:
        return len(self._lancamentos)
