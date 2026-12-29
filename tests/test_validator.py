"""Testes unitários offline do validador determinístico de partidas dobradas."""

from decimal import Decimal

import pytest

from accounting_agent.tools import (
    InMemoryPlanoDeContasRepo,
    LancamentoContabil,
    Partida,
    validar_lancamento,
)


@pytest.fixture
def plano_repo() -> InMemoryPlanoDeContasRepo:
    return InMemoryPlanoDeContasRepo()


def test_lancamento_simples_valido(plano_repo: InMemoryPlanoDeContasRepo) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("2500.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("2500.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento do aluguel de novembro de 2026",
        justificativa="Despesa de aluguel debitada e banco creditado.",
        plano_repo=plano_repo,
    )
    assert erros == []

    lancamento = LancamentoContabil(
        id=1,
        partidas=partidas,
        historico="Pagamento do aluguel de novembro de 2026",
        justificativa="Despesa de aluguel debitada e banco creditado.",
    )
    assert lancamento.eh_simples is True
    assert lancamento.total_debitos == Decimal("2500.00")
    assert lancamento.total_creditos == Decimal("2500.00")


def test_lancamento_composto_valido(plano_repo: InMemoryPlanoDeContasRepo) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("2000.00")),
        Partida(conta="4.1.1", tipo="debito", valor=Decimal("500.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("1500.00")),
        Partida(conta="1.1.1", tipo="credito", valor=Decimal("1000.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento composto de aluguel e material",
        justificativa="Rateio entre contas bancária e caixa.",
        plano_repo=plano_repo,
    )
    assert erros == []

    lancamento = LancamentoContabil(
        id=2,
        partidas=partidas,
        historico="Pagamento composto de aluguel e material",
        justificativa="Rateio entre contas bancária e caixa.",
    )
    assert lancamento.eh_simples is False
    assert len(lancamento.debitos) == 2
    assert len(lancamento.creditos) == 2
    assert lancamento.total_debitos == lancamento.total_creditos == Decimal("2500.00")


@pytest.mark.parametrize("codigo_invalido", ["9.9.9", "4.1.09"])
def test_recusa_conta_inexistente(
    plano_repo: InMemoryPlanoDeContasRepo, codigo_invalido: str
) -> None:
    partidas = [
        Partida(conta=codigo_invalido, tipo="debito", valor=Decimal("100.00")),
        Partida(conta="1.1.1", tipo="credito", valor=Decimal("100.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Teste de conta inexistente",
        justificativa="Deve rejeitar código fora do plano.",
        plano_repo=plano_repo,
    )
    assert any(codigo_invalido in erro for erro in erros)


def test_recusa_partidas_desbalanceadas(plano_repo: InMemoryPlanoDeContasRepo) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("2500.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("2400.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento com valor divergente",
        justificativa="Teste de desbalanceamento contábil.",
        plano_repo=plano_repo,
    )
    assert any("desbalanceadas" in erro.lower() for erro in erros)


def test_recusa_mais_de_duas_casas_decimais(
    plano_repo: InMemoryPlanoDeContasRepo,
) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("2500.005")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("2500.005")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento com fração de centavo",
        justificativa="Não deve arredondar silenciosamente.",
        plano_repo=plano_repo,
    )
    assert len(erros) == 2
    assert all("2 casas" in erro for erro in erros)


def test_recusa_debito_e_credito_na_mesma_conta(
    plano_repo: InMemoryPlanoDeContasRepo,
) -> None:
    partidas = [
        Partida(conta="1.1.2", tipo="debito", valor=Decimal("500.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("500.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Lançamento na mesma conta",
        justificativa="Não permite débito e crédito simultâneos.",
        plano_repo=plano_repo,
    )
    assert any("mesma conta" in erro.lower() for erro in erros)


@pytest.mark.parametrize("valor_invalido", [Decimal("0"), Decimal("-10.00")])
def test_recusa_valor_nao_positivo(
    plano_repo: InMemoryPlanoDeContasRepo, valor_invalido: Decimal
) -> None:
    partidas = [
        Partida(conta="4.1.1", tipo="debito", valor=valor_invalido),
        Partida(conta="1.1.1", tipo="credito", valor=valor_invalido),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Compra de material",
        justificativa="Teste de valor inválido.",
        plano_repo=plano_repo,
    )
    assert any("maior que zero" in erro.lower() for erro in erros)


def test_recusa_historico_e_justificativa_curtos(
    plano_repo: InMemoryPlanoDeContasRepo,
) -> None:
    partidas = [
        Partida(conta="4.1.1", tipo="debito", valor=Decimal("100.00")),
        Partida(conta="1.1.1", tipo="credito", valor=Decimal("100.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="  ok ",
        justificativa="abcd",
        plano_repo=plano_repo,
    )
    assert any("histórico" in erro.lower() for erro in erros)
    assert any("justificativa" in erro.lower() for erro in erros)


def test_recusa_ausencia_de_debito_ou_credito(
    plano_repo: InMemoryPlanoDeContasRepo,
) -> None:
    erros_sem_credito = validar_lancamento(
        partidas=[Partida(conta="4.1.1", tipo="debito", valor=Decimal("10.00"))],
        historico="Apenas débito",
        justificativa="Deve exigir partida credora.",
        plano_repo=plano_repo,
    )
    assert any("crédito" in erro.lower() for erro in erros_sem_credito)

    erros_sem_debito = validar_lancamento(
        partidas=[Partida(conta="1.1.1", tipo="credito", valor=Decimal("10.00"))],
        historico="Apenas crédito",
        justificativa="Deve exigir partida devedora.",
        plano_repo=plano_repo,
    )
    assert any("débito" in erro.lower() for erro in erros_sem_debito)
