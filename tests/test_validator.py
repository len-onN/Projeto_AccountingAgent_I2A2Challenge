"""Testes unitários offline do validador determinístico de partidas dobradas."""

from decimal import Decimal

import pytest

from accounting_agent.tools import (
    InMemoryPlanoDeContasRepo,
    LancamentoContabil,
    Partida,
    validar_lancamento,
)
from accounting_agent.tools.validator import (
    avaliar_grounding_valores,
    extrair_valores_brl,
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


@pytest.mark.parametrize(
    ("texto", "esperado"),
    [
        ("Pagamento de aluguel no valor de R$ 2.500,00.", [Decimal("2500.00")]),
        ("Referente a nov/2026, no valor de R$ 2.500,00, por transferência.", [Decimal("2500.00")]),
        ("Compra rápida por R$2500,00 via Pix.", [Decimal("2500.00")]),
        ("Material de escritório pago por R$ 480,00, em dinheiro.", [Decimal("480.00")]),
        ("Reembolso de R$ 1.200.", [Decimal("1200")]),
        ("Parcela de R$ 1.200, paga em dia.", [Decimal("1200")]),
        ("Taxa administrativa de R$ 300 e nada mais.", [Decimal("300")]),
        ("Recebimento de R$ 1.200,50 por serviços.", [Decimal("1200.50")]),
        ("Aquisição de imóvel por R$ 1.000.000,99.", [Decimal("1000000.99")]),
        ("Valor com três casas R$ 100,125 sem arredondar.", [Decimal("100.125")]),
        ("Pagamento de dois mil e quinhentos reais em dinheiro.", []),
        ("Aluguel de R$ 2.500,00 com multa de R$ 50,00.", [Decimal("2500.00"), Decimal("50.00")]),
    ],
)
def test_extrair_valores_brl(texto: str, esperado: list[Decimal]) -> None:
    assert extrair_valores_brl(texto) == esperado


def test_extrair_valores_brl_rejeita_separador_decimal_ambiguo_ou_prefixo() -> None:
    assert extrair_valores_brl("Valor em BR$ 100,00 não é BRL.") == []
    assert extrair_valores_brl("Formato ambíguo R$ 2500.50 ignorado.") == []
    assert extrair_valores_brl("Formato malformado R$ 2.500,00,5 ignorado.") == []
    assert extrair_valores_brl("Formato inválido R$ 1.2005 ignorado.") == []


def test_avaliar_grounding_valores() -> None:
    valor, aviso = avaliar_grounding_valores("Pagamento de R$ 2.500,00.")
    assert valor == Decimal("2500.00")
    assert aviso is None

    valor_zero, aviso_zero = avaliar_grounding_valores("Pagamento sem símbolo monetário.")
    assert valor_zero is None
    assert aviso_zero is not None
    assert "nenhum valor explícito 'r$'" in aviso_zero.lower()

    valor_multi, aviso_multi = avaliar_grounding_valores(
        "Pagamento de R$ 2.500,00 com multa de R$ 50,00."
    )
    assert valor_multi is None
    assert aviso_multi is not None
    assert "múltiplos valores 'r$'" in aviso_multi.lower()
    assert "R$ 2.500,00" in aviso_multi
    assert "R$ 50,00" in aviso_multi


def test_validar_lancamento_grounding_valor_unico_valido(
    plano_repo: InMemoryPlanoDeContasRepo,
) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("2500.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("2500.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento de aluguel via transferência bancária",
        justificativa="Despesa de aluguel debitada e banco creditado.",
        plano_repo=plano_repo,
        operacao_texto="Pagamento de aluguel no valor de R$ 2.500,00 via transferência.",
    )
    assert erros == []

    # Inteiro sem centavos no texto deve casar exatamente com Decimal("300.00").
    partidas_int = [
        Partida(conta="4.1.1", tipo="debito", valor=Decimal("300.00")),
        Partida(conta="1.1.1", tipo="credito", valor=Decimal("300.00")),
    ]
    erros_int = validar_lancamento(
        partidas=partidas_int,
        historico="Compra de material em dinheiro",
        justificativa="Material debitado e caixa creditado.",
        plano_repo=plano_repo,
        operacao_texto="Compra de material por R$ 300.",
    )
    assert erros_int == []


def test_validar_lancamento_grounding_rejeita_valor_divergente(
    plano_repo: InMemoryPlanoDeContasRepo,
) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("250.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("250.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento de aluguel via transferência bancária",
        justificativa="Despesa de aluguel debitada e banco creditado.",
        plano_repo=plano_repo,
        operacao_texto="Pagamento de aluguel no valor de R$ 2.500,00 via transferência.",
    )
    assert len(erros) == 1
    assert "Valor divergente da operação original" in erros[0]
    assert "R$ 2.500,00" in erros[0]
    assert "débito de R$ 250,00" in erros[0]
    assert "crédito de R$ 250,00" in erros[0]


@pytest.mark.parametrize(
    "operacao_texto",
    [
        None,
        "Pagamento de dois mil e quinhentos reais sem símbolo.",
        "Aluguel de R$ 2.500,00 com multa de R$ 50,00 via banco.",
    ],
)
def test_validar_lancamento_grounding_nao_bloqueia_none_zero_ou_multiplos(
    plano_repo: InMemoryPlanoDeContasRepo,
    operacao_texto: str | None,
) -> None:
    partidas = [
        Partida(conta="4.1.2", tipo="debito", valor=Decimal("2550.00")),
        Partida(conta="1.1.2", tipo="credito", valor=Decimal("2550.00")),
    ]
    erros = validar_lancamento(
        partidas=partidas,
        historico="Pagamento de aluguel com encargos",
        justificativa="Valor total pago por transferência bancária.",
        plano_repo=plano_repo,
        operacao_texto=operacao_texto,
    )
    assert erros == []
