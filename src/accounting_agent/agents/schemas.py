"""Schemas de planejamento (DTOs do LLM) e modelos de estado/resultado do agente."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

from accounting_agent.tools.validator import LancamentoContabil

FERRAMENTAS_CONHECIDAS: frozenset[str] = frozenset(
    {"consultar_plano_de_contas", "registrar_lancamento"}
)

_FERRAMENTAS_VAZIAS: frozenset[str] = frozenset(
    {
        "nenhuma",
        "nenhum",
        "null",
        "none",
        "finalizar",
        "resposta_final",
        "n/a",
        "na",
    }
)

StatusEtapa = Literal["pendente", "em_execucao", "concluida", "ajustada", "falhou"]
FaseLog = Literal[
    "PLANNING", "LOOP", "TOOL", "REPLAN", "VALIDATION", "ERROR", "FINISH"
]
MotivoParada = Literal[
    "lancamento_registrado_e_validado",
    "falha_no_planejamento",
    "falha_na_chamada_llm",
    "cota_esgotada",
    "sem_progresso",
    "erros_repetidos",
    "limite_de_iteracoes",
]


class EtapaPlanejada(BaseModel):
    """DTO enxuto de uma etapa retornada pelo LLM durante o planejamento."""

    ordem: int
    descricao: str = Field(min_length=3)
    ferramenta_prevista: Optional[str] = None

    @field_validator("ferramenta_prevista", mode="before")
    @classmethod
    def _normalizar_ferramenta_prevista(cls, value: Any) -> Optional[str]:
        if value is None or not isinstance(value, str):
            return None
        normalizado = value.strip().lower()
        if not normalizado or normalizado in _FERRAMENTAS_VAZIAS:
            return None
        if normalizado not in FERRAMENTAS_CONHECIDAS:
            return None
        return normalizado


class PlanoGerado(BaseModel):
    """DTO enxuto retornado pelo LLM para representar o plano completo."""

    objetivo_resumido: str = Field(min_length=3)
    etapas: list[EtapaPlanejada] = Field(min_length=2)


class EtapaPlano(BaseModel):
    """Estado mutável de uma etapa dentro do plano em execução."""

    ordem: int
    descricao: str = Field(min_length=3)
    ferramenta_prevista: Optional[str] = None
    status: StatusEtapa = "pendente"


class PlanoExecucao(BaseModel):
    """Plano de execução gerenciado deterministicamente pelo orquestrador."""

    objetivo_resumido: str = Field(min_length=3)
    etapas: list[EtapaPlano] = Field(min_length=2)

    @classmethod
    def from_gerado(cls, gerado: PlanoGerado) -> PlanoExecucao:
        """Converte DTO gerado pelo LLM renumerando 1..N e forçando status 'pendente'."""
        objetivo_limpo = gerado.objetivo_resumido.strip()
        objetivo = objetivo_limpo if len(objetivo_limpo) >= 3 else gerado.objetivo_resumido

        etapas: list[EtapaPlano] = []
        for idx, etapa in enumerate(gerado.etapas, start=1):
            desc_limpa = etapa.descricao.strip()
            descricao = desc_limpa if len(desc_limpa) >= 3 else etapa.descricao
            etapas.append(
                EtapaPlano(
                    ordem=idx,
                    descricao=descricao,
                    ferramenta_prevista=etapa.ferramenta_prevista,
                    status="pendente",
                )
            )
        return cls(objetivo_resumido=objetivo, etapas=etapas)


class EventoLog(BaseModel):
    """Registro cronológico estruturado emitido durante a execução."""

    timestamp: str
    fase: FaseLog
    mensagem: str


class ResultadoExecucao(BaseModel):
    """Resultado consolidado de uma execução do AccountingAgent."""

    operacao: str
    plano: Optional[PlanoExecucao] = None
    status: Literal["concluido", "interrompido", "erro"]
    motivo_parada: MotivoParada
    iteracoes: int
    lancamento: Optional[LancamentoContabil] = None
    resposta_final: str
    logs: list[EventoLog] = Field(default_factory=list)
