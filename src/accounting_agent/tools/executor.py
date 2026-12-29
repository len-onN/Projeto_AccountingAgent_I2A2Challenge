"""Executor seguro de tool calls com pré-validação Pydantic e retry exponencial."""

from __future__ import annotations

import time
from typing import Any, Callable, Optional

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from accounting_agent.tools.accounting_tools import ErroFerramenta, ErroTransitorio


def _formatar_erros_validacao(exc: ValidationError) -> str:
    partes: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ())) or "argumentos"
        msg = err.get("msg", "valor inválido")
        partes.append(f"{loc}: {msg}")
    return "; ".join(partes)


def executar_com_seguranca(
    call: dict[str, Any],
    ferramentas: dict[str, BaseTool],
    max_tentativas: int = 3,
    espera_base: float = 0.2,
    on_retry: Optional[Callable[[int, int, Exception, float], None]] = None,
) -> ToolMessage:
    """Executa uma chamada de ferramenta garantindo retorno sempre em `ToolMessage`."""
    call_id = str(call.get("id", ""))
    name = str(call.get("name", ""))
    args = call.get("args") or {}

    if name not in ferramentas:
        disponiveis = ", ".join(sorted(ferramentas.keys()))
        return ToolMessage(
            content=f"ERRO: ferramenta '{name}' inexistente. Ferramentas disponíveis: {disponiveis}.",
            tool_call_id=call_id,
            name=name,
            status="error",
        )

    tool = ferramentas[name]

    if tool.args_schema is not None and hasattr(tool.args_schema, "model_validate"):
        try:
            validated = tool.args_schema.model_validate(args)
            invoke_args = validated.model_dump()
        except ValidationError as exc:
            resumo = _formatar_erros_validacao(exc)
            return ToolMessage(
                content=f"ERRO: argumentos inválidos para '{name}': {resumo}.",
                tool_call_id=call_id,
                name=name,
                status="error",
            )
    else:
        invoke_args = args

    tentativas = max(1, max_tentativas)
    for tentativa in range(1, tentativas + 1):
        try:
            resultado = tool.invoke(invoke_args)
            return ToolMessage(
                content=str(resultado),
                tool_call_id=call_id,
                name=name,
                status="success",
            )
        except ErroFerramenta as exc:
            return ToolMessage(
                content=f"ERRO: {exc}",
                tool_call_id=call_id,
                name=name,
                status="error",
            )
        except ErroTransitorio as exc:
            if tentativa >= tentativas:
                return ToolMessage(
                    content=(
                        f"ERRO: ferramenta '{name}' indisponível após {tentativas} "
                        f"tentativas: {exc}"
                    ),
                    tool_call_id=call_id,
                    name=name,
                    status="error",
                )
            atraso = espera_base * (2 ** (tentativa - 1))
            if on_retry is not None:
                on_retry(tentativa, tentativas, exc, atraso)
            time.sleep(atraso)
        except Exception:
            return ToolMessage(
                content=f"ERRO: falha inesperada ao executar a ferramenta '{name}'.",
                tool_call_id=call_id,
                name=name,
                status="error",
            )

    return ToolMessage(
        content=f"ERRO: ferramenta '{name}' não pôde ser concluída.",
        tool_call_id=call_id,
        name=name,
        status="error",
    )
