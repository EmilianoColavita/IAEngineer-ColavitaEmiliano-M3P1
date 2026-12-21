"""Triage de errores al ejecutar una tool: ¿se lo cuento al modelo, reintento o corto?

Tres clases, tres tratamientos:

| Clase        | Ejemplos                                        | Qué hace el loop                              |
|--------------|-------------------------------------------------|-----------------------------------------------|
| recuperable  | INVALID_INPUT, NOT_FOUND, UNKNOWN_TOOL          | se le devuelve al modelo como observación: puede corregir el argumento o informarlo |
| transitorio  | rate limit / 5xx / timeout de embeddings, base de datos bloqueada | reintentar con backoff (acotado); si se agota, pasa a duro |
| duro         | API key inválida, índice inexistente, bug       | cortar: `error_duro` + derivación a un humano |

Los recuperables NO son excepciones: `execute_tool` ya los devuelve como `ToolResult` con
`error_code` (son parte normal del diálogo). Acá llegan solo las excepciones.

Por qué cortar ante un error duro en vez de pasárselo al modelo: el modelo no lo puede arreglar
(no tiene la API key ni puede crear el índice), y si lo ve tiende a reintentar o, peor, a inventar
una respuesta "como si" la tool hubiera andado.
"""
from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Callable

from src import llm
from src.mcp_client import McpUnavailable
from src.tools import ToolResult

TOOL_RETRIES = 2

TRANSIENT = "transitorio"
HARD = "duro"
RECOVERABLE = "recuperable"


def classify(exc: BaseException) -> str:
    """Clasifica una excepción de una tool en transitoria o dura."""
    import openai  # las búsquedas embeben la consulta: pueden fallar como cualquier llamada a OpenAI

    if isinstance(exc, llm.RetryableError):
        return TRANSIENT
    if isinstance(exc, openai.RateLimitError):
        return HARD if getattr(exc, "code", None) == "insufficient_quota" else TRANSIENT
    if isinstance(exc, (openai.APIConnectionError, openai.InternalServerError, TimeoutError, ConnectionError)):
        return TRANSIENT
    if isinstance(exc, McpUnavailable):  # el server MCP no respondió o se cayó: el reintento lo relanza.
        return TRANSIENT                 # Reintentar create_ticket es seguro por la clave de idempotencia.
    if isinstance(exc, sqlite3.OperationalError) and "locked" in str(exc).lower():
        return TRANSIENT
    return HARD  # por defecto: lo desconocido NO se reintenta a ciegas


@dataclass
class ToolOutcome:
    kind: str                     # "ok" | "recuperable" | "duro"
    result: ToolResult | None     # None si fue duro
    attempts: int
    error: str | None = None      # detalle del error duro o del último transitorio


def run_with_triage(fn: Callable[[], ToolResult], retries: int = TOOL_RETRIES,
                    sleep: Callable[[float], None] | None = None) -> ToolOutcome:
    sleep = sleep or llm._sleep
    last = None
    for attempt in range(1, retries + 2):
        try:
            result = fn()
        except Exception as e:  # noqa: BLE001 — justamente acá se clasifica todo
            last = f"{type(e).__name__}: {e}"
            if classify(e) == TRANSIENT and attempt <= retries:
                sleep(llm.backoff_delay(attempt - 1))
                continue
            return ToolOutcome(HARD, None, attempt, last)
        return ToolOutcome("ok" if result.ok else RECOVERABLE, result, attempt)
    raise AssertionError("inalcanzable")

