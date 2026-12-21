"""Las tools de Nubbix Desk: lo que el LLM VE (specs) y lo que el código EJECUTA (execute_tool).

Una tool tiene dos mitades que no hay que confundir:
- la SPEC: nombre + descripción + JSON Schema de los argumentos. Es texto para el modelo: con eso
  decide si la llama y con qué. Formato de function calling de la Responses API de OpenAI.
- la EJECUCIÓN: código nuestro. El modelo solo PIDE la llamada; el código decide si la corre, con
  qué permisos y con qué datos que el modelo no controla.

Por eso el email del empleado NO está en ningún schema: lo pone el código desde `ToolContext`.
Aunque el modelo "quiera" consultar el ticket de otra persona, no tiene cómo pedirlo.

Las búsquedas van por dominio (search_hr / search_it / search_finance): cada una usa un Retriever
filtrado a UN documento. En la fase 4 cada especialista recibe solo su búsqueda (permiso mínimo).

Las tools de tickets se ejecutan en el SERVER MCP (`mcp_server/`, otro proceso), vía src/mcp_client.py.
Las specs que ve el modelo están escritas acá y no se copian de `tools/list`: así un cambio (o una
descripción maliciosa) en el server no altera el prompt, y una consulta que no toca tickets no paga
el arranque del proceso. `scripts/check_mcp.py` verifica que ambos contratos coincidan.

Resultado de cada ejecución: `ToolResult` con `ok`, el texto que vuelve al modelo (JSON) y, si falló
de forma esperable, un `error_code` estable (INVALID_INPUT, NOT_FOUND, UNKNOWN_TOOL). Las excepciones
INESPERADAS (base caída, API de embeddings caída) NO se capturan acá: las clasifica el triage de
errores del agente (fase 2), que es quien decide si reintentar o cortar.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path

from src import tickets
from src.mcp_client import McpToolError, get_client
from src.retriever import Retriever

# dominio → documento del corpus que puede leer
DOMAINS = {"HR": "hr_policies.md", "IT": "it_manual.md", "Finance": "finance_processes.md"}
SEARCH_TOOLS = {"search_hr": "HR", "search_it": "IT", "search_finance": "Finance"}
SEARCH_K = 4
_open_index = threading.Lock()
QUERY_MAX = 500

DOMAIN_TOPICS = {
    "HR": "licencias, vacaciones, home office, enfermedad y ausentismo, cumpleaños, feriados y beneficios",
    "IT": "accesos y permisos, equipos y hardware, contraseñas y MFA, seguridad de datos y backups, "
          "soporte técnico y mesa de ayuda, offboarding",
    "Finance": "reintegro de gastos y viáticos, compras de insumos y licencias, cobro de haberes, "
               "presupuesto de capacitación, bonos y compensación variable, facturación",
}


def _search_spec(name: str, domain: str) -> dict:
    return {
        "type": "function",
        "name": name,
        "description": (f"Busca en la documentación interna de {domain} de Nubbix ({DOMAIN_TOPICS[domain]}). "
                        "Devuelve fragmentos con su chunk_id; citá el chunk_id entre corchetes al usar un dato."),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Qué buscar, en palabras clave o una pregunta corta."},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        "strict": True,
    }


TOOL_SPECS: dict[str, dict] = {
    **{name: _search_spec(name, domain) for name, domain in SEARCH_TOOLS.items()},
    "create_ticket": {
        "type": "function",
        "name": "create_ticket",
        "description": ("Crea un ticket en la mesa de ayuda a nombre del empleado que está consultando. "
                        "Usala solo si el empleado pide explícitamente que le creen o abran un ticket."),
        "parameters": {
            "type": "object",
            "properties": {
                "category": {"type": "string", "enum": list(tickets.CATEGORIES),
                             "description": "Área que resuelve el ticket."},
                "description": {"type": "string",
                                "description": (f"Descripción clara del problema, entre {tickets.DESCRIPTION_MIN} "
                                                f"y {tickets.DESCRIPTION_MAX} caracteres.")},
            },
            "required": ["category", "description"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    "get_ticket_status": {
        "type": "function",
        "name": "get_ticket_status",
        "description": "Consulta el estado de un ticket del empleado por su id (formato TICK-XXXXXX).",
        "parameters": {
            "type": "object",
            "properties": {"ticket_id": {"type": "string", "description": "Id del ticket, ej. TICK-A1B2C3."}},
            "required": ["ticket_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    "list_my_tickets": {
        "type": "function",
        "name": "list_my_tickets",
        "description": ("Lista los tickets del empleado (los más recientes primero). Usala cuando pregunta por "
                        "sus tickets sin dar un id."),
        "parameters": {"type": "object", "properties": {}, "required": [], "additionalProperties": False},
        "strict": True,
    },
}


def specs(names: list[str] | tuple[str, ...]) -> list[dict]:
    """Las specs de estas tools, en este orden. Un nombre desconocido es un error de programación."""
    return [TOOL_SPECS[n] for n in names]


DOMAIN_SEARCH = {domain: name for name, domain in SEARCH_TOOLS.items()}
TICKET_TOOLS = ("create_ticket", "get_ticket_status", "list_my_tickets")


def specialist_tools(domain: str, can_create: bool = True) -> tuple[str, ...]:
    """Permiso mínimo de un especialista: SU búsqueda + consultar tickets, y crear solo si le toca a él."""
    return tuple(t for t in (DOMAIN_SEARCH[domain], *TICKET_TOOLS) if can_create or t != "create_ticket")


def specialist_specs(domain: str, can_create: bool = True) -> list[dict]:
    """Las specs que ve el especialista. `create_ticket` va SIN `category`: la fija el código
    (`ToolContext.ticket_category`), así un especialista de HR no puede abrir tickets de Finance."""
    create = {**TOOL_SPECS["create_ticket"],
              "description": (f"Crea un ticket de {domain} en la mesa de ayuda a nombre del empleado que está "
                              "consultando. Usala solo si el empleado pide explícitamente que le creen o abran "
                              "un ticket."),
              "parameters": {**TOOL_SPECS["create_ticket"]["parameters"],
                             "properties": {"description": TOOL_SPECS["create_ticket"]["parameters"]
                                            ["properties"]["description"]},
                             "required": ["description"]}}
    return [create if t == "create_ticket" else TOOL_SPECS[t] for t in specialist_tools(domain, can_create)]


@dataclass
class ToolContext:
    """Lo que el código sabe y el modelo no elige: quién consulta, dónde está la base, cómo buscar."""
    employee_email: str
    db_path: Path = tickets.DB_PATH
    search_mode: str = "hybrid"         # "bm25" permite probar sin API
    index: str = "section"
    ticket_backend: str = "mcp"         # "mcp" = server en otro proceso; "local" = directo (tests rápidos)
    ticket_category: str | None = None  # si está, create_ticket usa SIEMPRE esta categoría (especialistas)
    _retrievers: dict[str, Retriever] = field(default_factory=dict, repr=False)

    def retriever(self, domain: str) -> Retriever:
        if domain not in self._retrievers:
            with _open_index:  # abrir Chroma desde varios hilos a la vez (especialistas en paralelo) no es seguro
                self._retrievers[domain] = Retriever(self.index, source=DOMAINS[domain])
        return self._retrievers[domain]

    def call_ticket_server(self, name: str, arguments: dict) -> dict:
        """Llama a una tool del server MCP. La sesión es de ESTE empleado (se fija al lanzar el proceso)."""
        return get_client(self.employee_email, self.db_path).call(name, arguments)

    @property
    def embedding_tokens(self) -> int:
        return sum(r.embedding_tokens for r in self._retrievers.values())


@dataclass
class ToolResult:
    ok: bool
    content: str                       # JSON que vuelve al modelo como observación
    error_code: str | None = None      # INVALID_INPUT, NOT_FOUND, UNKNOWN_TOOL

    @classmethod
    def success(cls, data: dict) -> "ToolResult":
        return cls(True, json.dumps(data, ensure_ascii=False))

    @classmethod
    def failure(cls, code: str, message: str) -> "ToolResult":
        return cls(False, json.dumps({"error": code, "message": message}, ensure_ascii=False), code)


# --- implementaciones ---------------------------------------------------------------------------

def _search(domain: str, args: dict, ctx: ToolContext) -> ToolResult:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        return ToolResult.failure("INVALID_INPUT", "Falta el texto a buscar (query).")
    query = query.strip()[:QUERY_MAX]
    hits = ctx.retriever(domain).search(query, k=SEARCH_K, mode=ctx.search_mode)
    return ToolResult.success({
        "domain": domain,
        "results": [{"chunk_id": h.chunk.chunk_id, "section": h.chunk.section, "content": h.chunk.content}
                    for h in hits],
    })


def _create_ticket(args: dict, ctx: ToolContext, key: str | None) -> ToolResult:
    category = ctx.ticket_category or args.get("category")  # el del contexto manda: lo fija el código
    if ctx.ticket_backend == "mcp":
        return ToolResult.success(ctx.call_ticket_server("create_ticket", {
            "category": category, "description": args.get("description"), "idempotency_key": key}))
    t = tickets.create_ticket(ctx.employee_email, category, args.get("description"), idempotency_key=key,
                              path=ctx.db_path)
    return ToolResult.success({"created": True, **t.to_dict()})


def _get_ticket_status(args: dict, ctx: ToolContext) -> ToolResult:
    if ctx.ticket_backend == "mcp":
        return ToolResult.success(ctx.call_ticket_server("get_ticket_status", {"ticket_id": args.get("ticket_id")}))
    t = tickets.get_ticket(args.get("ticket_id"), ctx.employee_email, path=ctx.db_path)
    return ToolResult.success(t.to_dict())


def _list_my_tickets(args: dict, ctx: ToolContext) -> ToolResult:
    if ctx.ticket_backend == "mcp":
        return ToolResult.success(ctx.call_ticket_server("list_my_tickets", {}))
    ts = tickets.list_tickets(ctx.employee_email, path=ctx.db_path)
    return ToolResult.success({"count": len(ts), "tickets": [t.to_dict() for t in ts]})


def execute_tool(name: str, args: dict, ctx: ToolContext, allowed: set[str] | None = None,
                 call_id: str | None = None) -> ToolResult:
    """Ejecuta una tool pedida por el modelo.

    `allowed`: las tools que ESTE agente puede usar. Si el modelo pide otra (alucinada o fuera de sus
    permisos), no se ejecuta: vuelve UNKNOWN_TOOL. El permiso se chequea acá, en el código.
    `call_id`: id de la llamada del modelo. Viaja como clave de idempotencia de create_ticket: queda en
    el checkpoint, así que reintentar o retomar tras una caída no crea un segundo ticket.
    """
    if name not in TOOL_SPECS or (allowed is not None and name not in allowed):
        return ToolResult.failure("UNKNOWN_TOOL", f"La herramienta {name!r} no existe o no está disponible.")
    if not isinstance(args, dict):
        return ToolResult.failure("INVALID_INPUT", "Los argumentos tienen que ser un objeto JSON.")
    try:
        if name in SEARCH_TOOLS:
            return _search(SEARCH_TOOLS[name], args, ctx)
        if name == "create_ticket":
            return _create_ticket(args, ctx, call_id)
        if name == "get_ticket_status":
            return _get_ticket_status(args, ctx)
        return _list_my_tickets(args, ctx)
    except (tickets.TicketError, McpToolError) as e:  # esperables: el modelo puede corregirlos o informarlos
        return ToolResult.failure(e.code, str(e))
