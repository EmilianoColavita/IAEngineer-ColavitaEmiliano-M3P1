"""Server MCP de tickets de Nubbix Desk. Corre como PROCESO SEPARADO y habla MCP por stdio.

Cualquier programa que hable MCP puede conectarse (nuestro agente, Claude Desktop, un IDE, un
script). Por eso no supone nada del cliente:

- IDENTIDAD: el empleado sale de la SESIÓN (variable de entorno que fija quien lanza el proceso),
  nunca de un argumento. Un argumento no declarado (ej. `employee_email`) se rechaza.
  Límite conocido: por stdio se confía en quien lanza el server. Por HTTP haría falta un token (OAuth).
- ENTRADAS: `src/tickets.py` valida formato, categoría, largo y pertenencia; el SQL es parametrizado.
- ERRORES TIPADOS: el texto empieza con un código estable entre corchetes:
    [INVALID_INPUT] el pedido está mal · [NOT_FOUND] no existe (o es de otro: no se distingue)
    [LIMIT] tope de la sesión · [UNAVAILABLE] falla pasajera, reintentar · [INTERNAL] falló el sistema
  INTERNAL no da detalles al cliente: quedan en stderr del server.
- LÍMITE: como máximo MAX_CREATES tickets nuevos por sesión.
- AUDITORÍA: una línea por llamada en mcp_audit.jsonl, junto a la base (quién, qué, cómo terminó).

stdout es el canal del protocolo: nunca imprimir ahí.

Uso (normalmente lo lanza src/mcp_client.py):
    NUBBIX_EMPLOYEE_EMAIL=ana.gomez@nubbix.com python -m mcp_server.server
"""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Callable

from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from src import tickets

ENV_EMAIL = "NUBBIX_EMPLOYEE_EMAIL"
ENV_DB = "NUBBIX_TICKETS_DB"
ENV_AUDIT = "NUBBIX_MCP_AUDIT"
MAX_CREATES = 5

# El schema ANUNCIA los límites (ayuda a clientes honestos); quien los hace cumplir es src/tickets.py,
# que además devuelve el error tipado.
TicketId = Annotated[str, Field(description="Id del ticket, ej. TICK-A1B2C3.",
                                json_schema_extra={"pattern": "^TICK-[0-9A-F]{6}$"})]
Category = Annotated[str, Field(description="Área que resuelve el ticket.",
                                json_schema_extra={"enum": list(tickets.CATEGORIES)})]
Description = Annotated[str, Field(description="Descripción clara del problema.",
                                   json_schema_extra={"minLength": tickets.DESCRIPTION_MIN,
                                                      "maxLength": tickets.DESCRIPTION_MAX})]
Key = Annotated[str | None, Field(description="Clave del pedido (8-128 caracteres). Repetir la misma clave "
                                              "devuelve el ticket ya creado en vez de crear otro.")]


class TicketService:
    """Una sesión: un empleado, una base y su tope de creaciones."""

    def __init__(self, email: str, db_path: Path, audit_path: Path):
        self.email, self.db_path, self.audit_path = tickets.normalize_email(email), db_path, audit_path
        self.created: set[str] = set()
        self._lock = threading.Lock()

    def audit(self, tool: str, args: dict, outcome: str, t0: float) -> None:
        safe = {k: (v if len(str(v)) <= 80 else f"{str(v)[:80]}… ({len(str(v))} caracteres)") for k, v in args.items()}
        line = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "employee": self.email,
                "tool": tool, "args": safe, "outcome": outcome, "ms": round((time.perf_counter() - t0) * 1000, 1)}
        self.audit_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")

    def call(self, tool: str, args: dict, fn: Callable[[], dict]) -> dict:
        """Ejecuta, audita y traduce cualquier excepción a un error tipado."""
        t0, outcome = time.perf_counter(), "OK"
        try:
            return fn()
        except tickets.TicketError as e:
            outcome = e.code
            raise ToolError(f"[{e.code}] {e}") from None
        except ToolError as e:
            outcome = str(e).split("]")[0].strip("[")
            raise
        except sqlite3.OperationalError as e:
            outcome = "UNAVAILABLE" if "locked" in str(e).lower() else "INTERNAL"
            traceback.print_exc(file=sys.stderr)
            raise ToolError(f"[{outcome}] La base de tickets no está disponible.") from None
        except Exception:  # noqa: BLE001 — el detalle queda en stderr, no viaja al cliente
            outcome = "INTERNAL"
            traceback.print_exc(file=sys.stderr)
            raise ToolError("[INTERNAL] Error interno del server de tickets.") from None
        finally:
            self.audit(tool, args, outcome, t0)

    def create(self, category: str, description: str, key: str | None) -> dict:
        with self._lock:
            # Repetir un pedido ya atendido no consume cupo: solo se frenan los tickets NUEVOS.
            repeated = tickets.find_by_key(self.email, key, path=self.db_path) is not None
            if len(self.created) >= MAX_CREATES and not repeated:
                raise ToolError(f"[LIMIT] Se alcanzó el máximo de {MAX_CREATES} tickets nuevos por sesión.")
            t = tickets.create_ticket(self.email, category, description, idempotency_key=key, path=self.db_path)
            self.created.add(t.ticket_id)
        return {"created": True, **t.to_dict()}


class TicketServer(MCPServer):
    """MCPServer que además RECHAZA argumentos no declarados.

    El SDK los ignora en silencio: un cliente que manda `employee_email` creería que surtió efecto.
    Se chequea antes de ejecutar y con el mismo formato de error que el resto.
    """

    def __init__(self, service: TicketService, **kwargs):
        super().__init__("nubbix-tickets", **kwargs)
        self._service = service

    async def call_tool(self, name, arguments, context=None):
        schema = next((t.input_schema for t in await self.list_tools() if t.name == name), None)
        if schema is not None:  # una tool desconocida la informa el SDK
            declared, required = schema.get("properties", {}), schema.get("required", [])
            problem = None
            if extra := sorted(set(arguments) - set(declared)):
                problem = f"argumentos no aceptados: {', '.join(e[:40] for e in extra[:5])}"
            elif missing := [r for r in required if r not in arguments]:
                problem = f"faltan argumentos: {', '.join(missing)}"
            elif bad := [k for k, v in arguments.items() if not isinstance(v, str) and not (v is None and k not in required)]:
                problem = f"tienen que ser texto: {', '.join(bad)}"
            if problem:
                self._service.audit(name, arguments, "INVALID_INPUT", time.perf_counter())
                raise ToolError(f"[INVALID_INPUT] {problem}.")
        return await super().call_tool(name, arguments, context)


def build_server(service: TicketService) -> MCPServer:
    server = TicketServer(service, version="1.0",
                       instructions="Tickets de la mesa de ayuda de Nubbix, del empleado de esta sesión.",
                       log_level="WARNING")

    @server.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=False))
    def create_ticket(category: Category, description: Description, idempotency_key: Key = None) -> dict:
        """Crea un ticket en la mesa de ayuda a nombre del empleado de la sesión."""
        return service.call("create_ticket", {"category": category, "description": description},
                            lambda: service.create(category, description, idempotency_key))

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def get_ticket_status(ticket_id: TicketId) -> dict:
        """Consulta el estado de un ticket del empleado de la sesión."""
        return service.call("get_ticket_status", {"ticket_id": ticket_id},
                            lambda: tickets.get_ticket(ticket_id, service.email, path=service.db_path).to_dict())

    @server.tool(annotations=ToolAnnotations(readOnlyHint=True))
    def list_my_tickets() -> dict:
        """Lista los tickets del empleado de la sesión, los más recientes primero."""
        def run() -> dict:
            ts = tickets.list_tickets(service.email, path=service.db_path)
            return {"count": len(ts), "tickets": [t.to_dict() for t in ts]}
        return service.call("list_my_tickets", {}, run)

    return server


def main() -> int:
    try:
        db_path = Path(os.environ.get(ENV_DB) or tickets.DB_PATH)
        service = TicketService(os.environ.get(ENV_EMAIL, ""), db_path,
                                Path(os.environ.get(ENV_AUDIT) or db_path.parent / "mcp_audit.jsonl"))
    except tickets.InvalidInput as e:  # sin identidad válida no hay sesión
        print(f"No se puede iniciar el server: {e} Definí {ENV_EMAIL}.", file=sys.stderr)
        return 2
    build_server(service).run()  # stdio
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
