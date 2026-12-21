"""Cliente MCP de Nubbix Desk: lanza el server de tickets como subproceso y lo usa de forma síncrona.

    tools.py ── call("get_ticket_status", {...}) ──► hilo con event loop ══ stdio ══► mcp_server (otro proceso)

- Una sesión por (empleado, base): el email se fija al LANZAR el proceso, no viaja en las llamadas.
- El server recibe un entorno mínimo: el SDK solo hereda variables básicas (PATH, etc.), así que
  OPENAI_API_KEY no llega a un proceso que no la necesita.
- Los nodos del grafo son síncronos y el SDK es asíncrono: la sesión vive en un hilo con su propio
  event loop y `call` le delega el trabajo.
- Errores: el código entre corchetes que manda el server decide qué pasa.
    INVALID_INPUT / NOT_FOUND / LIMIT → McpToolError   (vuelve al modelo como observación)
    UNAVAILABLE, timeout o proceso caído → McpUnavailable (el triage reintenta; la próxima llamada
                                           relanza el server)
    cualquier otro (INTERNAL...)      → McpServerError (error duro: cortar y derivar)
"""
from __future__ import annotations

import asyncio
import atexit
import json
import re
import sys
import threading
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
START_TIMEOUT_S = 30.0
CALL_TIMEOUT_S = 15.0
SERVER_MODULE = "mcp_server.server"   # scripts/check_mcp.py lo cambia para simular fallas
RECOVERABLE_CODES = ("INVALID_INPUT", "NOT_FOUND", "LIMIT")
_ERROR_RE = re.compile(r"\[(INVALID_INPUT|NOT_FOUND|LIMIT|UNAVAILABLE|INTERNAL)\] (.*)", re.DOTALL)


class McpToolError(Exception):
    """El server rechazó el pedido de forma esperable. `code`: INVALID_INPUT, NOT_FOUND o LIMIT."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class McpUnavailable(Exception):
    """El server no respondió, se cayó o informó una falla pasajera. Se puede reintentar."""


class McpServerError(Exception):
    """El server falló por dentro. No se reintenta."""


class TicketClient:
    """Una sesión MCP con el server de tickets, para UN empleado."""

    def __init__(self, employee_email: str, db_path: Path, module: str | None = None,
                 extra_env: dict[str, str] | None = None):
        from mcp.client.stdio import StdioServerParameters

        env = {"NUBBIX_EMPLOYEE_EMAIL": employee_email, "NUBBIX_TICKETS_DB": str(Path(db_path).resolve()),
               "PYTHONUTF8": "1", **(extra_env or {})}
        self._params = StdioServerParameters(command=sys.executable, args=["-m", module or SERVER_MODULE], env=env, cwd=str(ROOT))
        self._ready: Future = Future()
        self._thread = threading.Thread(target=lambda: asyncio.run(self._session()), daemon=True,
                                        name="mcp-tickets")
        self._thread.start()
        try:
            self._ready.result(timeout=START_TIMEOUT_S)
        except FutureTimeout:
            raise McpUnavailable("el server MCP no arrancó a tiempo") from None

    async def _session(self) -> None:
        from mcp import Client

        try:
            async with Client(self._params) as client:
                self._client, self._loop, self._stop = client, asyncio.get_running_loop(), asyncio.Event()
                self._ready.set_result(True)
                await self._stop.wait()
        except BaseException as e:  # noqa: BLE001 — se informa en el hilo que llamó
            if not self._ready.done():
                self._ready.set_exception(McpUnavailable(f"el server MCP no arrancó ({type(e).__name__})"))

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _rpc(self, coro_factory, timeout: float = CALL_TIMEOUT_S):
        if not self.alive:
            raise McpUnavailable("la sesión con el server MCP está cerrada")
        future = asyncio.run_coroutine_threadsafe(coro_factory(), self._loop)
        try:
            return future.result(timeout=timeout)
        except FutureTimeout:
            future.cancel()
            raise McpUnavailable(f"el server MCP no respondió en {timeout:.0f} s") from None
        except Exception as e:  # conexión cortada, proceso muerto
            raise McpUnavailable(f"se cortó la conexión con el server MCP ({type(e).__name__})") from e

    def list_tools(self) -> list:
        return self._rpc(lambda: self._client.list_tools()).tools

    def call(self, name: str, arguments: dict) -> dict:
        try:
            r = self._rpc(lambda: self._client.call_tool(name, arguments))
        except McpUnavailable:
            discard(self)  # la próxima llamada relanza el server
            raise
        text = "".join(c.text for c in r.content if hasattr(c, "text"))
        if not r.is_error:
            return json.loads(text)
        m = _ERROR_RE.search(text)
        code, message = m.groups() if m else ("INTERNAL", text)
        if code in RECOVERABLE_CODES:
            raise McpToolError(code, message)
        if code == "UNAVAILABLE":
            raise McpUnavailable(message)
        raise McpServerError(message)

    def close(self) -> None:
        if self.alive and self._ready.done() and not self._ready.exception():
            self._loop.call_soon_threadsafe(self._stop.set)
            self._thread.join(timeout=10)


# --- un server por (empleado, base), compartido por los especialistas de la misma consulta ---------
_clients: dict[tuple[str, str], TicketClient] = {}
_lock = threading.Lock()


def get_client(employee_email: str, db_path: Path) -> TicketClient:
    key = (employee_email, str(db_path))
    with _lock:
        client = _clients.get(key)
        if client is None or not client.alive:
            client = _clients[key] = TicketClient(employee_email, db_path)
        return client


def discard(client: TicketClient) -> None:
    with _lock:
        for key in [k for k, c in _clients.items() if c is client]:
            del _clients[key]
    threading.Thread(target=client.close, daemon=True).start()  # cerrar puede tardar: no frena la consulta


def close_all() -> None:
    with _lock:
        clients = list(_clients.values())
        _clients.clear()
    for c in clients:
        c.close()



def close_for(employee_email: str, db_path: Path) -> None:
    """Cierra la sesión de un empleado (los evals usan una base y un server por caso)."""
    with _lock:
        client = _clients.pop((employee_email, str(db_path)), None)
    if client:
        client.close()


atexit.register(close_all)
