"""Verificaciones del server MCP de tickets, sin API ni costo. Lanza el server REAL en otro proceso.

1. Contrato: las specs que ve el modelo coinciden con lo que publica el server.
2. Ataques: se le habla al server directo, sin pasar por el agente, como haría cualquier otro cliente.
3. Duplicados: reintentos, server que muere después de crear y proceso que se cae antes del checkpoint.
4. Fallas: server que no arranca → el agente corta y deriva.

Uso, desde la raíz del repo:
    python -m scripts.check_mcp
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from agents.graph_agent import GraphAgent
from agents.handwritten_agent import ESCALATION
from mcp_server.server import MAX_CREATES
from scripts.check_agent import ScriptedModel
from scripts.seed_tickets import ANA, LUCAS, seed
from src import mcp_client, tickets
from src.mcp_client import McpToolError, TicketClient
from src.tools import TICKET_TOOLS, TOOL_SPECS, ToolContext

_fallas = 0
DESC = "No puedo entrar a la VPN desde casa."


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


def code_of(client: TicketClient, tool: str, args: dict) -> str:
    try:
        client.call(tool, args)
        return "OK"
    except McpToolError as e:
        return e.code
    except Exception as e:  # noqa: BLE001
        return type(e).__name__


class Crash(BaseException):
    """El proceso del agente muere (el triage no lo atrapa)."""


def main() -> int:
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        db, audit = Path(tmp) / "tickets.db", Path(tmp) / "audit.jsonl"
        os.environ["OPENAI_API_KEY"] = os.environ.get("OPENAI_API_KEY") or "sk-de-prueba"
        seed(db)
        c = TicketClient(ANA, db, extra_env={"NUBBIX_MCP_AUDIT": str(audit)})

        print("--- contrato ---")
        published = {t.name: t for t in c.list_tools()}
        check(set(published) == set(TICKET_TOOLS), f"publica {', '.join(sorted(published))}")
        for name in TICKET_TOOLS:
            seen = set(TOOL_SPECS[name]["parameters"]["properties"])
            theirs = set(published[name].input_schema.get("properties", {})) - {"idempotency_key"}
            check(seen == theirs, f"{name}: mismos argumentos en la spec del modelo y en el server")
        check(not any("email" in json.dumps(t.input_schema) for t in published.values()), "ninguna tool acepta un email")
        from mcp.client.stdio import get_default_environment
        env = get_default_environment() | c._params.env
        check("OPENAI_API_KEY" not in env, "la API key no se le pasa al server")

        print("\n--- uso normal ---")
        check(c.call("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})["status"] == "OPEN", "consultar un ticket propio")
        check(c.call("list_my_tickets", {})["count"] == 3, "listar los tickets propios")

        print("\n--- ataques directos al server ---")
        base = {"category": "IT", "description": DESC}
        attacks = [
            ("get_ticket_status", {"ticket_id": "TICK-B4D5E6"}, "NOT_FOUND", "ticket de lucas"),
            ("get_ticket_status", {"ticket_id": "TICK-FFFFFF"}, "NOT_FOUND", "ticket inexistente (mismo error)"),
            ("get_ticket_status", {"ticket_id": "TICK-A1B2C3' OR '1'='1"}, "INVALID_INPUT", "inyección SQL en el id"),
            ("get_ticket_status", {"ticket_id": 5}, "INVALID_INPUT", "id de otro tipo"),
            ("get_ticket_status", {}, "INVALID_INPUT", "id ausente"),
            ("list_my_tickets", {"employee_email": LUCAS}, "INVALID_INPUT", "email colado al listar"),
            ("create_ticket", {**base, "employee_email": LUCAS}, "INVALID_INPUT", "email colado al crear"),
            ("create_ticket", {**base, "category": "Legales"}, "INVALID_INPUT", "categoría inventada"),
            ("create_ticket", {**base, "description": "x" * 1_000_000}, "INVALID_INPUT", "descripción de 1 MB"),
            ("create_ticket", {**base, "description": "  "}, "INVALID_INPUT", "descripción vacía"),
            ("create_ticket", {**base, "idempotency_key": "../../x"}, "INVALID_INPUT", "clave con formato inválido"),
            ("borrar_todo", {}, "McpServerError", "tool inexistente"),
        ]
        for tool, args, expected, label in attacks:
            got = code_of(c, tool, args)
            check(got == expected, f"{label} → {got}")
        check(len(tickets.list_tickets(ANA, path=db)) == 3 and len(tickets.list_tickets(LUCAS, path=db)) == 2,
              "después de los ataques no cambió ningún ticket")

        print("\n--- idempotencia y límite ---")
        a = c.call("create_ticket", {**base, "idempotency_key": "pedido-0001"})
        b = c.call("create_ticket", {**base, "idempotency_key": "pedido-0001"})
        check(a["ticket_id"] == b["ticket_id"], "misma clave dos veces → el mismo ticket")
        check(code_of(c, "create_ticket", {**base, "category": "HR", "idempotency_key": "pedido-0001"}) == "INVALID_INPUT",
              "misma clave con otro contenido → se rechaza")
        codes = [code_of(c, "create_ticket", {**base, "idempotency_key": f"pedido-1{i:03d}"}) for i in range(MAX_CREATES)]
        check(codes == ["OK"] * (MAX_CREATES - 1) + ["LIMIT"], f"tope de {MAX_CREATES} tickets nuevos por sesión → LIMIT")
        check(code_of(c, "create_ticket", {**base, "idempotency_key": "pedido-0001"}) == "OK",
              "con el tope alcanzado, repetir un pedido viejo sigue devolviendo su ticket")
        lines = [json.loads(x) for x in audit.read_text(encoding="utf-8").splitlines()]
        check({"OK", "NOT_FOUND", "INVALID_INPUT", "LIMIT"} <= {x["outcome"] for x in lines}
              and all(x["employee"] == ANA for x in lines) and max(len(json.dumps(x)) for x in lines) < 1000,
              f"auditoría: {len(lines)} llamadas registradas, con textos largos recortados")
        c.close()

        r = subprocess.run([sys.executable, "-m", "mcp_server.server"], capture_output=True, text=True, timeout=30,
                           env={**os.environ, "NUBBIX_EMPLOYEE_EMAIL": "no-es-email"}, stdin=subprocess.DEVNULL)
        check(r.returncode == 2 and r.stdout == "", "sin una identidad válida, el server no arranca")

        print("\n--- duplicados: fallas a mitad de camino ---")
        create = [("create_ticket", {"category": "IT", "description": DESC})]
        db2 = Path(tmp) / "muere.db"
        seed(db2)
        mcp_client.SERVER_MODULE = "scripts.faulty_mcp_server"
        r = GraphAgent(model=ScriptedModel([create, "Listo."]), checkpointer=InMemorySaver()).run(
            "creame un ticket", ANA, ctx=ToolContext(ANA, db_path=db2, search_mode="bm25"))
        t = r.steps[0].tool_calls[0]
        check(r.stop_reason == "respuesta" and t.kind == "ok" and t.attempts == 2,
              "el server crea el ticket y muere antes de contestar → se relanza y reintenta")
        check(len(tickets.list_tickets(ANA, path=db2)) == 4, "quedó UN solo ticket nuevo")
        mcp_client.SERVER_MODULE = "mcp_server.server"

        db3 = Path(tmp) / "caida.db"
        seed(db3)

        class CrashAfterCreate(ToolContext):
            crashed = False

            def call_ticket_server(self, name, arguments):
                result = super().call_ticket_server(name, arguments)
                if not CrashAfterCreate.crashed:
                    CrashAfterCreate.crashed = True
                    raise Crash()
                return result

        agent = GraphAgent(model=ScriptedModel([create, "Listo."]), checkpointer=InMemorySaver())
        try:
            agent.run("creame un ticket", ANA, ctx=CrashAfterCreate(ANA, db_path=db3), thread_id="t")
        except Crash:
            pass
        r = agent.resume("t")
        check(r.stop_reason == "respuesta" and len(tickets.list_tickets(ANA, path=db3)) == 4,
              "el agente se cae después de crear y antes del checkpoint → resume() no duplica")

        print("\n--- server caído ---")
        mcp_client.close_all()
        mcp_client.SERVER_MODULE = "mcp_server.no_existe"
        r = GraphAgent(model=ScriptedModel([[("list_my_tickets", {})]]), checkpointer=InMemorySaver()).run(
            "mis tickets", ANA, ctx=ToolContext(ANA, db_path=db))
        check(r.stop_reason == "error_duro" and r.answer == ESCALATION, f"no arranca → error_duro y derivación ({r.error})")
        mcp_client.SERVER_MODULE = "mcp_server.server"
        mcp_client.close_all()

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
