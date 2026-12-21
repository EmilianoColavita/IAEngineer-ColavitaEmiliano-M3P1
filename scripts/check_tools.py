"""Verificaciones de las tools (src/tools.py), sin API ni costo.

Las búsquedas corren en modo BM25 (no embebe la consulta), contra el índice real: necesita haber
corrido la ingesta. Los tickets usan una base temporal.

Uso, desde la raíz del repo:
    python -m scripts.check_tools
"""
import json
import sys
import tempfile
from pathlib import Path

from scripts.seed_tickets import ANA, seed
from src.tools import DOMAINS, SEARCH_TOOLS, TOOL_SPECS, ToolContext, execute_tool

_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


def main() -> int:
    print("--- specs ---")
    for name, spec in TOOL_SPECS.items():
        params = spec["parameters"]
        ok = (spec["strict"] and params["additionalProperties"] is False
              and set(params["required"]) == set(params["properties"]))
        check(ok, f"{name}: strict, sin campos extra y todos requeridos")
    check(all("email" not in json.dumps(s["parameters"]) for s in TOOL_SPECS.values()),
          "ningún schema le deja al modelo elegir el email")

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "tickets.db"
        seed(db)
        ctx = ToolContext(ANA, db_path=db, search_mode="bm25", ticket_backend="local")

        print("\n--- búsqueda filtrada por dominio ---")
        probes = ["días de vacaciones", "contraseña VPN", "rendición de gastos reintegro", "licencias", "#it-ops"]
        for tool, domain in SEARCH_TOOLS.items():
            sources = set()
            for q in probes:
                r = execute_tool(tool, {"query": q}, ctx)
                sources |= {x["chunk_id"].split("#")[0] for x in json.loads(r.content)["results"]}
            check(sources == {DOMAINS[domain]}, f"{tool}: {len(probes)} búsquedas, solo devuelve {DOMAINS[domain]}")
        r = json.loads(execute_tool("search_finance", {"query": "rendición de gastos"}, ctx).content)
        check(r["results"][0]["chunk_id"].startswith("finance_processes.md#reintegro-de-gastos"),
              "search_finance('rendición de gastos') → primero la sección de reintegro de gastos")
        check(execute_tool("search_hr", {"query": "  "}, ctx).error_code == "INVALID_INPUT", "query vacía → INVALID_INPUT")

        print("\n--- tickets ---")
        r = execute_tool("get_ticket_status", {"ticket_id": "TICK-A1B2C3"}, ctx)
        check(r.ok and json.loads(r.content)["status"] == "OPEN", "get_ticket_status de un ticket propio")
        check(execute_tool("get_ticket_status", {"ticket_id": "TICK-B4D5E6"}, ctx).error_code == "NOT_FOUND",
              "ticket ajeno → NOT_FOUND")
        check(execute_tool("get_ticket_status", {"ticket_id": "123"}, ctx).error_code == "INVALID_INPUT",
              "id mal formado → INVALID_INPUT (el modelo puede corregirlo)")
        r = execute_tool("get_ticket_status", {"ticket_id": "TICK-B4D5E6", "employee_email": "lucas.perez@nubbix.com"}, ctx)
        check(r.error_code == "NOT_FOUND", "un email 'colado' en los argumentos se ignora: manda el del contexto")
        r = execute_tool("create_ticket", {"category": "IT", "description": "No puedo configurar el mail corporativo."}, ctx)
        data = json.loads(r.content)
        check(r.ok and data["employee_email"] == ANA and data["status"] == "OPEN", "create_ticket a nombre de ana")
        r = json.loads(execute_tool("list_my_tickets", {}, ctx).content)
        check(r["count"] == 4 and data["ticket_id"] in [t["ticket_id"] for t in r["tickets"]],
              "list_my_tickets incluye el recién creado")

        print("\n--- permisos ---")
        check(execute_tool("delete_ticket", {}, ctx).error_code == "UNKNOWN_TOOL", "tool inexistente → UNKNOWN_TOOL")
        r = execute_tool("search_finance", {"query": "gastos"}, ctx, allowed={"search_hr", "get_ticket_status"})
        check(r.error_code == "UNKNOWN_TOOL", "tool real pero fuera de los permisos del agente → no se ejecuta")
        check(execute_tool("search_hr", "no es un dict", ctx).error_code == "INVALID_INPUT", "argumentos no-objeto")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
