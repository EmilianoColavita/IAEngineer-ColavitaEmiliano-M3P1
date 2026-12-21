"""Verificaciones del router y del orquestador multi-agente, sin API ni costo.

Modelos guionados: uno para el router (y la síntesis) y uno por especialista (corren en paralelo,
así cada uno tiene su propio guion). Búsquedas en modo BM25 y tickets en una base temporal.

Uso, desde la raíz del repo:
    python -m scripts.check_orchestrator
"""
import json
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from agents.handwritten_agent import ESCALATION
from agents.orchestrator import OUT_OF_SCOPE, Orchestrator
from scripts.check_agent import ScriptedModel
from scripts.seed_tickets import ANA, seed
from src.router import Router, RouterError, validate_route
from src.tools import ToolContext, specialist_specs

_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


def route_json(domains, action="none", tasks=None, reason="test", ticket_domain="none") -> str:
    tasks = tasks if tasks is not None else [{"domain": d, "task": f"parte de {d}"} for d in domains]
    return json.dumps({"domains": domains, "action": action, "tasks": tasks, "reason": reason,
                       "ticket_domain": ticket_domain})


def main() -> int:
    print("--- validación de la salida del router ---")
    q = "consulta"
    r = validate_route(route_json(["IT", "Finance"]), q)
    check(r.domains == ["IT", "Finance"] and r.tasks["IT"] == "parte de IT", "salida normal: 2 dominios con su tarea")
    r = validate_route({"domains": ["Legal", "it", "IT"], "action": "none", "tasks": [], "reason": ""}, q)
    check(r.domains == ["IT"] and any("Legal" in n for n in r.notes),
          "dominio inexistente descartado, minúsculas normalizadas, sin duplicados")
    r = validate_route({"domains": [], "action": "ticket_status", "tasks": [], "reason": ""}, q)
    check(r.domains == ["IT"] and r.tasks["IT"] == q, "estado de ticket sin dominio → IT, con la consulta completa")
    r = validate_route({"domains": [], "action": "create_ticket", "tasks": [], "reason": ""}, q)
    check(r.domains == ["IT"], "pedido de ticket sin dominio → IT")
    r = validate_route({"domains": [], "action": "borrar_todo", "tasks": [{"domain": "HR", "task": "x"}]}, q)
    check(r.action == "none" and r.domains == ["HR"], "acción desconocida → none; las tasks también aportan dominio")
    r = validate_route(route_json([]), q)
    check(r.out_of_scope and r.tasks == {}, "sin dominios → fuera de alcance")
    for bad in ["no es json", "[1, 2]", 42]:
        try:
            validate_route(bad, q)
            ok = False
        except RouterError:
            ok = True
        check(ok, f"salida inutilizable {bad!r} → RouterError")

    r = validate_route({"domains": ["HR", "IT"], "action": "create_ticket", "ticket_domain": "Finance", "tasks": []}, q)
    check(r.ticket_domain == "HR", "ticket_domain fuera de los dominios elegidos → el primero")
    r = validate_route({"domains": ["HR"], "action": "none", "ticket_domain": "HR", "tasks": []}, q)
    check(r.ticket_domain is None, "sin pedido de ticket no hay quien lo cree")

    print("\n--- router con reintento ---")
    m = ScriptedModel(["esto no es JSON", route_json(["HR"])])
    run = Router(m).route("¿días de vacaciones?")
    check(run.route.domains == ["HR"] and len(run.steps) == 2, "JSON inválido → 1 reintento con feedback y sigue")
    check(m.calls[0]["json_schema"]["name"] == "route", "pide salida estructurada (json_schema)")
    try:
        Router(ScriptedModel(["mal", "mal otra vez"])).route("x")
        err = None
    except RouterError as e:
        err = e
    check(err is not None and len(err.steps) == 2, "dos salidas inválidas → RouterError (con las 2 llamadas pagadas)")

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "tickets.db"
        seed(db)

        def desk(router_script, specialists: dict, max_cost=0.03):
            models = {d: ScriptedModel(script) for d, script in specialists.items()}
            o = Orchestrator(model=ScriptedModel(router_script), specialist_models=models, max_cost_usd=max_cost, require_approval=False,
                             checkpointer=InMemorySaver(),
                             ctx_factory=lambda email, d: ToolContext(email, db_path=db, search_mode="bm25", ticket_backend="local",
                                                                      ticket_category=d))
            return o, models

        print("\n--- orquestador: caminos ---")
        o, ms = desk([route_json(["HR"])], {"HR": [[("search_hr", {"query": "casamiento"})], "Son 10 días."]})
        r = o.run("¿cuántos días por casamiento?", ANA)
        check(r.route == ["HR"] and r.answer == "Son 10 días." and r.stop_reason == "respuesta",
              "un dominio: responde el especialista de HR")
        check(r.synthesis is None and r.steps == 3, "sin síntesis; pasos = 1 router + 2 especialista")
        check(r.path == ["router", "specialist", "synthesize"], f"recorrido: {' → '.join(r.path)}")
        check("parte de HR" in ms["HR"].calls[0]["items"][0]["content"], "el especialista recibe SU tarea")
        check(ms["HR"].calls[0]["instructions"].startswith("Sos el especialista de HR"), "con su prompt de dominio")

        o, ms = desk([route_json([])], {})
        r = o.run("¿me recomendás un restaurante?", ANA)
        check(r.answer == OUT_OF_SCOPE and r.stop_reason == "fuera_de_alcance" and r.agents == [] and r.steps == 1,
              "fuera de alcance: mensaje fijo, sin especialistas, 1 paso (el router)")

        o, ms = desk([route_json(["IT", "Finance"]), "Respuesta unida [it] [fin]."],
                     {"IT": [[("search_it", {"query": "robo notebook"})], "Avisá en #it-ops."],
                      "Finance": [[("search_finance", {"query": "reintegro viaje"})], "Rendilo antes del 25."]})
        r = o.run("me robaron la notebook en un viaje", ANA)
        check([a["domain"] for a in r.agents] == ["IT", "Finance"], "cruza dominios: IT y Finance, en el orden del router")
        check("specialist×2" in r.path, f"los dos especialistas en el mismo paso (paralelo): {' → '.join(r.path)}")
        check(r.synthesis["llm"] and r.answer == "Respuesta unida [it] [fin].", "síntesis con una llamada al LLM")
        check(r.steps == 6 and r.tools_used == ["search_it", "search_finance"], "pasos 1+2+2+1 = 6; tools de ambos")
        check(abs(r.cost_usd - 6 * (1000 * 0.75 + 100 * 4.5) / 1e6) < 1e-9, "costo = router + especialistas + síntesis")

        o, ms = desk([route_json([], action="ticket_status")],
                     {"IT": [[("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})], "Está OPEN."]})
        r = o.run("¿cómo va mi ticket TICK-A1B2C3?", ANA)
        check(r.route == ["IT"] and r.tools_used == ["get_ticket_status"] and "→ IT" in " ".join(r.router["notes"]),
              "estado sin dominio → lo atiende IT (corrección anotada)")

        print("\n--- permisos mínimos (en el código) ---")
        check([s["name"] for s in specialist_specs("HR")] == ["search_hr", "create_ticket", "get_ticket_status",
                                                              "list_my_tickets"], "HR ve solo search_hr + tickets")
        check("category" not in specialist_specs("HR")[1]["parameters"]["properties"],
              "su create_ticket no tiene el parámetro category")
        o, ms = desk([route_json(["HR"], "create_ticket", ticket_domain="HR")],
                     {"HR": [[("search_finance", {"query": "sueldo"}),
                              ("create_ticket", {"category": "Finance", "description": "Quiero que me aumenten el sueldo."})],
                             "Listo."]})
        r = o.run("x", ANA)
        traj = r.agents[0]["trajectory"][0]["tool_calls"]
        check(traj[0]["error_code"] == "UNKNOWN_TOOL", "el especialista de HR no puede ejecutar search_finance")
        created = json.loads(traj[1]["output"])
        with closing(sqlite3.connect(db)) as conn:
            cat = conn.execute("SELECT category FROM tickets WHERE ticket_id = ?", (created["ticket_id"],)).fetchone()[0]
        check(cat == "HR", "aunque el modelo pida category=Finance, el ticket queda como HR")

        def tickets_in_db() -> int:
            with closing(sqlite3.connect(db)) as conn:
                return conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]

        create = [("create_ticket", {"description": "Se me rompió la pantalla de la notebook."})]
        before = tickets_in_db()
        o, ms = desk([route_json(["HR", "IT"], "create_ticket", ticket_domain="IT"), "Listo."],
                     {"IT": [create, "Creado."], "HR": [create, "No puedo."]})
        r = o.run("creame un ticket y decime los días por enfermedad", ANA)
        hr = next(a for a in r.agents if a["domain"] == "HR")
        check(tickets_in_db() == before + 1 and hr["trajectory"][0]["tool_calls"][0]["error_code"] == "UNKNOWN_TOOL",
              "consulta cruzada: aunque los dos pidan crear, solo puede el designado → UN ticket (caso CR6)")
        o, ms = desk([route_json(["IT"])], {"IT": [create, "Escribí a #it-help."]})
        o.run("se me rompió la pantalla, ¿a quién aviso?", ANA)
        check(tickets_in_db() == before + 1, "si el router no detectó un pedido de ticket, nadie puede crearlo")

        print("\n--- presupuesto y errores ---")
        loop = [[("search_hr", {"query": f"intento {i}"})] for i in range(20)]
        o, ms = desk([route_json(["HR"])], {"HR": loop}, max_cost=0.004)
        r = o.run("x", ANA)
        check(r.stop_reason == "presupuesto" and r.agents[0]["budget_usd"] < 0.004,
              f"el especialista corta por SU parte del presupuesto (USD {r.agents[0]['budget_usd']:.4f})")
        o, ms = desk([route_json(["IT", "Finance"])],
                     {"IT": [[("search_it", {"query": "a"})], "ok IT"], "Finance": [[("search_finance", {"query": "b"})], "ok F"]},
                     max_cost=0.004)
        r = o.run("x", ANA)
        check(r.stop_reason == "presupuesto" and r.synthesis["llm"] is False and "IT: ok IT" in r.answer,
              "sin presupuesto para sintetizar → une las respuestas sin LLM")
        o, ms = desk(["mal", "mal"], {})
        r = o.run("x", ANA)
        check(r.stop_reason == "error_duro" and r.answer == ESCALATION and r.agents == [] and r.steps == 2,
              "router inutilizable → derivación (no cae a un agente con todos los permisos)")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
