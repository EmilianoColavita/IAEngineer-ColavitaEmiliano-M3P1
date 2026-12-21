"""Verificaciones de la trazabilidad (src/tracing.py), sin API ni costo ni cuenta de Langfuse.

Uso, desde la raíz del repo:
    python -m scripts.check_tracing
"""
import json
import os
import sys
import tempfile
from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver

from agents.orchestrator import Orchestrator
from scripts.check_agent import ScriptedModel
from scripts.check_orchestrator import route_json
from scripts.seed_tickets import ANA, seed
from src import tracing
from src.tools import ToolContext

_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


def main() -> int:
    os.environ["NUBBIX_TRACING"] = "on"
    for k in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):   # nunca mandar guiones a la nube
        os.environ.pop(k, None)
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tracing.TRACES_DIR = Path(tmp) / "traces"
        db = Path(tmp) / "tickets.db"
        seed(db)

        def desk(router, specialists):
            return Orchestrator(model=ScriptedModel(router), checkpointer=InMemorySaver(),
                                specialist_models={d: ScriptedModel(s) for d, s in specialists.items()},
                                ctx_factory=lambda e, d: ToolContext(e, db_path=db, search_mode="bm25",
                                                                     ticket_backend="local", ticket_category=d))

        r = desk([route_json(["IT", "Finance"]), "Unida."],
                 {"IT": [[("search_it", {"query": "robo"})], "IT ok"],
                  "Finance": [[("get_ticket_status", {"ticket_id": "TICK-B4D5E6"})], "No lo encontré"]}).run("consulta", ANA)
        rows = tracing.read_local(r.trace_id)
        by_id = {x["id"]: x for x in rows}

        def ancestors(x):
            out = []
            while x["parent_id"] in by_id:
                x = by_id[x["parent_id"]]
                out.append(x["name"])
            return out

        print("--- una consulta que cruza dominios ---")
        roots = [x for x in rows if x["parent_id"] not in by_id]
        check(len(roots) == 1 and roots[0]["name"] == "nubbix-desk", f"una sola raíz, {len(rows)} observaciones")
        names = {x["name"] for x in rows}
        check({"router", "specialist_IT", "specialist_Finance", "synthesize", "guard", "agent", "tools", "llm",
               "search_it", "get_ticket_status"} <= names, "están router, especialistas, nodos, LLM, tools y síntesis")
        tool = next(x for x in rows if x["name"] == "search_it")
        check(ancestors(tool) == ["tools", "specialist_IT", "nubbix-desk"],
              "la tool cuelga de SU especialista, aunque corran en paralelo")
        check(sum(x["name"] == "llm" for x in rows) == r.steps, f"una generación por paso ({r.steps})")
        check(abs(sum(map(tracing.cost_of, rows)) - r.cost_usd) < 1e-9, "la suma de costos de la traza = cost_usd de la salida")
        failed = next(x for x in rows if x["name"] == "get_ticket_status")
        check(failed["attributes"].get("langfuse.observation.level") == "WARNING", "un NOT_FOUND queda marcado como WARNING")
        check(ANA not in json.dumps(roots), "el usuario de la traza va seudonimizado")

        print("\n--- pausa y reanudación ---")
        o = desk([route_json(["IT"], "create_ticket")],
                 {"IT": [[("create_ticket", {"description": "No anda el mail corporativo."})], "Creado."]})
        a = o.run("creame un ticket", ANA)
        b = o.resume(a.thread_id, True)
        rows = tracing.read_local(a.trace_id)
        check(a.trace_id == b.trace_id and sum(x["name"] == "nubbix-desk" for x in rows) == 2, "las dos partes quedan en la misma traza")
        check(any("esperando" in str(x["attributes"].get("langfuse.observation.status_message")) for x in rows
                  if x["name"] == "approval"), "la pausa se ve como espera, no como error")
        check(abs(sum(map(tracing.cost_of, rows)) - b.cost_usd) < 1e-9, "sin costos contados dos veces")

        print("\n--- apagada ---")
        os.environ["NUBBIX_TRACING"] = "off"
        n = len(list(tracing.TRACES_DIR.glob("*")))
        r = desk([route_json([])], {}).run("hola", ANA)
        check(r.trace_id is None and len(list(tracing.TRACES_DIR.glob("*"))) == n, "NUBBIX_TRACING=off no registra nada")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
