"""Verificaciones del human-in-the-loop (confirmar antes de crear un ticket), sin API ni costo.

Uso, desde la raíz del repo:
    python -m scripts.check_hitl
"""
import sys
import tempfile
from pathlib import Path

from agents.orchestrator import Orchestrator
from scripts.check_agent import FakeClock, ScriptedModel
from scripts.check_orchestrator import route_json
from scripts.seed_tickets import ANA, seed
from src import tickets
from src.checkpoints import open_checkpointer
from src.tools import ToolContext

_fallas = 0
CREATE = [("create_ticket", {"description": "No puedo configurar el mail corporativo."})]


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


def main() -> int:
    savers = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        cp = Path(tmp) / "cp.db"

        def desk(name, router, specialists, clock=None):
            db = Path(tmp) / f"{name}.db"
            if not db.exists():
                seed(db)
            savers.append(open_checkpointer(cp))
            models = {d: ScriptedModel(s) for d, s in specialists.items()}
            return Orchestrator(
                model=ScriptedModel(router), specialist_models=models, checkpointer=savers[-1],
                clock=clock or FakeClock(),
                ctx_factory=lambda e, d: ToolContext(e, db_path=db, search_mode="bm25", ticket_backend="local",
                                                     ticket_category=d)), models, db

        def count(db):
            return len(tickets.list_tickets(ANA, path=db))

        print("--- aprobación, desde otro proceso ---")
        clock = FakeClock()
        o, ms, db = desk("ok", [route_json(["IT"], "create_ticket")], {"IT": [CREATE]}, clock)
        r = o.run("creame un ticket", ANA, thread_id="ok")
        check(r.stop_reason == "esperando_confirmacion" and r.pending == [
            {"category": "IT", "description": "No puedo configurar el mail corporativo."}], "se pausa y muestra qué va a crear")
        check(count(db) == 3, "mientras espera, NO se creó nada")
        clock.t = 3600
        o2, ms2, _ = desk("ok", [], {"IT": ["Ticket creado."]}, clock)
        r = o2.resume("ok", True)
        check(r.stop_reason == "respuesta" and count(db) == 4, "otra instancia retoma con 'sí' → se crea el ticket")
        check(len(ms["IT"].calls) == 1 and len(ms2["IT"].calls) == 1 and ms2["IT"].calls[0]["tools"]
              and len(o2.model.calls) == 0, "no se repite ninguna llamada al LLM (ni router ni especialista)")
        check(r.latency_s == 0, "la hora que tardó la persona no cuenta como latencia ni dispara el timeout")
        try:
            o2.resume("ok", True)
            again = False
        except ValueError:
            again = True
        check(again and count(db) == 4, "confirmar dos veces no crea otro ticket")

        print("\n--- rechazo ---")
        o, ms, db = desk("no", [route_json(["IT"], "create_ticket")], {"IT": [CREATE, CREATE, "No creé el ticket."]})
        asked = []
        r = o.run_with("creame un ticket", ANA, lambda p: asked.append(p) or False, "no")
        check(count(db) == 3 and r.answer == "No creé el ticket." and r.stop_reason == "respuesta", "con 'no' no se crea y se le informa")
        check(len(asked) == 1, "si el modelo insiste, no se le vuelve a preguntar: queda rechazado")
        kinds = [t["kind"] for s in r.agents[0]["trajectory"] for t in s["tool_calls"]]
        check(kinds == ["rechazada", "rechazada"] and r.tools_used == [], "la trayectoria registra el rechazo")
        o, ms, db = desk("raro", [route_json(["IT"], "create_ticket")], {"IT": [CREATE, "No creé el ticket."]})
        o.run("creame un ticket", ANA, thread_id="raro")
        o.resume("raro", "claro")
        check(count(db) == 3, "una decisión que no es exactamente True cuenta como rechazo")

        print("\n--- casos borde ---")
        o, ms, db = desk("inv", [route_json(["IT"], "create_ticket")], {"IT": [[("create_ticket", {"description": "mail"})], "Dame más detalle."]})
        r = o.run("creame un ticket", ANA)
        check(not r.pending and r.agents[0]["trajectory"][0]["tool_calls"][0]["error_code"] == "INVALID_INPUT",
              "descripción inválida: vuelve al modelo sin molestar a la persona")
        o, ms, db = desk("st", [route_json(["IT"], "ticket_status")], {"IT": [[("list_my_tickets", {})], "Tenés 3."]})
        check(not o.run("mis tickets", ANA).pending, "consultar tickets no pide confirmación")
        o, ms, db = desk("dos", [route_json(["IT", "Finance"], "create_ticket"), "Todo listo."],
                         {"IT": [CREATE, "IT listo."],
                          "Finance": [[("search_finance", {"query": "reintegro"})], "Finance listo."]})
        r = o.run("creame un ticket y decime del reintegro", ANA, thread_id="dos")
        check(len(r.pending) == 1, "consulta cruzada: pausa si uno de los dos especialistas quiere crear un ticket")
        r = o.resume("dos", True)
        check(r.answer == "Todo listo." and count(db) == 4 and len(ms["Finance"].calls) == 2,
              "al confirmar termina, sin volver a correr el especialista que ya había terminado")

        for s in savers:
            s.conn.close()
    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
