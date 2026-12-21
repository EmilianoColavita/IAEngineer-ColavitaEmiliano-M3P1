"""Verificaciones del agente en LangGraph (agents/graph_agent.py), sin API ni costo.

1. Misma trayectoria: cada guion de check_agent corre con el agente a mano y con el grafo, y se
   comparan stop_reason, pasos, tools, ruta, tipo de cada tool call, costo y respuesta.
2. Checkpoints: recorrido de nodos, estado persistido en SQLite (lo lee otra instancia) y retomar
   una ejecución que se cayó a mitad de camino SIN repetir la llamada al LLM ya hecha.

Uso, desde la raíz del repo:
    python -m scripts.check_graph
"""
import sys
import tempfile
from pathlib import Path

from agents.graph_agent import GraphAgent
from agents.handwritten_agent import HandwrittenAgent, StopRules
from scripts.check_agent import FakeClock, ScriptedModel
from scripts.seed_tickets import ANA, seed
from src.checkpoints import open_checkpointer
from src.llm import ProviderError, RetryableError
from src.tools import ToolContext

_fallas = 0
_savers = []


def checkpointer(path: Path):
    """Abre un SqliteSaver y lo anota para cerrarlo al final (Windows no borra archivos abiertos)."""
    saver = open_checkpointer(path)
    _savers.append(saver)
    return saver


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


class Crash(BaseException):
    """Simula que el proceso muere (no es un Exception: el triage no lo atrapa)."""


def signature(r) -> tuple:
    return (r.stop_reason, len(r.steps), tuple(r.tools_used), tuple(r.route),
            tuple(tuple(t.kind for t in s.tool_calls) for s in r.steps),
            tuple(s.closing for s in r.steps), round(r.cost_usd, 9), r.answer)


def main() -> int:
    loop = [[("search_it", {"query": f"intento {i}"})] for i in range(20)]
    scenarios = {
        "responde directo": dict(script=["Solo ayudo con HR, IT o Finance."]),
        "estado de ticket": dict(script=[[("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})], "Está OPEN."]),
        "2 tools en paralelo": dict(script=[[("search_hr", {"query": "vacaciones"}),
                                             ("search_finance", {"query": "gastos"})], "ok"]),
        "max_pasos": dict(script=loop),
        "llamada_repetida": dict(script=[[("search_it", {"query": "vpn"})], [("search_it", {"query": "vpn"})]]),
        "presupuesto": dict(script=loop, model_kw={"tokens_in": 12_000}),
        "tiempo": dict(script=loop, model_kw={"seconds": 25}),
        "max_steps=2": dict(script=loop, rules=StopRules(max_steps=2)),
        "429 y sigue": dict(script=[RetryableError("429"), "ok"]),
        "LLM caído": dict(script=[ProviderError("key inválida")]),
        "id inválido y se corrige": dict(script=[[("get_ticket_status", {"ticket_id": "123"})],
                                                 [("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})], "ok"]),
        "ticket ajeno": dict(script=[[("get_ticket_status", {"ticket_id": "TICK-B4D5E6"})], "No lo encontré."]),
        "JSON roto": dict(script=[[("search_hr", '{"query": "vac')], "ok"]),
        "tool inventada": dict(script=[[("borrar_todo", {})], "ok"]),
    }

    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "tickets.db"
        seed(db)

        def ctx() -> ToolContext:
            return ToolContext(ANA, db_path=db, search_mode="bm25", ticket_backend="local")

        print("--- misma trayectoria: loop a mano vs grafo ---")
        for name, sc in scenarios.items():
            results = []
            for kind in ("mano", "grafo"):
                clock = FakeClock()
                model = ScriptedModel(sc["script"], clock=clock, **sc.get("model_kw", {}))
                rules = sc.get("rules") or StopRules()
                if kind == "mano":
                    agent = HandwrittenAgent(model=model, rules=rules, clock=clock)
                else:
                    agent = GraphAgent(model=model, rules=rules, clock=clock,
                                       checkpointer=checkpointer(Path(tmp) / "cp_equiv.db"))
                results.append(agent.run("consulta", ANA, ctx=ctx()))
            a, b = results
            check(signature(a) == signature(b), f"{name}: {b.stop_reason}, {len(b.steps)} pasos, iguales")

        print("\n--- checkpoints ---")
        cp_path = Path(tmp) / "checkpoints.db"
        model = ScriptedModel([[("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})], "Está OPEN."])
        agent = GraphAgent(model=model, checkpointer=checkpointer(cp_path), clock=FakeClock())
        r = agent.run("¿cómo va mi ticket?", ANA, ctx=ctx(), thread_id="t-estado")
        path = agent.path("t-estado")
        check(path == ["guard", "agent", "tools", "guard", "agent"], f"recorrido: {' → '.join(path)}")
        other = GraphAgent(model=ScriptedModel([]), checkpointer=checkpointer(cp_path), clock=FakeClock())
        saved = other.graph.get_state(GraphAgent.config("t-estado")).values
        check(saved["stop_reason"] == "respuesta" and saved["answer"] == "Está OPEN.",
              "otra instancia (otro 'proceso') lee el estado final desde SQLite")
        check(len(saved["steps"]) == 2 and saved["steps"][0]["tool_calls"][0]["name"] == "get_ticket_status",
              "la trayectoria completa queda persistida")

        print("\n--- retomar después de una caída ---")

        class CrashOnce(ToolContext):
            crashed = False

            def retriever(self, domain):
                if not CrashOnce.crashed:
                    CrashOnce.crashed = True
                    raise Crash("se cortó la luz")
                return super().retriever(domain)

        model = ScriptedModel([[("search_hr", {"query": "vacaciones"})], "Son 14 días."])
        agent = GraphAgent(model=model, checkpointer=checkpointer(cp_path), clock=FakeClock())
        try:
            agent.run("¿cuántos días de vacaciones?", ANA, ctx=CrashOnce(ANA, db_path=db, search_mode="bm25", ticket_backend="local"),
                      thread_id="t-caida")
            crashed = False
        except Crash:
            crashed = True
        check(crashed and len(model.calls) == 1, "el proceso 'muere' en el nodo tools, después de 1 llamada al LLM")
        snap = agent.graph.get_state(GraphAgent.config("t-caida"))
        check(snap.next == ("tools",), "el checkpoint quedó justo antes de tools (lo pendiente está guardado)")
        r = agent.resume("t-caida")
        check(r.stop_reason == "respuesta" and r.answer == "Son 14 días.", "resume() termina la consulta")
        check(len(model.calls) == 2, "en total 2 llamadas al LLM: la primera NO se repitió (no se pagó dos veces)")
        check(r.tools_used == ["search_hr"], "la tool se ejecutó una sola vez")

        print("\n--- diagrama ---")
        mermaid = agent.mermaid()
        check(all(n in mermaid for n in ("guard", "agent", "tools", "closing")), "el grafo se dibuja (Mermaid)")

        for saver in _savers:
            saver.conn.close()

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
