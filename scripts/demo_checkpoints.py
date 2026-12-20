"""Demo con la API: una consulta real por el grafo, su recorrido leído del checkpointer y el diagrama.

Guarda el diagrama Mermaid en docs/grafo_agente.md (lo usa el README).

Uso, desde la raíz del repo:
    python -m scripts.demo_checkpoints
    python -m scripts.demo_checkpoints "¿Cómo va mi ticket TICK-A1B2C3?"
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

from agents.graph_agent import GraphAgent
from src.checkpoints import CHECKPOINTS_PATH

DIAGRAM = Path(__file__).resolve().parent.parent / "docs" / "grafo_agente.md"


def main() -> int:
    load_dotenv(".env")
    query = sys.argv[1] if len(sys.argv) > 1 else "¿Cuántos días de licencia tengo por casamiento?"
    agent = GraphAgent()
    r = agent.run(query)
    print(f"Consulta: {query}")
    print(f"thread_id: {r.thread_id}  (checkpoints en {CHECKPOINTS_PATH})")
    print(f"Recorrido: {' → '.join(agent.path(r.thread_id))}")
    history = list(agent.graph.get_state_history(GraphAgent.config(r.thread_id)))
    print(f"Checkpoints guardados: {len(history)} (uno por nodo ejecutado + el inicial)")
    print(f"Resultado: stop_reason={r.stop_reason} · {len(r.steps)} pasos · tools={r.tools_used} · "
          f"USD {r.cost_usd:.5f}")
    print(f"Respuesta: {r.answer}")
    DIAGRAM.write_text("# Grafo del agente (fase 3)\n\nGenerado con `python -m scripts.demo_checkpoints`.\n\n"
                       f"```mermaid\n{agent.mermaid()}```\n", encoding="utf-8")
    print(f"Diagrama: {DIAGRAM}")
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
