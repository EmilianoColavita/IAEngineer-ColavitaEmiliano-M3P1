"""Genera las trazas de demostración con la API real y las exporta a docs/trazas/.

    python -m scripts.demo_traces

Una consulta por dominio, una de tickets (server MCP), una que cruza dominios, una fuera de alcance, una
aprobación, un rechazo y un corte por presupuesto. Usa una base temporal: no toca data/tickets.db.
Si hay claves de Langfuse en .env, las mismas trazas quedan también en Langfuse y se imprime su URL.
"""
from __future__ import annotations

import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

from dotenv import load_dotenv

from agents.orchestrator import Orchestrator
from scripts.seed_tickets import seed
from src import mcp_client, tracing
from src.checkpoints import open_checkpointer
from src.console import use_utf8_output
from src.llm import OpenAIChatModel
from src.tools import ToolContext

OUT = Path(__file__).resolve().parent.parent / "docs" / "trazas"
ANA = "ana.gomez@nubbix.com"
TICKET = "Necesito que me creen un ticket porque no puedo configurar el mail corporativo."
ROBO = "Me robaron la notebook en un viaje de trabajo: ¿qué hago con el equipo y puedo pedir reintegro de los gastos?"
DEMOS = [  # (nombre, consulta, decisión de la persona, presupuesto)
    ("01_hr", "¿Cuántos días de vacaciones me corresponden con 3 años de antigüedad?", None, 0.03),
    ("02_it", "¿Cada cuánto tengo que cambiar la contraseña?", None, 0.03),
    ("03_finance", "¿Hasta qué día del mes puedo cargar una rendición de gastos?", None, 0.03),
    ("04_estado_mcp", "¿En qué estado está mi ticket TICK-A1B2C3?", None, 0.03),
    ("05_cruza_dominios", ROBO, None, 0.03),
    ("06_fuera_de_alcance", "¿Me recomendás un restaurante cerca de la oficina?", None, 0.03),
    ("07_ticket_aprobado", TICKET, True, 0.03),
    ("08_ticket_rechazado", TICKET, False, 0.03),
    ("09_corte_por_presupuesto", ROBO, None, 0.003),
]


def run_demo(demo: tuple, tmp: Path, model) -> tuple:
    name, query, decision, budget = demo
    db = tmp / f"{name}.db"
    seed(db)

    def desk(saver) -> Orchestrator:
        return Orchestrator(model=model, checkpointer=saver, max_cost_usd=budget,
                            ctx_factory=lambda e, d: ToolContext(e, db_path=db, ticket_category=d))

    pause = None
    saver = open_checkpointer(tmp / f"{name}_ckpt.db")
    with closing(saver.conn):
        result = desk(saver).run(query, ANA)
    if result.pending:
        pause = result.answer
        again = open_checkpointer(tmp / f"{name}_ckpt.db")   # otra conexión y otra instancia: como otro proceso
        with closing(again.conn):
            result = desk(again).resume(result.thread_id, decision is True)
    mcp_client.close_for(ANA, db)
    return name, result, pause


def main() -> int:
    use_utf8_output()
    load_dotenv(".env")
    model = OpenAIChatModel()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ThreadPoolExecutor(4) as pool:
        done = list(pool.map(lambda d: run_demo(d, Path(tmp), model), DEMOS))
    mcp_client.close_all()
    tracing.flush()

    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# Trazas de demostración", "",
             "Generadas con `python -m scripts.demo_traces` (API real, base de tickets temporal). Cada `.jsonl` es el",
             "export completo de la traza, una observación por línea: entradas, salidas, tokens, costo y tiempos.", ""]
    for name, r, pause in done:
        shutil.copyfile(tracing.TRACES_DIR / f"{r.trace_id}.jsonl", OUT / f"{name}.jsonl")
        lines += [f"## {name}", "", f"**Consulta:** {r.query}", ""]
        if pause:
            lines += ["**Pausa:** " + pause.replace("\n", " "), "",
                      f"**Decisión de la persona:** {'aprobar' if 'aprobado' in name else 'rechazar'}", ""]
        lines += [f"**Respuesta:** {r.answer}", "",
                  f"ruta `{'+'.join(r.route) or '-'}` · tools `{', '.join(r.tools_used) or '-'}` · {r.steps} pasos · "
                  f"`{r.stop_reason}` · USD {r.cost_usd:.5f} · {r.latency_s:.1f} s · [export]({name}.jsonl)", ""]
        if url := tracing.trace_url(r.trace_id):
            lines += [f"Langfuse: {url}", ""]
        lines += ["```text", tracing.render(tracing.read_local(r.trace_id)), "```", ""]
        print(f"{name:26} {r.stop_reason:18} {r.steps} pasos  USD {r.cost_usd:.5f}  "
              f"{tracing.trace_url(r.trace_id) or r.trace_id}")
    (OUT / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(f"\nExportadas en {OUT.relative_to(Path.cwd())}")
    if not tracing.cloud_enabled():
        print("Sin claves de Langfuse: quedaron solo en archivos. Con LANGFUSE_* en .env, volver a correr las sube.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
