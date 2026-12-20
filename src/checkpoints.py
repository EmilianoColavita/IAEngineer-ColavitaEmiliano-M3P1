"""Checkpointer de LangGraph sobre SQLite: guarda el estado del grafo después de cada nodo.

Cada ejecución tiene un `thread_id`. Con él se puede:
- ver por dónde pasó (`graph.get_state_history(config)`),
- retomar después de una caída (`graph.invoke(None, config)` sigue desde el último nodo completo),
- y, en la fase 6, pausar con `interrupt()` y continuar cuando el empleado confirma.

En archivo (no en memoria) para que sobreviva al proceso. `data/checkpoints.db` no se versiona.
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

CHECKPOINTS_PATH = Path(__file__).resolve().parent.parent / "data" / "checkpoints.db"


def open_checkpointer(path: Path = CHECKPOINTS_PATH) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    # check_same_thread=False: LangGraph puede usar la conexión desde otro hilo del mismo proceso.
    return SqliteSaver(sqlite3.connect(path, check_same_thread=False))
