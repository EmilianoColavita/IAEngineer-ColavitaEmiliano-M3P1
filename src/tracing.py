"""Trazabilidad: cada consulta es una traza navegable de punta a punta (Langfuse, SDK 5).

    nubbix-desk (agent)                       ← la consulta: ruta, respuesta, pasos, costo, stop_reason
    ├─ router (chain) ─ llm (generation)      ← tokens y costo de cada llamada
    ├─ specialist_IT (agent)
    │  ├─ guard · agent ─ llm · approval · tools ─ search_it (retriever) ─ embedding
    │  └─ ...
    └─ synthesize (chain) ─ llm

Una sola instrumentación, dos destinos:
- SIEMPRE un archivo local por traza (data/traces/<trace_id>.jsonl): se puede auditar sin cuenta;
- además Langfuse, si LANGFUSE_PUBLIC_KEY y LANGFUSE_SECRET_KEY están en el entorno.
NUBBIX_TRACING=off la apaga (la usan los checks). Una falla al trazar no puede romper una consulta: el
envío a Langfuse es en segundo plano y el archivo local ignora errores de escritura.

El trace_id se deriva del thread_id: una consulta que se pausa para confirmar y se retoma más tarde,
incluso desde otro proceso, queda en la MISMA traza.

Privacidad: la traza guarda la consulta y lo que devolvieron las tools. Acá los datos son ficticios; con
empleados reales habría que enmascararlos (parámetro `mask` del SDK). El usuario va seudonimizado.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

TRACES_DIR = Path(__file__).resolve().parent.parent / "data" / "traces"
_client = None
_lock = threading.Lock()


def enabled() -> bool:
    return os.getenv("NUBBIX_TRACING", "on").lower() not in ("off", "0", "false")


def cloud_enabled() -> bool:
    return enabled() and bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def _exporters():
    from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

    class LocalExporter(SpanExporter):
        """Una línea JSON por observación terminada, en el archivo de su traza."""

        def __init__(self):
            self._write = threading.Lock()

        def export(self, spans):
            try:
                TRACES_DIR.mkdir(parents=True, exist_ok=True)
                with self._write:
                    for s in spans:
                        trace_id = format(s.context.trace_id, "032x")
                        row = {"trace_id": trace_id, "id": format(s.context.span_id, "016x"),
                               "parent_id": format(s.parent.span_id, "016x") if s.parent else None,
                               "name": s.name, "start": s.start_time, "end": s.end_time,
                               "attributes": {k: list(v) if isinstance(v, tuple) else v
                                              for k, v in (s.attributes or {}).items()}}
                        with open(TRACES_DIR / f"{trace_id}.jsonl", "a", encoding="utf-8") as f:
                            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            except OSError:
                return SpanExportResult.FAILURE
            return SpanExportResult.SUCCESS

    class NullExporter(SpanExporter):
        """Reemplaza el envío a Langfuse cuando no hay claves."""

        def export(self, spans):
            return SpanExportResult.SUCCESS

    return LocalExporter, NullExporter


def client():
    """El cliente de Langfuse (uno por proceso), con el exportador local agregado."""
    global _client
    with _lock:
        if _client is None:
            from langfuse import Langfuse
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import SimpleSpanProcessor

            local, null = _exporters()
            provider = TracerProvider()
            provider.add_span_processor(SimpleSpanProcessor(local()))
            if cloud_enabled():
                _client = Langfuse(tracer_provider=provider)
            else:
                _client = Langfuse(public_key="pk-lf-local", secret_key="sk-lf-local", tracer_provider=provider,
                                   span_exporter=null())
        return _client


class _Null:
    """Observación nula: con la trazabilidad apagada, todo sigue igual y no se registra nada."""

    def update(self, **_: Any) -> None:
        pass


@contextmanager
def trace(name: str, *, thread_id: str, employee_email: str, query: str | None = None,
          tags: list[str] | None = None) -> Iterator[Any]:
    """La raíz de una consulta. Lo que se observe adentro queda anidado, también en los hilos del grafo."""
    if not enabled():
        yield _Null()
        return
    from langfuse import propagate_attributes

    user = "emp-" + hashlib.sha256(employee_email.lower().encode()).hexdigest()[:10]
    with client().start_as_current_observation(name=name, as_type="agent", input=query,
                                               trace_context={"trace_id": trace_id_for(thread_id)}) as obs:
        with propagate_attributes(user_id=user, session_id=thread_id, trace_name=name, tags=tags or []):
            yield obs


@contextmanager
def observe(name: str, as_type: str = "span", **fields: Any) -> Iterator[Any]:
    """Una observación hija de la actual. Fuera de una traza no registra nada."""
    if not enabled() or _current_trace() is None:
        yield _Null()
        return
    from langgraph.errors import GraphInterrupt

    with client().start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        try:
            yield obs
        except GraphInterrupt:   # pausa para confirmar: no es un error
            obs.update(level="WARNING", status_message="pausa: esperando la confirmación del empleado")
            raise
        except BaseException as e:
            obs.update(level="ERROR", status_message=f"{type(e).__name__}: {e}")
            raise


def _current_trace() -> str | None:
    from opentelemetry import trace as otel

    ctx = otel.get_current_span().get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


def trace_id_for(thread_id: str) -> str | None:
    if not enabled():
        return None
    from langfuse import Langfuse

    return Langfuse.create_trace_id(seed=thread_id)


def record_llm(obs, step) -> None:
    """Lo que se registra de una llamada al LLM. Las tool calls explican POR QUÉ el agente siguió."""
    obs.update(model=step.model, output={"text": step.text, "tool_calls": [
        {"name": c.name, "arguments": c.arguments if c.arguments is not None else c.raw_arguments}
        for c in step.tool_calls]},
        usage_details={"input": step.input_tokens - step.cached_input_tokens,
                       "input_cached_tokens": step.cached_input_tokens, "output": step.output_tokens},
        cost_details={"total": step.cost_usd})


def record_tool(obs, outcome) -> None:
    """`outcome`: ToolOutcome del triage. El nivel permite filtrar las trazas con problemas."""
    obs.update(output=outcome.result.content if outcome.result else None,
               metadata={"triage": outcome.kind, "attempts": outcome.attempts})
    if outcome.kind == "duro":
        obs.update(level="ERROR", status_message=outcome.error)
    elif outcome.kind != "ok" or outcome.attempts > 1:
        obs.update(level="WARNING", status_message=(outcome.result.error_code if outcome.result else None)
                   or f"{outcome.attempts} intentos")


def score(trace_id: str | None, name: str, value: bool | float, comment: str | None = None) -> None:
    """Un puntaje de los evals sobre una traza (solo Langfuse; localmente ya está en evals/results)."""
    if trace_id and cloud_enabled():
        client().create_score(trace_id=trace_id, name=name, value=float(value), comment=comment,
                              data_type="BOOLEAN" if isinstance(value, bool) else "NUMERIC")


def flush() -> None:
    if _client is not None:
        _client.flush()


def trace_url(trace_id: str | None) -> str | None:
    if not (trace_id and cloud_enabled()):
        return None
    try:
        return client().get_trace_url(trace_id=trace_id)
    except Exception:  # noqa: BLE001 — la URL es informativa
        return None


# --- lectura de la traza local (python -m src.tracing <trace_id>) ------------------------------------

def read_local(trace_id: str) -> list[dict]:
    path = TRACES_DIR / f"{trace_id}.jsonl"
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _attr(row: dict, key: str) -> Any:
    return row["attributes"].get(f"langfuse.observation.{key}")


def cost_of(row: dict) -> float:
    raw = _attr(row, "cost_details")
    return json.loads(raw).get("total", 0.0) if raw else 0.0


def render(rows: list[dict]) -> str:
    """La traza como árbol de texto: lo que muestra la UI de Langfuse."""
    ids, lines = {r["id"] for r in rows}, []

    def walk(parent: str | None, depth: int) -> None:
        level = [r for r in rows if (r["parent_id"] if r["parent_id"] in ids else None) == parent]
        for r in sorted(level, key=lambda r: r["start"]):
            cost, status = cost_of(r), _attr(r, "status_message")
            lines.append(f"{'   ' * depth}{'└─ ' if depth else ''}{r['name']} ({_attr(r, 'type') or 'span'}) · "
                         f"{(r['end'] - r['start']) / 1e9:.2f}s" + (f" · USD {cost:.5f}" if cost else "")
                         + (f" · {status}" if status else ""))
            walk(r["id"], depth + 1)

    walk(None, 0)
    lines.append(f"Costo total: USD {sum(cost_of(r) for r in rows):.5f}")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys

    from src.console import use_utf8_output

    use_utf8_output()
    if len(sys.argv) != 2 or not (TRACES_DIR / f"{Path(sys.argv[1]).name}.jsonl").exists():
        print("Uso: python -m src.tracing TRACE_ID   (trazas locales en data/traces/)", file=sys.stderr)
        raise SystemExit(2)
    print(render(read_local(Path(sys.argv[1]).name)))
