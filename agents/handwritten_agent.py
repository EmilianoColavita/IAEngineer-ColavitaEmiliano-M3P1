"""Nubbix Desk · agente escrito a mano (sin framework): loop ReAct + stopping rules + triage de errores.

    items = [pregunta]
    repetir:
        ¿alguna stopping rule dice que paremos?  → salir del loop                 (StopRules.check)
        step = LLM(items, tools)                                                  ← razonar
        si no pidió tools                         → es la respuesta: "respuesta"
        por cada tool call:
            ¿ya hice esta misma llamada?          → no ejecutar: "llamada_repetida"
            ejecutar con triage                                                    ← actuar
              recuperable → el error vuelve al modelo como observación
              transitorio → reintento con backoff (acotado)
              duro        → "error_duro"
        agregar los resultados a items                                             ← observar
    si una regla cortó: UNA llamada más, sin tools, para responder con lo que se sabe (cierre)
    si fue error duro:  mensaje fijo de derivación (no se le pide nada más al modelo)

Las stopping rules las aplica el CÓDIGO, no el modelo: un prompt que dice "no repitas búsquedas" es
una sugerencia; `if pasos >= max_steps` se cumple siempre. Cada salida dice POR QUÉ terminó
(`stop_reason`), y eso es lo que después miden los evals de trayectoria.

Es un agente ÚNICO con todas las tools: el baseline contra el que se compara el grafo multi-agente.
`route` se deduce de lo que hizo (qué dominios buscó, de qué categoría era el ticket), para poder
comparar su "routing implícito" con el router explícito del orquestador.

Uso:
    python -m agents.handwritten_agent "¿Hasta qué día puedo cargar una rendición de gastos?"
    python -m agents.handwritten_agent "¿Cómo va mi ticket TICK-A1B2C3?" --email ana.gomez@nubbix.com -v
"""
from __future__ import annotations

import json
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Callable

from src import errors, tracing
from src.embeddings import embedding_model
from src.llm import (ChatModel, LLMStep, OpenAIChatModel, ProviderError, ToolCall, Usage, call_with_backoff,
                     function_output, user_message)
from src.pricing import embedding_cost
from src.prompts import load_prompt
from src.tools import SEARCH_TOOLS, ToolContext, ToolResult, execute_tool, specs

ALL_TOOLS = ("search_hr", "search_it", "search_finance", "create_ticket", "get_ticket_status", "list_my_tickets")
DEFAULT_EMAIL = "ana.gomez@nubbix.com"
MAX_OUTPUT_TOKENS = 800
CLOSING_MAX_OUTPUT_TOKENS = 400

NOT_RUN = ("repetida", "rechazada", "no_ejecutada")   # tool calls pedidas que no se ejecutaron
STOP_REASONS = ("respuesta", "max_pasos", "llamada_repetida", "presupuesto", "tiempo", "error_duro")
_MOTIVOS = {
    "max_pasos": "se alcanzó el máximo de pasos permitidos",
    "llamada_repetida": "se pidió una herramienta con los mismos argumentos que una llamada anterior",
    "presupuesto": "se alcanzó el presupuesto de costo de la consulta",
    "tiempo": "se superó el tiempo máximo de la consulta",
}
CLOSING = ("[Control del sistema] Se cortó la ejecución: {motivo}. No llames más herramientas. Respondé al "
           "empleado con lo que ya averiguaste (citando los fragmentos), aclarando qué quedó pendiente.")
ESCALATION = ("No pude completar tu consulta por un problema del sistema. La derivé a una persona de la mesa de "
              "ayuda, que va a seguir el caso con vos.")
REJECTED = json.dumps({"error": "REJECTED_BY_USER", "message": "El empleado NO confirmó la creación del ticket: no "
                       "se creó. No vuelvas a intentarlo; confirmale que no se creó nada."}, ensure_ascii=False)
NOT_EXECUTED = json.dumps({"error": "NOT_EXECUTED", "message": "No se ejecutó: el sistema cortó la ejecución."})


@dataclass
class StopRules:
    """Límites por consulta. Se chequean ANTES de cada llamada al LLM con tools."""
    max_steps: int = 6            # llamadas al LLM con tools (el cierre no cuenta)
    max_cost_usd: float = 0.02    # LLM + embeddings acumulados
    timeout_s: float = 60.0
    stop_on_repeat: bool = True   # misma tool + mismos argumentos → cortar

    def check(self, steps: int, cost_usd: float, elapsed_s: float) -> str | None:
        if elapsed_s >= self.timeout_s:
            return "tiempo"
        if cost_usd >= self.max_cost_usd:
            return "presupuesto"
        if steps >= self.max_steps:
            return "max_pasos"
        return None


# --- traza de la ejecución ----------------------------------------------------------------------

@dataclass
class ToolTrace:
    name: str
    arguments: dict | str
    kind: str                       # ok | recuperable | duro | repetida | rechazada | no_ejecutada
    error_code: str | None = None
    attempts: int = 0
    error: str | None = None
    output: str | None = None       # lo que vio el modelo (para debug y evals)


@dataclass
class StepTrace:
    number: int
    text: str
    tool_calls: list[ToolTrace]
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_s: float
    api_retries: int = 0
    closing: bool = False           # la llamada extra sin tools después de un corte


@dataclass
class AgentResult:
    query: str
    employee_email: str
    answer: str
    stop_reason: str
    steps: list[StepTrace]
    route: list[str]
    tools_used: list[str]
    llm_cost_usd: float
    embedding_cost_usd: float
    latency_s: float
    error: str | None = None
    trace_id: str | None = None     # lo completa Langfuse (fase 7)
    thread_id: str | None = None    # solo el grafo: la conversación en el checkpointer

    @property
    def cost_usd(self) -> float:
        return self.llm_cost_usd + self.embedding_cost_usd

    def to_output(self) -> dict:
        """El formato de salida del enunciado: ruta, respuesta, herramientas, pasos, corte y costo."""
        return {"query": self.query, "route": self.route, "answer": self.answer, "tools_used": self.tools_used,
                "steps": len(self.steps), "stop_reason": self.stop_reason, "cost_usd": round(self.cost_usd, 6),
                "latency_s": round(self.latency_s, 2), "trace_id": self.trace_id}

    def to_dict(self) -> dict:
        return {**self.to_output(), "employee_email": self.employee_email, "error": self.error,
                "thread_id": self.thread_id,
                "llm_cost_usd": self.llm_cost_usd, "embedding_cost_usd": self.embedding_cost_usd,
                "trajectory": [asdict(s) for s in self.steps]}


def _route_from(traces: list[ToolTrace]) -> list[str]:
    """Dominios que el agente tocó de verdad, en orden de aparición (su routing implícito)."""
    route: list[str] = []
    for t in traces:
        domain = None
        if t.kind == "ok" and t.name in SEARCH_TOOLS:
            domain = SEARCH_TOOLS[t.name]
        elif t.kind == "ok" and t.name in ("create_ticket", "get_ticket_status") and t.output:
            domain = json.loads(t.output).get("category")
        if domain and domain not in route:
            route.append(domain)
    return route


def _call_key(call: ToolCall) -> str:
    args = json.dumps(call.arguments, sort_keys=True, ensure_ascii=False) if call.arguments is not None \
        else call.raw_arguments
    return f"{call.name}:{args}"


def _step_trace(number: int, step: LLMStep, tool_calls: list[ToolTrace], closing: bool = False) -> StepTrace:
    return StepTrace(number, step.text, tool_calls, step.input_tokens, step.cached_input_tokens,
                     step.output_tokens, step.cost_usd, step.latency_s, step.api_retries, closing)


@dataclass
class ToolRound:
    """Lo que dejó ejecutar las tool calls de UN paso."""
    traces: list[ToolTrace]
    outputs: list[dict]             # function_call_output para reenviar al modelo (uno por call_id)
    stop_reason: str | None = None  # "llamada_repetida" | "error_duro" | None
    error: str | None = None


def run_tool_calls(calls: list[ToolCall], ctx: ToolContext, allowed: set[str], seen: set[str],
                   stop_on_repeat: bool = True, rejected: frozenset[str] = frozenset()) -> ToolRound:
    """Ejecuta las tool calls de un paso con triage y detección de repetidas. `seen` se actualiza.

    Cada call_id recibe SIEMPRE un function_call_output (aunque no se ejecute): la API rechaza un
    historial con una llamada sin su resultado. `rejected`: call_ids que la persona no aprobó.
    """
    rnd = ToolRound([], [])
    for call in calls:
        args = call.arguments if call.arguments is not None else call.raw_arguments
        if rnd.stop_reason:  # ya se decidió cortar en esta vuelta: el resto no se ejecuta
            rnd.traces.append(ToolTrace(call.name, args, "no_ejecutada"))
            rnd.outputs.append(function_output(call.call_id, NOT_EXECUTED))
            continue
        if call.call_id in rejected:
            rnd.traces.append(ToolTrace(call.name, args, "rechazada", "REJECTED_BY_USER", 0, None, REJECTED))
            rnd.outputs.append(function_output(call.call_id, REJECTED))
            continue
        key = _call_key(call)
        if stop_on_repeat and key in seen:
            rnd.stop_reason = "llamada_repetida"
            rnd.traces.append(ToolTrace(call.name, args, "repetida"))
            rnd.outputs.append(function_output(call.call_id, NOT_EXECUTED))
            continue
        seen.add(key)

        with tracing.observe(call.name, "retriever" if call.name in SEARCH_TOOLS else "tool", input=args) as obs:
            if call.arguments is None:  # JSON roto: recuperable, el modelo puede reintentar bien
                outcome = errors.ToolOutcome(errors.RECOVERABLE, ToolResult.failure(
                    "INVALID_INPUT", "Los argumentos no son un JSON válido."), 0)
            else:
                outcome = errors.run_with_triage(lambda c=call: execute_tool(
                    c.name, c.arguments, ctx, allowed=allowed, call_id=c.call_id))
            tracing.record_tool(obs, outcome)

        if outcome.kind == errors.HARD:
            rnd.stop_reason, rnd.error = "error_duro", f"{call.name}: {outcome.error}"
            rnd.traces.append(ToolTrace(call.name, args, errors.HARD, None, outcome.attempts, outcome.error))
            rnd.outputs.append(function_output(call.call_id, NOT_EXECUTED))
            continue
        r = outcome.result
        rnd.traces.append(ToolTrace(call.name, args, outcome.kind, r.error_code, outcome.attempts, None, r.content))
        rnd.outputs.append(function_output(call.call_id, r.content))
    return rnd


def closing_answer(model: ChatModel, system: str, items: list[dict], tool_specs: list[dict],
                   stop_reason: str) -> tuple[LLMStep | None, str, str | None]:
    """Cómo se responde cuando el loop NO terminó solo. Devuelve (llamada de cierre o None, respuesta, error).

    - error_duro: mensaje fijo de derivación, sin volver a llamar al modelo.
    - una stopping rule: UNA llamada más, sin tools, para responder con lo que ya se sabe.
    """
    if stop_reason == "error_duro":
        return None, ESCALATION, None
    closing_items = items + [user_message(CLOSING.format(motivo=_MOTIVOS[stop_reason]))]
    try:
        step = call_with_backoff(model, system, closing_items, tool_specs,
                                 max_output_tokens=CLOSING_MAX_OUTPUT_TOKENS, tool_choice="none")
    except ProviderError as e:
        return None, ESCALATION, f"LLM (cierre): {e}"
    return step, step.text, None


class HandwrittenAgent:
    def __init__(self, model: ChatModel | None = None, rules: StopRules | None = None,
                 prompt: str = "agent_v1", tools: tuple[str, ...] = ALL_TOOLS,
                 clock: Callable[[], float] = time.monotonic):
        self.model = model or OpenAIChatModel()
        self.rules = rules or StopRules()
        self.prompt = load_prompt(prompt)
        self.tools = tools
        self.tool_specs = specs(tools)
        self.clock = clock

    def run(self, query: str, employee_email: str = DEFAULT_EMAIL, ctx: ToolContext | None = None) -> AgentResult:
        thread_id = uuid.uuid4().hex
        with tracing.trace("nubbix-agente-unico", thread_id=thread_id, employee_email=employee_email, query=query,
                           tags=["agente-unico"]) as obs:
            result = self._run(query, employee_email, ctx)
            result.trace_id = tracing.trace_id_for(thread_id)
            obs.update(output=result.answer, metadata={k: v for k, v in result.to_output().items()
                                                       if k not in ("query", "answer")})
        return result

    def _run(self, query: str, employee_email: str, ctx: ToolContext | None) -> AgentResult:
        ctx = ctx or ToolContext(employee_email)
        start = self.clock()
        usage = Usage()
        items: list[dict] = [user_message(self.prompt.render_user(query=query))]
        steps: list[StepTrace] = []
        all_tools: list[ToolTrace] = []
        seen: set[str] = set()
        stop_reason, answer, error = None, "", None

        def total_cost() -> float:
            return usage.cost_usd + embedding_cost(embedding_model(), ctx.embedding_tokens)

        while stop_reason is None:
            # 1. ¿alguna stopping rule dice que paremos?
            stop_reason = self.rules.check(len(steps), total_cost(), self.clock() - start)
            if stop_reason:
                break

            # 2. razonar
            try:
                step = call_with_backoff(self.model, self.prompt.render_system(), items, self.tool_specs,
                                         max_output_tokens=MAX_OUTPUT_TOKENS)
            except ProviderError as e:  # incluye RetryableError agotado: el modelo no responde
                stop_reason, error = "error_duro", f"LLM: {e}"
                break
            usage.add(step)
            items += step.output_items

            if not step.tool_calls:  # parada natural: respondió sin pedir herramientas
                steps.append(_step_trace(len(steps) + 1, step, []))
                stop_reason, answer = "respuesta", step.text
                break

            # 3. actuar y observar (con triage y detección de llamadas repetidas)
            rnd = run_tool_calls(step.tool_calls, ctx, set(self.tools), seen, self.rules.stop_on_repeat)
            items += rnd.outputs
            steps.append(_step_trace(len(steps) + 1, step, rnd.traces))
            all_tools += rnd.traces
            stop_reason, error = rnd.stop_reason, rnd.error

        # 4. cierre según cómo terminó
        if stop_reason != "respuesta":
            closing, answer, closing_error = closing_answer(self.model, self.prompt.render_system(), items,
                                                            self.tool_specs, stop_reason)
            error = error or closing_error
            if closing:
                usage.add(closing)
                steps.append(_step_trace(len(steps) + 1, closing, [], closing=True))

        return AgentResult(
            query=query, employee_email=ctx.employee_email, answer=answer.strip(), stop_reason=stop_reason,
            steps=steps, route=_route_from(all_tools),
            tools_used=[t.name for t in all_tools if t.kind not in NOT_RUN],
            llm_cost_usd=usage.cost_usd,
            embedding_cost_usd=embedding_cost(embedding_model(), ctx.embedding_tokens),
            latency_s=self.clock() - start, error=error,
        )


def _print_trajectory(result: AgentResult) -> None:
    for s in result.steps:
        tag = " (cierre)" if s.closing else ""
        print(f"[paso {s.number}{tag}] {s.input_tokens} in / {s.output_tokens} out · USD {s.cost_usd:.5f} · "
              f"{s.latency_s:.2f}s", file=sys.stderr)
        for t in s.tool_calls:
            extra = f" [{t.error_code or t.error}]" if (t.error_code or t.error) else ""
            print(f"    → {t.name}({json.dumps(t.arguments, ensure_ascii=False)}) = {t.kind}{extra}", file=sys.stderr)
    print(f"[fin] stop_reason={result.stop_reason} · USD {result.cost_usd:.5f} · {result.latency_s:.2f}s",
          file=sys.stderr)


def main() -> int:
    import argparse

    from dotenv import load_dotenv

    from src.console import use_utf8_output

    use_utf8_output()
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description="Nubbix Desk · agente único escrito a mano")
    parser.add_argument("query")
    parser.add_argument("--email", default=DEFAULT_EMAIL, help="empleado que consulta (lo inyecta el código)")
    parser.add_argument("-v", "--verbose", action="store_true", help="muestra la trayectoria por stderr")
    args = parser.parse_args()
    try:
        result = HandwrittenAgent().run(args.query, args.email)
    except ProviderError as e:  # p. ej. falta la API key: antes de empezar el loop
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if args.verbose:
        _print_trajectory(result)
    tracing.flush()
    print(json.dumps(result.to_output(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
