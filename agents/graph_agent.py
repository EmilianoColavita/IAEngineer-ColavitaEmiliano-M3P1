"""Nubbix Desk · el agente de la fase 2 migrado a LangGraph: mismo comportamiento, ahora como grafo.

    START ─► guard ──(sigue)──► agent ──(pidió tools)──► tools ──(sigue)──► guard ...
               │                  │                        │
               │ (regla cortó)    ├─(respondió)──► END     └─(repetida / error duro)─┐
               ▼                  └─(error del LLM)─┐                                │
            closing ◄───────────────────────────────┴────────────────────────────────┘
               │
               ▼
              END

Con `require_approval=True` (fase 6), un pedido de `create_ticket` pasa antes por `approval`:

    agent ──(pidió crear un ticket)──► approval ──► tools      `interrupt()` pausa el grafo ahí

Qué cambia respecto del loop a mano (agents/handwritten_agent.py):
- El "while" desaparece: el recorrido lo definen las aristas. Cada vuelta del loop es
  guard → agent → tools, y cada nodo tiene nombre (se ve en el diagrama y en las trazas).
- Las stopping rules son un NODO propio (`guard`): el corte queda como un paso explícito.
- El estado es un TypedDict tipado y serializable. Después de CADA nodo, el checkpointer lo guarda
  en SQLite bajo un `thread_id`: se puede ver la historia, retomar tras una caída sin repetir las
  llamadas ya hechas y (fase 6) pausar para pedir confirmación.

Qué NO cambia: la lógica. Las stopping rules, el triage, la ejecución de tools y el cierre son las
MISMAS funciones del agente a mano (`StopRules`, `run_tool_calls`, `closing_answer`). Por eso la
trayectoria tiene que ser idéntica, y `scripts/check_graph.py` lo verifica.

Uso:
    python -m agents.graph_agent "¿Cuántos días de licencia tengo por casamiento?" -v
"""
from __future__ import annotations

import json
import operator
import sys
import time
import uuid
from dataclasses import asdict, replace
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from agents.handwritten_agent import (ALL_TOOLS, DEFAULT_EMAIL, MAX_OUTPUT_TOKENS, NOT_RUN, AgentResult, StepTrace,
                                      StopRules, ToolTrace, _print_trajectory, _route_from, _step_trace,
                                      closing_answer, run_tool_calls)
from src import tracing
from src.embeddings import embedding_model
from src.llm import ChatModel, OpenAIChatModel, ProviderError, ToolCall, call_with_backoff, user_message
from src.pricing import embedding_cost
from src.prompts import load_prompt
from src.tickets import TicketError, normalize_description
from src.tools import ToolContext, specs

RECURSION_LIMIT = 50  # tope de LangGraph en supersteps: una red de seguridad DEBAJO de StopRules
SQLITE = "sqlite"     # checkpointer por defecto: data/checkpoints.db


class AgentState(TypedDict, total=False):
    # fijos por ejecución
    query: str
    employee_email: str
    started_at: float
    max_cost_usd: float | None    # presupuesto de ESTA ejecución (el orquestador le asigna una parte)
    # se ACUMULAN: cada nodo devuelve solo lo nuevo y el reducer (operator.add) lo concatena
    items: Annotated[list[dict], operator.add]     # historial que ve el modelo (Responses API)
    steps: Annotated[list[dict], operator.add]     # StepTrace como dict (con sus ToolTrace)
    # se REEMPLAZAN
    pending: dict | None          # tool calls que pidió el modelo y todavía no se ejecutaron
    rejected_calls: list[str]     # call_ids que la persona no aprobó
    creation_rejected: bool       # ya dijo que no: no se le vuelve a preguntar en esta consulta
    waited_s: float               # tiempo esperando a la persona (no cuenta para el timeout ni la latencia)
    seen_calls: list[str]         # firmas tool+args ya ejecutadas (para detectar repetidas)
    llm_cost_usd: float
    embedding_tokens: int
    stop_reason: str | None
    answer: str
    error: str | None


def _total_cost(s: AgentState) -> float:
    return s.get("llm_cost_usd", 0.0) + embedding_cost(embedding_model(), s.get("embedding_tokens", 0))


def _steps_from(dicts: list[dict]) -> list[StepTrace]:
    return [StepTrace(**{**d, "tool_calls": [ToolTrace(**t) for t in d["tool_calls"]]}) for d in dicts]


class GraphAgent:
    def __init__(self, model: ChatModel | None = None, rules: StopRules | None = None,
                 prompt: str = "agent_v1", tools: tuple[str, ...] = ALL_TOOLS, checkpointer=SQLITE,
                 clock: Callable[[], float] = time.time, tool_specs: list[dict] | None = None,
                 system_fields: dict[str, str] | None = None,
                 ctx_factory: Callable[[str], ToolContext] | None = None, name: str = "agent",
                 require_approval: bool = False):
        """
        `checkpointer`: SQLITE (data/checkpoints.db), un checkpointer, o None = SUBGRAFO: hereda el
            del grafo padre cuando se lo invoca desde un nodo (así el orquestador persiste todo y, en
            la fase 6, un interrupt() del especialista pausa el sistema entero).
        `clock`: reloj de pared (el estado persiste entre procesos: `started_at` es una hora real).
        `tools` (nombres) define los PERMISOS; `tool_specs` (opcional) lo que ve el modelo.
        `require_approval`: pausa y pide confirmación antes de crear un ticket (human-in-the-loop).
        `system_fields`: valores para el prompt (ej. {"domain": "HR"}). `ctx_factory`: email → ToolContext.
        """
        if checkpointer == SQLITE:
            from src.checkpoints import open_checkpointer
            checkpointer = open_checkpointer()
        self.name = name
        self.require_approval = require_approval
        self.model = model or OpenAIChatModel()
        self.rules = rules or StopRules()
        self.prompt = load_prompt(prompt)
        self.system = self.prompt.render_system(**(system_fields or {}))
        self.tools = tools
        self.tool_specs = tool_specs or specs(tools)
        self.clock = clock
        self.ctx_factory = ctx_factory or ToolContext
        self._contexts: dict[str, ToolContext] = {}   # el ToolContext no va en el estado (no se serializa)
        self.graph = self._build(checkpointer)

    # --- contexto de tools: se reconstruye desde el email, que SÍ está en el estado ---------------

    def _ctx(self, email: str) -> ToolContext:
        if email not in self._contexts:
            self._contexts[email] = self.ctx_factory(email)
        return self._contexts[email]

    # --- nodos ------------------------------------------------------------------------------------

    def guard(self, s: AgentState) -> dict:
        """Stopping rules, antes de cada llamada al LLM. Solo decide: no llama a nadie."""
        rules = self.rules if s.get("max_cost_usd") is None else replace(self.rules, max_cost_usd=s["max_cost_usd"])
        elapsed = self.clock() - s["started_at"] - s["waited_s"]
        return {"stop_reason": rules.check(len(s["steps"]), _total_cost(s), elapsed)}

    def agent(self, s: AgentState) -> dict:
        """Razonar: una llamada al LLM con tools."""
        try:
            step = call_with_backoff(self.model, self.system, s["items"], self.tool_specs,
                                     max_output_tokens=MAX_OUTPUT_TOKENS)
        except ProviderError as e:
            return {"stop_reason": "error_duro", "error": f"LLM: {e}"}
        update = {"items": step.output_items, "llm_cost_usd": s["llm_cost_usd"] + step.cost_usd}
        trace = asdict(_step_trace(len(s["steps"]) + 1, step, []))
        if not step.tool_calls:
            return {**update, "steps": [trace], "stop_reason": "respuesta", "answer": step.text}
        return {**update, "pending": {"step": trace, "calls": [asdict(c) for c in step.tool_calls],
                                      "asked_at": self.clock()}}

    @staticmethod
    def _creations(s: AgentState) -> list[dict]:
        """Los create_ticket pendientes que se podrían ejecutar. Uno con la descripción inválida no se le
        muestra a la persona: va a `tools`, que le devuelve el error al modelo."""
        out = []
        for c in s["pending"]["calls"]:
            if c["name"] == "create_ticket" and c["arguments"] is not None:
                try:
                    normalize_description(c["arguments"].get("description"))
                    out.append(c)
                except TicketError:
                    pass
        return out

    def approval(self, s: AgentState) -> dict:
        """Human-in-the-loop: pausa el grafo hasta que el empleado confirme la creación del ticket.

        Al reanudar, LangGraph vuelve a ejecutar este nodo DESDE EL PRINCIPIO e `interrupt` devuelve la
        decisión: por eso acá no hay ningún efecto (el ticket se crea en `tools`, después).
        Solo `True` aprueba: cualquier otro valor cuenta como rechazo.
        """
        creations = self._creations(s)
        ids = [c["call_id"] for c in creations]
        if s.get("creation_rejected"):
            return {"rejected_calls": ids}
        ctx = self._ctx(s["employee_email"])
        approved = interrupt({"action": "create_ticket", "employee_email": s["employee_email"], "tickets": [
            {"category": ctx.ticket_category or c["arguments"].get("category"),
             "description": c["arguments"]["description"]} for c in creations]})
        waited = max(self.clock() - s["pending"]["asked_at"], 0.0)
        update: dict = {"waited_s": s["waited_s"] + waited}
        if approved is not True:
            update |= {"rejected_calls": ids, "creation_rejected": True}
        return update

    def tools_node(self, s: AgentState) -> dict:
        """Actuar y observar: ejecuta las tool calls pendientes con triage y detección de repetidas."""
        ctx = self._ctx(s["employee_email"])
        tokens_before = ctx.embedding_tokens
        seen = set(s.get("seen_calls", []))
        calls = [ToolCall(**c) for c in s["pending"]["calls"]]
        rnd = run_tool_calls(calls, ctx, set(self.tools), seen, self.rules.stop_on_repeat,
                             frozenset(s.get("rejected_calls") or []))
        step = {**s["pending"]["step"], "tool_calls": [asdict(t) for t in rnd.traces]}
        return {"items": rnd.outputs, "steps": [step], "pending": None, "rejected_calls": [],
                "seen_calls": sorted(seen),
                "embedding_tokens": s["embedding_tokens"] + (ctx.embedding_tokens - tokens_before),
                "stop_reason": rnd.stop_reason, "error": rnd.error}

    def closing(self, s: AgentState) -> dict:
        """Cierre tras un corte: una llamada sin tools, o la derivación fija si fue error duro."""
        step, answer, err = closing_answer(self.model, self.system, s["items"], self.tool_specs,
                                           s["stop_reason"])
        update: dict = {"answer": answer, "error": s.get("error") or err}
        if step:
            update["steps"] = [asdict(_step_trace(len(s["steps"]) + 1, step, [], closing=True))]
            update["llm_cost_usd"] = s["llm_cost_usd"] + step.cost_usd
        return update

    # --- aristas condicionales --------------------------------------------------------------------

    @staticmethod
    def after_guard(s: AgentState) -> str:
        return "closing" if s.get("stop_reason") else "agent"

    def after_agent(self, s: AgentState) -> str:
        if s.get("stop_reason") == "respuesta":
            return END
        if s.get("stop_reason"):
            return "closing"
        return "approval" if self.require_approval and self._creations(s) else "tools"

    @staticmethod
    def after_tools(s: AgentState) -> str:
        return "closing" if s.get("stop_reason") else "guard"

    @staticmethod
    def _traced(name: str, fn):
        """Cada nodo deja una observación con lo que decidió: el recorrido del grafo se lee en la traza."""
        def node(s: AgentState) -> dict:
            with tracing.observe(name) as obs:
                update = fn(s)
                obs.update(output={k: v for k, v in update.items() if k in ("stop_reason", "error", "rejected_calls")})
                if update.get("stop_reason") not in (None, "respuesta"):
                    obs.update(level="WARNING", status_message=f"corte: {update['stop_reason']}")
                return update
        return node

    def _build(self, checkpointer):
        g = StateGraph(AgentState)
        g.add_node("guard", self._traced("guard", self.guard))
        g.add_node("agent", self._traced("agent", self.agent))
        g.add_node("tools", self._traced("tools", self.tools_node))
        g.add_node("closing", self._traced("closing", self.closing))
        g.add_edge(START, "guard")
        g.add_conditional_edges("guard", self.after_guard, ["agent", "closing"])
        targets = ["tools", "closing", END]
        if self.require_approval:
            g.add_node("approval", self._traced("approval", self.approval))
            g.add_edge("approval", "tools")
            targets.append("approval")
        g.add_conditional_edges("agent", self.after_agent, targets)
        g.add_conditional_edges("tools", self.after_tools, ["guard", "closing"])
        g.add_edge("closing", END)
        return g.compile(checkpointer=checkpointer)

    # --- API ----------------------------------------------------------------------------------------

    @staticmethod
    def config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    def run(self, query: str, employee_email: str = DEFAULT_EMAIL, ctx: ToolContext | None = None,
            thread_id: str | None = None) -> AgentResult:
        if ctx is not None:
            self._contexts[ctx.employee_email] = ctx
            employee_email = ctx.employee_email
        thread_id = thread_id or uuid.uuid4().hex
        final = self.graph.invoke(self.initial_state(query, employee_email), self.config(thread_id))
        return self._result(final, thread_id)

    def initial_state(self, query: str, employee_email: str, user_text: str | None = None,
                      max_cost_usd: float | None = None) -> AgentState:
        """`user_text`: lo que ve el modelo (por defecto la consulta; el orquestador manda consulta + tarea)."""
        return {
            "query": query, "employee_email": employee_email, "started_at": self.clock(),
            "max_cost_usd": max_cost_usd,
            "items": [user_message(user_text or self.prompt.render_user(query=query))], "steps": [],
            "pending": None, "rejected_calls": [], "creation_rejected": False, "waited_s": 0.0, "seen_calls": [], "llm_cost_usd": 0.0, "embedding_tokens": 0, "stop_reason": None,
            "answer": "", "error": None,
        }

    def resume(self, thread_id: str) -> AgentResult:
        """Retoma una ejecución interrumpida desde el último checkpoint (no repite los nodos ya hechos)."""
        final = self.graph.invoke(None, self.config(thread_id))
        return self._result(final, thread_id)

    def path(self, thread_id: str) -> list[str]:
        """Los nodos por los que pasó la ejecución, en orden (leídos del checkpointer)."""
        history = list(self.graph.get_state_history(self.config(thread_id)))
        return [snap.next[0] for snap in reversed(history) if snap.next and snap.next[0] != "__start__"]

    def _result(self, s: AgentState, thread_id: str | None) -> AgentResult:
        steps = _steps_from(s["steps"])
        all_tools = [t for st in steps for t in st.tool_calls]
        return AgentResult(
            query=s["query"], employee_email=s["employee_email"], answer=(s.get("answer") or "").strip(),
            stop_reason=s["stop_reason"], steps=steps, route=_route_from(all_tools),
            tools_used=[t.name for t in all_tools if t.kind not in NOT_RUN],
            llm_cost_usd=s["llm_cost_usd"],
            embedding_cost_usd=embedding_cost(embedding_model(), s["embedding_tokens"]),
            latency_s=self.clock() - s["started_at"] - s["waited_s"], error=s.get("error"), thread_id=thread_id,
        )

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


def main() -> int:
    import argparse

    from dotenv import load_dotenv

    from src.console import use_utf8_output

    use_utf8_output()
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description="Nubbix Desk · agente único sobre LangGraph")
    parser.add_argument("query")
    parser.add_argument("--email", default=DEFAULT_EMAIL, help="empleado que consulta (lo inyecta el código)")
    parser.add_argument("-v", "--verbose", action="store_true", help="muestra nodos y trayectoria por stderr")
    args = parser.parse_args()
    try:
        agent = GraphAgent()
        result = agent.run(args.query, args.email)
    except ProviderError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if args.verbose:
        print(f"[grafo] thread {result.thread_id}: {' → '.join(agent.path(result.thread_id))}", file=sys.stderr)
        _print_trajectory(result)
    print(json.dumps(result.to_output(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
