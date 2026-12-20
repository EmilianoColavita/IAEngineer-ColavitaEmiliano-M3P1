"""Nubbix Desk · el agente de la fase 2 migrado a LangGraph: mismo comportamiento, ahora como grafo.

    START ─► guard ──(sigue)──► agent ──(pidió tools)──► tools ──(sigue)──► guard ...
               │                  │                        │
               │ (regla cortó)    ├─(respondió)──► END     └─(repetida / error duro)─┐
               ▼                  └─(error del LLM)─┐                                │
            closing ◄───────────────────────────────┴────────────────────────────────┘
               │
               ▼
              END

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
from dataclasses import asdict
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.handwritten_agent import (ALL_TOOLS, DEFAULT_EMAIL, MAX_OUTPUT_TOKENS, AgentResult, StepTrace,
                                      StopRules, ToolTrace, _print_trajectory, _route_from, _step_trace,
                                      closing_answer, run_tool_calls)
from src.embeddings import embedding_model
from src.llm import ChatModel, OpenAIChatModel, ProviderError, ToolCall, call_with_backoff, user_message
from src.pricing import embedding_cost
from src.prompts import load_prompt
from src.tools import ToolContext, specs

RECURSION_LIMIT = 50  # tope de LangGraph en supersteps: una red de seguridad DEBAJO de StopRules


class AgentState(TypedDict, total=False):
    # fijos por ejecución
    query: str
    employee_email: str
    started_at: float
    # se ACUMULAN: cada nodo devuelve solo lo nuevo y el reducer (operator.add) lo concatena
    items: Annotated[list[dict], operator.add]     # historial que ve el modelo (Responses API)
    steps: Annotated[list[dict], operator.add]     # StepTrace como dict (con sus ToolTrace)
    # se REEMPLAZAN
    pending: dict | None          # tool calls que pidió el modelo y todavía no se ejecutaron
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
                 prompt: str = "agent_v1", tools: tuple[str, ...] = ALL_TOOLS, checkpointer=None,
                 clock: Callable[[], float] = time.time):
        """`checkpointer`: por defecto SQLite en data/checkpoints.db. `clock`: reloj de pared (el estado
        persiste entre procesos, así que `started_at` tiene que ser una hora real, no time.monotonic)."""
        if checkpointer is None:
            from src.checkpoints import open_checkpointer
            checkpointer = open_checkpointer()
        self.model = model or OpenAIChatModel()
        self.rules = rules or StopRules()
        self.prompt = load_prompt(prompt)
        self.tools = tools
        self.tool_specs = specs(tools)
        self.clock = clock
        self._contexts: dict[str, ToolContext] = {}   # el ToolContext no va en el estado (no se serializa)
        self.graph = self._build(checkpointer)

    # --- contexto de tools: se reconstruye desde el email, que SÍ está en el estado ---------------

    def _ctx(self, email: str) -> ToolContext:
        if email not in self._contexts:
            self._contexts[email] = ToolContext(email)
        return self._contexts[email]

    # --- nodos ------------------------------------------------------------------------------------

    def guard(self, s: AgentState) -> dict:
        """Stopping rules, antes de cada llamada al LLM. Solo decide: no llama a nadie."""
        return {"stop_reason": self.rules.check(len(s["steps"]), _total_cost(s), self.clock() - s["started_at"])}

    def agent(self, s: AgentState) -> dict:
        """Razonar: una llamada al LLM con tools."""
        try:
            step = call_with_backoff(self.model, self.prompt.render_system(), s["items"], self.tool_specs,
                                     max_output_tokens=MAX_OUTPUT_TOKENS)
        except ProviderError as e:
            return {"stop_reason": "error_duro", "error": f"LLM: {e}"}
        update = {"items": step.output_items, "llm_cost_usd": s["llm_cost_usd"] + step.cost_usd}
        trace = asdict(_step_trace(len(s["steps"]) + 1, step, []))
        if not step.tool_calls:
            return {**update, "steps": [trace], "stop_reason": "respuesta", "answer": step.text}
        return {**update, "pending": {"step": trace, "calls": [asdict(c) for c in step.tool_calls]}}

    def tools_node(self, s: AgentState) -> dict:
        """Actuar y observar: ejecuta las tool calls pendientes con triage y detección de repetidas."""
        ctx = self._ctx(s["employee_email"])
        tokens_before = ctx.embedding_tokens
        seen = set(s.get("seen_calls", []))
        calls = [ToolCall(**c) for c in s["pending"]["calls"]]
        rnd = run_tool_calls(calls, ctx, set(self.tools), seen, self.rules.stop_on_repeat)
        step = {**s["pending"]["step"], "tool_calls": [asdict(t) for t in rnd.traces]}
        return {"items": rnd.outputs, "steps": [step], "pending": None, "seen_calls": sorted(seen),
                "embedding_tokens": s["embedding_tokens"] + (ctx.embedding_tokens - tokens_before),
                "stop_reason": rnd.stop_reason, "error": rnd.error}

    def closing(self, s: AgentState) -> dict:
        """Cierre tras un corte: una llamada sin tools, o la derivación fija si fue error duro."""
        step, answer, err = closing_answer(self.model, self.prompt.render_system(), s["items"], self.tool_specs,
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

    @staticmethod
    def after_agent(s: AgentState) -> str:
        if s.get("stop_reason") == "respuesta":
            return END
        return "closing" if s.get("stop_reason") else "tools"

    @staticmethod
    def after_tools(s: AgentState) -> str:
        return "closing" if s.get("stop_reason") else "guard"

    def _build(self, checkpointer):
        g = StateGraph(AgentState)
        g.add_node("guard", self.guard)
        g.add_node("agent", self.agent)
        g.add_node("tools", self.tools_node)
        g.add_node("closing", self.closing)
        g.add_edge(START, "guard")
        g.add_conditional_edges("guard", self.after_guard, ["agent", "closing"])
        g.add_conditional_edges("agent", self.after_agent, ["tools", "closing", END])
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
        initial: AgentState = {
            "query": query, "employee_email": employee_email, "started_at": self.clock(),
            "items": [user_message(self.prompt.render_user(query=query))], "steps": [], "pending": None,
            "seen_calls": [], "llm_cost_usd": 0.0, "embedding_tokens": 0, "stop_reason": None, "answer": "",
            "error": None,
        }
        final = self.graph.invoke(initial, self.config(thread_id))
        return self._result(final, thread_id)

    def resume(self, thread_id: str) -> AgentResult:
        """Retoma una ejecución interrumpida desde el último checkpoint (no repite los nodos ya hechos)."""
        final = self.graph.invoke(None, self.config(thread_id))
        return self._result(final, thread_id)

    def path(self, thread_id: str) -> list[str]:
        """Los nodos por los que pasó la ejecución, en orden (leídos del checkpointer)."""
        history = list(self.graph.get_state_history(self.config(thread_id)))
        return [snap.next[0] for snap in reversed(history) if snap.next and snap.next[0] != "__start__"]

    def _result(self, s: AgentState, thread_id: str) -> AgentResult:
        steps = _steps_from(s["steps"])
        all_tools = [t for st in steps for t in st.tool_calls]
        return AgentResult(
            query=s["query"], employee_email=s["employee_email"], answer=(s.get("answer") or "").strip(),
            stop_reason=s["stop_reason"], steps=steps, route=_route_from(all_tools),
            tools_used=[t.name for t in all_tools if t.kind not in ("repetida", "no_ejecutada")],
            llm_cost_usd=s["llm_cost_usd"],
            embedding_cost_usd=embedding_cost(embedding_model(), s["embedding_tokens"]),
            latency_s=self.clock() - s["started_at"], error=s.get("error"), thread_id=thread_id,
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
