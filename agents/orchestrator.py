"""Nubbix Desk · orquestador + especialistas (HR, IT, Finance) sobre LangGraph.

    START ─► router ──┬─(Send)─► specialist[HR] ──────┐
              │       ├─(Send)─► specialist[IT] ──────┼─► synthesize ─► END
              │       └─(Send)─► specialist[Finance] ─┘
              ├─► out_of_scope ─► END        (sin dominios: mensaje fijo, sin especialista)
              └─► END                        (router inutilizable: derivación, stop_reason error_duro)

1. ROUTER (src/router.py): una llamada con salida estructurada → dominios, acción y una tarea por
   dominio. El código la valida antes de usarla (dominios inexistentes, estado sin dominio → IT...).
2. ESPECIALISTAS: cada uno es el grafo de la fase 3 (agents/graph_agent.py) usado como SUBGRAFO,
   con permisos mínimos en el código: SU búsqueda + tickets con la categoría fijada a su dominio.
   `create_ticket` la recibe UNO solo (`ticket_domain` del router): sin eso, dos especialistas creaban
   un ticket cada uno por el mismo pedido (caso CR6 de los evals).
   Con `Send` corren EN PARALELO: la latencia es la del más lento, no la suma. Cada uno devuelve su
   resultado y el reducer `operator.add` los junta en `results`, terminen en el orden que terminen.
3. SÍNTESIS: con más de un especialista, una llamada une las respuestas; con uno, pasa directo
   (no se paga una síntesis que no sintetiza nada).

Presupuesto por consulta (corte explícito): `max_cost_usd` total. El router se paga primero; lo que
queda se reparte en partes iguales entre los especialistas (cada uno corta con su StopRules). Si al
sintetizar ya no queda presupuesto, las respuestas se concatenan SIN LLM y `stop_reason="presupuesto"`.

Human-in-the-loop: crear un ticket requiere confirmación. El `interrupt()` de un especialista pausa TODO
el grafo; `run` devuelve `stop_reason="esperando_confirmacion"` y `pending` con lo que se va a crear.
`resume(thread_id, approved)` lo continúa, incluso desde otro proceso (el estado está en SQLite).

Uso:
    python -m agents.orchestrator "Creame un ticket: no puedo configurar el mail"      # pregunta s/n
    python -m agents.orchestrator --resume THREAD_ID --reject                          # decidir después
    python -m agents.orchestrator "Me robaron la notebook en un viaje: ¿qué hago y puedo pedir reintegro?" -v
"""
from __future__ import annotations

import json
import operator
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from agents.graph_agent import SQLITE, GraphAgent
from agents.handwritten_agent import DEFAULT_EMAIL, ESCALATION, StopRules
from src import tracing
from src.llm import ChatModel, OpenAIChatModel, ProviderError, call_with_backoff, user_message
from src.prompts import load_prompt
from src.router import Router, RouterError
from src.tools import DOMAIN_SEARCH, DOMAIN_TOPICS, DOMAINS, ToolContext, specialist_specs, specialist_tools

OUT_OF_SCOPE = ("Solo puedo ayudarte con consultas internas de Nubbix sobre HR (licencias, vacaciones, "
                "beneficios), IT (accesos, equipos, soporte) o Finance (gastos, compras, sueldos). "
                "¿Tenés alguna consulta sobre esos temas?")
TICKET_NOTES = {
    "mine": "el empleado pide un ticket y te toca crearlo a vos (uno solo), si el pedido es válido.",
    "other": "el ticket que pide lo crea el especialista de {owner}. No lo menciones.",
    "none": "en esta consulta no podés crear tickets. Si la documentación indica abrir uno, contale cómo.",
}
SYNTHESIS_MAX_OUTPUT_TOKENS = 700
DEFAULT_MAX_COST_USD = 0.03
SPECIALIST_MAX_STEPS = 5
RECURSION_LIMIT = 50


class DeskState(TypedDict, total=False):
    query: str
    employee_email: str
    started_at: float
    max_cost_usd: float
    route: dict | None                              # Route validada (src/router.py)
    router_calls: list[dict]                        # tokens, costo y latencia de cada llamada del router
    router_cost_usd: float
    results: Annotated[list[dict], operator.add]    # uno por especialista (se juntan en paralelo)
    synthesis: dict | None                          # {"llm": bool, "cost_usd", "latency_s"}
    answer: str
    stop_reason: str | None
    error: str | None


@dataclass
class DeskResult:
    query: str
    employee_email: str
    route: list[str]
    action: str
    answer: str
    stop_reason: str
    agents: list[dict]
    router: dict
    synthesis: dict | None
    latency_s: float
    error: str | None = None
    thread_id: str | None = None
    trace_id: str | None = None   # lo completa Langfuse (fase 7)
    path: list[str] = field(default_factory=list)
    pending: list[dict] = field(default_factory=list)   # lo que espera confirmación (si se pausó)

    @property
    def cost_usd(self) -> float:
        return (self.router["cost_usd"] + sum(a["cost_usd"] for a in self.agents)
                + (self.synthesis or {}).get("cost_usd", 0.0))

    @property
    def steps(self) -> int:
        """Llamadas al LLM de toda la consulta: router + pasos de cada especialista + síntesis."""
        return (len(self.router["calls"]) + sum(a["steps"] for a in self.agents)
                + (1 if (self.synthesis or {}).get("llm") else 0))

    @property
    def tools_used(self) -> list[str]:
        return [t for a in self.agents for t in a["tools_used"]]

    def to_output(self) -> dict:
        return {"query": self.query, "route": self.route, "action": self.action, "answer": self.answer,
                "tools_used": self.tools_used, "steps": self.steps, "stop_reason": self.stop_reason,
                "cost_usd": round(self.cost_usd, 6), "latency_s": round(self.latency_s, 2),
                "trace_id": self.trace_id, **({"pending": self.pending, "thread_id": self.thread_id} if self.pending else {}),
                "agents": [{k: a[k] for k in ("domain", "steps", "stop_reason", "tools_used", "cost_usd")}
                           for a in self.agents]}

    def to_dict(self) -> dict:
        return {**self.to_output(), "employee_email": self.employee_email, "error": self.error,
                "thread_id": self.thread_id, "path": self.path, "router": self.router,
                "synthesis": self.synthesis, "agents": self.agents}


class Orchestrator:
    def __init__(self, model: ChatModel | None = None, specialist_models: dict[str, ChatModel] | None = None,
                 max_cost_usd: float = DEFAULT_MAX_COST_USD, checkpointer=SQLITE,
                 ctx_factory: Callable[[str, str], ToolContext] | None = None,
                 router_prompt: str = "router_v2", clock: Callable[[], float] = time.time,
                 require_approval: bool = True):
        """`model`: el del router y la síntesis (y de los especialistas si no se pasa `specialist_models`).
        `ctx_factory(email, domain)`: el ToolContext de cada especialista (por defecto, categoría = dominio)."""
        if checkpointer == SQLITE:
            from src.checkpoints import open_checkpointer
            checkpointer = open_checkpointer()
        self.model = model or OpenAIChatModel()
        self.max_cost_usd = max_cost_usd
        self.clock = clock
        self.router = Router(self.model, router_prompt)
        self.synthesis_prompt = load_prompt("synthesis_v2")
        self.specialist_prompt = load_prompt("specialist_v2")
        make_ctx = ctx_factory or (lambda email, domain: ToolContext(email, ticket_category=domain))
        self.specialists = {   # dos versiones de cada uno: con y sin permiso para crear tickets
            (d, can_create): GraphAgent(
                model=(specialist_models or {}).get(d, self.model),
                rules=StopRules(max_steps=SPECIALIST_MAX_STEPS, max_cost_usd=max_cost_usd),
                prompt="specialist_v2", tools=specialist_tools(d, can_create),
                tool_specs=specialist_specs(d, can_create),
                system_fields={"domain": d, "topics": DOMAIN_TOPICS[d], "search_tool": DOMAIN_SEARCH[d]},
                ctx_factory=lambda email, d=d: make_ctx(email, d),
                checkpointer=None,   # subgrafo: usa el checkpointer del orquestador
                clock=clock, name=f"specialist_{d}", require_approval=require_approval)
            for d in DOMAINS for can_create in (True, False)
        }
        self.graph = self._build(checkpointer)

    # --- nodos ------------------------------------------------------------------------------------

    def router_node(self, s: DeskState) -> dict:
        with tracing.observe("router", "chain", input=s["query"]) as obs:
            update = self._route(s)
            obs.update(output=update.get("route") or {"error": update.get("error")})
            if update.get("error"):
                obs.update(level="ERROR", status_message=update["error"])
            return update

    def _route(self, s: DeskState) -> dict:
        try:
            run = self.router.route(s["query"])
        except (RouterError, ProviderError) as e:
            steps = getattr(e, "steps", [])
            return {"router_calls": [self._call(st) for st in steps],
                    "router_cost_usd": sum(st.cost_usd for st in steps),
                    "stop_reason": "error_duro", "error": f"router: {e}", "answer": ESCALATION}
        return {"route": run.route.to_dict(), "router_calls": [self._call(st) for st in run.steps],
                "router_cost_usd": run.cost_usd}

    def dispatch(self, s: DeskState):
        """Arista condicional: a qué especialistas mandar (en paralelo) y con qué presupuesto."""
        if s.get("stop_reason"):
            return END
        domains = s["route"]["domains"]
        if not domains:
            return "out_of_scope"
        budget = max(s["max_cost_usd"] - s["router_cost_usd"], 0.0) / len(domains)
        return [Send("specialist", {"domain": d, "task": s["route"]["tasks"][d], "query": s["query"],
                                    "employee_email": s["employee_email"], "budget": budget,
                                    "ticket_domain": s["route"].get("ticket_domain")})
                for d in domains]

    def specialist_node(self, payload: dict) -> dict:
        """Corre el subgrafo del especialista. Recibe el payload del Send, no el estado completo."""
        with tracing.observe(f"specialist_{payload['domain']}", "agent", input=payload["task"]) as obs:
            update = self._run_specialist(payload)
            r = update["results"][0]
            obs.update(output=r["answer"], metadata={k: r[k] for k in ("stop_reason", "steps", "tools_used",
                                                                       "cost_usd", "budget_usd")})
            if r["stop_reason"] != "respuesta":
                obs.update(level="WARNING", status_message=f"corte: {r['stop_reason']}")
            return update

    def _run_specialist(self, payload: dict) -> dict:
        d = payload["domain"]
        owner = payload["ticket_domain"]
        agent = self.specialists[d, owner == d]
        note = (TICKET_NOTES["mine"] if owner == d else
                TICKET_NOTES["other"].format(owner=owner) if owner else TICKET_NOTES["none"])
        text = self.specialist_prompt.render_user(query=payload["query"], domain=d, task=payload["task"], ticket_note=note)
        state = agent.graph.invoke(agent.initial_state(payload["query"], payload["employee_email"], user_text=text,
                                                       max_cost_usd=payload["budget"]))
        r = agent._result(state, None)
        return {"results": [{"domain": d, "task": payload["task"], "budget_usd": payload["budget"],
                             "answer": r.answer, "stop_reason": r.stop_reason, "steps": len(r.steps),
                             "tools_used": r.tools_used, "route": r.route, "cost_usd": r.cost_usd,
                             "latency_s": r.latency_s, "waited_s": state["waited_s"], "error": r.error,
                             "trajectory": [asdict(st) for st in r.steps]}]}

    def out_of_scope_node(self, s: DeskState) -> dict:
        with tracing.observe("out_of_scope") as obs:
            obs.update(output="mensaje fijo, sin especialista")
        return {"answer": OUT_OF_SCOPE, "stop_reason": "fuera_de_alcance"}

    def synthesize_node(self, s: DeskState) -> dict:
        with tracing.observe("synthesize", "chain") as obs:
            update = self._synthesize(s)
            obs.update(output={"stop_reason": update["stop_reason"], "llm": bool((update["synthesis"] or {}).get("llm"))})
            return update

    def _synthesize(self, s: DeskState) -> dict:
        order = s["route"]["domains"]
        results = sorted(s["results"], key=lambda r: order.index(r["domain"]))
        not_ok = [r["stop_reason"] for r in results if r["stop_reason"] != "respuesta"]
        stop_reason = not_ok[0] if not_ok else "respuesta"
        if len(results) == 1:
            return {"answer": results[0]["answer"], "stop_reason": stop_reason, "synthesis": None}

        spent = s["router_cost_usd"] + sum(r["cost_usd"] for r in results)
        concat = "\n\n".join(f"{r['domain']}: {r['answer']}" for r in results)
        if spent >= s["max_cost_usd"]:  # corte explícito: unir sin LLM
            return {"answer": concat, "stop_reason": "presupuesto",
                    "synthesis": {"llm": False, "cost_usd": 0.0, "latency_s": 0.0}}
        answers = "\n\n".join(f"[{r['domain']}]\n{r['answer']}" for r in results)
        try:
            step = call_with_backoff(self.model, self.synthesis_prompt.render_system(),
                                     [user_message(self.synthesis_prompt.render_user(query=s["query"], answers=answers))],
                                     [], max_output_tokens=SYNTHESIS_MAX_OUTPUT_TOKENS)
        except ProviderError as e:  # sin síntesis igual hay respuesta: las de los especialistas
            return {"answer": concat, "stop_reason": stop_reason, "error": f"síntesis: {e}",
                    "synthesis": {"llm": False, "cost_usd": 0.0, "latency_s": 0.0}}
        return {"answer": step.text, "stop_reason": stop_reason,
                "synthesis": {"llm": True, **self._call(step)}}

    @staticmethod
    def _call(step) -> dict:
        return {"input_tokens": step.input_tokens, "cached_input_tokens": step.cached_input_tokens,
                "output_tokens": step.output_tokens, "cost_usd": step.cost_usd, "latency_s": step.latency_s,
                "api_retries": step.api_retries}

    def _build(self, checkpointer):
        g = StateGraph(DeskState)
        g.add_node("router", self.router_node)
        g.add_node("specialist", self.specialist_node)
        g.add_node("out_of_scope", self.out_of_scope_node)
        g.add_node("synthesize", self.synthesize_node)
        g.add_edge(START, "router")
        g.add_conditional_edges("router", self.dispatch, ["specialist", "out_of_scope", END])
        g.add_edge("specialist", "synthesize")
        g.add_edge("out_of_scope", END)
        g.add_edge("synthesize", END)
        return g.compile(checkpointer=checkpointer)

    # --- API ----------------------------------------------------------------------------------------

    @staticmethod
    def config(thread_id: str) -> dict:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    def run(self, query: str, employee_email: str = DEFAULT_EMAIL, thread_id: str | None = None) -> DeskResult:
        thread_id = thread_id or uuid.uuid4().hex
        initial: DeskState = {"query": query, "employee_email": employee_email, "started_at": self.clock(),
                              "max_cost_usd": self.max_cost_usd, "route": None, "router_calls": [],
                              "router_cost_usd": 0.0, "results": [], "synthesis": None, "answer": "",
                              "stop_reason": None, "error": None}
        return self._invoke(initial, thread_id, employee_email, query)

    def _invoke(self, payload, thread_id: str, employee_email: str, query: str, tags: tuple[str, ...] = ()) -> DeskResult:
        """Corre el grafo adentro de una traza. Pausa y reanudación comparten trace_id (sale del thread_id)."""
        with tracing.trace("nubbix-desk", thread_id=thread_id, employee_email=employee_email, query=query,
                           tags=["multi-agente", *tags]) as obs:
            result = self._result(self.graph.invoke(payload, self.config(thread_id)), thread_id)
            obs.update(output=result.answer, metadata={k: v for k, v in result.to_output().items()
                                                       if k not in ("query", "answer", "agents")})
        return result

    def resume(self, thread_id: str, approved: bool) -> DeskResult:
        """Continúa una consulta pausada con la decisión de la persona. Vale para todo lo pendiente."""
        state = self.graph.get_state(self.config(thread_id))
        interrupts = state.interrupts
        if not interrupts:
            raise ValueError(f"No hay nada pendiente de confirmar en {thread_id!r}")
        return self._invoke(Command(resume={i.id: approved for i in interrupts}), thread_id,
                            state.values["employee_email"], state.values["query"],
                            ("aprobado" if approved is True else "rechazado",))

    def run_with(self, query: str, employee_email: str, decide: Callable[[list[dict]], bool],
                 thread_id: str | None = None) -> DeskResult:
        """`run` + `resume` hasta terminar; `decide(pending)` contesta cada confirmación (CLI, evals)."""
        result = self.run(query, employee_email, thread_id)
        while result.pending:
            result = self.resume(result.thread_id, decide(result.pending))
        return result

    def path(self, thread_id: str) -> list[str]:
        """Nodos recorridos (de los checkpoints). Los especialistas en paralelo aparecen juntos."""
        history = list(self.graph.get_state_history(self.config(thread_id)))
        out = []
        for snap in reversed(history):
            nodes = [n for n in snap.next if n != "__start__"]
            if nodes:
                out.append(nodes[0] if len(nodes) == 1 else f"{nodes[0]}×{len(nodes)}")
        return out

    def _result(self, s: DeskState, thread_id: str) -> DeskResult:
        route = s.get("route") or {"domains": [], "action": "none", "notes": [], "reason": ""}
        order = route["domains"]
        agents = sorted(s.get("results", []), key=lambda r: order.index(r["domain"]))
        pending = [t for i in s.get("__interrupt__", []) for t in i.value["tickets"]]
        answer, stop_reason = (s.get("answer") or "").strip(), s["stop_reason"]
        if pending:
            detail = "\n".join(f"- [{t['category']}] {t['description']}" for t in pending)
            answer, stop_reason = f"Voy a crear este ticket a tu nombre. ¿Confirmás?\n{detail}", "esperando_confirmacion"
        waited = max((a["waited_s"] for a in agents), default=0.0)
        return DeskResult(
            query=s["query"], employee_email=s["employee_email"], route=route["domains"], action=route["action"],
            answer=answer, stop_reason=stop_reason, agents=agents, pending=pending,
            router={"calls": s.get("router_calls", []), "cost_usd": s.get("router_cost_usd", 0.0),
                    "reason": route.get("reason", ""), "notes": route.get("notes", []),
                    "tasks": route.get("tasks", {})},
            synthesis=s.get("synthesis"), latency_s=self.clock() - s["started_at"] - waited, error=s.get("error"),
            thread_id=thread_id, trace_id=tracing.trace_id_for(thread_id), path=self.path(thread_id))

    def mermaid(self) -> str:
        return self.graph.get_graph().draw_mermaid()


def main() -> int:
    import argparse

    from dotenv import load_dotenv

    from src.console import use_utf8_output

    use_utf8_output()
    load_dotenv(".env")
    parser = argparse.ArgumentParser(description="Nubbix Desk · orquestador multi-agente")
    parser.add_argument("query", nargs="?")
    parser.add_argument("--email", default=DEFAULT_EMAIL, help="empleado que consulta (lo inyecta el código)")
    parser.add_argument("-v", "--verbose", action="store_true", help="router, nodos y trayectorias por stderr")
    parser.add_argument("--resume", metavar="THREAD_ID", help="continuar una consulta que espera confirmación")
    decision = parser.add_mutually_exclusive_group()
    decision.add_argument("--approve", action="store_true", help="confirmar la creación del ticket sin preguntar")
    decision.add_argument("--reject", action="store_true", help="rechazar la creación del ticket sin preguntar")
    args = parser.parse_args()
    if bool(args.query) == bool(args.resume):
        parser.error("pasá una consulta o --resume THREAD_ID (una de las dos)")
    if args.resume and not (args.approve or args.reject):
        parser.error("--resume necesita --approve o --reject")

    def ask(pending: list[dict]) -> bool:
        if args.approve or args.reject:
            return args.approve
        for t in pending:
            print(f"\nSe va a crear un ticket de {t['category']} a nombre de {args.email}:\n  {t['description']}",
                  file=sys.stderr)
        print("¿Confirmás? [s/N] ", end="", file=sys.stderr, flush=True)
        return input().strip().lower() in ("s", "si", "sí")

    try:
        desk = Orchestrator()
        if args.resume:
            result = desk.resume(args.resume, args.approve)
        else:
            result = desk.run(args.query, args.email)
            while result.pending:
                try:
                    approved = ask(result.pending)
                except EOFError:   # no hay a quién preguntarle: queda pausada y se sigue con --resume
                    print("(sin respuesta: queda pendiente, seguí con --resume)", file=sys.stderr)
                    break
                result = desk.resume(result.thread_id, approved)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    except ProviderError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 2
    if args.verbose:
        r = result.router
        print(f"[router] {result.route or 'fuera de alcance'} · action={result.action} · {r['reason']}", file=sys.stderr)
        if r["notes"]:
            print(f"[router] validación: {r['notes']}", file=sys.stderr)
        print(f"[grafo] {' → '.join(result.path)}", file=sys.stderr)
        for a in result.agents:
            print(f"[{a['domain']}] tarea: {a['task']}", file=sys.stderr)
            for st in a["trajectory"]:
                for t in st["tool_calls"]:
                    extra = f" [{t['error_code']}]" if t["error_code"] else ""
                    print(f"    → {t['name']}({json.dumps(t['arguments'], ensure_ascii=False)}) = {t['kind']}{extra}",
                          file=sys.stderr)
            print(f"    stop_reason={a['stop_reason']} · {a['steps']} pasos · USD {a['cost_usd']:.5f}", file=sys.stderr)
    tracing.flush()
    if args.verbose:
        print(f"[traza] {tracing.trace_url(result.trace_id) or f'python -m src.tracing {result.trace_id}'}", file=sys.stderr)
    print(json.dumps(result.to_output(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
