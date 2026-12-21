"""Router de Nubbix Desk: clasifica la intención con UNA llamada al LLM y el código valida la decisión.

1. El LLM devuelve JSON con salida estructurada estricta (la API garantiza la forma):
       {"domains": [...], "action": "...", "ticket_domain": "...", "tasks": [{"domain", "task"}],
        "reason": "..."}
2. `validate_route` NO confía en esa forma igual (otro modelo, otro proveedor, un cambio del schema):
   - dominios fuera de HR/IT/Finance → se descartan (anotado en `notes`);
   - dominios repetidos → uno solo; las tasks también aportan dominios;
   - estado de ticket o pedido de ticket sin dominio → IT (convención: IT administra la mesa);
   - un dominio sin task → la task es la consulta completa;
   - acción desconocida → "none";
   - `ticket_domain`: UN solo especialista puede crear el ticket. Sin uno válido, el primer dominio.
   Sin dominios = fuera de alcance: no se llama a ningún especialista.
3. Si el JSON no se puede parsear, un reintento con el error como feedback; si vuelve a fallar,
   `RouterError` (el orquestador corta con derivación: NO cae al agente con todas las tools).
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from src.llm import ChatModel, LLMStep, call_with_backoff, user_message
from src.prompts import load_prompt
from src.tools import DOMAINS

ACTIONS = ("none", "create_ticket", "ticket_status")
DEFAULT_TICKET_DOMAIN = "IT"
ROUTER_MAX_OUTPUT_TOKENS = 400
ROUTER_RETRIES = 1

ROUTE_SCHEMA = {
    "name": "route",
    "schema": {
        "type": "object",
        "properties": {
            "domains": {"type": "array", "items": {"type": "string", "enum": list(DOMAINS)}},
            "action": {"type": "string", "enum": list(ACTIONS)},
            "ticket_domain": {"type": "string", "enum": [*DOMAINS, "none"]},
            "tasks": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"domain": {"type": "string", "enum": list(DOMAINS)}, "task": {"type": "string"}},
                    "required": ["domain", "task"],
                    "additionalProperties": False,
                },
            },
            "reason": {"type": "string"},
        },
        "required": ["domains", "action", "ticket_domain", "tasks", "reason"],
        "additionalProperties": False,
    },
}


class RouterError(Exception):
    """El router no devolvió una decisión utilizable (ni después del reintento).

    `steps`: las llamadas que sí se hicieron (se pagaron: cuentan para el costo de la consulta)."""

    def __init__(self, message: str, steps: list[LLMStep] | None = None):
        super().__init__(message)
        self.steps = steps or []


@dataclass
class Route:
    domains: list[str]
    action: str
    tasks: dict[str, str]
    reason: str = ""
    ticket_domain: str | None = None                 # el único especialista que puede crear el ticket
    notes: list[str] = field(default_factory=list)   # qué corrigió la validación (para debug y evals)

    @property
    def out_of_scope(self) -> bool:
        return not self.domains

    def to_dict(self) -> dict:
        return asdict(self)


def _canonical_domain(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    for d in DOMAINS:
        if value.strip().lower() == d.lower():
            return d
    return None


def validate_route(raw: object, query: str) -> Route:
    """De la salida cruda del LLM (str JSON o dict) a una `Route` segura de usar."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError as e:
            raise RouterError(f"La salida del router no es JSON: {e}") from None
    if not isinstance(raw, dict):
        raise RouterError("La salida del router no es un objeto JSON")

    notes: list[str] = []
    raw_tasks = raw.get("tasks") if isinstance(raw.get("tasks"), list) else []
    candidates = list(raw.get("domains") or []) if isinstance(raw.get("domains"), list) else []
    candidates += [t.get("domain") for t in raw_tasks if isinstance(t, dict)]

    domains: list[str] = []
    for value in candidates:
        d = _canonical_domain(value)
        if d is None:
            notes.append(f"dominio descartado: {value!r}")
        elif d not in domains:
            domains.append(d)

    action = raw.get("action")
    if action not in ACTIONS:
        notes.append(f"acción desconocida {action!r} → none")
        action = "none"
    if action in ("ticket_status", "create_ticket") and not domains:
        domains = [DEFAULT_TICKET_DOMAIN]
        notes.append(f"{action} sin dominio → {DEFAULT_TICKET_DOMAIN}")

    ticket_domain = None
    if action == "create_ticket":
        ticket_domain = _canonical_domain(raw.get("ticket_domain"))
        if ticket_domain not in domains:
            notes.append(f"ticket_domain {raw.get('ticket_domain')!r} → {domains[0]}")
            ticket_domain = domains[0]

    tasks: dict[str, str] = {}
    for t in raw_tasks:
        if isinstance(t, dict) and (d := _canonical_domain(t.get("domain"))) in domains:
            text = t.get("task")
            if isinstance(text, str) and text.strip() and d not in tasks:
                tasks[d] = text.strip()[:500]
    for d in domains:
        if d not in tasks:
            tasks[d] = query
            notes.append(f"{d} sin task → consulta completa")

    reason = raw.get("reason") if isinstance(raw.get("reason"), str) else ""
    return Route(domains, action, tasks, reason[:300], ticket_domain, notes)


@dataclass
class RouterRun:
    route: Route
    steps: list[LLMStep]

    @property
    def cost_usd(self) -> float:
        return sum(s.cost_usd for s in self.steps)


class Router:
    def __init__(self, model: ChatModel, prompt: str = "router_v2"):
        self.model = model
        self.prompt = load_prompt(prompt)

    def route(self, query: str) -> RouterRun:
        items = [user_message(self.prompt.render_user(query=query))]
        steps: list[LLMStep] = []
        last_error = ""
        for _ in range(ROUTER_RETRIES + 1):
            step = call_with_backoff(self.model, self.prompt.render_system(), items, [],
                                     max_output_tokens=ROUTER_MAX_OUTPUT_TOKENS, json_schema=ROUTE_SCHEMA)
            steps.append(step)
            try:
                return RouterRun(validate_route(step.text, query), steps)
            except RouterError as e:
                last_error = str(e)
                items = items + step.output_items + [user_message(
                    f"[Control del sistema] Tu salida no es válida ({e}). Devolvé solo el JSON pedido.")]
        raise RouterError(f"{last_error} (después de {len(steps)} intentos)", steps)
