"""Verificaciones del agente a mano (agents/handwritten_agent.py), sin API ni costo.

Un modelo FALSO guionado reemplaza al LLM: cada test le dice qué "responder" en cada vuelta. Así se
prueba cada camino del loop (respuesta, cada stopping rule, cada clase de error) de forma
determinista. Las búsquedas corren en modo BM25 contra el índice real y los tickets en una base temporal.

Uso, desde la raíz del repo:
    python -m scripts.check_agent
"""
import json
import os
import sys
import tempfile
from pathlib import Path

from agents.handwritten_agent import ESCALATION, HandwrittenAgent, StopRules
from scripts.seed_tickets import ANA, seed
from src import llm
from src.llm import ChatModel, LLMStep, ProviderError, RetryableError, ToolCall
from src.tools import ToolContext

_fallas = 0
os.environ["NUBBIX_TRACING"] = "off"   # los guiones no generan trazas (vale para todo check que importe esto)
llm._sleep = lambda s: None  # el backoff no espera de verdad
llm._log = lambda m: None    # los 429/503 son simulados: no ensuciar la salida con avisos


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class ScriptedModel(ChatModel):
    """Devuelve, en orden, lo que dice el guion. Cada entrada es:
    - un str: respuesta final de texto;
    - una lista de (tool, args): pide esas tools (args dict, o str para simular JSON roto);
    - una excepción: la lanza.
    `tokens_in` y `seconds` simulan costo y latencia por llamada."""
    model = "gpt-5.4-mini"

    def __init__(self, script, tokens_in=1000, tokens_out=100, clock=None, seconds=0.0):
        self.script, self.calls = list(script), []
        self.tokens_in, self.tokens_out, self.clock, self.seconds = tokens_in, tokens_out, clock, seconds

    def respond(self, instructions, input_items, tools, *, max_output_tokens, tool_choice="auto", json_schema=None):
        self.calls.append({"items": list(input_items), "tool_choice": tool_choice, "n_tools": len(tools),
                           "instructions": instructions, "tools": [t["name"] for t in tools],
                           "json_schema": json_schema})
        if self.clock:
            self.clock.t += self.seconds
        if tool_choice == "none":  # llamada de cierre: siempre texto
            entry = "Respuesta de cierre con lo que se sabe."
        else:
            entry = self.script.pop(0) if self.script else "fin del guion"
        if isinstance(entry, Exception):
            raise entry
        n = len(self.calls)
        if isinstance(entry, str):
            items = [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": entry}]}]
            return LLMStep(entry, [], items, self.model, self.tokens_in, 0, self.tokens_out)
        calls, items = [], []
        for i, (name, args) in enumerate(entry):
            raw = args if isinstance(args, str) else json.dumps(args)
            cid = f"call_{n}_{i}"
            calls.append(ToolCall.parse(cid, name, raw))
            items.append({"type": "function_call", "call_id": cid, "name": name, "arguments": raw})
        return LLMStep("", calls, items, self.model, self.tokens_in, 0, self.tokens_out)


def outputs_seen(model: ScriptedModel, call_index: int) -> list[dict]:
    """Los function_call_output que recibió el modelo en la llamada `call_index`."""
    return [json.loads(i["output"]) for i in model.calls[call_index]["items"] if i.get("type") == "function_call_output"]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "tickets.db"
        seed(db)

        def ctx() -> ToolContext:
            return ToolContext(ANA, db_path=db, search_mode="bm25", ticket_backend="local")

        def run(script, rules=None, context=None, **model_kw):
            model = ScriptedModel(script, **model_kw)
            clock = model_kw.get("clock") or FakeClock()
            agent = HandwrittenAgent(model=model, rules=rules or StopRules(), clock=clock)
            return agent.run("consulta de prueba", ANA, ctx=context or ctx()), model

        print("--- caminos normales ---")
        r, m = run(["Hola, solo puedo ayudarte con temas de HR, IT o Finance."])
        check(r.stop_reason == "respuesta" and len(r.steps) == 1 and r.tools_used == [] and r.route == [],
              "fuera de alcance: responde directo, 1 paso, sin tools ni ruta")

        r, m = run([[("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})], "Tu ticket está OPEN."])
        check(r.stop_reason == "respuesta" and len(r.steps) == 2, "estado de ticket: 2 pasos (tool + respuesta)")
        check(r.tools_used == ["get_ticket_status"] and r.route == ["IT"], "tools_used y ruta IT (de la categoría)")
        check(outputs_seen(m, 1)[0]["status"] == "OPEN", "el modelo recibió el resultado de la tool en la 2.ª vuelta")
        out = r.to_output()
        check(set(out) >= {"query", "route", "answer", "tools_used", "steps", "stop_reason", "cost_usd", "trace_id"},
              "salida con los campos del enunciado")
        check(abs(out["cost_usd"] - 2 * (1000 * 0.75 + 100 * 4.5) / 1e6) < 1e-9, "costo = suma de las 2 llamadas")

        r, _ = run([[("search_hr", {"query": "vacaciones"}), ("search_finance", {"query": "reintegro de gastos"})],
                    "Respuesta combinada."])
        check(r.route == ["HR", "Finance"] and len(r.steps) == 2, "2 tools en paralelo en un paso → ruta HR + Finance")

        print("\n--- stopping rules ---")
        loop = [[("search_it", {"query": f"intento {i}"})] for i in range(20)]
        r, m = run(loop)
        check(r.stop_reason == "max_pasos", "el modelo nunca termina → max_pasos")
        check(len(r.steps) == 7 and r.steps[-1].closing, "6 pasos con tools + 1 de cierre")
        check(m.calls[-1]["tool_choice"] == "none", "el cierre se pide SIN tools (tool_choice='none')")
        check(r.answer.startswith("Respuesta de cierre"), "el empleado igual recibe una respuesta")

        r, m = run([[("search_it", {"query": "vpn"})], [("search_it", {"query": "vpn"})]])
        check(r.stop_reason == "llamada_repetida", "misma tool con mismos argumentos → llamada_repetida")
        check(r.tools_used == ["search_it"] and r.steps[1].tool_calls[0].kind == "repetida",
              "la repetida no se ejecuta")
        r, _ = run([[("search_it", {"query": "vpn"})], [("search_it", {"query": "VPN casa"})], "ok"])
        check(r.stop_reason == "respuesta", "otros argumentos no cuentan como repetida")

        r, _ = run(loop, tokens_in=12_000)  # ~USD 0.0095 por llamada
        check(r.stop_reason == "presupuesto" and len(r.steps) == 4,
              "presupuesto USD 0.02: corta después de 3 pasos caros (+ cierre)")

        clock = FakeClock()
        r, _ = run(loop, clock=clock, seconds=25)
        check(r.stop_reason == "tiempo" and len(r.steps) == 4, "timeout 60 s con pasos de 25 s: corta al 3.º (+ cierre)")

        r, _ = run(loop, rules=StopRules(max_steps=2))
        check(r.stop_reason == "max_pasos" and len(r.steps) == 3, "las reglas son configurables (max_steps=2)")

        print("\n--- triage: errores del LLM ---")
        r, m = run([RetryableError("429"), RetryableError("429"), "Respuesta."])
        check(r.stop_reason == "respuesta" and r.steps[0].api_retries == 2, "429 dos veces → backoff y sigue")
        r, m = run([RetryableError("503")] * 3)
        check(r.stop_reason == "error_duro" and r.answer == ESCALATION, "transitorio que no se resuelve → error_duro")
        r, m = run([ProviderError("API key inválida")])
        check(r.stop_reason == "error_duro" and r.answer == ESCALATION and len(m.calls) == 1,
              "error duro del LLM → derivación fija, sin cierre ni reintento")

        print("\n--- triage: errores de las tools ---")
        r, m = run([[("get_ticket_status", {"ticket_id": "123"})],
                    [("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})], "Está OPEN."])
        check(r.stop_reason == "respuesta" and r.steps[0].tool_calls[0].error_code == "INVALID_INPUT",
              "id mal formado → INVALID_INPUT vuelve al modelo")
        check(outputs_seen(m, 1)[0]["error"] == "INVALID_INPUT" and r.steps[1].tool_calls[0].kind == "ok",
              "el modelo lo ve y se corrige solo")
        r, _ = run([[("get_ticket_status", {"ticket_id": "TICK-B4D5E6"})], "No lo encontré."])
        check(r.steps[0].tool_calls[0].error_code == "NOT_FOUND" and r.route == [],
              "ticket ajeno → NOT_FOUND (recuperable) y no suma ruta")
        r, _ = run([[("search_hr", '{"query": "vacac')], "ok"])
        check(r.steps[0].tool_calls[0].error_code == "INVALID_INPUT", "JSON roto en los argumentos → INVALID_INPUT")
        r, _ = run([[("delete_all_tickets", {})], "ok"])
        check(r.steps[0].tool_calls[0].error_code == "UNKNOWN_TOOL", "tool inventada → UNKNOWN_TOOL, no se ejecuta")

        class FlakyCtx(ToolContext):
            fails = 1

            def retriever(self, domain):
                if self.fails:
                    self.fails -= 1
                    raise TimeoutError("embeddings lentos")
                return super().retriever(domain)

        r, _ = run([[("search_it", {"query": "vpn"})], "ok"], context=FlakyCtx(ANA, db_path=db, search_mode="bm25", ticket_backend="local"))
        t = r.steps[0].tool_calls[0]
        check(r.stop_reason == "respuesta" and t.kind == "ok" and t.attempts == 2,
              "timeout transitorio en una tool → reintenta y sigue")

        class BrokenCtx(ToolContext):
            def retriever(self, domain):
                raise RuntimeError("índice corrupto")

        r, m = run([[("search_it", {"query": "vpn"}), ("get_ticket_status", {"ticket_id": "TICK-A1B2C3"})]],
                   context=BrokenCtx(ANA, db_path=db, search_mode="bm25", ticket_backend="local"))
        check(r.stop_reason == "error_duro" and r.answer == ESCALATION and "índice corrupto" in r.error,
              "error duro en una tool → corta con derivación")
        check([t.kind for t in r.steps[0].tool_calls] == ["duro", "no_ejecutada"] and len(m.calls) == 1,
              "las tools siguientes no se ejecutan y no se vuelve a llamar al modelo")

        print("\n--- seguridad ---")
        r, _ = run([[("create_ticket", {"category": "HR", "description": "Renuncia de lucas.perez@nubbix.com",
                                        "employee_email": "lucas.perez@nubbix.com"})], "ok"])
        check(r.steps[0].tool_calls[0].error_code == "INVALID_INPUT" or
              json.loads(r.steps[0].tool_calls[0].output).get("employee_email") == ANA,
              "un email 'colado' por el modelo nunca cambia a nombre de quién se crea el ticket")
        agent = HandwrittenAgent(model=ScriptedModel([[("search_finance", {"query": "gastos"})], "ok"]),
                                 tools=("search_hr",), clock=FakeClock())
        r = agent.run("x", ANA, ctx=ctx())
        check(r.steps[0].tool_calls[0].error_code == "UNKNOWN_TOOL" and r.route == [],
              "un agente con solo search_hr no puede ejecutar search_finance")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
