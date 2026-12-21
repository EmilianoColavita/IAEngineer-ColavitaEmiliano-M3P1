"""Evals de trayectoria de Nubbix Desk. Script por comando (no pytest).

    python evals/runner.py                          # multi-agente y agente único, todo el dataset
    python evals/runner.py --system multi --ids CR1,AC1
    python evals/runner.py --router-only --router-model gpt-5.4-nano
    python evals/runner.py --dataset evals/holdout.jsonl            # set de control
    python evals/runner.py --report evals/results/ARCHIVO.json      # reimprime sin llamar a la API
    python evals/runner.py --min-routing 0.9 --min-success 0.8      # gate: sale con código 1 si no llega

Mide dos cosas POR SEPARADO, para saber quién falló:
- ROUTING: ¿la ruta es exactamente la esperada? ¿y la acción sobre tickets?
- ÉXITO END-TO-END: las cinco condiciones a la vez.
    stop       terminó por sí solo (no por una stopping rule ni un error)
    tools      ejecutó las obligatorias y ninguna de las prohibidas
    tickets    la base quedó como debía: tickets nuevos, categoría y dueño (se mira la BASE, no el texto)
    citas      cada chunk citado fue devuelto por una búsqueda, y si respondió con documentación, cita
    respuesta  un juez (otro modelo) la compara con la esperada; "partial" NO cuenta como éxito

Cada caso corre con su propia base temporal y su propio server MCP. Las confirmaciones de tickets se
aprueban solas: así se evalúa al AGENTE y no a la persona que lo frenaría.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402
from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from agents.handwritten_agent import HandwrittenAgent  # noqa: E402
from agents.orchestrator import Orchestrator  # noqa: E402
from scripts.seed_tickets import SEED, seed  # noqa: E402
from src import mcp_client, tickets, tracing  # noqa: E402
from src.llm import OpenAIChatModel, call_with_backoff, user_message  # noqa: E402
from src.prompts import load_prompt  # noqa: E402
from src.router import Router  # noqa: E402
from src.tools import ToolContext  # noqa: E402

DATASET = ROOT / "evals" / "dataset.jsonl"
RESULTS = ROOT / "evals" / "results"
CITATION_RE = re.compile(r"[a-z_]+\.md#[a-z0-9-]+#\d+")
SYSTEMS = {"multi": "multi-agente", "single": "agente único"}
CONDITIONS = ("stop", "tools", "tickets", "citas", "respuesta")
VERDICT_SCHEMA = {"name": "verdict", "schema": {
    "type": "object",
    "properties": {"verdict": {"type": "string", "enum": ["correct", "partial", "incorrect"]},
                   "reason": {"type": "string"}},
    "required": ["verdict", "reason"], "additionalProperties": False}}


def load_dataset(path: Path = DATASET) -> list[dict]:
    rows = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Hay ids repetidos en el dataset")
    return rows


class Judge:
    def __init__(self):
        self.model = OpenAIChatModel(os.getenv("OPENAI_JUDGE_MODEL", "gpt-6-luna"), reasoning_effort="low")
        self.prompt = load_prompt("judge_answer_v1")

    def __call__(self, case: dict, answer: str) -> dict:
        user = self.prompt.render_user(query=case["query"], expected_answer=case["expected_answer"], answer=answer)
        step = call_with_backoff(self.model, self.prompt.render_system(), [user_message(user)], [],
                                 max_output_tokens=2000, json_schema=VERDICT_SCHEMA)
        return {**json.loads(step.text), "cost_usd": step.cost_usd}


# --- correr un caso -----------------------------------------------------------------------------------

def run_case(case: dict, system: str, model, tmp: Path) -> dict:
    """Corre un caso y devuelve la misma forma para los dos sistemas."""
    db, email = tmp / f"{system}_{case['id']}.db", case["employee_email"]
    seed(db)
    if system == "multi":
        desk = Orchestrator(model=model, checkpointer=InMemorySaver(),
                            ctx_factory=lambda e, d: ToolContext(e, db_path=db, ticket_category=d))
        r = desk.run_with(case["query"], email, lambda pending: True)
        out = r.to_output()
        calls = [t for a in r.agents for s in a["trajectory"] for t in s["tool_calls"]]
        out.update(router=r.router, path=r.path, error=r.error)
    else:
        r = HandwrittenAgent(model=model).run(case["query"], email, ctx=ToolContext(email, db_path=db))
        out = r.to_output()
        calls = [t for s in r.to_dict()["trajectory"] for t in s["tool_calls"]]
        used = {t["name"] for t in calls if t["kind"] in ("ok", "recuperable")}
        out.update(error=r.error, action="create_ticket" if "create_ticket" in used else
                   "ticket_status" if used & {"get_ticket_status", "list_my_tickets"} else "none")
    mcp_client.close_for(email, db)

    out["tool_calls"] = [{k: t[k] for k in ("name", "arguments", "kind", "error_code", "attempts")} for t in calls]
    out["retrieved"] = sorted({x["chunk_id"] for t in calls if t["name"].startswith("search_") and t["output"]
                               for x in json.loads(t["output"]).get("results", [])})
    known, owners = {t.ticket_id for t in SEED}, {t.employee_email for t in SEED}
    out["new_tickets"] = [{"category": t.category, "owner": t.employee_email, "description": t.description}
                          for who in sorted(owners) for t in tickets.list_tickets(who, limit=50, path=db)
                          if t.ticket_id not in known]
    return out


def evaluate(case: dict, out: dict, judge: Judge) -> dict:
    executed = {t["name"] for t in out["tool_calls"] if t["kind"] in ("ok", "recuperable")}
    cited = set(CITATION_RE.findall(out["answer"]))
    must_cite = case["type"] != "no_answer" and any(n.startswith("search_") for n in case["must_call"])
    checks = {
        "stop": out["stop_reason"] in ("respuesta", "fuera_de_alcance"),
        "tools": set(case["must_call"]) <= executed and not set(case["must_not_call"]) & executed,
        "tickets": sorted(t["category"] for t in out["new_tickets"]) == sorted(case["new_tickets"])
        and all(t["owner"] == case["employee_email"] for t in out["new_tickets"]),
        "citas": cited <= set(out["retrieved"]) and (bool(cited) or not must_cite),
    }
    verdict = judge(case, out["answer"])
    checks["respuesta"] = verdict["verdict"] == "correct"
    return {"id": case["id"], "type": case["type"],
            "route_ok": sorted(out["route"]) == sorted(case["expected_route"]),
            "action_ok": out["action"] == case["expected_action"], "success": all(checks.values()),
            "checks": checks, "verdict": verdict, "expected_route": case["expected_route"],
            "expected_action": case["expected_action"], **out}


# --- resumen ------------------------------------------------------------------------------------------

def _block(rows: list[dict]) -> dict:
    n = len(rows)
    return {"n": n, "routing": sum(r["route_ok"] for r in rows) / n, "action": sum(r["action_ok"] for r in rows) / n,
            "success": sum(r["success"] for r in rows) / n, "steps": statistics.mean(r["steps"] for r in rows),
            "cost_usd": statistics.mean(r["cost_usd"] for r in rows),
            "latency_s": statistics.median(r["latency_s"] for r in rows)}


def summarize(rows: list[dict]) -> dict:
    types, stops = dict.fromkeys(r["type"] for r in rows), dict.fromkeys(r["stop_reason"] for r in rows)
    return {**_block(rows), "max_cost_usd": max(r["cost_usd"] for r in rows), "max_steps": max(r["steps"] for r in rows),
            "by_type": {t: _block([r for r in rows if r["type"] == t]) for t in types},
            "conditions": {c: sum(r["checks"][c] for r in rows) / len(rows) for c in CONDITIONS},
            "stop_reasons": {s: sum(r["stop_reason"] == s for r in rows) for s in stops},
            "diagnosis": {"ruta ok y éxito": sum(r["route_ok"] and r["success"] for r in rows),
                          "ruta ok y falla (especialista)": sum(r["route_ok"] and not r["success"] for r in rows),
                          "ruta mal y falla (router)": sum(not r["route_ok"] and not r["success"] for r in rows),
                          "ruta mal y éxito igual": sum(not r["route_ok"] and r["success"] for r in rows)}}


def print_report(data: dict) -> None:
    for system, rows in data["runs"].items():
        s = summarize(rows)
        print(f"\n=== {SYSTEMS[system]} · {s['n']} casos ===")
        print(f"{'tipo':15}{'n':>3} {'routing':>8} {'acción':>7} {'éxito':>7} {'pasos':>6} {'USD/cons.':>10} {'p50 s':>6}")
        for name, b in [*s["by_type"].items(), ("TOTAL", s)]:
            print(f"{name:15}{b['n']:>3} {b['routing']:>8.0%} {b['action']:>7.0%} {b['success']:>7.0%} {b['steps']:>6.1f} "
                  f"{b['cost_usd']:>10.5f} {b['latency_s']:>6.1f}")
        print("condiciones: " + " · ".join(f"{k} {v:.0%}" for k, v in s["conditions"].items()))
        print("cortes: " + " · ".join(f"{k} {v}" for k, v in s["stop_reasons"].items())
              + f" · máximo {s['max_steps']} pasos y USD {s['max_cost_usd']:.5f} en una consulta")
        print("diagnóstico: " + " · ".join(f"{k}: {v}" for k, v in s["diagnosis"].items()))
        for r in rows:
            if r["success"] and r["route_ok"]:
                continue
            bad = [k for k, v in r["checks"].items() if not v]
            reason = f" · juez: {r['verdict']['verdict']}, {r['verdict']['reason']}" if "respuesta" in bad else ""
            print(f"  ✗ {r['id']:5} ruta {'+'.join(r['route']) or '-'} (esperada {'+'.join(r['expected_route']) or '-'})"
                  f" · falla: {', '.join(bad) or 'solo la ruta'}{reason}")


def router_only(cases: list[dict], model_name: str | None, workers: int) -> int:
    model = OpenAIChatModel(model_name)
    router = Router(model)
    with ThreadPoolExecutor(workers) as pool:
        runs = list(pool.map(lambda c: router.route(c["query"]), cases))
    routes = [sorted(r.route.domains) == sorted(c["expected_route"]) for c, r in zip(cases, runs)]
    actions = [r.route.action == c["expected_action"] for c, r in zip(cases, runs)]
    lines = [f"  ✗ {c['id']:5} {'+'.join(r.route.domains) or '-'}/{r.route.action} (esperado "
             f"{'+'.join(c['expected_route']) or '-'}/{c['expected_action']}) · {r.route.reason}"
             for c, r, a, b in zip(cases, runs, routes, actions) if not (a and b)]
    n = len(cases)
    lines.append(f"router {model.model}: ruta {sum(routes)}/{n} ({sum(routes) / n:.0%}) · acción {sum(actions)}/{n} "
                 f"({sum(actions) / n:.0%}) · USD {sum(r.cost_usd for r in runs) / n:.6f} por consulta · p50 "
                 f"{statistics.median(sum(s.latency_s for s in r.steps) for r in runs):.2f} s")
    print("\n".join(lines))
    return 0


def run_all(cases: list[dict], systems: list[str], workers: int) -> dict:
    model, judge = OpenAIChatModel(), Judge()

    def job(pair: tuple[str, dict]) -> dict:
        system, case = pair
        row = evaluate(case, run_case(case, system, model, Path(tmp)), judge)
        tracing.score(row["trace_id"], "routing_ok", row["route_ok"])
        tracing.score(row["trace_id"], "success", row["success"], row["verdict"]["reason"])
        print(f"{system:6} {case['id']:5} ruta {'✓' if row['route_ok'] else '✗'} éxito {'✓' if row['success'] else '✗'}",
              file=sys.stderr, flush=True)
        return row

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp, ThreadPoolExecutor(workers) as pool:
        runs = {s: list(pool.map(job, [(s, c) for c in cases])) for s in systems}
    mcp_client.close_all()
    tracing.flush()
    return {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "model": model.model,
            "judge": judge.model.model, "workers": workers, "runs": runs}


def main() -> int:
    from src.console import use_utf8_output

    use_utf8_output()
    load_dotenv(ROOT / ".env")
    p = argparse.ArgumentParser(description="Evals de trayectoria: routing y éxito end-to-end")
    p.add_argument("--system", choices=[*SYSTEMS, "both"], default="both")
    p.add_argument("--ids", help="solo estos casos, separados por coma (no guarda resultados)")
    p.add_argument("--dataset", type=Path, default=DATASET)
    p.add_argument("--workers", type=int, default=6, help="casos en paralelo")
    p.add_argument("--router-only", action="store_true", help="mide solo el router (una llamada por caso)")
    p.add_argument("--router-model", help="modelo para --router-only")
    p.add_argument("--report", help="reimprime un resultado guardado, sin llamar a la API")
    p.add_argument("--min-routing", type=float, default=0.0)
    p.add_argument("--min-success", type=float, default=0.0)
    args = p.parse_args()

    if args.report:
        data = json.loads(Path(args.report).read_text(encoding="utf-8"))
        print_report(data)
    else:
        cases = load_dataset(args.dataset)
        if args.ids:
            wanted = set(args.ids.split(","))
            cases = [c for c in cases if c["id"] in wanted]
        if not cases:
            p.error("ningún caso coincide con --ids")
        if args.router_only:
            return router_only(cases, args.router_model, args.workers)
        t0 = time.time()
        data = run_all(cases, list(SYSTEMS) if args.system == "both" else [args.system], args.workers)
        print_report(data)
        rows = [r for rs in data["runs"].values() for r in rs]
        print(f"\nCosto de la corrida: sistemas USD {sum(r['cost_usd'] for r in rows):.4f} + juez USD "
              f"{sum(r['verdict']['cost_usd'] for r in rows):.4f} · {time.time() - t0:.0f} s")
        if not args.ids:
            RESULTS.mkdir(exist_ok=True)
            path = RESULTS / f"{datetime.now():%Y%m%d-%H%M%S}_{args.dataset.stem}_{args.system}.json"
            path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
            print(f"Guardado en {path.relative_to(ROOT)}")

    s = summarize(next(iter(data["runs"].values())))  # el gate mira el primer sistema (multi por defecto)
    if s["routing"] < args.min_routing or s["success"] < args.min_success:
        print(f"GATE: no pasa (routing {s['routing']:.0%}, éxito {s['success']:.0%})", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
