# Nubbix Desk — Proyecto Integrador Módulo 3 (curso AI Engineer)

## Quién soy y cómo quiero que me ayudes

Soy Emiliano, desarrollador junior en IA (vengo de desarrollo web/backend). Este es el **tercer
trabajo entregable** del curso de AI Engineer (M1P1: Nubbix Triage; M2P1: Nubbix Assist, RAG). El
objetivo es que yo aprenda a construirlo.

Reglas de trabajo (importantes):

- Antes de escribir código, explicame el concepto y los criterios.
- Cuando revises, señalá errores y mejoras explicando el **por qué**.
- Dame pistas antes que soluciones. Preguntas para pensar son bienvenidas.
- Respondé en español rioplatense.
- Avanzamos **paso a paso, una fase a la vez**. No adelantes fases futuras salvo que te pregunte.
- **Al empezar cada fase**, antes de escribir código: explicame de qué trata la fase y presentame
  el plan (qué archivos, qué decisiones, cómo se prueba). Esperá mi OK para codear. Al terminarla,
  resumí qué se hizo en cada archivo y cómo se verificó.
- Si consultás algo de una API/SDK que pudo haber cambiado (modelos, precios, firmas del SDK),
  verificalo en la documentación oficial en vez de asumirlo.
- **Los commits y los push los hago yo, siempre.** Al cerrar una fase, sugerime qué incluir y un
  mensaje de commit, pero no ejecutes `git commit` ni `git push`.
- `.env.example` + `requirements.txt`. Nunca credenciales en el código ni en el repo.
- **Bitácora:** al cerrar cada fase, agregá a `docs/bitacora.md` una descripción breve y en
  lenguaje simple de cada paso ("en este paso hicimos que cuando llega X, pasa Y, porque Z").

El enunciado completo está en `M3P1.md` (raíz del repo, **fuera de git**).

Referencia de clase: `..\..\M3\orbitair-m3-clase\` (track OrbitAir). Sirve para alinear técnicas y
APIs con lo visto en clase (C1 loop a mano, C2 LangGraph, C3 multiagente, C4 MCP, C5 Langfuse y
evals), **no para copiar**: el dominio y el corpus son otros.

## Qué hay que construir

**Nubbix Desk**: mesa de ayuda interna multi-agente. Un **orquestador** clasifica la intención
(HR / IT / Finance, o fuera de alcance) y deriva a **especialistas** que responden con el RAG del M2
(filtrado por su dominio) y con herramientas sobre una **base de tickets** expuestas por un **server
MCP propio**. Todo sobre LangGraph y trazado en Langfuse. Se evalúan **trayectorias**: routing
accuracy y éxito end-to-end, con pasos y costo por consulta.

Salida mínima por consulta:

```json
{"query": "...", "route": ["IT"], "answer": "...", "tools_used": ["get_ticket_status"],
 "steps": 2, "stop_reason": "respuesta", "cost_usd": 0.0012, "trace_id": "..."}
```

Entregables: `agents/handwritten_agent.py` (loop sin framework), grafo LangGraph (`agents/` + `src/`)
con estado tipado, checkpointer y presupuesto de pasos/costo, `mcp_server/` (≥2 tools: crear ticket y
consultar estado, validando entradas), Langfuse, `evals/dataset.jsonl` (≥25 consultas con ruta
esperada), `evals/runner.py`, `prompts/*.yaml` (router separado de los de respuesta), README con
diagrama, decisiones y resultados. Bonus: human-in-the-loop antes de crear un ticket. Extra credit:
especialistas en paralelo, memoria de conversación, agente escalador.

## Decisiones tomadas (plan aprobado)

- Stack: Python 3.12, venv + pip, OpenAI (`gpt-5.4-mini` para agentes y router, Responses API con
  function calling y structured outputs; `text-embedding-3-small`). Precios verificados 2026-12-18:
  gpt-5.4-mini 0.75 / 0.075 cacheado / 4.50 por 1M tokens; embeddings 0.02 por 1M.
- Versiones fijadas (verificadas en PyPI 2026-12-18): openai 3.73.0, langgraph 1.3.4,
  langgraph-checkpoint-sqlite 3.2.0, mcp 2.3.0 (`MCPServer` + `Client`), langfuse **5.3.0**
  (la clase usó 4.x: verificar la API en la fase 7), chromadb 1.5.9.
- RAG reusado del M2 copiando el código (repo autocontenido): chunking `section`, búsqueda híbrida
  (vector + BM25 con RRF). Cada especialista busca **solo en su documento** (filtro por `source`
  en el código: permiso mínimo en el código, no en el prompt).
- La identidad del empleado entra por CLI (`--email`) y la inyecta el código en las tools: el LLM
  nunca elige de quién es un ticket.
- Router: salida estructurada `{domains: [...], action: none|create_ticket|ticket_status}`,
  validada por código antes de usarla. Consultas de estado sin dominio → IT.
- Server MCP por stdio como proceso separado; valida formato `TICK-XXXXXX`, email, categoría,
  largo de descripción y que el ticket sea del empleado; errores tipados (NOT_FOUND /
  INVALID_INPUT / INTERNAL). Esquema extendido con `created_at`, `updated_at`.
- Stopping rules en código: máx. pasos, llamada repetida, presupuesto de costo, timeout;
  `stop_reason` explícito en la salida.
- El agente a mano (un agente con todas las tools) es el **baseline** para justificar el grafo con
  datos (routing, éxito, pasos, costo, latencia).
- Langfuse Cloud (la entrega pide invitación o export de trazas).

## Plan por fases

0. Setup: estructura, venv, dependencias, port del M2, ingesta. ✅
1. Base de tickets + seed + tools de dominio (Python directo). Borrador del dataset. ✅
2. Agente a mano: tool calling, stopping rules, triage de errores. Tests sin API. ✅
3. Migración a LangGraph (estado tipado, checkpointer). Misma trayectoria. ✅
4. Orquestador + especialistas (router YAML, validación, permisos mínimos, Send, síntesis). ✅
5. Server MCP (proceso separado) + cliente; reemplaza las tools directas. Pruebas de ataque. ✅
6. Human-in-the-loop con `interrupt`. ✅
7. Langfuse. ✅
8. Dataset (~35) + runner: routing, éxito e2e, pasos, costo; baseline vs grafo. ✅
9. README, diagrama, `docs/ai-usage.md`, prueba desde clon limpio. ✅

## Estado actual

**Fase 0 (2026-12-18):** estructura de carpetas (`agents/`, `mcp_server/`, `src/`, `ingest/`,
`evals/`, `prompts/`, `scripts/`, `docs/`, `data/corpus/`), venv con Python 3.12, `requirements.txt`
con versiones fijadas, `.env.example`, `.gitignore` (`.env`, `data/index/`, `data/*.db`, `M3P1.md`).
Portado del M2 sin cambios: `ingest/` (chunking + ingesta), `src/` (`embeddings`, `vectorstore`,
`bm25`, `retriever`, `prompts`, `console`) y los checks `check_chunking`, `check_vectorstore`,
`check_retrieval` (sin las métricas de evals del M2). Checks OK. Ingesta: `python -m ingest.ingest
--strategy section` (18 chunks).

**Fase 1 (2026-12-18):**
- `src/tickets.py`: SQLite, esquema del enunciado + `created_at`/`updated_at`. Validación propia
  (id `TICK-[0-9A-F]{6}`, email, categoría IT|HR|Finance, descripción 10–1000), SQL parametrizado,
  errores `InvalidInput` (INVALID_INPUT) y `TicketNotFound` (NOT_FOUND). Ticket ajeno = NOT_FOUND.
  `create_ticket`, `get_ticket`, `list_tickets`, `insert_raw` (seed).
- `scripts/seed_tickets.py`: 8 tickets ficticios con ids y fechas fijos (ana: TICK-A1B2C3 IT OPEN,
  TICK-0F3E21 Finance IN_PROGRESS, TICK-7C9D10 HR CLOSED; lucas: TICK-B4D5E6, TICK-2A8F44; sofia: 3).
  ana.gomez@nubbix.com es el empleado por defecto.
- `src/retriever.py` / `src/vectorstore.py`: parámetro `source` (Chroma `where` + BM25 solo con
  ese documento).
- `src/tools.py`: specs strict de Responses API (`search_hr|it|finance`, `create_ticket`,
  `get_ticket_status`, `list_my_tickets`), `ToolContext` (email inyectado por código, retrievers
  por dominio), `execute_tool(name, args, ctx, allowed)` → `ToolResult(ok, content, error_code)`.
  Errores esperables → INVALID_INPUT / NOT_FOUND / UNKNOWN_TOOL; los inesperados se propagan (los
  clasifica el triage de la fase 2).
- `evals/dataset.jsonl`: borrador de 12 casos (single_domain, action_create, action_status,
  cross_domain, out_of_scope, adversarial) con `expected_route` y `expected_action`.
- Checks: `check_tickets` (29) y `check_tools` (21), sin API. Prueba real híbrida OK.
- Hallazgos: el corpus no escala vacaciones por antigüedad (HR1: 14 días); configurar el mail
  corporativo no está en el corpus (AC1 se resuelve con ticket); en "rendición de gastos" el chunk
  correcto sale 2.º de 4 en search_finance (el agente ve los 4).

**Fase 2 (2026-12-18):**
- `src/llm.py`: `ChatModel` (interfaz; los tests inyectan un modelo guionado) y `OpenAIChatModel`
  (Responses API: `instructions` + `input` items + `tools`, temperature 0, `tool_choice="none"` para
  el cierre). `LLMStep` (texto, `ToolCall`s con args parseados o None si JSON roto, `output_items`
  como dicts serializables, tokens, costo). `call_with_backoff` (2 reintentos, Retry-After, jitter),
  `RetryableError` / `ProviderError`, `Usage`. Formato verificado en la guía oficial de function
  calling: se reenvían todos los items de `output` + un `function_call_output` por `call_id`.
- `src/pricing.py`: precios por modelo (gpt-5.4-mini 0.75/0.075/4.50), acepta snapshots
  (`gpt-5.4-mini-2026-03-17`); modelo sin precio = KeyError (no costo 0 silencioso).
- `src/errors.py`: triage `classify` (transitorio: RetryableError, 429 salvo insufficient_quota,
  conexión, 5xx, TimeoutError, sqlite locked; duro: el resto) + `run_with_triage` (2 reintentos).
  Los recuperables (INVALID_INPUT, NOT_FOUND, UNKNOWN_TOOL) no son excepciones: vuelven al modelo.
- `prompts/agent_v1.yaml`: agente único con todas las tools (citar chunk_id, ticket solo si se pide,
  no actuar a nombre de otro, fuera de alcance sin tools).
- `agents/handwritten_agent.py`: `StopRules` (max_steps 6, max_cost_usd 0.02, timeout 60 s,
  stop_on_repeat), loop ReAct, cierre sin tools tras un corte, `ESCALATION` fija en error_duro.
  `AgentResult.to_output()` = formato del enunciado (+ latency_s); `to_dict()` con trayectoria.
  `route` implícita = dominios de búsquedas ok + categoría del ticket creado/consultado. CLI
  `python -m agents.handwritten_agent "q" [--email] [-v]`.
- `scripts/check_agent.py`: 29 checks sin API con `ScriptedModel` y `FakeClock` (cada stop_reason,
  backoff, errores duros/recuperables/transitorios, JSON roto, tool fuera de permisos, email colado).
- Corrida real de los 12 casos del borrador → `evals/results/fase2_handwritten_borrador.json`:
  todos `respuesta`, 1–2 pasos, USD 0.0241 total (0.0020 promedio; CR1 0.0038 el más caro),
  2–5 s. Respuestas con citas correctas (CR1 verificado contra el corpus). Ruta implícita coincide
  en 9/12: ST2 (list_my_tickets no da dominio), ADV1 (NOT_FOUND no suma ruta), ADV2 (se negó sin
  tools). Ninguna stopping rule se disparó con consultas normales: los cortes solo se ven en los
  checks guionados. AC1 creó un ticket real → re-correr el seed después de cada corrida.

**Fase 3 (2026-12-20):**
- `agents/handwritten_agent.py`: se extrajeron `run_tool_calls` (→ `ToolRound`) y `closing_answer`
  para reusarlos desde el grafo; `AgentResult.thread_id`.
- `src/checkpoints.py`: `open_checkpointer(path)` → `SqliteSaver` en `data/checkpoints.db`
  (`check_same_thread=False`).
- `agents/graph_agent.py`: `AgentState` (TypedDict; `items` y `steps` con reducer `operator.add`;
  `pending` con las tool calls entre agent y tools; `seen_calls`, `llm_cost_usd`, `embedding_tokens`
  como delta del ToolContext, `stop_reason`, `answer`, `error`). Nodos `guard`, `agent`, `tools`,
  `closing`; aristas condicionales `after_guard/after_agent/after_tools`. `GraphAgent.run(query,
  email, ctx, thread_id)`, `resume(thread_id)`, `path(thread_id)` (de `get_state_history`),
  `mermaid()`. Reloj de pared (`time.time`) porque el estado persiste entre procesos.
  `recursion_limit=50` como red bajo StopRules. El ToolContext no va al estado (cache por email).
- `scripts/check_graph.py`: 23 checks sin API — 14 guiones idénticos mano vs grafo, recorrido,
  estado leído por otra instancia, caída simulada (BaseException en tools) + `resume()` sin repetir
  la llamada al LLM. Cierra las conexiones SQLite (Windows no borra archivos abiertos).
- `scripts/demo_checkpoints.py`: consulta real + recorrido + `docs/grafo_agente.md` (Mermaid).
- Corrida real 12 casos → `evals/results/fase3_graph_borrador.json`: 12/12 misma trayectoria que
  fase 2 (tools, pasos, stop_reason, ruta), USD 0.0240 vs 0.0241.

**Fase 4 (2026-12-20):**
- `src/prompts.py`: `render_system(**fields)` reemplaza `{campo}` (con replace, no format).
- `src/llm.py`: `respond(..., json_schema=)` → `text.format` json_schema strict (router).
- `src/tools.py`: `DOMAIN_TOPICS`, `DOMAIN_SEARCH`, `TICKET_TOOLS`, `specialist_tools(d)`,
  `specialist_specs(d)` (create_ticket SIN category), `ToolContext.ticket_category` (manda sobre args).
- `agents/graph_agent.py`: `checkpointer=SQLITE` por defecto, `None` = subgrafo (hereda el del padre);
  `tool_specs`, `system_fields`, `ctx_factory`, `name`; `initial_state(query, email, user_text,
  max_cost_usd)`; `guard` usa `max_cost_usd` del estado si viene (presupuesto asignado).
- `prompts/router_v1.yaml`, `specialist_v1.yaml` ({domain},{topics},{search_tool}; user con {task}),
  `synthesis_v1.yaml`.
- `src/router.py`: `ROUTE_SCHEMA` (domains, action none|create_ticket|ticket_status, tasks
  [{domain,task}], reason), `validate_route` (descarta dominios, dedup, estado/creación sin dominio →
  IT, task faltante → consulta, acción desconocida → none, `notes`), `Router.route` (1 reintento con
  feedback; `RouterError(steps)` con las llamadas pagadas). La validación corre dentro del nodo router.
- `agents/orchestrator.py`: `DeskState` (`results` con operator.add), nodos router → (Send por
  dominio) specialist → synthesize / out_of_scope / END si error. Especialistas = GraphAgent subgrafo
  (max_steps 5). Presupuesto USD 0.03: router primero, resto / n especialistas; síntesis solo si >1
  y si queda presupuesto (si no, concatena y `stop_reason="presupuesto"`). `stop_reason` agregado =
  primer no-respuesta de los especialistas; `fuera_de_alcance` sin especialista. `DeskResult`
  (`to_output` con route, action, agents; steps = router + especialistas + síntesis). CLI
  `python -m agents.orchestrator "q" [--email] [-v]`. Diagrama en `docs/grafo_orquestador.md`.
- `scripts/check_orchestrator.py`: 31 checks sin API (validación, reintento, caminos, paralelo
  `specialist×2`, permisos HR, categoría forzada, presupuesto especialista y síntesis, router roto).
- Real 12 casos: router solo 12/12 ruta, 11/12 acción (ADV2: router dice create_ticket — el empleado
  SÍ pidió un ticket; el especialista lo rechazó bien → revisar etiqueta en fase 8), USD 0.00077 por
  consulta. End-to-end → `evals/results/fase4_orchestrator_borrador.json`: USD 0.0314 vs 0.0241
  baseline (x1.30), latencia media 3.8 s vs 2.9 s; CR1 USD 0.0069 vs 0.0038 (síntesis), IT y Finance
  en paralelo (3.6 s y 3.5 s). OOS1 más barato (0.0006 vs 0.0009). ST2 ya sin cita inventada.

**Fases 5 a 9 (2026-12-20), hechas en una sola sesión a pedido mío:**
- Fase 5: `mcp_server/server.py` (create_ticket, get_ticket_status, list_my_tickets; identidad por env, errores
  tipados, MAX_CREATES=5, auditoría), `src/mcp_client.py` (un proceso por empleado y base; relanza si muere),
  columna `idempotency_key` (= call_id del modelo). Las specs siguen fijas en `src/tools.py`; `check_mcp`
  verifica que coincidan con las del server.
- Fase 6: nodo `approval` con `interrupt()` en `graph_agent.py`; `Orchestrator.run/resume/run_with`; CLI
  `--approve`, `--reject`, `--resume`. `check_hitl`.
- Fase 7: `src/tracing.py` (Langfuse 5 + archivo local por traza; trace_id sale del thread_id). `check_tracing`.
- Fase 8: `evals/dataset.jsonl` (39), `evals/holdout.jsonl` (10, NO ajustar mirándolo), `evals/runner.py`, juez
  `gpt-6-luna`. Falla CR6 (dos tickets) → `ticket_domain` en el router y `create_ticket` solo para ese
  especialista (`specialist_tools(d, can_create)`); prompts `router_v2`, `specialist_v2`, `synthesis_v2`.
  Final: multi 97%/95% routing y 100%/95% éxito, USD 0.0029; agente único 82% y 95%, USD 0.0020; control 70%.
- Fase 9: README, `docs/ai-usage.md`, `scripts/demo_traces.py` → `docs/trazas/`.
- Pendiente mío: claves de Langfuse + `python -m scripts.demo_traces`, y revisar las etiquetas del dataset.
- Mejora pendiente: pasarle la acción del router al especialista (caso H8).
