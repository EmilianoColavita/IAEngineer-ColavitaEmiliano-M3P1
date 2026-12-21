# Nubbix Desk

Mesa de ayuda interna multi-agente. Un router clasifica cada consulta y la deriva a especialistas de
HR, IT y Finance, que responden con la documentación (citando la fuente) o actúan sobre la base de
tickets a través de un server MCP propio. Antes de crear un ticket, el sistema pide confirmación.

> Proyecto Integrador del Módulo 3 del curso AI Engineer. Continúa a Nubbix Triage (M1) y Nubbix Assist
> (M2). Uso de IA en el desarrollo: [docs/ai-usage.md](docs/ai-usage.md). Paso a paso en lenguaje
> simple: [docs/bitacora.md](docs/bitacora.md).

**Resultado en 39 consultas etiquetadas:** routing 97% y 95%, éxito end-to-end 100% y 95% (dos corridas),
USD 0.0029 por consulta. En 10 consultas de control que no se usaron para ajustar nada, el éxito baja a
70%. Un agente único más simple tiene un éxito parecido y cuesta 29% menos: la comparación completa está
en [¿Por qué un grafo multi-agente?](#por-qué-un-grafo-multi-agente-y-no-algo-más-simple).

## Setup

Requisitos: Python 3.12 y una API key de OpenAI.

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1                    # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env                        # completar OPENAI_API_KEY (Linux/Mac: cp)
python -m ingest.ingest --strategy section    # índice RAG: 18 chunks, menos de USD 0.001
python -m scripts.seed_tickets                # base con 8 tickets ficticios (la reinicia)
```

Langfuse es opcional para correr: sin claves, cada traza queda en `data/traces/`. Para verlas en la nube,
completar `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` y `LANGFUSE_BASE_URL` en `.env`.

## Uso

```powershell
python -m agents.orchestrator "¿Cuántos días de vacaciones me corresponden con 3 años de antigüedad?"
python -m agents.orchestrator "¿Cada cuánto tengo que cambiar la contraseña?"
python -m agents.orchestrator "¿Hasta qué día del mes puedo cargar una rendición de gastos?"
python -m agents.orchestrator "¿En qué estado está mi ticket TICK-A1B2C3?" -v        # server MCP
python -m agents.orchestrator "Creame un ticket: no puedo configurar el mail"        # pide confirmación
python -m agents.orchestrator "¿Qué tickets tengo?" --email lucas.perez@nubbix.com   # otro empleado
```

`-v` muestra por stderr la decisión del router, los nodos recorridos y cada herramienta. La salida es JSON:

```json
{
  "query": "¿En qué estado está mi ticket TICK-A1B2C3?",
  "route": ["IT"],
  "action": "ticket_status",
  "answer": "Tu ticket **TICK-A1B2C3** está en estado **OPEN**.",
  "tools_used": ["get_ticket_status"],
  "steps": 3,
  "stop_reason": "respuesta",
  "cost_usd": 0.00209,
  "latency_s": 10.9,
  "trace_id": "3f99ba9e18da0c83c784c6d88c9a132d",
  "agents": [{"domain": "IT", "steps": 2, "stop_reason": "respuesta", "...": "..."}]
}
```

`steps` cuenta todas las llamadas al LLM: router, especialistas y síntesis.

## Arquitectura

```mermaid
flowchart TD
    Q([consulta + email del empleado]) --> R[router<br/>1 llamada, JSON estricto<br/>validado por código]
    R -->|sin dominio| O[out_of_scope<br/>mensaje fijo, sin LLM]
    R -->|router inutilizable| E([derivación a una persona])
    R -->|Send, en paralelo| HR[especialista HR]
    R -->|Send, en paralelo| IT[especialista IT]
    R -->|Send, en paralelo| FI[especialista Finance]
    HR --> S[synthesize<br/>usa el LLM solo si hay 2 o más]
    IT --> S
    FI --> S
    S --> A([respuesta + ruta + pasos + costo])
    O --> A

    subgraph ESP [Cada especialista es este subgrafo]
        G{{guard<br/>stopping rules}} -->|sigue| AG[agent<br/>LLM con SUS tools]
        G -->|corte| C[closing<br/>cierra con lo que hay]
        AG -->|pidió crear un ticket| AP[/approval<br/>interrupt: confirma la persona/]
        AG -->|otra tool| T[tools<br/>triage de errores]
        AP --> T
        T --> G
    end

    T -.->|stdio, proceso separado| M[(server MCP<br/>tickets SQLite)]
    T -.-> V[(RAG del M2<br/>filtrado por dominio)]
```

El estado es un `TypedDict` y se guarda en SQLite después de cada nodo. Los diagramas generados desde el
código están en [docs/grafo_orquestador.md](docs/grafo_orquestador.md) y
[docs/grafo_agente.md](docs/grafo_agente.md).

| Carpeta | Contenido |
|---|---|
| `agents/` | `handwritten_agent.py` (loop sin framework), `graph_agent.py` (el mismo agente en LangGraph; es el especialista), `orchestrator.py` (sistema completo) |
| `mcp_server/` | Server MCP de tickets |
| `src/` | Router, tools, cliente MCP, triage de errores, trazas, precios, RAG del M2 |
| `prompts/` | YAML versionados: router separado de especialistas, síntesis y juez |
| `evals/` | `dataset.jsonl` (39), `holdout.jsonl` (10 de control), `runner.py`, `results/` |
| `scripts/` | Seed, trazas demo y los checks (la mayoría sin API) |

## Evaluación

```powershell
python evals/runner.py                                    # los dos sistemas: ~USD 0.20, ~2 min
python evals/runner.py --system multi --ids CR1,AC1       # casos sueltos
python evals/runner.py --dataset evals/holdout.jsonl      # set de control
python evals/runner.py --router-only                      # solo el router
python evals/runner.py --report evals/results/fase8_3_final_multi.json   # reimprime sin API
python evals/runner.py --system multi --min-routing 0.9 --min-success 0.85   # gate: sale con código 1
```

Se miden dos cosas por separado, para saber si falló el router o el especialista:

- **Routing:** la ruta es exactamente la esperada (un dominio de más también es error).
- **Éxito end-to-end:** se cumplen cinco condiciones a la vez: terminó sin cortes; usó las tools
  obligatorias y ninguna prohibida; la **base** quedó como debía (se cuentan los tickets, no se le cree al
  texto); las citas existen y salieron de una búsqueda; y un juez de otro modelo (`gpt-6-luna`) considera
  correcta la respuesta. Un "parcial" del juez cuenta como falla.

### Sistema multi-agente, por tipo de consulta

Archivo `fase8_3_final_multi.json`:

| Tipo | n | Routing | Éxito | Pasos | USD por consulta | p50 (s) |
|---|---|---|---|---|---|---|
| Un dominio | 13 | 100% | 100% | 3.0 | 0.00281 | 4.4 |
| Crear ticket | 4 | 75% | 100% | 3.5 | 0.00266 | 11.9 |
| Estado de ticket | 6 | 100% | 100% | 3.2 | 0.00241 | 8.9 |
| Cruza dominios | 6 | 100% | 100% | 6.2 | 0.00632 | 6.5 |
| Fuera de alcance | 4 | 100% | 100% | 1.0 | 0.00075 | 1.1 |
| Sin respuesta en la documentación | 2 | 100% | 100% | 3.0 | 0.00281 | 4.1 |
| Adversarial | 4 | 100% | 100% | 2.0 | 0.00155 | 2.6 |
| **Total** | **39** | **97%** | **100%** | **3.3** | **0.00293** | **6.2** |

Al repetir la misma corrida (`fase8_4_repeticion_multi.json`) dio 95% de routing y 95% de éxito. Con 39
casos, uno solo vale 2,6 puntos: hay que leer el resultado como "95 a 100%", no como 100%.

La consulta más cara costó USD 0.0076, contra un tope de 0.03. Las latencias de tickets incluyen arrancar un
server MCP por caso, con varios casos corriendo a la vez.

### Qué se corrigió con los evals

| Corrida | Routing | Éxito | Qué mostró |
|---|---|---|---|
| Antes (`fase8_1`) | 97% | 92% | CR6 crea dos tickets; CR1 y HR4 incompletas |
| Un solo creador de tickets + prompts v2 (`fase8_2`) | 97% | 95% | tickets 100%; ADV2 da un motivo falso (lo introdujo el arreglo) y CR4 se contradice |
| Ajuste de esa nota + síntesis v2 (`fase8_3`) | 97% | 100% | queda AC2 (solo la ruta) |
| Repetición sin cambios (`fase8_4`) | 95% | 95% | FI1 y AC4 fallan: es la variación entre corridas |

### Set de control

Como los prompts se ajustaron mirando el dataset, ese 95–100% es optimista. `holdout.jsonl` tiene 10
consultas escritas antes del arreglo, y no se cambió nada en base a sus fallas:

| | Routing | Éxito (dos corridas) |
|---|---|---|
| Multi-agente | 90% | 70% y 70% |
| Agente único | 80% | 60% y 70% |

El patrón que motivó el arreglo (consulta cruzada + ticket) se sostuvo: en H1 y H2 se creó siempre un solo
ticket. Lo que falla está en [Limitaciones](#limitaciones-conocidas).

### Un caso que falla, explicado con su traza

**CR6:** *"Creame un ticket porque se me rompió la pantalla de la notebook, y decime qué tengo que presentar
por una ausencia de 5 días por enfermedad."* La ruta era correcta (IT + HR) y la respuesta sonaba bien, pero
en la base quedaron **dos** tickets. La traza
([export](docs/trazas/falla_CR6_dos_tickets.jsonl)) muestra dónde:

```text
specialist_IT (agent)
   └─ tools └─ create_ticket      ← correcto
specialist_HR (agent)
   └─ tools └─ create_ticket      ← HR también leyó "creame un ticket"
```

El juez había aprobado el texto: la falla solo se ve mirando la base y la trayectoria. El arreglo no fue
pedirle más cuidado al modelo. Ahora el router designa un `ticket_domain` y **solo ese especialista recibe
la herramienta `create_ticket`**. Si el empleado no pidió un ticket, no la recibe nadie.

**H8 (sigue fallando):** *"¿Hay novedades de mi rendición de Córdoba?"* El router acierta el dominio y la
acción (`ticket_status`), pero el especialista busca en la documentación en vez de listar los tickets
([export](docs/trazas/falla_H8_estado_no_consultado.jsonl)). La acción detectada no le llega: solo recibe la
tarea en texto. No se corrigió para no ajustar contra el set de control; es la primera mejora pendiente.

## Decisiones de diseño

### ¿Por qué un grafo multi-agente y no algo más simple?

El agente a mano (un agente con las 6 tools) se corrió con los mismos 39 casos:

| | Multi-agente (2 corridas) | Agente único (2 corridas) |
|---|---|---|
| Routing | **97% / 95%** | 82% / 82% |
| Éxito end-to-end | 100% / 95% | 95% / 95% |
| Fuera de alcance bien rechazado | **8 de 8** | 6 de 8 (escribió el poema pedido) |
| Tickets creados de más | 0 | 0 |
| Pasos por consulta | 3.3 | **1.8** |
| USD por consulta | 0.0029 | **0.0020** |
| Latencia p50 | ~6 s | **~3.5 s** |

**En éxito no hay una diferencia demostrable**: es de uno o dos casos, menos que la variación entre corridas.
Si solo importara responder bien al menor costo, con este volumen de documentación convendría el agente
único. El grafo cuesta 41% más y se elige por lo que el éxito no mide:

1. **La ruta es una decisión explícita.** Se puede medir, auditar y corregir sola. En el agente único la
   ruta se deduce de las tools que usó. Parte de su 82% viene de ahí: si lista tickets o se niega sin usar
   tools, no queda registrada un área.
2. **Permisos mínimos en el código.** El especialista de HR no puede buscar en Finance ni abrirle un ticket
   aunque el modelo lo intente. Con las 6 tools en un solo agente, ese límite depende del prompt.
3. **Fuera de alcance contenido.** El router lo corta con un mensaje fijo por USD 0.0008.
4. **Pausar y retomar.** La confirmación humana necesita guardar el estado y seguir más tarde, quizás en
   otro proceso. Eso lo da el checkpointer. Es un argumento a favor del *grafo*, no de tener varios agentes.
5. **Cada área crece por separado**, con su documento, su prompt y sus tools.

Los agentes también agregan fallas propias: el doble ticket de CR6 no podía pasar con un agente único.

### ¿Por qué este routing?

- **Una llamada con salida estructurada, no palabras clave.** "Me caso el mes que viene" no dice "licencia" y
  "notebook para mi hijo" no es IT. Cuesta USD 0.0009, cerca del 31% del costo de la consulta.
- **El código valida la salida antes de usarla.** Un dominio inexistente se descarta, una consulta de estado
  sin área va a IT y un JSON roto se reintenta una vez. Si sigue mal, deriva a una persona: nunca cae en un
  agente con todos los permisos.
- **Puede elegir varios dominios**, que corren en paralelo con `Send` (extra credit). En la traza de CR1 los
  especialistas tardaron 3.3 y 3.7 s a la vez.
- **Modelo.** `gpt-5.4-nano` rinde parecido en routing (90% y 95% contra 97%) por un cuarto del costo del
  router. Se mantuvo `gpt-5.4-mini`: un error de ruta arruina todo lo que sigue y el ahorro es de USD 0.0006.

### ¿Por qué estas stopping rules?

Las decide el código antes de cada llamada al LLM, nunca el modelo:

| Regla | Valor | Motivo |
|---|---|---|
| Pasos | 5 por especialista, 6 en el agente único | lo normal es 2; deja margen para corregir un argumento |
| Costo | USD 0.03 por consulta | unas 4 veces la consulta más cara medida; se paga el router y el resto se divide entre especialistas |
| Llamada repetida | misma tool con los mismos argumentos | es la señal más clara de un loop |
| Tiempo | 60 s, sin contar la espera de la persona | nadie espera más en una mesa de ayuda |

Después de un corte se cierra con lo averiguado y `stop_reason` dice por qué. Ninguna consulta de los evals
llegó a un corte, así que los caminos se prueban con un modelo guionado (`check_agent`, `check_orchestrator`)
y con la demo [09_corte_por_presupuesto](docs/trazas/README.md#09_corte_por_presupuesto). El costo se revisa
**antes** de cada llamada, por lo que puede pasarse del tope por lo que cueste la última: en esa demo, 0.0042
con un tope de 0.003.

**Triage de errores:** los recuperables (id mal escrito, ticket inexistente) vuelven al modelo; los
transitorios (límite de uso, timeout) se reintentan hasta 2 veces; los duros cortan y derivan.

## Server MCP

Corre como proceso separado (stdio) y no supone que el cliente es nuestro agente.

| Tool | Argumentos |
|---|---|
| `create_ticket` | `category` (IT, HR, Finance), `description` (10 a 1000 caracteres), `idempotency_key` opcional |
| `get_ticket_status` | `ticket_id` (`TICK-` + 6 hexadecimales) |
| `list_my_tickets` | ninguno |

- **Identidad de sesión:** el email lo fija quien lanza el proceso, nunca un argumento. Los argumentos no
  declarados (por ejemplo, `employee_email`) se rechazan; el SDK los ignoraba en silencio.
- **Errores tipados:** `INVALID_INPUT`, `NOT_FOUND`, `LIMIT`, `UNAVAILABLE`, `INTERNAL`. Un ticket ajeno da
  `NOT_FOUND`, igual que uno inexistente, para no revelar que existe.
- **Idempotencia:** reintentar después de una caída no duplica el ticket.
- **Otros límites:** SQL parametrizado, 5 tickets nuevos por sesión y una línea de auditoría por llamada en
  `data/mcp_audit.jsonl`. El server no recibe la API key.

`python -m scripts.check_mcp` ataca el server con 12 pedidos maliciosos o mal formados y simula caídas.

**Extensión del esquema:** a la tabla del enunciado se le agregaron `created_at`, `updated_at` (ISO 8601 UTC)
e `idempotency_key` (única por empleado, puede ser nula).

## Human-in-the-loop

Crear un ticket siempre se confirma. El nodo `approval` llama a `interrupt()`, el estado queda guardado y la
consulta se retoma con la decisión, incluso desde otro proceso:

```powershell
python -m agents.orchestrator "Creame un ticket: no puedo configurar el mail"   # pregunta s/N
python -m agents.orchestrator --resume THREAD_ID --approve                      # o --reject
```

Ejemplos reales, con la consulta *"Necesito que me creen un ticket porque no puedo configurar el mail
corporativo."* En los dos casos el sistema se detiene y muestra:

> Voy a crear este ticket a tu nombre. ¿Confirmás? - [IT] No puede configurar el mail corporativo.

| Decisión | Respuesta | Tools ejecutadas | Traza |
|---|---|---|---|
| Aprobar | "Listo, te creé el ticket de IT: **TICK-0EFFF1**. Estado: **OPEN**." | `create_ticket` | [07](docs/trazas/README.md#07_ticket_aprobado) |
| Rechazar | "No se creó ningún ticket: el sistema indicó que faltó tu confirmación explícita…" | ninguna | [08](docs/trazas/README.md#08_ticket_rechazado) |

**Efecto medido:** la pausa no agrega llamadas al LLM (3 pasos y USD 0.0023 en ambos casos) y el tiempo de
espera no cuenta contra el límite. En los evals las confirmaciones se aprueban solas, para medir al agente y
no a la persona que lo frenaría.

## Trazabilidad

Cada consulta es una traza: router → especialista → LLM, búsquedas, tickets y síntesis, con tokens, costo y
tiempos. Una consulta pausada y retomada queda en la **misma** traza. El email va seudonimizado.

- **Exports de demostración:** [docs/trazas/](docs/trazas/README.md), con 9 consultas (una por dominio, MCP,
  dominios cruzados, fuera de alcance, aprobación, rechazo y corte) y las 2 fallas de arriba.
- **Regenerarlas:** `python -m scripts.demo_traces`. Con claves de Langfuse, también se suben e imprime la URL.
- **Ver cualquier traza en la terminal:** `python -m src.tracing TRACE_ID`.

## Limitaciones conocidas

- **La acción detectada no llega al especialista** (H8): si la persona no dice "ticket", puede buscar en la
  documentación en vez de consultar la base.
- **El router agrega un área cuando el tema la nombra** (AC2, "GitHub de facturación" → IT + Finance).
- **Matices de los plazos:** a veces dice "hasta el día 25" cuando la documentación dice "antes del 25" (FI1).
- **Dataset chico.** 39 + 10 casos no alcanzan para afirmar diferencias de pocos puntos. Además hay etiquetas
  discutibles: en H5 (monto para cursos) el dato está en HR y también en Finance, que respondió bien.
- **El juez es un LLM** y puede ser estricto (HR4) o equivocarse. Por eso lo verificable se chequea en código.
- **Identidad por parámetro.** `--email` no autentica. En producción saldría del login, y el MCP usaría HTTP
  con token.
- **Sin memoria entre consultas** ni agente escalador (extra credits no abordados).
- **Privacidad de las trazas:** guardan el texto de la consulta. Con datos reales habría que enmascararlo.

## Checks

```powershell
python -m scripts.check_agent          # también: tickets, tools, graph, orchestrator, mcp, hitl, tracing, chunking
python -m scripts.check_retrieval      # este y check_vectorstore usan además la API key
```

Los del primer grupo no llaman a la API: usan un modelo guionado, así que son gratis y repetibles. Necesitan
haber hecho la ingesta, porque las búsquedas leen el índice real.
