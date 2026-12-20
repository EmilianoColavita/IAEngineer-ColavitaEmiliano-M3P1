# Bitácora de Nubbix Desk

Qué se hizo en cada paso, contado en simple: qué pasa cuando el sistema recibe una consulta y por qué
se decidió así. Se actualiza al cerrar cada fase.

---

## Fase 0 — Preparar el terreno

**Objetivo:** tener el proyecto armado y el conocimiento del M2 funcionando dentro de este repo.

- **Estructura del repo.** Se crearon las carpetas que pide el enunciado: `agents/` (los agentes),
  `mcp_server/` (el server de tickets), `src/` (piezas compartidas), `evals/` (evaluación), `prompts/`
  (los prompts en YAML), `data/` (corpus, índice y bases). Así cada cosa tiene un lugar fijo.
- **Dependencias con versión fija.** En `requirements.txt` quedó cada librería con su versión exacta
  (LangGraph, MCP, Langfuse, OpenAI, Chroma). Así quien clone el repo instala exactamente lo mismo y
  no se le rompe por una versión nueva.
- **Copiamos el RAG del M2.** Se trajeron el chunking, la ingesta y el buscador híbrido. Se copian
  (no se importan desde el otro repo) porque el enunciado pide un repo autocontenido.
- **Ingesta.** `python -m ingest.ingest --strategy section` lee los 3 documentos, los corta en 18
  pedazos (uno por sección), le pide a OpenAI un vector por pedazo y los guarda en Chroma, en disco.
  Se corre una sola vez: después las consultas solo leen ese índice.

## Fase 1 — La base de tickets y las herramientas

**Objetivo:** construir las "manos" del agente, todavía sin agente: buscar en la documentación y
crear o consultar tickets.

- **Base de tickets (`src/tickets.py`).** Una tabla SQLite con el esquema del enunciado más dos
  fechas (`created_at`, `updated_at`). Cuando alguien crea un ticket, el código primero valida todo
  (email, categoría IT/HR/Finance, largo de la descripción) y recién ahí lo guarda con un id
  aleatorio `TICK-XXXXXX`. Si algo no cumple, devuelve un error con nombre (`INVALID_INPUT`).
- **Nadie ve tickets ajenos.** Cuando un empleado consulta un ticket que es de otra persona, el
  sistema responde "no encontrado", exactamente igual que si no existiera. Así no se revela que ese
  ticket existe.
- **Protección contra inyección SQL.** El texto del usuario nunca se pega dentro del SQL: va como
  parámetro. Si alguien escribe `'; DROP TABLE tickets; --`, se guarda como texto y la tabla sigue
  intacta.
- **Datos de demo (`scripts/seed_tickets.py`).** Carga 8 tickets ficticios de 3 empleados, siempre
  con los mismos ids y fechas, para que las pruebas den siempre lo mismo.
- **Búsqueda por dominio.** Al buscador se le agregó un filtro por documento. Así, cuando se busca
  con `search_hr`, el código solo mira `hr_policies.md`: aunque la pregunta sea de Finance, nunca
  devuelve un pedazo de otro documento. El límite está en el código, no en el prompt.
- **Las tools (`src/tools.py`).** Cada herramienta tiene dos partes: la *spec* (nombre, descripción y
  qué argumentos acepta, que es lo que lee el modelo) y la *ejecución* (nuestro código). El modelo solo
  pide "llamá a tal tool con tales datos"; el código decide si la ejecuta. El email del empleado no
  figura en ninguna spec: lo pone el código, así el modelo no puede pedir datos de otra persona.
- **Borrador del dataset.** 12 consultas de prueba con la ruta esperada (qué área debería
  atenderla y si requiere una acción sobre tickets).

## Fase 2 — El agente escrito a mano

**Objetivo:** un agente que piensa, usa herramientas y responde, escrito sin framework para entender
qué hace por dentro.

- **El loop.** Cuando llega una consulta, el agente le manda al modelo la pregunta y la lista de
  tools. El modelo puede responder directo o pedir una tool. Si pide una, el código la ejecuta, le
  devuelve el resultado al modelo y vuelve a preguntarle. Esto se repite hasta que el modelo responde
  sin pedir más tools. Ejemplo: "¿cómo está mi ticket TICK-A1B2C3?" → el modelo pide
  `get_ticket_status` → el código consulta la base → el modelo recibe "OPEN" y responde. Son 2 pasos.
- **Stopping rules (reglas de corte).** Antes de cada vuelta, el código revisa cuatro límites:
  máximo 6 pasos, máximo USD 0.02 gastados, máximo 60 segundos y no repetir la misma llamada con los
  mismos datos. Si se pasa alguno, corta el loop. Lo decide el código, no el modelo.
- **Cierre cuando se corta.** Si una regla corta el loop, se hace una última llamada al modelo
  *sin* herramientas para que le responda al empleado con lo que ya averiguó. Así el empleado nunca
  se queda sin respuesta.
- **Triage de errores.** Cuando una tool falla, el código decide qué hacer según el tipo de error:
  - *Recuperable* (id mal escrito, ticket no encontrado): se le cuenta al modelo, que puede corregir
    el dato o explicárselo al empleado.
  - *Transitorio* (la API tardó, límite de uso): se espera un poco y se reintenta, hasta 2 veces.
  - *Duro* (falta la API key, índice roto): se corta y se deriva a una persona con un mensaje fijo.
- **Costo y pasos medidos.** Cada respuesta dice por qué terminó (`stop_reason`), cuántos pasos dio,
  qué tools usó, qué áreas tocó (`route`) y cuánto costó. Es el formato de salida del enunciado.
- **Tests sin API.** Para probar cada camino (incluidos los cortes y los errores) se usa un modelo
  falso que sigue un guion. Así se prueba gratis y siempre da lo mismo.
- **Resultado real.** Con los 12 casos del borrador: todos respondidos en 1 o 2 pasos, USD 0.002 por
  consulta en promedio. Se vio una debilidad: en 3 casos el agente único no deja claro a qué área
  correspondía la consulta. Es un argumento para el router explícito de la fase 4.

## Fase 3 — El mismo agente, ahora como grafo (LangGraph)

**Objetivo:** que el agente haga exactamente lo mismo, pero organizado en pasos con nombre, con su
estado guardado después de cada paso.

- **De loop a grafo.** El `while` del agente a mano se reemplazó por 4 nodos unidos por flechas:
  `guard` (revisa las reglas de corte), `agent` (llama al modelo), `tools` (ejecuta las herramientas)
  y `closing` (la respuesta de cierre si hubo un corte). Cuando llega una consulta, el grafo recorre
  guard → agent → tools → guard → agent… hasta que el modelo responde o una regla corta.
- **Las reglas de corte son un nodo.** Antes, el chequeo de límites era una línea dentro del loop.
  Ahora es el nodo `guard`, así que cada corte aparece como un paso visible en el recorrido y en el
  diagrama.
- **Estado tipado.** Todo lo que viaja entre nodos (la consulta, el historial, los pasos, el costo,
  el motivo de corte) está definido en un `TypedDict`. Cada nodo devuelve solo lo que cambió; las
  listas (historial y pasos) se van sumando solas.
- **Checkpoints.** Después de cada nodo, el estado se guarda en `data/checkpoints.db` con un
  `thread_id`. Gracias a eso:
  - se puede ver por dónde pasó cada consulta (ej. `guard → agent → tools → guard → agent`);
  - si el proceso se cae a mitad de camino, `resume()` sigue desde el último nodo terminado sin
    volver a pagar las llamadas al modelo que ya se habían hecho (está probado simulando una caída);
  - en la fase 6 se va a poder pausar para que el empleado confirme antes de crear un ticket.
- **Sin lógica duplicada.** El grafo usa las mismas funciones que el agente a mano (reglas de corte,
  triage, ejecución de tools, cierre). Para eso se separaron dos funciones del agente a mano:
  `run_tool_calls` y `closing_answer`.
- **Verificación de que no cambió nada.** Los 14 guiones de prueba dan resultados idénticos con los dos
  agentes, y con la API real los 12 casos del borrador hicieron la misma trayectoria (mismas tools,
  mismos pasos, mismo motivo de corte) con el mismo costo (USD 0.0240 contra 0.0241).
- **Diagrama.** `python -m scripts.demo_checkpoints` dibuja el grafo en `docs/grafo_agente.md`.
