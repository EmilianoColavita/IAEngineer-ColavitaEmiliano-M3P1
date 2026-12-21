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

## Fase 4 — Orquestador y especialistas (multi-agente)

**Objetivo:** en vez de un agente que hace todo, un router que decide a quién derivar y tres
especialistas (HR, IT, Finance), cada uno solo con lo que necesita.

- **El router.** Cuando llega una consulta, primero se hace una sola llamada al modelo que NO le
  responde al empleado: devuelve un JSON con qué áreas tienen que intervenir (`domains`), si se pide
  una acción sobre tickets (`action`: crear o consultar estado) y qué parte de la consulta le toca a
  cada área (`tasks`). Su prompt (`prompts/router_v1.yaml`) está separado de los prompts de respuesta.
- **El código valida al router.** Antes de usar esa decisión, el código la revisa: si aparece un área
  que no existe se descarta, si es una consulta de estado de ticket sin área va a IT, si el JSON viene
  roto se reintenta una vez y, si sigue roto, se deriva a una persona. Un router que se equivoca nunca
  rompe el sistema ni termina en un agente con todos los permisos.
- **Especialistas con permisos mínimos.** Cada especialista es el grafo de la fase 3 con su propio
  prompt y solo 4 tools: SU búsqueda y las de tickets. Además, su `create_ticket` no tiene el campo
  categoría: la pone el código. Así el especialista de HR no puede buscar en Finance ni abrir un
  ticket de Finance, aunque el modelo lo intente (está probado).
- **En paralelo.** Si la consulta toca dos áreas (ej. robo de notebook en un viaje: IT + Finance), el
  router manda la consulta a los dos especialistas a la vez con `Send`. En la prueba real cada uno
  tardó ~3.5 s y corrieron juntos, en vez de uno detrás del otro.
- **Síntesis.** Si respondió más de un especialista, una llamada más une las respuestas en una sola,
  manteniendo las citas. Si respondió uno solo, su respuesta pasa directo (no se paga una síntesis
  que no sintetiza nada).
- **Fuera de alcance sin gastar.** Si el router dice que no es de ninguna área (ej. "¿me recomendás
  un restaurante?"), se responde con un mensaje fijo, sin llamar a ningún especialista.
- **Presupuesto por consulta.** USD 0.03 en total: primero se paga el router y lo que queda se reparte
  entre los especialistas, que cortan solos si se pasan. Si al final no queda plata para la síntesis,
  las respuestas se juntan sin llamar al modelo y la salida dice `stop_reason: "presupuesto"`.
- **Resultado real (12 casos).** El router acertó la ruta en 12 de 12 (el agente único, en 9 de 12)
  y cuesta USD 0.0008 por consulta. El sistema completo cuesta un 30% más que el agente único
  (USD 0.0314 contra 0.0241) y tarda ~0.9 s más en promedio, por la llamada extra del router.

## Fase 5 — El server MCP de tickets

**Objetivo:** que la base de tickets viva detrás de un programa aparte, que valida todo lo que le piden.

- **Un proceso separado.** Cuando un especialista quiere crear o consultar un ticket, ya no toca la base:
  le manda el pedido a `mcp_server/server.py`, que corre como otro programa y habla el protocolo MCP. Así
  cualquier otra aplicación podría usar los mismos tickets sin copiar nuestro código.
- **La identidad no se puede pedir.** El server sabe quién es el empleado porque se lo dice quien lo
  arranca. Si alguien manda `employee_email` como argumento, lo rechaza. Encontramos que la librería
  ignoraba esos argumentos sin avisar, así que agregamos el control.
- **Errores con nombre.** "No encontrado" es distinto de "falló el sistema". Según el nombre, el agente
  corrige el dato, reintenta o deriva a una persona.
- **Reintentar no duplica.** Cada pedido lleva una clave. Si el server crea el ticket y se cae antes de
  contestar, el reintento usa la misma clave y recibe el ticket que ya existía. Esto corrige algo que en la
  fase 3 habíamos dado por resuelto y no lo estaba.
- **Prueba.** `check_mcp` manda 12 pedidos maliciosos o mal formados y simula tres caídas.

## Fase 6 — Pedir permiso antes de crear un ticket

**Objetivo:** que ninguna acción que modifica datos se haga sin un "sí" de la persona.

- **La pausa.** Cuando el agente quiere crear un ticket, el grafo llega al nodo `approval` y se detiene
  con `interrupt()`. Muestra qué ticket va a crear y espera. El estado queda guardado, así que se puede
  contestar más tarde y hasta desde otro programa.
- **Si dice que sí**, sigue desde ahí y crea el ticket. **Si dice que no**, el agente se entera, no lo crea y
  se lo explica al empleado. No insiste: si vuelve a intentarlo, el código lo frena sin preguntar otra vez.
- **La espera no cuenta** contra el límite de 60 segundos.
- **Prueba.** `check_hitl`, más una aprobación y un rechazo reales en `docs/trazas/`.

## Fase 7 — Trazas

**Objetivo:** poder reconstruir cualquier consulta de punta a punta.

- **Un árbol por consulta.** Cada paso (router, especialista, llamada al modelo, búsqueda, ticket) queda
  anotado con lo que recibió, lo que devolvió, cuánto tardó y cuánto costó.
- **Dos destinos.** Siempre se guarda un archivo en `data/traces/`. Si en `.env` están las claves de
  Langfuse, además se sube. Así el proyecto se puede auditar aunque quien lo corrija no tenga cuenta.
- **La pausa no corta la traza.** Una consulta que se pausa y se retoma queda en la misma traza.
- **Privacidad.** En lugar del email se guarda un código.

## Fase 8 — Evaluar el recorrido

**Objetivo:** saber con números si el sistema funciona y, cuando falla, quién falló.

- **Dataset.** 39 consultas con su ruta esperada, las herramientas que tiene que usar, las que no puede usar
  y cuántos tickets nuevos tienen que quedar.
- **Dos notas separadas.** Una para el router (¿eligió bien el área?) y otra para el resultado final. La
  segunda exige cinco cosas a la vez, y una es abrir la base y contar los tickets.
- **Lo que encontramos.** Con "creame un ticket por la pantalla y decime cómo justifico una ausencia", el
  sistema creaba **dos** tickets: uno IT y otro HR. La respuesta sonaba bien; solo se vio al contar en la
  base. Ahora el router designa quién crea el ticket y los demás no reciben esa herramienta.
- **El control.** Escribimos 10 preguntas nuevas antes de arreglar nada y no las usamos para ajustar. Ahí el
  éxito es 70%, contra 95–100% en el dataset. Es la señal más honesta de cómo andaría con consultas nuevas.
- **Contra el agente único.** Aciertan casi lo mismo, y el único es más barato y rápido. El grafo gana en
  saber a qué área fue cada consulta, en rechazar lo que no corresponde y en límites puestos por código.

## Fase 9 — Documentación y entrega

- **README** con setup, diagrama, decisiones, resultados y limitaciones; **`docs/ai-usage.md`** con el uso de IA.
- **Trazas de demostración.** `python -m scripts.demo_traces` corre 9 consultas reales y las exporta.
- **Prueba desde cero.** Se copió a una carpeta nueva solo lo que va al repo, se instalaron las
  dependencias y se corrieron el seed y los checks sin API. Así vimos que los checks necesitan la ingesta y
  lo aclaramos en el README. La ingesta y las consultas reales no se repitieron ahí, porque necesitan la API key.
