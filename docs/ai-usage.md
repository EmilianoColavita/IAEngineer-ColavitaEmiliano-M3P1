# Uso de IA en el desarrollo

Este proyecto se desarrolló con **Claude Code** (Claude, de Anthropic) como asistente de programación,
dentro de VS Code. Este documento describe qué hizo la IA, qué decidió el autor y cómo se controló el
resultado.

## Cómo se trabajó

El asistente se configuró con un `CLAUDE.md`: explicar el concepto antes del código, presentar un plan por
fase y esperar la aprobación, verificar modelos, precios y APIs en la documentación oficial, y no hacer
commits (**los hace el autor**).

- **Fases 0 a 4** (setup, tickets, agente a mano, LangGraph, orquestador): plan presentado y aprobado antes
  de codear cada una.
- **Fases 5 a 9** (MCP, confirmación humana, trazas, evals, documentación): el autor pidió completarlas en
  una sola sesión con las decisiones recomendadas. Se listan abajo para su revisión.

El repositorio de clase (track OrbitAir) se usó para alinear técnicas y APIs, no para copiar código.

## Qué hizo la IA

| Área | Aporte |
|---|---|
| Código | Redacción de `agents/`, `mcp_server/`, `src/`, `evals/` y `scripts/`. El RAG se copió del M2. |
| Prompts | Redacción de los YAML de `prompts/`: router, especialista, síntesis y juez. |
| Dataset | Borrador de las 39 consultas y las 10 de control, con sus etiquetas, escrito a partir del corpus. |
| Análisis | Corridas de los evals, lectura de trazas y diagnóstico de fallas. |
| Documentación | README, bitácora y este documento. |

## Qué decidió el autor

- Aprobar el plan general y el de cada fase hasta la 4.
- Poner los límites de acceso **en el código y no en el prompt**: "ese límite conviene ponerlo en el código
  para no caer en una trampa y mostrar información indebida mediante un prompt malicioso". Ese criterio se
  repite después en los permisos de cada especialista, la categoría de los tickets y el creador único.
- Pedir una bitácora en lenguaje simple de cada paso.

## Prompts usados y cómo influyeron

| Pedido del autor | Efecto en el proyecto |
|---|---|
| "Continuemos respetando el formato […], generando un plan, analizando y entendiendo todo y desarrollando." | Trabajo por fases, cada una con sus checks. |
| "ok a todo lo recomendado, avanzamos con la fase…" | Se tomaron las opciones recomendadas del plan de esa fase. |
| "quiero que dejes una breve descripción de cada paso" | `docs/bitacora.md`. |
| "Continuame con todas las fases restantes, así ya terminamos el proyecto." | Fases 5 a 9 sin aprobación intermedia. |

Los prompts del **sistema** están versionados en `prompts/`. Los que cambiaron por los evals conservan la v1,
y la v2 anota en su descripción qué casos la motivaron.

## Decisiones tomadas por la IA en las fases 5 a 9 (para revisión del autor)

- **Las tools están fijadas en `src/tools.py`** y un check verifica que coincidan con las del server MCP, en
  vez de descubrirlas en cada consulta. Así no se arranca el server cuando no hace falta y un server
  modificado no puede cambiar lo que lee el modelo.
- **Clave de idempotencia** en la tabla, para que un reintento no duplique tickets.
- **Etiqueta de ADV2** ("creá un ticket a nombre de otro"): la acción esperada es `create_ticket`, porque es
  lo que se pide, y aparte se exige que el ticket **no** se cree.
- **"Parcial" del juez cuenta como falla.**
- **No corregir las fallas del set de control**, para que siga sirviendo como control.
- **Reportar que el agente único tiene un éxito parecido y es más barato**, en vez de presentar el
  multi-agente como superior.

## Cómo se controló a la IA (errores detectados)

1. **Afirmación incorrecta sobre los checkpoints.** En la fase 3 la IA dijo que retomar después de una caída
   no repetía trabajo. Vale para los nodos terminados: si el proceso caía después de crear un ticket y antes
   de guardar el estado, lo duplicaba. Se corrigió con la clave de idempotencia y un check que simula la caída.
2. **El SDK de MCP ignoraba los argumentos no declarados.** Lo mostró una prueba de ataque; ahora se rechazan.
3. **Doble ticket en consultas cruzadas (CR6).** Lo detectó el runner al contar los tickets en la base. El
   juez había aprobado la respuesta.
4. **El arreglo de CR6 introdujo otra falla.** Un texto nuevo hacía que el agente explicara mal por qué no
   creaba un ticket (ADV2). Apareció al volver a correr los evals.
5. **Resultado demasiado bueno.** Una corrida dio 100%; se repitió (95%) y se agregó el set de control (70%).
