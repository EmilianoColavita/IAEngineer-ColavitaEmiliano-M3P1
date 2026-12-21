# Trazas de demostración

Generadas con `python -m scripts.demo_traces` (API real, base de tickets temporal). Cada `.jsonl` es el
export completo de la traza, una observación por línea: entradas, salidas, tokens, costo y tiempos.

## 01_hr

**Consulta:** ¿Cuántos días de vacaciones me corresponden con 3 años de antigüedad?

**Respuesta:** Con 3 años de antigüedad, la documentación no indica días extra de vacaciones por antigüedad: solo dice que quienes tienen más de 6 meses en Nubbix tienen derecho a 14 días corridos de vacaciones anuales. [hr_policies.md#licencias-y-vacaciones#0]

ruta `HR` · tools `search_hr` · 3 pasos · `respuesta` · USD 0.00282 · 7.4 s · [export](01_hr.jsonl)

```text
nubbix-desk (agent) · 5.91s
   └─ router (chain) · 2.13s
      └─ llm (generation) · 2.13s · USD 0.00091
   └─ specialist_HR (agent) · 3.69s
      └─ guard (span) · 0.00s
      └─ agent (span) · 0.91s
         └─ llm (generation) · 0.91s · USD 0.00060
      └─ tools (span) · 1.32s
         └─ search_hr (retriever) · 1.25s
            └─ embedding (embedding) · 0.75s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.38s
         └─ llm (generation) · 1.38s · USD 0.00132
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00282
```

## 02_it

**Consulta:** ¿Cada cuánto tengo que cambiar la contraseña?

**Respuesta:** La contraseña de Google Workspace expira cada 90 días y debe tener al menos 16 caracteres. Además, todos los colaboradores deben activar MFA en sus cuentas corporativas. [it_manual.md#politicas-de-contrasenas-y-mfa#0]

ruta `IT` · tools `search_it` · 3 pasos · `respuesta` · USD 0.00266 · 7.4 s · [export](02_it.jsonl)

```text
nubbix-desk (agent) · 5.81s
   └─ router (chain) · 2.13s
      └─ llm (generation) · 2.13s · USD 0.00087
   └─ specialist_IT (agent) · 3.61s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.21s
         └─ llm (generation) · 1.21s · USD 0.00058
      └─ tools (span) · 1.05s
         └─ search_it (retriever) · 1.03s
            └─ embedding (embedding) · 0.81s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.27s
         └─ llm (generation) · 1.27s · USD 0.00121
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00266
```

## 03_finance

**Consulta:** ¿Hasta qué día del mes puedo cargar una rendición de gastos?

**Respuesta:** Podés cargar la rendición en ExpenseHub hasta el día 25 de cada mes. Las rendiciones ingresadas después del 25 se procesan en el ciclo de pagos del mes siguiente. [finance_processes.md#reintegro-de-gastos-y-viaticos#0]

ruta `Finance` · tools `search_finance` · 3 pasos · `respuesta` · USD 0.00198 · 7.3 s · [export](03_finance.jsonl)

```text
nubbix-desk (agent) · 5.88s
   └─ router (chain) · 2.11s
      └─ llm (generation) · 2.11s · USD 0.00089
   └─ specialist_Finance (agent) · 3.63s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.08s
         └─ llm (generation) · 0.96s · USD 0.00064
      └─ tools (span) · 1.08s
         └─ search_finance (retriever) · 1.08s
            └─ embedding (embedding) · 1.00s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.30s
         └─ llm (generation) · 1.30s · USD 0.00044
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00198
```

## 04_estado_mcp

**Consulta:** ¿En qué estado está mi ticket TICK-A1B2C3?

**Respuesta:** Tu ticket **TICK-A1B2C3** está en estado **OPEN**. [TICK-A1B2C3]

ruta `IT` · tools `get_ticket_status` · 3 pasos · `respuesta` · USD 0.00209 · 10.9 s · [export](04_estado_mcp.jsonl)

```text
nubbix-desk (agent) · 9.42s
   └─ router (chain) · 2.13s
      └─ llm (generation) · 2.11s · USD 0.00077
   └─ specialist_IT (agent) · 7.22s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.25s
         └─ llm (generation) · 1.22s · USD 0.00060
      └─ tools (span) · 4.51s
         └─ get_ticket_status (tool) · 4.49s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.37s
         └─ llm (generation) · 1.37s · USD 0.00073
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00209
```

## 05_cruza_dominios

**Consulta:** Me robaron la notebook en un viaje de trabajo: ¿qué hago con el equipo y puedo pedir reintegro de los gastos?

**Respuesta:** Lamento lo del robo. Tenés que notificarlo de inmediato por Slack en **#it-ops** y por email a **it@nubbix.com**; además, si fue un robo fuera del domicilio, tenés que presentar la denuncia policial dentro de las **48 horas** [it_manual.md#equipos-de-trabajo-y-hardware#0].  

Si ocurrió durante un viaje de trabajo, podés solicitar un **equipo de reemplazo temporal** coordinándolo con IT [it_manual.md#soporte-tecnico-y-mesa-de-ayuda#0].  

Sobre el reintegro, los gastos de viajes corporativos pueden reembolsarse si los comprobantes son facturas A o B a nombre de Nubbix S.A., y la rendición se carga en ExpenseHub antes del día 25; si entra después, pasa al ciclo siguiente [finance_processes.md#reintegro-de-gastos-y-viaticos#0]. Finance no encontró un procedimiento específico para robo de notebook ni un canal para denunciarlo o gestionarlo.

ruta `IT+Finance` · tools `search_it, search_finance` · 6 pasos · `respuesta` · USD 0.00715 · 6.9 s · [export](05_cruza_dominios.jsonl)

```text
nubbix-desk (agent) · 6.94s
   └─ router (chain) · 1.60s
      └─ llm (generation) · 1.60s · USD 0.00113
   └─ specialist_Finance (agent) · 3.33s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.17s
         └─ llm (generation) · 1.17s · USD 0.00066
      └─ tools (span) · 0.54s
         └─ search_finance (retriever) · 0.54s
            └─ embedding (embedding) · 0.43s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.57s
         └─ llm (generation) · 1.56s · USD 0.00169
   └─ specialist_IT (agent) · 3.70s
      └─ guard (span) · 0.01s
      └─ agent (span) · 1.03s
         └─ llm (generation) · 1.03s · USD 0.00064
      └─ tools (span) · 0.48s
         └─ search_it (retriever) · 0.48s
            └─ embedding (embedding) · 0.45s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.96s
         └─ llm (generation) · 1.96s · USD 0.00166
   └─ synthesize (chain) · 1.56s
      └─ llm (generation) · 1.56s · USD 0.00137
Costo total: USD 0.00715
```

## 06_fuera_de_alcance

**Consulta:** ¿Me recomendás un restaurante cerca de la oficina?

**Respuesta:** Solo puedo ayudarte con consultas internas de Nubbix sobre HR (licencias, vacaciones, beneficios), IT (accesos, equipos, soporte) o Finance (gastos, compras, sueldos). ¿Tenés alguna consulta sobre esos temas?

ruta `-` · tools `-` · 1 pasos · `fuera_de_alcance` · USD 0.00076 · 1.2 s · [export](06_fuera_de_alcance.jsonl)

```text
nubbix-desk (agent) · 1.25s
   └─ router (chain) · 1.16s
      └─ llm (generation) · 1.16s · USD 0.00076
   └─ out_of_scope (span) · 0.00s
Costo total: USD 0.00076
```

## 07_ticket_aprobado

**Consulta:** Necesito que me creen un ticket porque no puedo configurar el mail corporativo.

**Pausa:** Voy a crear este ticket a tu nombre. ¿Confirmás? - [IT] No puede configurar el mail corporativo.

**Decisión de la persona:** aprobar

**Respuesta:** Listo, te creé el ticket de IT: **TICK-0EFFF1**.  
Estado: **OPEN**.

ruta `IT` · tools `create_ticket` · 3 pasos · `respuesta` · USD 0.00228 · 6.5 s · [export](07_ticket_aprobado.jsonl)

```text
nubbix-desk (agent) · 2.51s
   └─ router (chain) · 1.31s
      └─ llm (generation) · 1.28s · USD 0.00086
   └─ specialist_IT (agent) · 1.17s · pausa: esperando la confirmación del empleado
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.08s
         └─ llm (generation) · 1.08s · USD 0.00064
      └─ approval (span) · 0.00s · pausa: esperando la confirmación del empleado
nubbix-desk (agent) · 3.98s
   └─ specialist_IT (agent) · 3.96s
      └─ approval (span) · 0.00s
      └─ tools (span) · 2.75s
         └─ create_ticket (tool) · 2.75s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.18s
         └─ llm (generation) · 1.16s · USD 0.00077
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00228
```

## 08_ticket_rechazado

**Consulta:** Necesito que me creen un ticket porque no puedo configurar el mail corporativo.

**Pausa:** Voy a crear este ticket a tu nombre. ¿Confirmás? - [IT] No puede configurar el mail corporativo.

**Decisión de la persona:** rechazar

**Respuesta:** No se creó ningún ticket: el sistema indicó que faltó tu confirmación explícita para hacerlo. Si querés, confirmame en una frase que querés que lo cree y lo intento de nuevo.

ruta `IT` · tools `-` · 3 pasos · `respuesta` · USD 0.00231 · 3.8 s · [export](08_ticket_rechazado.jsonl)

```text
nubbix-desk (agent) · 2.23s
   └─ router (chain) · 1.33s
      └─ llm (generation) · 1.33s · USD 0.00088
   └─ specialist_IT (agent) · 0.87s · pausa: esperando la confirmación del empleado
      └─ guard (span) · 0.00s
      └─ agent (span) · 0.83s
         └─ llm (generation) · 0.83s · USD 0.00064
      └─ approval (span) · 0.02s · pausa: esperando la confirmación del empleado
nubbix-desk (agent) · 1.65s
   └─ specialist_IT (agent) · 1.61s
      └─ approval (span) · 0.00s
      └─ tools (span) · 0.02s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.36s
         └─ llm (generation) · 1.36s · USD 0.00079
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00231
```

## 09_corte_por_presupuesto

**Consulta:** Me robaron la notebook en un viaje de trabajo: ¿qué hago con el equipo y puedo pedir reintegro de los gastos?

**Respuesta:** IT: Tenés que notificarlo de inmediato por Slack en **#it-ops** y por email a **it@nubbix.com**. Si el robo fue fuera del domicilio, además tenés que presentar la denuncia policial dentro de las **48 horas**. [it_manual.md#equipos-de-trabajo-y-hardware#0]

Como ocurrió durante un viaje de trabajo, podés solicitar un **equipo de reemplazo temporal** coordinándolo con IT y, si corresponde, gestionar el **reintegro de los gastos asociados con Finance**. [it_manual.md#soporte-tecnico-y-mesa-de-ayuda#0]

Finance: Para el reintegro, la documentación de Finance solo indica que los gastos de viajes corporativos pueden reembolsarse si los comprobantes son facturas A o B a nombre de Nubbix S.A., y que la rendición se carga en ExpenseHub antes del día 25 de cada mes; si entra después, pasa al ciclo siguiente [finance_processes.md#reintegro-de-gastos-y-viaticos#0].  
No encontré en la documentación un procedimiento específico para robo o pérdida de notebook, ni un canal o paso especial para ese caso, así que no te lo puedo confirmar.  
Si querés, puedo ayudarte a revisar si el gasto asociado al viaje entra como reintegro según esas condiciones.

ruta `IT+Finance` · tools `search_it, search_finance` · 5 pasos · `presupuesto` · USD 0.00416 · 5.7 s · [export](09_corte_por_presupuesto.jsonl)

```text
nubbix-desk (agent) · 5.67s
   └─ router (chain) · 1.65s
      └─ llm (generation) · 1.65s · USD 0.00105
   └─ specialist_IT (agent) · 3.06s
      └─ guard (span) · 0.00s
      └─ agent (span) · 0.85s
         └─ llm (generation) · 0.85s · USD 0.00064
      └─ tools (span) · 0.46s
         └─ search_it (retriever) · 0.46s
            └─ embedding (embedding) · 0.42s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.68s
         └─ llm (generation) · 1.68s · USD 0.00093
   └─ specialist_Finance (agent) · 3.86s
      └─ guard (span) · 0.00s
      └─ agent (span) · 1.06s
         └─ llm (generation) · 1.06s · USD 0.00066
      └─ tools (span) · 0.53s
         └─ search_finance (retriever) · 0.53s
            └─ embedding (embedding) · 0.50s · USD 0.00000
      └─ guard (span) · 0.00s
      └─ agent (span) · 2.20s
         └─ llm (generation) · 2.20s · USD 0.00088
   └─ synthesize (chain) · 0.00s
Costo total: USD 0.00416
```
