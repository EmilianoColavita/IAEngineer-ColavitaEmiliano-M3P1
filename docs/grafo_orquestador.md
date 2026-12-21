# Grafo del orquestador

Cada `specialist` es el grafo de la fase 3 (`docs/grafo_agente.md`) usado como subgrafo, con sus propias tools. `router → specialist` es un fan-out con `Send`: uno por dominio, en paralelo. Dentro de cada especialista, crear un ticket pasa además por el nodo `approval` (confirmación humana).

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	router(router)
	specialist(specialist)
	out_of_scope(out_of_scope)
	synthesize(synthesize)
	__end__([<p>__end__</p>]):::last
	__start__ --> router;
	router -.-> __end__;
	router -.-> out_of_scope;
	router -.-> specialist;
	specialist --> synthesize;
	out_of_scope --> __end__;
	synthesize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
