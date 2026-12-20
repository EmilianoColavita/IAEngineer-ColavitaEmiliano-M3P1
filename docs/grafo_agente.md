# Grafo del agente (fase 3)

Generado con `python -m scripts.demo_checkpoints`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	guard(guard)
	agent(agent)
	tools(tools)
	closing(closing)
	__end__([<p>__end__</p>]):::last
	__start__ --> guard;
	agent -.-> __end__;
	agent -.-> closing;
	agent -.-> tools;
	guard -.-> agent;
	guard -.-> closing;
	tools -.-> closing;
	tools -.-> guard;
	closing --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```
