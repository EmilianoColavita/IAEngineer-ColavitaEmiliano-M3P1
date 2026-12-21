"""Precios por 1M de tokens (USD, tier estándar). Verificados en la página oficial de OpenAI el 2026-12-18.

Cambian seguido: si se cambia de modelo, verificar en https://developers.openai.com/api/docs/pricing.
Un modelo sin precio cargado es un error explícito (mejor que reportar costo 0 sin darse cuenta).
"""
from __future__ import annotations

# modelo: (input, input cacheado, output)
LLM_PRICES_PER_1M: dict[str, tuple[float, float, float]] = {
    "gpt-5.4-mini": (0.75, 0.075, 4.50),
    "gpt-5.4-nano": (0.20, 0.02, 1.25),
    "gpt-6-luna": (0.10, 0.01, 0.50),       # juez de los evals
}
EMBEDDING_PRICES_PER_1M: dict[str, float] = {"text-embedding-3-small": 0.02}


def _base_model(model: str) -> str:
    """'gpt-5.4-mini-2026-03-17' (snapshot que informa la API) → 'gpt-5.4-mini'."""
    for name in sorted(LLM_PRICES_PER_1M, key=len, reverse=True):
        if model == name or model.startswith(name + "-"):
            return name
    raise KeyError(f"No hay precio cargado para el modelo {model!r} (src/pricing.py)")


def llm_cost(model: str, input_tokens: int, output_tokens: int, cached_input_tokens: int = 0) -> float:
    price_in, price_cached, price_out = LLM_PRICES_PER_1M[_base_model(model)]
    uncached = max(input_tokens - cached_input_tokens, 0)
    return (uncached * price_in + cached_input_tokens * price_cached + output_tokens * price_out) / 1_000_000


def embedding_cost(model: str, tokens: int) -> float:
    return tokens * EMBEDDING_PRICES_PER_1M[model] / 1_000_000
