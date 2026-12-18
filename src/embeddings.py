"""Embeddings: de texto a vector con OpenAI. Lo usan los DOS procesos (ingesta y consulta).

Regla de oro: indexar y consultar con el MISMO modelo. Un vector solo se puede comparar con otro
generado por el mismo modelo; mezclarlos no tira error, pero la búsqueda devuelve basura.
Por eso el modelo sale de un solo lugar (`embedding_model()`) y la vector DB guarda con cuál se
construyó cada colección (ver src/vectorstore.py).

Reintentos: por ahora, los del SDK de OpenAI (2 por defecto). En la fase 4 se unifica con el
backoff del M1.
"""

import os
from dataclasses import dataclass

import numpy as np
from openai import OpenAI

DEFAULT_MODEL = "text-embedding-3-small"

# USD por 1M tokens de entrada (developers.openai.com/api/docs/pricing, verificado 2026-11-28).
PRICES_PER_1M = {
    "text-embedding-3-small": 0.02,
    "text-embedding-3-large": 0.13,
}

# Límites de la API: 2048 textos y 300.000 tokens por request, 8192 tokens por texto.
# 256 queda muy lejos de los límites; el corpus entero entra en una sola request.
BATCH_SIZE = 256


@dataclass
class EmbeddingResult:
    vectors: np.ndarray  # una fila por texto, en el mismo orden: shape (n_textos, dimensiones)
    model: str
    tokens: int

    @property
    def dimensions(self) -> int:
        return int(self.vectors.shape[1])

    @property
    def cost_usd(self) -> float:
        return self.tokens * PRICES_PER_1M.get(self.model, 0.0) / 1_000_000


def embedding_model() -> str:
    """El modelo configurado en el .env. Único lugar de donde sale."""
    return os.getenv("OPENAI_EMBEDDING_MODEL", DEFAULT_MODEL)


def embed(texts: list[str], model: str | None = None, client: OpenAI | None = None) -> EmbeddingResult:
    """Embeddea una lista de textos por lotes. Devuelve los vectores en el mismo orden."""
    if not texts:
        raise ValueError("embed() necesita al menos un texto")
    model = model or embedding_model()
    client = client or OpenAI()

    rows, tokens = [], 0
    for i in range(0, len(texts), BATCH_SIZE):
        resp = client.embeddings.create(model=model, input=texts[i:i + BATCH_SIZE])
        # La API devuelve cada vector con su `index`: ordenamos por las dudas.
        rows += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        tokens += resp.usage.total_tokens
    return EmbeddingResult(np.array(rows, dtype=np.float32), model, tokens)
