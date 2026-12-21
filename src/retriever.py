"""Retriever: búsqueda vectorial, léxica (BM25) o híbrida (fusión RRF de las dos).

Reciprocal Rank Fusion (RRF): cada buscador aporta 1 / (K_RRF + posición) por cada chunk que
devuelve; se suman y se ordena. Usa POSICIONES, no scores: el coseno (0.2–0.7) y BM25 (0–15)
están en escalas incomparables, y sumarlos directamente haría que BM25 mande siempre.
  - K_RRF = 60 (el valor del paper original y el de clase): suaviza la diferencia entre el 1.º y
    el 2.º; un chunk que aparece bien rankeado en las DOS listas le gana a uno que es 1.º en una sola.
  - CANDIDATES = 20: cuántos resultados pide cada buscador antes de fusionar.

BM25 se construye en memoria desde los chunks del índice (Chroma no hace búsqueda léxica BM25).
Con 18–52 chunks es instantáneo; con millones habría que persistirlo o usar una DB que lo traiga.
"""

from dataclasses import dataclass

import numpy as np

from ingest.chunking import Chunk
from src import tracing
from src.bm25 import BM25
from src.embeddings import embed, embedding_model
from src.vectorstore import VectorStore

MODES = ("vector", "bm25", "hybrid")
K_RRF = 60
CANDIDATES = 20


@dataclass
class Retrieved:
    chunk: Chunk
    score: float  # el del modo pedido
    vector_score: float | None = None
    bm25_score: float | None = None


def rrf(rankings: list[list[str]], k: int = K_RRF) -> list[tuple[str, float]]:
    """Fusiona listas de ids ordenadas (de más a menos relevante) por Reciprocal Rank Fusion."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for position, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


class Retriever:
    def __init__(self, index: str = "section", source: str | None = None):
        """`source`: restringe TODA búsqueda a un documento (ej. "hr_policies.md").

        Es el permiso mínimo de cada especialista en Nubbix Desk: el filtro lo aplica el código
        (en Chroma y en BM25), no el prompt, así que ninguna consulta puede leer otro dominio.
        """
        self.index = index
        self.source = source
        self.store = VectorStore(index)
        self.model = embedding_model()
        self.store.check_model(self.model)  # nunca consultar con otro modelo que el del índice
        chunks = [c for c in self.store.all_chunks() if source is None or c.source == source]
        if not chunks:
            raise ValueError(f"El índice '{index}' no tiene chunks del documento {source!r}")
        self.by_id = {c.chunk_id: c for c in chunks}
        self.bm25 = BM25([c.chunk_id for c in chunks], [c.content for c in chunks])
        self.embedding_tokens = 0  # tokens gastados embeddeando preguntas (para el costo)

    def embed_query(self, question: str) -> np.ndarray:
        with tracing.observe("embedding", "embedding", model=self.model, input=question) as obs:
            result = embed([question], model=self.model)
            obs.update(usage_details={"input": result.tokens}, cost_details={"total": result.cost_usd})
        self.embedding_tokens += result.tokens
        return result.vectors[0]

    def search(self, question: str, k: int = 5, mode: str = "hybrid",
               vector: np.ndarray | None = None) -> list[Retrieved]:
        """Top-k chunks. `vector`: embedding ya calculado de la pregunta (los evals lo reutilizan)."""
        if mode not in MODES:
            raise ValueError(f"Modo desconocido: {mode!r}. Opciones: {', '.join(MODES)}")
        n = CANDIDATES if mode == "hybrid" else k

        vec_hits: dict[str, float] = {}
        if mode in ("vector", "hybrid"):
            v = vector if vector is not None else self.embed_query(question)
            vec_hits = {r.chunk.chunk_id: r.score for r in self.store.search(v, k=n, source=self.source)
                        if r.chunk.chunk_id in self.by_id}  # defensa extra: nunca otro documento
        bm25_hits: dict[str, float] = {}
        if mode in ("bm25", "hybrid"):
            bm25_hits = dict(self.bm25.search(question, k=n))

        if mode == "vector":
            ranked = list(vec_hits.items())
        elif mode == "bm25":
            ranked = list(bm25_hits.items())
        else:
            ranked = [(i, round(s, 5)) for i, s in rrf([list(vec_hits), list(bm25_hits)])]

        return [Retrieved(self.by_id[i], s, vec_hits.get(i), bm25_hits.get(i)) for i, s in ranked[:k]]
