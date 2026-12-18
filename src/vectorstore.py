"""Vector store: Chroma local persistente, una colección por estrategia de chunking.

Cada registro guarda cuatro cosas: id (para citar), vector (para buscar), texto (para que lea el
LLM) y metadatos (para rastrear la cita al documento).

Decisiones:
  - Métrica coseno. Chroma devuelve DISTANCIA (1 - coseno, más chico = más parecido); acá se
    convierte a score = 1 - distancia (más alto = mejor), que es lo que va en el JSON de salida.
  - `embedding_function=None`: Chroma nunca embeddea por su cuenta. Si alguien le pasa texto en
    vez de vectores, falla. Sin esto, usaría su modelo local por defecto y la búsqueda compararía
    vectores de dos modelos distintos sin avisar.
  - La colección guarda con qué modelo se construyó; consultar con otro modelo es un error.
  - Re-ingestar borra y reconstruye la colección: nunca quedan chunks viejos.
"""

from dataclasses import dataclass
from pathlib import Path

import chromadb
import numpy as np
from chromadb.errors import NotFoundError

from ingest.chunking import Chunk

INDEX_DIR = Path(__file__).resolve().parent.parent / "data" / "index"
COLLECTION_PREFIX = "nubbix_"  # nubbix_section, nubbix_fixed (Chroma exige ≥3 caracteres)
WRITE_BATCH = 100


class IndexNotFoundError(RuntimeError):
    """La colección no existe: falta correr la ingesta."""


class EmbeddingModelMismatchError(RuntimeError):
    """Se quiere consultar con un modelo de embeddings distinto del que construyó el índice."""


@dataclass
class SearchResult:
    chunk: Chunk
    score: float  # similitud coseno: 1 = idéntico


def collection_name(strategy: str) -> str:
    return f"{COLLECTION_PREFIX}{strategy}"


class VectorStore:
    def __init__(self, strategy: str, path: Path = INDEX_DIR):
        self.strategy = strategy
        self.name = collection_name(strategy)
        self.path = path
        self.client = chromadb.PersistentClient(
            path=str(path), settings=chromadb.Settings(anonymized_telemetry=False)
        )

    # --- escritura (ingesta) -------------------------------------------------------------

    def rebuild(self, chunks: list[Chunk], vectors: np.ndarray, info: dict) -> None:
        """Borra la colección (si existe) y la vuelve a crear con estos chunks.

        `info`: datos del índice que se guardan en la colección (modelo, dimensiones, parámetros).
        Solo admite valores str/int/float/bool (restricción de Chroma).
        """
        if len(chunks) != len(vectors):
            raise ValueError(f"{len(chunks)} chunks pero {len(vectors)} vectores")
        try:
            self.client.delete_collection(self.name)
        except NotFoundError:
            pass  # primera ingesta: no había nada que borrar
        col = self.client.create_collection(
            self.name,
            configuration={"hnsw": {"space": "cosine"}},
            embedding_function=None,
            metadata=info,
        )
        for i in range(0, len(chunks), WRITE_BATCH):
            lote = chunks[i:i + WRITE_BATCH]
            col.add(
                ids=[c.chunk_id for c in lote],
                embeddings=vectors[i:i + WRITE_BATCH].tolist(),
                documents=[c.content for c in lote],
                metadatas=[c.metadata() for c in lote],
            )

    # --- lectura (consulta) --------------------------------------------------------------

    def _collection(self):
        try:
            return self.client.get_collection(self.name, embedding_function=None)
        except NotFoundError:
            raise IndexNotFoundError(
                f"No existe el índice '{self.name}' en {self.path}. "
                f"Corré primero: python -m ingest.ingest --strategy {self.strategy}"
            ) from None

    def info(self) -> dict:
        return dict(self._collection().metadata or {})

    def count(self) -> int:
        return self._collection().count()

    def check_model(self, model: str) -> None:
        built_with = self.info().get("embedding_model")
        if built_with != model:
            raise EmbeddingModelMismatchError(
                f"El índice '{self.name}' se construyó con {built_with!r} y se quiere consultar con "
                f"{model!r}. Volvé a correr la ingesta o cambiá OPENAI_EMBEDDING_MODEL."
            )

    def search(self, vector: np.ndarray, k: int = 5, source: str | None = None) -> list[SearchResult]:
        """Los k chunks más parecidos a `vector`, del más al menos similar.

        `source`: si se indica, solo busca en los chunks de ese documento (filtro de metadata de Chroma).
        """
        col = self._collection()
        expected = col.metadata.get("dimensions")
        if expected and len(vector) != expected:
            raise ValueError(f"El vector tiene {len(vector)} dimensiones y el índice {expected}")
        r = col.query(
            query_embeddings=[np.asarray(vector).tolist()],
            n_results=min(k, col.count()),
            where={"source": source} if source else None,
            include=["documents", "metadatas", "distances"],
        )
        return [
            SearchResult(Chunk(**meta, content=doc), round(1.0 - dist, 4))
            for doc, meta, dist in zip(r["documents"][0], r["metadatas"][0], r["distances"][0])
        ]

    def all_chunks(self) -> list[Chunk]:
        """Todos los chunks (sin vectores), en orden de documento. Lo usa BM25."""
        r = self._collection().get(include=["documents", "metadatas"])
        chunks = [Chunk(**meta, content=doc) for doc, meta in zip(r["documents"], r["metadatas"])]
        return sorted(chunks, key=lambda c: (c.source, c.chunk_index))
