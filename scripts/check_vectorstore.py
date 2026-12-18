"""Verificaciones del vector store, sin API ni costo: vectores falsos en una carpeta temporal.

Uso, desde la raíz del repo:
    python -m scripts.check_vectorstore
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from ingest.chunking import build_chunks
from src.vectorstore import (
    EmbeddingModelMismatchError, IndexNotFoundError, VectorStore,
)

ROOT = Path(__file__).resolve().parent.parent
DIM = 8
_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"{'OK  ' if cond else 'FAIL'}  {msg}")
    _fallas += not cond


def raises(fn, exc) -> bool:
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


def fake_vectors(n: int) -> np.ndarray:
    """Vectores aleatorios normalizados (semilla fija): el chunk i se encuentra buscando su vector."""
    v = np.random.default_rng(0).normal(size=(n, DIM))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def main() -> int:
    chunks = build_chunks("section")[:6]
    vectors = fake_vectors(len(chunks))
    info = {"strategy": "section", "embedding_model": "fake-model", "dimensions": DIM}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        path = Path(tmp)
        store = VectorStore("section", path=path)

        check(raises(store.count, IndexNotFoundError), "sin ingesta: IndexNotFoundError (no un error críptico)")

        store.rebuild(chunks, vectors, info)
        check(store.count() == 6, "rebuild guarda los 6 chunks")
        check(store.info()["embedding_model"] == "fake-model", "la colección guarda el modelo que la construyó")

        results = store.search(vectors[2], k=3)
        check(results[0].chunk.chunk_id == chunks[2].chunk_id, "buscar el vector del chunk 2 devuelve el chunk 2 primero")
        check(abs(results[0].score - 1.0) < 1e-3, f"y con score ≈ 1 (dio {results[0].score})")
        check([r.score for r in results] == sorted((r.score for r in results), reverse=True),
              "resultados ordenados de mayor a menor score")
        check(results[0].chunk == chunks[2], "el chunk vuelve idéntico: contenido y metadatos intactos")

        check(raises(lambda: store.check_model("otro-modelo"), EmbeddingModelMismatchError),
              "consultar con otro modelo de embeddings: EmbeddingModelMismatchError")
        store.check_model("fake-model")  # el correcto no tira error
        check(raises(lambda: store.search(np.ones(DIM + 1), k=1), ValueError),
              "vector de otra dimensión: ValueError")
        col = store.client.get_collection(store.name, embedding_function=None)
        check(raises(lambda: col.query(query_texts=["hola"], n_results=1), Exception),
              "Chroma se niega a embeddear texto por su cuenta (query_texts falla)")

        check([c.chunk_id for c in store.all_chunks()] == [c.chunk_id for c in chunks],
              "all_chunks devuelve todos, en orden de documento")

        store.rebuild(chunks[:3], vectors[:3], info)
        check(store.count() == 3, "re-ingestar reconstruye: 3 chunks, sin duplicados ni restos de antes")

        otra = VectorStore("fixed", path=path)
        check(raises(otra.count, IndexNotFoundError), "cada estrategia tiene su propia colección")

        # Persistencia de verdad: OTRO proceso de Python abre el índice desde el disco.
        code = ("from pathlib import Path; from src.vectorstore import VectorStore; "
                f"print(VectorStore('section', path=Path(r'{path}')).count())")
        out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True)
        check(out.stdout.strip() == "3", f"otro proceso lee el índice desde disco (count={out.stdout.strip() or out.stderr[-200:]})")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
