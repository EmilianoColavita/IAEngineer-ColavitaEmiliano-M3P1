"""Ingesta: corpus → chunks → embeddings → Chroma. Construye el índice de cero, por estrategia.

Uso, desde la raíz del repo:
    python -m ingest.ingest --strategy section
    python -m ingest.ingest --strategy fixed
    python -m ingest.ingest --strategy fixed_large   # variante de fixed (100/50), medida en evals
    python -m ingest.ingest --strategy all           # las tres

Cada corrida BORRA y reconstruye la colección de esa estrategia (nunca quedan chunks viejos).
La consulta solo lee el índice: no hace falta volver a correr esto salvo que cambie el corpus,
la estrategia o el modelo de embeddings.
"""

import argparse
import sys
import time
from datetime import datetime, timezone

from dotenv import load_dotenv

from ingest.chunking import INDEXES, build_index_chunks, load_corpus
from src.embeddings import embed, embedding_model
from src.vectorstore import VectorStore


def ingest(index: str) -> dict:
    """Construye el índice `index` (ver INDEXES) y devuelve un resumen de lo que hizo."""
    t0 = time.perf_counter()
    docs = load_corpus()
    chunks = build_index_chunks(index, docs)
    result = embed([c.content for c in chunks], model=embedding_model())

    strategy, params = INDEXES[index]
    info = {
        "index": index,
        "strategy": strategy,
        "params": ", ".join(f"{k}={v}" for k, v in params.items()),
        "embedding_model": result.model,
        "dimensions": result.dimensions,
        "distance": "cosine",
        "n_chunks": len(chunks),
        "n_documents": len(docs),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store = VectorStore(index)
    store.rebuild(chunks, result.vectors, info)

    return {**info, "stored": store.count(), "tokens": result.tokens,
            "cost_usd": result.cost_usd, "seconds": round(time.perf_counter() - t0, 2)}


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Construye el índice vectorial de una estrategia.")
    parser.add_argument("--strategy", required=True, choices=[*INDEXES, "all"])
    args = parser.parse_args()

    for index in INDEXES if args.strategy == "all" else (args.strategy,):
        r = ingest(index)
        print(f"[{index}] {r['n_documents']} documentos → {r['n_chunks']} chunks "
              f"({r['strategy']}: {r['params']})")
        print(f"      embeddings: {r['embedding_model']}, {r['dimensions']} dims, "
              f"{r['tokens']} tokens, USD {r['cost_usd']:.6f}")
        print(f"      Chroma: colección {VectorStore(index).name}, {r['stored']} registros, "
              f"distancia {r['distance']}  ·  {r['seconds']} s")
        if r["stored"] != r["n_chunks"]:
            print(f"ERROR: se guardaron {r['stored']} de {r['n_chunks']} chunks", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
