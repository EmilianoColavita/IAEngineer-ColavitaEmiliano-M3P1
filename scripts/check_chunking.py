"""Verificaciones del chunking, sin API ni costo.

Uso, desde la raíz del repo:
    python -m scripts.check_chunking
"""

import re
import sys

from ingest.chunking import (
    FIXED_SIZE, SECTION_MAX_TOKENS, STRATEGIES, build_chunks, chunk_by_section, count_tokens,
    load_corpus, slugify, split_lines, uncovered_text,
)

ID_RE = re.compile(r"^[\w.-]+\.md#[a-z0-9-]+#\d+$")
_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"{'OK  ' if cond else 'FAIL'}  {msg}")
    _fallas += not cond


def main() -> int:
    docs = load_corpus()
    check(len(docs) == 3 and all(len(d.sections) == 6 for d in docs),
          f"corpus: {len(docs)} documentos × {[len(d.sections) for d in docs]} secciones")
    check(slugify("Licencias y Vacaciones") == "licencias-y-vacaciones", "slugify básico")
    check(slugify("Políticas de Contraseñas y MFA") == "politicas-de-contrasenas-y-mfa",
          "slugify quita tildes y eñes")

    for strategy in STRATEGIES:
        print(f"\n--- {strategy} ---")
        chunks = build_chunks(strategy, docs)
        ids = [c.chunk_id for c in chunks]
        check(len(ids) == len(set(ids)), f"{len(chunks)} chunks, ids únicos")
        check(all(ID_RE.match(i) for i in ids), "formato documento#seccion#n")
        check(all(c.chunk_id.startswith(c.source + "#") and c.strategy == strategy for c in chunks),
              "el id empieza por su documento y el campo strategy es correcto")
        check(all(c.content.strip() for c in chunks), "ningún chunk vacío")
        check(all(c.n_tokens == count_tokens(c.content) for c in chunks), "n_tokens es exacto")
        check(not any("�" in c.content for c in chunks), "sin caracteres rotos (�)")
        by_doc = {d.source: d for d in docs}
        check(all(c.content.endswith(by_doc[c.source].text[c.start_char:c.end_char]) for c in chunks),
              "start_char/end_char apuntan al texto original (la cita es rastreable)")
        check(all(not uncovered_text(d, chunks) for d in docs),
              "cobertura: todo el texto del corpus está en algún chunk")
        check(build_chunks(strategy, docs) == chunks, "determinista: dos corridas dan lo mismo")

        if strategy == "section":
            check(len(chunks) == 18, "un chunk por sección (18)")
            check(all(c.n_tokens <= SECTION_MAX_TOKENS for c in chunks), f"≤ {SECTION_MAX_TOKENS} tokens")
            check(all(c.content.startswith(f"# {by_doc[c.source].title}\n## {c.section}\n") for c in chunks),
                  "cada chunk lleva el título del documento y de la sección")
            check(sum(len(split_lines(d, chunks)) for d in docs) == 0, "ninguna línea partida")
        else:
            check(len(chunks) >= 20, f"≥ 20 chunks (requisito del enunciado): {len(chunks)}")
            check(all(c.n_tokens <= FIXED_SIZE for c in chunks), f"≤ {FIXED_SIZE} tokens")
            seguidos = [(a, b) for a, b in zip(chunks, chunks[1:]) if a.source == b.source]
            check(all(b.start_char < a.end_char for a, b in seguidos),
                  "chunks consecutivos se solapan (overlap)")
            check(all(c.content == by_doc[c.source].text[c.start_char:c.end_char] for c in chunks),
                  "el contenido es el texto original, sin agregados")

    print("\n--- red de seguridad de section (sección más larga que el máximo) ---")
    hr = next(d for d in docs if d.source == "hr_policies.md")
    partes = chunk_by_section(hr, max_tokens=60)
    licencias = [c for c in partes if c.section == "Licencias y Vacaciones"]
    check(len(licencias) > 1, f"con max_tokens=60 la sección se parte en {len(licencias)} chunks")
    check(all(c.content.startswith("# Políticas de Recursos Humanos - Nubbix\n## Licencias y Vacaciones\n")
              for c in licencias), "cada parte repite el encabezado")
    check([c.chunk_id.rsplit("#", 1)[1] for c in licencias] == [str(i) for i in range(len(licencias))],
          "las partes se numeran #0, #1, #2...")
    check(not uncovered_text(hr, partes), "partida igual cubre todo el texto")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
