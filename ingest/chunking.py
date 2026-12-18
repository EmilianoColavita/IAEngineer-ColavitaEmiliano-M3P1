"""Chunking: carga del corpus y dos estrategias para partirlo, con metadatos por chunk.

Estrategias (se eligen por nombre, ver `build_chunks`):

  section  Un chunk por sección `##`, con el título del documento y de la sección adelante
           para que el chunk se entienda solo. Si una sección supera `SECTION_MAX_TOKENS`,
           se parte por líneas y cada parte repite el encabezado.

  fixed    Ventanas de `FIXED_SIZE` tokens que avanzan dejando `FIXED_OVERLAP` tokens de
           solapamiento con la anterior. NO mira la estructura: una ventana puede cruzar de una
           sección a otra. El tamaño se mide en tokens, pero los cortes caen en límites de
           palabra (cortar un token por la mitad rompe las letras con tilde).

El corpus no se modifica: la estructura (secciones, slugs, ids) se deriva acá.
"""

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import tiktoken
from pydantic import BaseModel, ConfigDict

CORPUS_DIR = Path(__file__).resolve().parent.parent / "data" / "corpus"

Strategy = Literal["section", "fixed"]
STRATEGIES: tuple[str, ...] = ("section", "fixed")

SECTION_MAX_TOKENS = 300  # red de seguridad: hoy la sección más larga tiene ~130 tokens
FIXED_SIZE = 80  # más chico que una sección (60-130 tokens), para que las estrategias difieran
FIXED_OVERLAP = 20  # 25%: un dato que cae en el borde aparece entero en alguna de las dos ventanas

# Índices que se construyen: nombre → (estrategia, parámetros). Cada uno es una colección propia.
# "section" y "fixed" son la comparación del entregable; "fixed_large" es la variante de fixed con
# overlap ≥ la oración más larga del corpus (57 tokens): no parte oraciones, pero duplica texto.
INDEXES: dict[str, tuple[str, dict]] = {
    "section": ("section", {"max_tokens": SECTION_MAX_TOKENS}),
    "fixed": ("fixed", {"size": FIXED_SIZE, "overlap": FIXED_OVERLAP}),
    "fixed_large": ("fixed", {"size": 100, "overlap": 50}),
}


def build_index_chunks(index: str, docs: "list[Document] | None" = None) -> "list[Chunk]":
    """Los chunks de un índice registrado en INDEXES (estrategia + sus parámetros)."""
    if index not in INDEXES:
        raise ValueError(f"Índice desconocido: {index!r}. Opciones: {', '.join(INDEXES)}")
    strategy, params = INDEXES[index]
    return build_chunks(strategy, docs, **params)

# text-embedding-3-small usa cl100k_base (verificado con tiktoken.encoding_for_model).
_ENCODING = tiktoken.get_encoding("cl100k_base")
_TITLE_RE = re.compile(r"^# +(.+?)\s*$", re.M)
_SECTION_RE = re.compile(r"^## +(.+?)\s*$", re.M)


def count_tokens(text: str) -> int:
    return len(_ENCODING.encode(text))


def slugify(text: str) -> str:
    """'Licencias y Vacaciones' -> 'licencias-y-vacaciones' (sin tildes ni símbolos)."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")


# --- Contrato del chunk -------------------------------------------------------------------


class Chunk(BaseModel):
    """Un pedazo del corpus listo para embeddear, con todo lo necesario para citarlo."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: str  # documento#slug-de-seccion#n, ej. hr_policies.md#licencias-y-vacaciones#0
    source: str  # archivo de origen, ej. hr_policies.md
    section: str  # título de la sección donde EMPIEZA el chunk
    strategy: Strategy
    chunk_index: int  # orden dentro del documento (0, 1, 2...)
    n_tokens: int
    start_char: int  # posición del texto original que cubre el chunk: [start_char, end_char)
    end_char: int
    content: str  # lo que se embeddea y lo que ve el LLM

    def metadata(self) -> dict:
        """Todo menos el contenido: lo que se guarda como metadatos en la vector DB."""
        return self.model_dump(exclude={"content"})


# --- Carga del corpus ---------------------------------------------------------------------


@dataclass(frozen=True)
class Section:
    title: str
    slug: str
    heading_start: int  # dónde empieza la línea "## ..."
    body_start: int  # el cuerpo, sin el encabezado ni espacios en los bordes
    body_end: int


@dataclass(frozen=True)
class Document:
    source: str
    title: str
    text: str
    sections: tuple[Section, ...]

    def section_at(self, char: int) -> Section:
        """La última sección que empieza antes de `char` (o la primera, si `char` es el título)."""
        current = self.sections[0]
        for s in self.sections:
            if s.heading_start <= char:
                current = s
        return current


def parse_document(source: str, text: str) -> Document:
    title_match = _TITLE_RE.search(text)
    title = title_match.group(1) if title_match else source
    headings = list(_SECTION_RE.finditer(text))
    if not headings:
        raise ValueError(f"{source}: no tiene secciones '## '")

    sections, used_slugs = [], set()
    for i, h in enumerate(headings):
        end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
        raw = text[h.end():end]
        body_start = h.end() + (len(raw) - len(raw.lstrip()))
        body_end = h.end() + len(raw.rstrip())
        slug = base = slugify(h.group(1))
        n = 2
        while slug in used_slugs:  # dos secciones con el mismo título: ids distintos igual
            slug, n = f"{base}-{n}", n + 1
        used_slugs.add(slug)
        sections.append(Section(h.group(1), slug, h.start(), body_start, body_end))
    return Document(source, title, text, tuple(sections))


def load_corpus(corpus_dir: Path = CORPUS_DIR) -> list[Document]:
    paths = sorted(corpus_dir.glob("*.md"))
    if not paths:
        raise FileNotFoundError(f"No hay documentos .md en {corpus_dir}")
    return [parse_document(p.name, p.read_text(encoding="utf-8")) for p in paths]


# --- Estrategias --------------------------------------------------------------------------


class _IdMaker:
    """Numera los chunks por (documento, sección): el n del chunk_id arranca en 0 en cada sección."""

    def __init__(self, source: str):
        self.source = source
        self.counts: dict[str, int] = {}

    def next(self, section: Section) -> str:
        n = self.counts.get(section.slug, 0)
        self.counts[section.slug] = n + 1
        return f"{self.source}#{section.slug}#{n}"


def _line_spans(text: str, start: int, end: int) -> list[tuple[int, int]]:
    """Posiciones [inicio, fin) de cada línea no vacía de text[start:end]."""
    spans, pos = [], start
    for line in text[start:end].split("\n"):
        if line.strip():
            spans.append((pos, pos + len(line.rstrip())))
        pos += len(line) + 1
    return spans


def chunk_by_section(doc: Document, max_tokens: int = SECTION_MAX_TOKENS) -> list[Chunk]:
    chunks, ids = [], _IdMaker(doc.source)
    for s in doc.sections:
        header = f"# {doc.title}\n## {s.title}\n"
        budget = max_tokens - count_tokens(header)
        # Agrupa líneas consecutivas sin pasar el presupuesto. Una línea sola nunca se parte.
        groups: list[list[tuple[int, int]]] = [[]]
        for span in _line_spans(doc.text, s.body_start, s.body_end):
            candidate = groups[-1] + [span]
            if groups[-1] and count_tokens(doc.text[candidate[0][0]:span[1]]) > budget:
                groups.append([span])
            else:
                groups[-1] = candidate
        for group in groups:
            start, end = group[0][0], group[-1][1]
            content = header + doc.text[start:end]
            chunks.append(Chunk(
                chunk_id=ids.next(s), source=doc.source, section=s.title, strategy="section",
                chunk_index=len(chunks), n_tokens=count_tokens(content),
                start_char=start, end_char=end, content=content,
            ))
    return chunks


def chunk_fixed(doc: Document, size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("overlap tiene que ser >= 0 y menor que size")
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", doc.text)]

    def tokens(i: int, j: int) -> int:  # tokens del texto original entre la palabra i y la j-1
        return count_tokens(doc.text[words[i][0]:words[j - 1][1]])

    chunks, ids, start = [], _IdMaker(doc.source), 0
    while start < len(words):
        end = start + 1
        while end < len(words) and tokens(start, end + 1) <= size:
            end += 1
        a, b = words[start][0], words[end - 1][1]
        section = doc.section_at(a)
        content = doc.text[a:b]
        chunks.append(Chunk(
            chunk_id=ids.next(section), source=doc.source, section=section.title, strategy="fixed",
            chunk_index=len(chunks), n_tokens=count_tokens(content),
            start_char=a, end_char=b, content=content,
        ))
        if end == len(words):
            break
        # La próxima ventana arranca retrocediendo desde el final hasta juntar `overlap` tokens.
        next_start = end
        while next_start - 1 > start and tokens(next_start - 1, end) <= overlap:
            next_start -= 1
        start = next_start
    return chunks


def build_chunks(strategy: str, docs: list[Document] | None = None, **params) -> list[Chunk]:
    """Punto de entrada de la ingesta: todos los chunks del corpus con la estrategia elegida.

    `params` permite probar otros valores sin tocar el código, ej. size=120, overlap=30.
    """
    docs = docs if docs is not None else load_corpus()
    if strategy == "section":
        return [c for d in docs for c in chunk_by_section(d, **params)]
    if strategy == "fixed":
        return [c for d in docs for c in chunk_fixed(d, **params)]
    raise ValueError(f"Estrategia desconocida: {strategy!r}. Opciones: {', '.join(STRATEGIES)}")


# --- Diagnóstico (lo usan ver_chunks y check_chunking) ------------------------------------


def split_lines(doc: Document, chunks: list[Chunk]) -> list[str]:
    """Líneas del cuerpo que NINGÚN chunk contiene enteras: datos partidos al medio.

    Es el problema típico del tamaño fijo: "Matrimonio: 10 días" en un chunk y "corridos" en otro.
    """
    spans = [(c.start_char, c.end_char) for c in chunks if c.source == doc.source]
    partidas = []
    for s in doc.sections:
        for a, b in _line_spans(doc.text, s.body_start, s.body_end):
            if not any(ca <= a and b <= cb for ca, cb in spans):
                partidas.append(doc.text[a:b])
    return partidas


def uncovered_text(doc: Document, chunks: list[Chunk]) -> str:
    """Texto del cuerpo de las secciones que no quedó en ningún chunk (debería ser vacío)."""
    covered = [False] * len(doc.text)
    for c in chunks:
        if c.source == doc.source:
            covered[c.start_char:c.end_char] = [True] * (c.end_char - c.start_char)
    missing = []
    for s in doc.sections:
        missing += [ch for i, ch in enumerate(doc.text[s.body_start:s.body_end], s.body_start)
                    if not covered[i] and not ch.isspace()]
    return "".join(missing)
