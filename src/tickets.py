"""Base de tickets de Nubbix Desk (SQLite): la lógica de negocio, sin agente ni MCP.

Esta capa es la ÚLTIMA línea de defensa: cualquier camino que llegue a la base (la tool directa del
agente, el server MCP de la fase 5, un script) pasa por la misma validación. El server MCP valida
otra vez en su borde, pero no depende de eso para ser seguro.

Reglas:
- Toda consulta SQL es parametrizada (`?`): el texto del usuario nunca se concatena al SQL.
- Un empleado solo ve SUS tickets. Pedir el ticket de otro devuelve "no encontrado", igual que un id
  inexistente: así no se revela que ese ticket existe.
- Errores tipados: `InvalidInput` (el pedido está mal formado) ≠ `TicketNotFound` (está bien formado
  pero no hay nada) ≠ cualquier otra excepción (falló el sistema).

Esquema: el de referencia del enunciado + tres columnas:
- `created_at` y `updated_at` (ISO 8601, UTC): responder "desde cuándo" y ordenar los tickets.
- `idempotency_key` (única por empleado): crear un ticket NO se puede repetir gratis. Si el pedido se
  reintenta (timeout, caída del proceso antes del checkpoint), la misma clave devuelve el ticket ya
  creado en vez de crear otro.
"""
from __future__ import annotations

import re
import secrets
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "data" / "tickets.db"

CATEGORIES = ("IT", "HR", "Finance")
STATUSES = ("OPEN", "IN_PROGRESS", "CLOSED")
DESCRIPTION_MIN = 10
DESCRIPTION_MAX = 1000
EMAIL_MAX = 254  # límite práctico de una dirección de email (RFC 5321)

TICKET_ID_RE = re.compile(r"^TICK-[0-9A-F]{6}$")
# Deliberadamente simple: valida forma (algo@dominio.tld), no que la casilla exista.
EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}$")

SCHEMA = """
CREATE TABLE IF NOT EXISTS tickets (
    ticket_id      TEXT PRIMARY KEY,   -- ej. TICK-A1B2C3
    employee_email TEXT NOT NULL,
    category       TEXT NOT NULL,      -- IT, HR, Finance
    description    TEXT NOT NULL,
    status         TEXT NOT NULL,      -- OPEN, IN_PROGRESS, CLOSED
    created_at     TEXT NOT NULL,      -- extensión: ISO 8601 UTC
    updated_at     TEXT NOT NULL,      -- extensión: ISO 8601 UTC
    idempotency_key TEXT               -- extensión: clave del pedido de creación (NULL en el seed)
);
CREATE INDEX IF NOT EXISTS idx_tickets_email ON tickets (employee_email);
"""
KEY_INDEX = ("CREATE UNIQUE INDEX IF NOT EXISTS idx_tickets_idempotency "
             "ON tickets (employee_email, idempotency_key)")   # los NULL no chocan entre sí
KEY_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
COLUMNS = "ticket_id, employee_email, category, description, status, created_at, updated_at"


class TicketError(Exception):
    """Base de los errores esperables de la capa de tickets. `code` es estable (lo usan agente y MCP)."""
    code = "ERROR"


class InvalidInput(TicketError):
    code = "INVALID_INPUT"


class TicketNotFound(TicketError):
    code = "NOT_FOUND"


@dataclass(frozen=True)
class Ticket:
    ticket_id: str
    employee_email: str
    category: str
    description: str
    status: str
    created_at: str
    updated_at: str

    def to_dict(self) -> dict:
        return asdict(self)


# --- validación --------------------------------------------------------------------------------

def normalize_email(email: object) -> str:
    if not isinstance(email, str) or not email.strip():
        raise InvalidInput("Falta el email del empleado.")
    email = email.strip().lower()
    if len(email) > EMAIL_MAX or not EMAIL_RE.match(email):
        raise InvalidInput(f"Email inválido: {email[:60]!r}.")
    return email


def normalize_ticket_id(ticket_id: object) -> str:
    if not isinstance(ticket_id, str) or not ticket_id.strip():
        raise InvalidInput("Falta el id del ticket.")
    tid = ticket_id.strip().upper()
    if not TICKET_ID_RE.match(tid):
        raise InvalidInput(f"Id de ticket inválido: {ticket_id[:30]!r}. Formato esperado: TICK-XXXXXX "
                           "(6 caracteres hexadecimales).")
    return tid


def normalize_category(category: object) -> str:
    if not isinstance(category, str):
        raise InvalidInput("Falta la categoría.")
    for c in CATEGORIES:  # acepta "it", "finance"... pero guarda la forma canónica
        if category.strip().lower() == c.lower():
            return c
    raise InvalidInput(f"Categoría inválida: {category[:30]!r}. Opciones: {', '.join(CATEGORIES)}.")


def normalize_description(description: object) -> str:
    if not isinstance(description, str):
        raise InvalidInput("Falta la descripción.")
    text = " ".join(description.split())  # colapsa espacios y saltos de línea
    if len(text) < DESCRIPTION_MIN:
        raise InvalidInput(f"La descripción es muy corta (mínimo {DESCRIPTION_MIN} caracteres).")
    if len(text) > DESCRIPTION_MAX:
        raise InvalidInput(f"La descripción es muy larga (máximo {DESCRIPTION_MAX} caracteres).")
    return text


def normalize_key(key: object) -> str | None:
    if key is None:
        return None
    if not isinstance(key, str) or not KEY_RE.match(key):
        raise InvalidInput("Clave de idempotencia inválida (8 a 128 letras, números, '_' o '-').")
    return key


# --- acceso a la base --------------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path = DB_PATH) -> sqlite3.Connection:
    """Conexión con la tabla creada (idempotente). La base vacía también es válida."""
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    if "idempotency_key" not in {r["name"] for r in conn.execute("PRAGMA table_info(tickets)")}:
        conn.execute("ALTER TABLE tickets ADD COLUMN idempotency_key TEXT")  # base creada antes de la fase 5
    conn.execute(KEY_INDEX)
    return conn


def _row_to_ticket(row: sqlite3.Row) -> Ticket:
    return Ticket(**dict(row))


def new_ticket_id(conn: sqlite3.Connection) -> str:
    """TICK- + 6 hex aleatorios (criptográficamente: no adivinables en secuencia). Reintenta si choca."""
    for _ in range(10):
        tid = f"TICK-{secrets.token_hex(3).upper()}"
        if not conn.execute("SELECT 1 FROM tickets WHERE ticket_id = ?", (tid,)).fetchone():
            return tid
    raise RuntimeError("No se pudo generar un id de ticket único")


def find_by_key(employee_email: str, idempotency_key: str | None, *, path: Path = DB_PATH) -> Ticket | None:
    """El ticket que ese empleado creó con esa clave, si existe."""
    key = normalize_key(idempotency_key)
    if key is None:
        return None
    with closing(connect(path)) as conn:
        row = conn.execute(f"SELECT {COLUMNS} FROM tickets WHERE employee_email = ? AND idempotency_key = ?",
                           (normalize_email(employee_email), key)).fetchone()
    return _row_to_ticket(row) if row else None


def create_ticket(employee_email: str, category: str, description: str, *,
                  idempotency_key: str | None = None, path: Path = DB_PATH) -> Ticket:
    """Crea el ticket. Con una `idempotency_key` ya usada por el empleado, devuelve el existente."""
    email = normalize_email(employee_email)
    cat = normalize_category(category)
    desc = normalize_description(description)
    key = normalize_key(idempotency_key)
    with closing(connect(path)) as conn, conn:  # el segundo `conn` hace commit (o rollback)
        conn.execute("BEGIN IMMEDIATE")  # buscar la clave e insertar es UNA operación, aunque haya concurrencia
        if key is not None:
            row = conn.execute(f"SELECT {COLUMNS} FROM tickets WHERE employee_email = ? AND idempotency_key = ?",
                               (email, key)).fetchone()
            if row is not None:
                existing = _row_to_ticket(row)
                if (existing.category, existing.description) != (cat, desc):
                    raise InvalidInput("Esa clave de idempotencia ya se usó para otro ticket.")
                return existing
        now = _now()
        ticket = Ticket(new_ticket_id(conn), email, cat, desc, "OPEN", now, now)
        conn.execute(
            f"INSERT INTO tickets ({COLUMNS}, idempotency_key) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (ticket.ticket_id, ticket.employee_email, ticket.category, ticket.description, ticket.status,
             ticket.created_at, ticket.updated_at, key),
        )
    return ticket


def get_ticket(ticket_id: str, employee_email: str, *, path: Path = DB_PATH) -> Ticket:
    """El ticket, solo si es de este empleado. Si no existe o es de otro: TicketNotFound (el mismo error)."""
    tid = normalize_ticket_id(ticket_id)
    email = normalize_email(employee_email)
    with closing(connect(path)) as conn:
        row = conn.execute(
            f"SELECT {COLUMNS} FROM tickets WHERE ticket_id = ? AND employee_email = ?", (tid, email)
        ).fetchone()
    if row is None:
        raise TicketNotFound(f"No encontré el ticket {tid} entre los tickets de {email}.")
    return _row_to_ticket(row)


def list_tickets(employee_email: str, *, limit: int = 10, path: Path = DB_PATH) -> list[Ticket]:
    """Los tickets del empleado, del más reciente al más viejo. Lista vacía si no tiene."""
    email = normalize_email(employee_email)
    limit = max(1, min(int(limit), 50))
    with closing(connect(path)) as conn:
        rows = conn.execute(
            f"SELECT {COLUMNS} FROM tickets WHERE employee_email = ? ORDER BY created_at DESC, ticket_id LIMIT ?",
            (email, limit),
        ).fetchall()
    return [_row_to_ticket(r) for r in rows]


def insert_raw(conn: sqlite3.Connection, ticket: Ticket) -> None:
    """Inserta un ticket ya armado (id y fechas fijos). Solo para el seed: pasa igual por la validación."""
    normalize_ticket_id(ticket.ticket_id)
    normalize_email(ticket.employee_email)
    normalize_category(ticket.category)
    normalize_description(ticket.description)
    if ticket.status not in STATUSES:
        raise InvalidInput(f"Estado inválido: {ticket.status!r}")
    conn.execute(
        "INSERT INTO tickets (ticket_id, employee_email, category, description, status, created_at, updated_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?)",
        (ticket.ticket_id, ticket.employee_email, ticket.category, ticket.description, ticket.status,
         ticket.created_at, ticket.updated_at),
    )
