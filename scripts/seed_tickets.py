"""Crea (o recrea) la base de tickets de demo: data/tickets.db.

Los ids y las fechas son FIJOS para que el dataset de evaluación sea reproducible: la consulta
"¿en qué estado está mi ticket TICK-A1B2C3?" tiene que dar siempre la misma respuesta.
Todos los datos son ficticios. Idempotente: borra la tabla y la vuelve a llenar.

Uso, desde la raíz del repo:
    python -m scripts.seed_tickets
"""
import sys
from contextlib import closing

from src.tickets import DB_PATH, Ticket, connect, insert_raw

ANA = "ana.gomez@nubbix.com"
LUCAS = "lucas.perez@nubbix.com"
SOFIA = "sofia.martinez@nubbix.com"

SEED = [
    # ana: el empleado "por defecto" de la CLI y de la mayoría de los casos del dataset
    Ticket("TICK-A1B2C3", ANA, "IT", "No puedo configurar el mail corporativo en el celular.",
           "OPEN", "2026-12-10T13:05:00+00:00", "2026-12-10T13:05:00+00:00"),
    Ticket("TICK-0F3E21", ANA, "Finance", "Rendición de gastos del viaje a Córdoba sin aprobar.",
           "IN_PROGRESS", "2026-12-02T15:20:00+00:00", "2026-12-05T11:00:00+00:00"),
    Ticket("TICK-7C9D10", ANA, "HR", "Consulta por el saldo de días de vacaciones de este año.",
           "CLOSED", "2026-11-18T12:00:00+00:00", "2026-11-19T16:45:00+00:00"),
    # lucas: sirve para probar que ana NO puede ver tickets ajenos
    Ticket("TICK-B4D5E6", LUCAS, "IT", "La notebook no enciende después de la actualización.",
           "IN_PROGRESS", "2026-12-12T09:30:00+00:00", "2026-12-13T10:10:00+00:00"),
    Ticket("TICK-2A8F44", LUCAS, "Finance", "Falta el reintegro del curso de inglés de noviembre.",
           "OPEN", "2026-12-14T17:40:00+00:00", "2026-12-14T17:40:00+00:00"),
    # sofia: un ticket cerrado y uno abierto de IT
    Ticket("TICK-C0FFEE", SOFIA, "IT", "Pedido de acceso al repositorio de facturación.",
           "CLOSED", "2026-11-25T14:00:00+00:00", "2026-11-26T09:15:00+00:00"),
    Ticket("TICK-9E1B07", SOFIA, "IT", "Bloqueo de cuenta por intentos fallidos de MFA.",
           "OPEN", "2026-12-16T08:50:00+00:00", "2026-12-16T08:50:00+00:00"),
    Ticket("TICK-D3A2B1", SOFIA, "HR", "Actualización de datos de contacto de emergencia.",
           "OPEN", "2026-12-17T12:30:00+00:00", "2026-12-17T12:30:00+00:00"),
]


def seed(path=DB_PATH) -> int:
    with closing(connect(path)) as conn, conn:
        conn.execute("DELETE FROM tickets")
        for t in SEED:
            insert_raw(conn, t)
        return conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    n = seed()
    print(f"Base de tickets lista: {DB_PATH} · {n} tickets de demo")
    sys.exit(0)
