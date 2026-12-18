"""Verificaciones de la base de tickets (src/tickets.py), sin API ni costo. Usa una base temporal.

Uso, desde la raíz del repo:
    python -m scripts.check_tickets
"""
import sqlite3
import sys
import tempfile
from contextlib import closing
from pathlib import Path

from scripts.seed_tickets import ANA, LUCAS, SEED, seed
from src import tickets
from src.tickets import InvalidInput, TicketNotFound

_fallas = 0


def check(cond: bool, msg: str) -> None:
    global _fallas
    print(f"  [{'OK' if cond else 'FALLA'}] {msg}")
    _fallas += not cond


def raises(exc: type[Exception], fn, *args, **kwargs) -> bool:
    try:
        fn(*args, **kwargs)
    except exc:
        return True
    except Exception as e:  # otra excepción: también es una falla del check
        print(f"         (lanzó {type(e).__name__}: {e})")
        return False
    return False


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "tickets.db"

        print("--- seed ---")
        check(seed(db) == len(SEED), f"el seed carga {len(SEED)} tickets")
        check(seed(db) == len(SEED), "correrlo dos veces deja el mismo estado (idempotente)")

        print("\n--- consultar ---")
        t = tickets.get_ticket("TICK-A1B2C3", ANA, path=db)
        check(t.status == "OPEN" and t.category == "IT", "TICK-A1B2C3 de ana: IT, OPEN")
        check(tickets.get_ticket("tick-a1b2c3", " Ana.Gomez@Nubbix.com ", path=db).ticket_id == "TICK-A1B2C3",
              "normaliza mayúsculas y espacios del id y del email")
        check(raises(TicketNotFound, tickets.get_ticket, "TICK-FFFFFF", ANA, path=db),
              "id bien formado pero inexistente → NOT_FOUND")
        check(raises(TicketNotFound, tickets.get_ticket, "TICK-B4D5E6", ANA, path=db),
              "ticket de lucas pedido por ana → NOT_FOUND (no revela que existe)")
        check(tickets.get_ticket("TICK-B4D5E6", LUCAS, path=db).employee_email == LUCAS,
              "el mismo ticket pedido por lucas sí aparece")
        for bad in ["A1B2C3", "TICK-123", "TICK-GGGGGG", "TICK-A1B2C3' OR '1'='1", "", None, 123]:
            check(raises(InvalidInput, tickets.get_ticket, bad, ANA, path=db), f"id inválido {bad!r} → INVALID_INPUT")

        print("\n--- listar ---")
        mine = tickets.list_tickets(ANA, path=db)
        check([x.ticket_id for x in mine] == ["TICK-A1B2C3", "TICK-0F3E21", "TICK-7C9D10"],
              "ana ve sus 3 tickets, el más reciente primero")
        check(all(x.employee_email == ANA for x in mine), "y ninguno ajeno")
        check(tickets.list_tickets("nadie@nubbix.com", path=db) == [], "empleado sin tickets → lista vacía")

        print("\n--- crear ---")
        new = tickets.create_ticket(ANA, "it", "  No me   anda la VPN desde casa.\n", path=db)
        check(tickets.TICKET_ID_RE.match(new.ticket_id) is not None, f"id generado con formato válido ({new.ticket_id})")
        check(new.category == "IT" and new.status == "OPEN", "categoría canónica y estado OPEN")
        check(new.description == "No me anda la VPN desde casa.", "descripción con espacios colapsados")
        check(tickets.get_ticket(new.ticket_id, ANA, path=db) == new, "se puede consultar después de crearlo")
        for email, cat, desc, why in [
            ("no-es-un-email", "IT", "Descripción suficientemente larga", "email inválido"),
            ("", "IT", "Descripción suficientemente larga", "email vacío"),
            (ANA, "Legales", "Descripción suficientemente larga", "categoría fuera del enum"),
            (ANA, "IT", "corta", "descripción muy corta"),
            (ANA, "IT", "x" * (tickets.DESCRIPTION_MAX + 1), "descripción muy larga"),
            (ANA, "IT", None, "descripción ausente"),
        ]:
            check(raises(InvalidInput, tickets.create_ticket, email, cat, desc, path=db), f"{why} → INVALID_INPUT")

        print("\n--- inyección SQL ---")
        evil = "Error'); DROP TABLE tickets; --"
        t = tickets.create_ticket(ANA, "IT", evil, path=db)
        check(tickets.get_ticket(t.ticket_id, ANA, path=db).description == evil, "el texto se guarda literal")
        with closing(sqlite3.connect(db)) as conn:
            n = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
        check(n == len(SEED) + 2, "la tabla sigue existiendo y tiene todos los tickets")

    print("\nTodos los checks OK" if not _fallas else f"\n{_fallas} checks fallaron")
    return 1 if _fallas else 0


if __name__ == "__main__":
    from src.console import use_utf8_output

    use_utf8_output()
    sys.exit(main())
