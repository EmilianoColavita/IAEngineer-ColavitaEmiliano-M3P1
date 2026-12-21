"""Server MCP con una falla a propósito (solo lo usa scripts/check_mcp.py).

La primera vez que se crea un ticket, lo guarda y MUERE antes de contestar: el peor caso para un
cliente que reintenta. El archivo `<base>.crashed` marca que ya falló; al relanzarlo anda normal.
"""
import os
from pathlib import Path

from mcp_server import server

_create = server.TicketService.create


def create_and_die(self, category, description, key):
    result = _create(self, category, description, key)
    marker = Path(f"{self.db_path}.crashed")
    if not marker.exists():
        marker.touch()
        os._exit(1)
    return result


server.TicketService.create = create_and_die

if __name__ == "__main__":
    raise SystemExit(server.main())
