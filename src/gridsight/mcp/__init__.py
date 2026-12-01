"""FastMCP tool server package."""

from __future__ import annotations

from gridsight.mcp.server import (
    MaintenanceMCPService,
    create_ticket,
    get_equipment_history,
    get_open_tickets,
    mcp,
)

__all__ = [
    "MaintenanceMCPService",
    "create_ticket",
    "get_equipment_history",
    "get_open_tickets",
    "mcp",
]
