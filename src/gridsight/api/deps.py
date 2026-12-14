"""Request dependencies shared by every API route: services, the authenticated caller, permissions.

Identity always comes from the bearer session token, resolved server-side; never from the client.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from gridsight.application import Services
from gridsight.security.auth import AuthError, Principal

bearer = HTTPBearer(auto_error=False)
BearerDep = Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]


def services(request: Request) -> Services:
    svc: Services = request.app.state.services
    return svc


def principal(
    creds: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
    svc: Annotated[Services, Depends(services)],
) -> Principal:
    if creds is None:
        raise HTTPException(401, "Missing bearer token", headers={"WWW-Authenticate": "Bearer"})
    try:
        return svc.auth.authenticate(creds.credentials)
    except AuthError as exc:
        raise HTTPException(401, str(exc), headers={"WWW-Authenticate": "Bearer"}) from exc


def require(p: Principal, equipment_id: str, permission: str) -> None:
    if not p.can(equipment_id, permission):
        raise HTTPException(403, f"Permission '{permission}' denied on {equipment_id}")


SvcDep = Annotated[Services, Depends(services)]

UserDep = Annotated[Principal, Depends(principal)]
