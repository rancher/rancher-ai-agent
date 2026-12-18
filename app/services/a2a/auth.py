"""Authentication for the A2A endpoint.

A2A clients send ``Authorization: Bearer <Rancher token>``. The middleware verifies
the token with Rancher and keeps it, with the user id, in the request state for
the rest of the agent (RBAC, MCP clients).
"""

from collections.abc import Awaitable, Callable

from starlette.datastructures import Headers
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

ResolveUser = Callable[[str], Awaitable[str | None]]

_BEARER = "bearer "


def _bearer_token(headers: Headers) -> str | None:
    value = headers.get("authorization", "")
    if value.lower().startswith(_BEARER):
        return value[len(_BEARER):].strip() or None
    return None


class A2AAuthMiddleware:
    """ASGI middleware (not built on BaseHTTPMiddleware) protecting every path under ``path_prefix``."""

    def __init__(self, app: ASGIApp, path_prefix: str, resolve_user: ResolveUser):
        self.app = app
        self.path_prefix = path_prefix
        self.resolve_user = resolve_user

    def _protects(self, path: str) -> bool:
        return path == self.path_prefix or path.startswith(self.path_prefix + "/")

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self._protects(scope["path"]):
            await self.app(scope, receive, send)
            return

        token = _bearer_token(Headers(scope=scope))
        user_id = await self.resolve_user(token) if token else None
        if not user_id:
            response = Response(
                "Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return

        state = scope.setdefault("state", {})
        state["user_id"] = user_id
        state["rancher_token"] = token
        await self.app(scope, receive, send)
