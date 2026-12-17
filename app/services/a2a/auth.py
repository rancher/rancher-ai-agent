"""Authentication for the A2A endpoint.

A2A clients send ``Authorization: Bearer <Rancher token>``, while the rest of the
agent reads the token from the ``R_SESS`` cookie. The middleware verifies the
caller with Rancher and presents the bearer token as that cookie, so everything
downstream (RBAC, MCP clients) works unchanged.
"""

from collections.abc import Awaitable, Callable, Mapping

from starlette.datastructures import Headers
from starlette.requests import HTTPConnection
from starlette.responses import Response
from starlette.types import ASGIApp, Receive, Scope, Send

ResolveUser = Callable[[Mapping[str, str]], Awaitable[str | None]]

_COOKIE = "R_SESS"
_BEARER = "bearer "


def _bearer_token(headers: Headers) -> str | None:
    value = headers.get("authorization", "")
    if value.lower().startswith(_BEARER):
        return value[len(_BEARER):].strip() or None
    return None


def _with_cookies(scope: Scope, cookies: Mapping[str, str]) -> Scope:
    """Return a copy of ``scope`` whose Cookie header is ``cookies``."""
    cookie_header = "; ".join(f"{k}={v}" for k, v in cookies.items()).encode("latin-1")
    headers = [(k, v) for k, v in scope["headers"] if k != b"cookie"]
    headers.append((b"cookie", cookie_header))
    return {**scope, "headers": headers}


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

        cookies = dict(HTTPConnection(scope).cookies)
        if token := _bearer_token(Headers(scope=scope)):
            cookies[_COOKIE] = token
            scope = _with_cookies(scope, cookies)

        user_id = await self.resolve_user(cookies) if cookies.get(_COOKIE) else None
        if not user_id:
            response = Response(
                "Unauthorized", status_code=401, headers={"WWW-Authenticate": "Bearer"}
            )
            await response(scope, receive, send)
            return

        scope.setdefault("state", {})["user_id"] = user_id
        await self.app(scope, receive, send)
