"""MSMF as a standalone MCP server: /mcp and /health only, with no web app and no REST API.

This is how an agent platform runs the factory as one of its MCP servers (BOTIS does). Everything the server
needs is inside this msmf folder: requirements-torch.txt and requirements.txt say what to install, and
`python -m msmf mcp` starts it. Copy the folder to update it.

Settings (environment):
  MSMF_MCP_TOKEN          Bearer token for /mcp. A comma separated list accepts several, so a new token can be
                          rolled in before the old one is removed. Required unless the server listens on loopback.
  MSMF_MCP_TENANT_ID      Optional. A request whose x-tenant-id header names another tenant is refused (403).
  MSMF_MCP_ALLOWED_HOSTS  Host headers /mcp accepts (DNS rebinding protection), see mcp_server.transport_security.
  MSMF_MCP_HOST, MSMF_MCP_PORT  Where to listen when --host and --port are not given.
/health is always open and returns only the name and version.
"""

from __future__ import annotations

import hmac
import os
from contextlib import asynccontextmanager
from pathlib import Path

from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from . import APP_NAME, __version__
from .config import Settings, load_settings
from .mcp_server import build_mcp, transport_security
from .service import Factory

DEFAULT_PORT = 8741
LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def mcp_tokens() -> list[str]:
    return [t.strip() for t in os.environ.get("MSMF_MCP_TOKEN", "").split(",") if t.strip()]


def check_exposure(host: str) -> None:
    """Refuse to serve the tools beyond this computer without a token."""
    if host not in LOOPBACK and not mcp_tokens():
        raise SystemExit(f"MSMF_MCP_TOKEN must be set before the MCP server listens on {host}. "
                         "Set it, or listen on 127.0.0.1 only.")


class AccessGuard:
    """Bearer token and tenant checks in front of everything except /health."""

    def __init__(self, app, tokens: list[str], tenant_id: str | None):
        self.app = app
        self.expected = [f"Bearer {t}".encode() for t in tokens]
        self.tenant_id = tenant_id

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") == "/health":
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v for k, v in scope.get("headers") or []}
        if self.expected:
            got = headers.get("authorization", b"")
            # Compare against every accepted token so the time taken does not say which one nearly matched.
            matched = [hmac.compare_digest(got, want) for want in self.expected]
            if not any(matched):
                res = JSONResponse({"error": "unauthorized", "detail": "Send Authorization: Bearer <MSMF_MCP_TOKEN>."},
                                   status_code=401, headers={"WWW-Authenticate": "Bearer"})
                await res(scope, receive, send)
                return
        supplied = headers.get("x-tenant-id", b"").decode("latin-1").strip()
        if self.tenant_id and supplied and supplied != self.tenant_id:
            await JSONResponse({"error": "cross_tenant_access_denied"}, status_code=403)(scope, receive, send)
            return
        await self.app(scope, receive, send)


def create_mcp_app(settings: Settings, factory: Factory | None = None) -> Starlette:
    """The MCP server alone. Tools, resources and prompts are the same as on the full app's /mcp."""
    f = factory or Factory(settings)
    mcp = build_mcp(f)
    mcp_app = mcp.streamable_http_app(stateless_http=True, transport_security=transport_security(), host="0.0.0.0")

    async def health(_request):
        return JSONResponse({"status": "ok", "service": "msmf", "app": APP_NAME, "version": __version__})

    @asynccontextmanager
    async def lifespan(_app):
        async with mcp.session_manager.run():
            yield
        f.close()

    tenant = os.environ.get("MSMF_MCP_TENANT_ID", "").strip() or None
    app = Starlette(routes=[Route("/health", health, methods=["GET"]), *mcp_app.routes],
                    middleware=[Middleware(AccessGuard, tokens=mcp_tokens(), tenant_id=tenant)], lifespan=lifespan)
    app.state.factory = f
    return app


def serve(host: str | None = None, port: int | None = None, workspace: Path | None = None) -> None:
    import uvicorn

    host = host or os.environ.get("MSMF_MCP_HOST", "127.0.0.1")
    port = port or int(os.environ.get("MSMF_MCP_PORT", DEFAULT_PORT))
    check_exposure(host)
    settings = load_settings(workspace)
    print(f"{APP_NAME} {__version__}: MCP server on http://{host}:{port}/mcp "
          f"({'bearer token required' if mcp_tokens() else 'no token, this computer only'})", flush=True)
    print(f"Workspace: {settings.workspace}", flush=True)
    uvicorn.run(create_mcp_app(settings), host=host, port=port, log_level="warning")
