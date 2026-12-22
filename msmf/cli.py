"""Command line: msmf up (the app) and msmf mcp (the MCP server alone)."""

from __future__ import annotations

import argparse
import webbrowser
from pathlib import Path

from . import APP_NAME, __version__
from .config import load_settings


def main() -> None:
    ap = argparse.ArgumentParser(prog="msmf", description=APP_NAME)
    ap.add_argument("--version", action="version", version=f"msmf {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("up", help="Start the app on this computer")
    up.add_argument("--host", default="127.0.0.1")
    up.add_argument("--port", type=int, default=8740)
    up.add_argument("--workspace", type=Path, help="Folder for datasets, pipelines and runs")
    up.add_argument("--open", action="store_true", help="Open the browser")
    mcp = sub.add_parser("mcp", help="Serve only the MCP server (/mcp and /health), for agents and agent platforms")
    mcp.add_argument("--host", help="Default MSMF_MCP_HOST, else 127.0.0.1. Any other address needs MSMF_MCP_TOKEN.")
    mcp.add_argument("--port", type=int, help="Default MSMF_MCP_PORT, else 8741")
    mcp.add_argument("--workspace", type=Path, help="Folder for datasets, pipelines and runs")
    args = ap.parse_args()

    if args.cmd == "mcp":
        from .mcp_service import serve

        serve(args.host, args.port, args.workspace)
        return

    if args.cmd == "up":
        import uvicorn

        from .api.app import create_app

        settings = load_settings(args.workspace)
        print(f"{APP_NAME} {__version__}")
        print(f"Workspace: {settings.workspace}")
        if settings.is_synced_folder():
            print("Warning: the workspace is inside OneDrive. Large checkpoints will sync. Use --workspace to move it.")
        url = f"http://{args.host}:{args.port}"
        print(f"Open {url}")
        if args.open:
            webbrowser.open(url)
        uvicorn.run(create_app(settings), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
