"""Workspace location and user settings.

The workspace holds datasets, pipelines and runs. It defaults to %LOCALAPPDATA%\\MSMF\\workspace
(outside OneDrive) and can be moved with the MSMF_WORKSPACE environment variable.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


def default_workspace() -> Path:
    env = os.environ.get("MSMF_WORKSPACE")
    if env:
        return Path(env).expanduser()
    base = os.environ.get("LOCALAPPDATA")
    if base:
        return Path(base) / "MSMF" / "workspace"
    return Path.home() / ".msmf" / "workspace"


@dataclass
class Settings:
    workspace: Path
    allowed_roots: list[str] = field(default_factory=list)

    @property
    def settings_file(self) -> Path:
        return self.workspace / "settings.json"

    def save(self) -> None:
        self.settings_file.parent.mkdir(parents=True, exist_ok=True)
        data = {"allowed_roots": self.allowed_roots}
        tmp = self.settings_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
        tmp.replace(self.settings_file)

    def is_synced_folder(self) -> bool:
        """True when the workspace sits inside a OneDrive folder."""
        parts = [p.lower() for p in self.workspace.resolve().parts]
        return any(p.startswith("onedrive") for p in parts)


def env_roots() -> list[str]:
    """Folders named in MSMF_ALLOWED_ROOTS (comma separated), such as the /data mount in Docker."""
    raw = os.environ.get("MSMF_ALLOWED_ROOTS", "")
    return [r.strip() for r in raw.split(",") if r.strip()]


def load_settings(workspace: Path | None = None) -> Settings:
    ws = (workspace or default_workspace()).resolve()
    ws.mkdir(parents=True, exist_ok=True)
    s = Settings(workspace=ws)
    if s.settings_file.exists():
        data = json.loads(s.settings_file.read_text(encoding="utf-8"))
        s.allowed_roots = list(data.get("allowed_roots", []))
    changed = False
    for root in env_roots():
        if root not in s.allowed_roots:
            s.allowed_roots.insert(0, root)
            changed = True
    if not s.allowed_roots:
        s.allowed_roots = [str(Path.home())]
        changed = True
    if changed:
        s.save()
    return s
