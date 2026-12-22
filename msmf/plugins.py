"""Custom networks as plugins: one Python file each.

People and agents save them into the workspace (workspace/plugins); files in MSMF_PLUGINS_DIR (default /plugins) are found too.

A plugin defines a literal PLUGIN dict and a build function:

    PLUGIN = {"name": "gated-mlp", "summary": "...", "options": {"width": 256}}

    def build(in_dim: int, out_dim: int, options: dict):   # returns a torch.nn.Module: [batch, in_dim] -> [batch, out_dim]

Plugins run arbitrary code with MSMF's own rights. They are on by default, for people and agents alike. Restricting agents
(Settings.agents_restricted) stops agents adding or changing them, and MSMF_PLUGINS=off turns them off for everyone. The API
process never runs a plugin: only training, Check shapes and prediction processes do. Listing reads the PLUGIN dict without running the file. A trained run keeps its own
copy, which only loads if this workspace trained with it or the same file is installed (a restored backup cannot bring code).
"""

from __future__ import annotations

import ast
import importlib.util
import os
import re
import shutil
from pathlib import Path

from .store import Workspace, read_json, sha256_file, write_json


def enabled() -> bool:
    return os.environ.get("MSMF_PLUGINS", "").strip().lower() not in ("0", "off", "false", "no")


def folder() -> Path:
    return Path(os.environ.get("MSMF_PLUGINS_DIR", "/plugins"))


def _folders(root: Path | None) -> list[Path]:
    """Where plugins live. A workspace plugin wins over an installed one with the same name."""
    return [d for d in ([root / "plugins"] if root else []) + [folder()] if d.is_dir()]


def _describe(path: Path) -> dict:
    out = {"name": path.stem, "file": path.name, "path": str(path), "summary": "", "options": {}, "error": None}
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
        meta = next((ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == "PLUGIN" for t in n.targets)), None)
        if not isinstance(meta, dict):
            raise TypeError("it has no PLUGIN = {...} dict")
        if not any(isinstance(n, ast.FunctionDef) and n.name == "build" for n in tree.body):
            raise ValueError("it has no build(in_dim, out_dim, options) function")
        out.update({k: meta[k] for k in ("name", "summary", "options") if k in meta})
    except (SyntaxError, TypeError, ValueError) as e:
        out["error"] = f"{path.name}: {e}"
    return out


def list_plugins(root: Path | None = None) -> list[dict]:
    if not enabled():
        return []
    out: dict[str, dict] = {}
    for d in _folders(root):
        for p in sorted(d.glob("*.py")):
            if not p.name.startswith("_"):
                info = _describe(p) | {"editable": bool(root) and d == root / "plugins"}
                out.setdefault(info["name"], info)
    return list(out.values())


def save(root: Path, name: str, code: str) -> dict:
    """Write or replace a workspace plugin. The code is parsed, not run."""
    if not enabled():
        raise ValueError(OFF)
    stem = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:64]
    if not stem:
        raise ValueError("Give the plugin a name with letters or digits.")
    d = root / "plugins"
    d.mkdir(parents=True, exist_ok=True)
    dest, tmp = d / f"{stem}.py", d / f"_{stem}.{os.getpid()}.tmp"
    tmp.write_text(code, encoding="utf-8")
    info = _describe(tmp)
    try:
        if info["error"]:
            raise ValueError(f"The plugin was not saved: {info['error'].split(': ', 1)[-1]}. It needs PLUGIN = {{\"name\": ..., \"summary\": ..., "
                             "\"options\": {...}} and build(in_dim, out_dim, options) returning a torch.nn.Module.")
        if info["name"] == tmp.stem:  # PLUGIN gives no name
            info["name"] = stem
        if clash := next((p for p in list_plugins(root) if p["editable"] and p["name"] == info["name"] and p["file"] != dest.name), None):
            raise ValueError(f"{clash['file']} already uses the name {info['name']}. Save it as {Path(clash['file']).stem} to replace it.")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return _describe(dest) | {"editable": True}


def remove(root: Path, name: str) -> dict:
    p = next((p for p in list_plugins(root) if name in (p["name"], Path(p["file"]).stem)), None)
    if not p:
        raise ValueError(f"No plugin {name!r}.")
    if not p["editable"]:
        raise ValueError(f"{p['name']} comes from the installed plugins folder, which is read only. Delete {p['file']} there.")
    Path(p["path"]).unlink()
    return {"deleted": p["name"]}


OFF = "Plugins are off (MSMF_PLUGINS=off). Remove that setting and restart MSMF to use them."


def find(name: str, root: Path | None = None) -> Path:
    if not enabled():
        raise ValueError(OFF)
    installed = list_plugins(root)
    for p in installed:
        if name in (p["name"], Path(p["file"]).stem):
            if p["error"]:
                raise ValueError(f"The plugin cannot be used: {p['error']}.")
            return Path(p["path"])
    raise ValueError((f"No plugin {name!r}." if name else "Choose a plugin first (model.plugin).") + f" Installed: {', '.join(p['name'] for p in installed) or 'none'}.")


def _trust_file(ws: Workspace) -> Path:
    return ws.root / "trusted_plugins.json"


def copy_into_run(name: str, run_dir: Path, ws: Workspace) -> Path:
    """Keep the exact plugin a run was trained with, and remember that this workspace trusted it."""
    dest = run_dir / "plugin.py"
    shutil.copyfile(find(name, ws.root), dest)
    trusted = set(read_json(_trust_file(ws), []))
    write_json(_trust_file(ws), sorted(trusted | {sha256_file(dest)}))
    return dest


def check_run_plugin(run_dir: Path) -> Path:
    path = run_dir / "plugin.py"
    if not enabled():
        raise ValueError(f"This model uses a plugin. {OFF}")
    ws_root = run_dir.parent.parent
    digest = sha256_file(path)
    installed = {sha256_file(p) for d in _folders(ws_root) for p in d.glob("*.py")}
    if digest not in installed and digest not in read_json(ws_root / "trusted_plugins.json", []):
        raise ValueError("This run carries plugin code that is not installed here. Read its plugin.py, then save it with msmf_save_plugin or on the canvas.")
    return path


def build_network(path: Path, in_dim: int, out_dim: int, options: dict):
    from torch import nn

    spec = importlib.util.spec_from_file_location(f"msmf_plugin_{path.stem}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.build(in_dim, out_dim, {**(getattr(mod, "PLUGIN", {}).get("options") or {}), **(options or {})})
    if not isinstance(net, nn.Module):
        raise TypeError(f"The plugin's build function returned {type(net).__name__}, not a torch.nn.Module.")
    return net
