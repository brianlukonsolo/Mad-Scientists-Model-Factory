"""Find and download public datasets: Hugging Face Hub, OpenML, Kaggle and plain URLs.

Safety rules:
- Only data files are kept: CSV, TSV, JSONL, JSON, Parquet (and images inside image datasets). Pickles,
  scripts and anything executable are never loaded.
- Archives are extracted with path checks and a total size cap.
- Every file gets a SHA-256; a caller can pin the expected hash of a URL download.
- The licence is recorded from the source's metadata and shown on the dataset card.
"""

from __future__ import annotations

import io
import json
import os
import re
import tarfile
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from ..store import sha256_file
from .io import SUPPORTED

HF = "https://huggingface.co"
HF_SERVER = "https://datasets-server.huggingface.co"
OPENML = "https://www.openml.org/api/v1/json"
KAGGLE = "https://www.kaggle.com/api/v1"
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tif", ".tiff"}
UA = {"User-Agent": "msmf-dataset-fetcher/0.2"}


class DownloadError(ValueError):
    pass


def max_bytes() -> int:
    return int(float(os.environ.get("MSMF_DOWNLOAD_MAX_GB", "5")) * (1 << 30))


def _client(timeout: float = 60):
    import httpx

    return httpx.Client(timeout=timeout, follow_redirects=True, headers=UA)


def _hf_headers() -> dict:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def _stream(url: str, dest: Path, headers: dict | None = None, progress: Callable | None = None, auth=None) -> Path:
    limit = max_bytes()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with _client(300) as c, c.stream("GET", url, headers=headers or {}, auth=auth) as r:
        if r.status_code == 401 or r.status_code == 403:
            raise DownloadError(f"{urlparse(url).netloc} refused access ({r.status_code}). The dataset may be gated: "
                                "accept its terms on the website and set HF_TOKEN (or the source's credentials) in .env.")
        if r.status_code >= 400:
            raise DownloadError(f"Download failed with HTTP {r.status_code} from {url}.")
        total = int(r.headers.get("content-length") or 0) or None
        if total and total > limit:
            raise DownloadError(f"The file is {total / 1e9:.1f} GB, over the {limit / 1e9:.1f} GB limit (MSMF_DOWNLOAD_MAX_GB).")
        got = 0
        with open(dest, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                got += len(chunk)
                if got > limit:
                    raise DownloadError(f"The download passed the {limit / 1e9:.1f} GB limit (MSMF_DOWNLOAD_MAX_GB).")
                f.write(chunk)
                if progress:
                    progress(got, total, f"{got / 1e6:.0f} MB")
    return dest


def _safe_extract(archive: Path, folder: Path) -> list[Path]:
    """Extract data files only, refusing paths that escape the folder and stopping at the size cap."""
    limit, total, out = max_bytes(), 0, []
    folder.mkdir(parents=True, exist_ok=True)
    root = folder.resolve()

    def keep(name: str) -> Path | None:
        ext = Path(name).suffix.lower()
        if ext not in SUPPORTED and ext not in IMAGE_EXT:
            return None
        target = (folder / name).resolve()
        if not str(target).startswith(str(root) + os.sep):
            raise DownloadError(f"The archive contains an unsafe path: {name}")
        return target

    if zipfile.is_zipfile(archive):
        with zipfile.ZipFile(archive) as z:
            for info in z.infolist():
                if info.is_dir():
                    continue
                t = keep(info.filename)
                if t is None:
                    continue
                total += info.file_size
                if total > limit:
                    raise DownloadError("The archive unpacks to more than the size limit.")
                t.parent.mkdir(parents=True, exist_ok=True)
                with z.open(info) as src, open(t, "wb") as dst:
                    dst.write(src.read())
                out.append(t)
    elif tarfile.is_tarfile(archive):
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                t = keep(m.name)
                if t is None:
                    continue
                total += m.size
                if total > limit:
                    raise DownloadError("The archive unpacks to more than the size limit.")
                t.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(m)
                if src:
                    t.write_bytes(src.read())
                    out.append(t)
    else:
        raise DownloadError(f"{archive.name} is not a zip or tar archive.")
    return out


# ---------------------------------------------------------------------------------------------- search
def search(query: str, source: str = "huggingface", limit: int = 10, task: str | None = None) -> list[dict]:
    limit = max(1, min(int(limit), 50))
    with _client(30) as c:
        if source == "openml":
            r = c.get(f"{OPENML}/data/list/data_name/{quote(query)}/limit/{limit}/status/active")
            if r.status_code == 412:  # OpenML answers 412 when nothing matches
                return []
            r.raise_for_status()
            rows = r.json().get("data", {}).get("dataset", [])
            out = []
            for d in rows:
                q = {x["name"]: x.get("value") for x in d.get("quality", [])} if isinstance(d.get("quality"), list) else {}
                out.append({"source": "openml", "id": str(d["did"]), "name": d.get("name"), "version": d.get("version"),
                            "rows": q.get("NumberOfInstances"), "columns": q.get("NumberOfFeatures"), "classes": q.get("NumberOfClasses"),
                            "url": f"https://www.openml.org/d/{d['did']}"})
            return out
        params: dict[str, Any] = {"search": query, "limit": limit, "sort": "downloads", "direction": -1, "full": "true"}
        if task:
            params["filter"] = f"task_categories:{task}"
        r = c.get(f"{HF}/api/datasets", params=params, headers=_hf_headers())
        r.raise_for_status()
        out = []
        for d in r.json():
            tags = d.get("tags") or []
            lic = next((t.split(":", 1)[1] for t in tags if t.startswith("license:")), None)
            size = next((t.split(":", 1)[1] for t in tags if t.startswith("size_categories:")), None)
            tasks = [t.split(":", 1)[1] for t in tags if t.startswith("task_categories:")]
            out.append({"source": "huggingface", "id": d["id"], "downloads": d.get("downloads"), "likes": d.get("likes"),
                        "license": lic, "size": size, "tasks": tasks, "gated": bool(d.get("gated")),
                        "description": (d.get("description") or "")[:240].strip(), "url": f"{HF}/datasets/{d['id']}"})
        return out


# ---------------------------------------------------------------------------------------------- Hugging Face
def hf_info(repo: str) -> dict:
    with _client(30) as c:
        r = c.get(f"{HF}/api/datasets/{repo}", headers=_hf_headers())
        if r.status_code == 404:
            raise DownloadError(f"No dataset named {repo} on the Hugging Face Hub. Search with msmf_search_datasets.")
        r.raise_for_status()
        info = r.json()
        p = c.get(f"{HF_SERVER}/parquet", params={"dataset": repo}, headers=_hf_headers())
        files = p.json().get("parquet_files", []) if p.status_code == 200 else []
    card = info.get("cardData") or {}
    lic = card.get("license") or next((t.split(":", 1)[1] for t in info.get("tags", []) if t.startswith("license:")), None)
    configs: dict[str, dict[str, int]] = {}
    for f in files:
        configs.setdefault(f["config"], {}).setdefault(f["split"], 0)
        configs[f["config"]][f["split"]] += int(f.get("size") or 0)
    return {"repo": repo, "license": lic if isinstance(lic, str) else (", ".join(lic) if lic else None), "gated": bool(info.get("gated")),
            "configs": configs, "files": files, "sha": info.get("sha"), "card_url": f"{HF}/datasets/{repo}"}


def download_hf(repo: str, folder: Path, config: str | None = None, splits: list[str] | None = None,
                max_rows: int | None = None, progress: Callable | None = None) -> dict:
    import pandas as pd

    info = hf_info(repo)
    if not info["files"]:
        raise DownloadError(f"{repo} has no Parquet export on the Hub (it may need a loading script, which MSMF never runs). "
                            "Look for another copy of the dataset, or download its files with source='url'.")
    configs = list(info["configs"])
    config = config or ("default" if "default" in configs else configs[0])
    if config not in info["configs"]:
        raise DownloadError(f"{repo} has no config {config}. Choose one of: {', '.join(configs)}.")
    files = [f for f in info["files"] if f["config"] == config and (not splits or f["split"] in splits)]
    if not files:
        raise DownloadError(f"No files for splits {splits} in {repo}/{config}. Available: {', '.join(info['configs'][config])}.")
    total = sum(int(f.get("size") or 0) for f in files)
    if total > max_bytes():
        raise DownloadError(f"{repo}/{config} is {total / 1e9:.1f} GB, over the limit. Pick fewer splits or raise MSMF_DOWNLOAD_MAX_GB.")
    raw = folder / "parts"
    by_split: dict[str, list[Path]] = {}
    done = 0
    for i, f in enumerate(files):
        dest = raw / f"{f['split']}-{i:03d}.parquet"
        _stream(f["url"], dest, _hf_headers())
        by_split.setdefault(f["split"], []).append(dest)
        done += int(f.get("size") or 0)
        if progress:
            progress(done, total or None, f"{f['split']} part {i + 1} of {len(files)}")
    out, rows = [], {}
    for split, parts in by_split.items():
        df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        if max_rows and len(df) > max_rows:
            df = df.sample(n=max_rows, random_state=20261220).reset_index(drop=True)
        df = _materialise_images(df, folder / "images" / split)
        df = _decode_class_labels(df, repo, config)
        name = {"validation": "dev", "valid": "dev", "val": "dev"}.get(split, split)
        dest = folder / f"{name}.parquet"
        df.to_parquet(dest, index=False)
        rows[name] = len(df)
        out.append(dest)
    for p in raw.glob("*.parquet"):
        p.unlink()
    raw.rmdir()
    return {"files": out, "provenance": {"kind": "huggingface", "repo": repo, "config": config, "revision": info["sha"],
                                         "license": info["license"], "url": info["card_url"], "rows": rows,
                                         "sampled_to": max_rows}}


def _materialise_images(df, folder: Path):
    """Image columns arrive as {'bytes': ..., 'path': ...}; write them to files and keep the paths."""
    for c in df.columns:
        sample = df[c].dropna().head(1)
        if len(sample) and isinstance(sample.iloc[0], dict) and "bytes" in sample.iloc[0]:
            folder.mkdir(parents=True, exist_ok=True)
            paths = []
            for i, v in enumerate(df[c]):
                if not isinstance(v, dict) or not v.get("bytes"):
                    paths.append(None)
                    continue
                ext = Path(v.get("path") or "x.png").suffix.lower()
                ext = ext if ext in IMAGE_EXT else ".png"
                p = folder / f"{i:07d}{ext}"
                p.write_bytes(v["bytes"])
                paths.append(str(p))
            df[c] = paths
    return df


def _decode_class_labels(df, repo: str, config: str):
    """Hugging Face stores class labels as integers; swap in the names from the dataset's features."""
    try:
        with _client(20) as c:
            r = c.get(f"{HF_SERVER}/info", params={"dataset": repo, "config": config}, headers=_hf_headers())
        feats = r.json().get("dataset_info", {}).get("features", {}) if r.status_code == 200 else {}
    except Exception:  # noqa: BLE001 - names are a nicety
        return df
    for col, f in feats.items():
        if isinstance(f, dict) and f.get("_type") == "ClassLabel" and col in df.columns and f.get("names"):
            names = f["names"]
            df[col] = df[col].map(lambda v, names=names: names[int(v)] if v is not None and 0 <= int(v) < len(names) else v)
    return df


# ---------------------------------------------------------------------------------------------- OpenML
def download_openml(dataset_id: str, folder: Path, progress: Callable | None = None) -> dict:
    with _client(30) as c:
        r = c.get(f"{OPENML}/data/{int(dataset_id)}")
        if r.status_code >= 400:
            raise DownloadError(f"OpenML has no dataset {dataset_id}.")
        d = r.json()["data_set_description"]
    url = d.get("parquet_url") or d.get("minio_url")
    if not url:
        raise DownloadError(f"OpenML dataset {dataset_id} has no Parquet file.")
    dest = _stream(url, folder / "pool.parquet", progress=progress)
    return {"files": [dest], "provenance": {"kind": "openml", "id": str(dataset_id), "name": d.get("name"), "version": d.get("version"),
                                            "license": d.get("licence"), "default_target": d.get("default_target_attribute"),
                                            "url": f"https://www.openml.org/d/{dataset_id}"}}


# ---------------------------------------------------------------------------------------------- Kaggle
def download_kaggle(ref: str, folder: Path, progress: Callable | None = None) -> dict:
    user, key = os.environ.get("KAGGLE_USERNAME"), os.environ.get("KAGGLE_KEY")
    if not user or not key:
        raise DownloadError("Kaggle needs KAGGLE_USERNAME and KAGGLE_KEY in .env (from kaggle.com, Account, Create API token).")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", ref):
        raise DownloadError("Give the Kaggle dataset as owner/name, for example uciml/iris.")
    archive = _stream(f"{KAGGLE}/datasets/download/{ref}", folder / "download.zip", progress=progress, auth=(user, key))
    files = _safe_extract(archive, folder / "files")
    archive.unlink()
    return {"files": [f for f in files if f.suffix.lower() in SUPPORTED] or files,
            "provenance": {"kind": "kaggle", "ref": ref, "url": f"https://www.kaggle.com/datasets/{ref}", "license": None}}


# ---------------------------------------------------------------------------------------------- plain URL
def download_url(url: str, folder: Path, sha256: str | None = None, progress: Callable | None = None) -> dict:
    u = urlparse(url)
    if u.scheme not in ("https", "http"):
        raise DownloadError("Only http and https URLs can be downloaded.")
    name = Path(u.path).name or "download"
    dest = _stream(url, folder / "raw" / name, progress=progress)
    digest = sha256_file(dest)
    if sha256 and digest.lower() != sha256.lower():
        dest.unlink()
        raise DownloadError(f"Checksum mismatch: expected {sha256}, got {digest}. The file was deleted.")
    ext = dest.suffix.lower()
    if ext in SUPPORTED:
        files = [dest]
    elif ext in (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz"):
        files = _safe_extract(dest, folder / "files")
        dest.unlink()
    else:
        dest.unlink()
        raise DownloadError(f"{name} is not a data file MSMF reads (CSV, TSV, JSONL, JSON, Parquet, or a zip/tar of them).")
    if not files:
        raise DownloadError("The archive held no CSV, TSV, JSONL, JSON or Parquet files.")
    return {"files": files, "provenance": {"kind": "url", "url": url, "sha256": digest, "license": None}}


def image_table(folder: Path) -> dict[str, list[dict]] | None:
    """A folder of images laid out as label/xxx.jpg or split/label/xxx.jpg becomes rows of {image, label}."""
    from .io import SPLIT_NAMES

    imgs = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXT]
    if len(imgs) < 2:
        return None
    out: dict[str, list[dict]] = {}
    for p in imgs:
        rel = p.relative_to(folder).parts
        if len(rel) >= 3 and rel[0].lower() in SPLIT_NAMES:
            split, label = SPLIT_NAMES[rel[0].lower()], rel[1]
        elif len(rel) >= 2:
            split, label = "pool", rel[-2]
        else:
            continue
        out.setdefault(split, []).append({"image": str(p), "label": label})
    if not out or len({r["label"] for rows in out.values() for r in rows}) < 2:
        return None
    return out


def describe_bytes(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def to_json_bytes(obj: Any) -> bytes:
    return io.BytesIO(json.dumps(obj).encode()).getvalue()
