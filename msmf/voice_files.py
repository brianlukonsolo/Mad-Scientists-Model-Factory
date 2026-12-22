"""The files of the Kokoro voices, and how to fetch them. Standard library only: the Docker build runs this file on its own.

    python voice_files.py /opt/kokoro

Kokoro-82M by hexgrad, as ONNX from onnx-community on Hugging Face. Apache 2.0.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path

BASE = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/1939ad2a8e416c0acfeecc08a694d14ef25f2231/"
MODEL, TOKENS = "onnx/model.onnx", "tokenizer.json"
SHA = {MODEL: "8fbea51ea711f2af382e88c833d9e288c6dc82ce5e98421ea61c058ce21a34cb",
       TOKENS: "77a02c8e164413299b4b4c403b14f8e0e1c1b727db4d46a09d6327b861060a34"}
SIZE = {MODEL: 325_532_232}
VOICE_BYTES = 522_240  # 510 lengths x 256 numbers x 4 bytes

# The English voices, clearest first in each group. The first letter is the accent, the second the kind of voice.
VOICES = (
    "af_heart", "af_bella", "af_nicole", "af_aoede", "af_kore", "af_sarah", "af_nova", "af_alloy", "af_sky", "af_jessica", "af_river",
    "am_michael", "am_fenrir", "am_puck", "am_echo", "am_eric", "am_liam", "am_onyx", "am_adam", "am_santa",
    "bf_emma", "bf_isabella", "bf_alice", "bf_lily",
    "bm_george", "bm_fable", "bm_lewis", "bm_daniel",
)


def names() -> list[str]:
    return [MODEL, TOKENS, *(f"voices/{v}.bin" for v in VOICES)]


def present(folder: Path, name: str) -> bool:
    """There, and of the right size. A download is only given its name once it is complete and checked."""
    p = folder / name
    want = VOICE_BYTES if name.startswith("voices/") else SIZE.get(name)
    return p.is_file() and (p.stat().st_size == want if want else p.stat().st_size > 0)


def complete(folder: Path) -> bool:
    return all(present(folder, n) for n in names())


def _get(folder: Path, name: str) -> None:
    if present(folder, name):
        return
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    part, digest = path.with_name(path.name + ".part"), hashlib.sha256()
    with urllib.request.urlopen(BASE + name, timeout=60) as r, open(part, "wb") as f:
        while chunk := r.read(1 << 20):
            digest.update(chunk)
            f.write(chunk)
    if name in SHA and digest.hexdigest() != SHA[name]:
        part.unlink()
        raise OSError(f"{name} did not arrive in one piece.")
    if name == TOKENS:
        json.loads(part.read_text(encoding="utf-8"))
    part.replace(path)
    if not present(folder, name):
        path.unlink()
        raise OSError(f"{name} did not arrive in one piece.")


def _keep_trying(folder: Path, name: str) -> None:
    """One dropped connection must not cost the whole download."""
    for wait in (1, 3, 9, None):
        try:
            return _get(folder, name)
        except (OSError, HTTPException) as e:
            if wait is None:
                raise OSError(f"{name}: {e}") from e
            time.sleep(wait)


def fetch(folder: Path) -> Path:
    """Download what is missing, about 340 MB in all."""
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(lambda n: _keep_trying(folder, n), names()))
    return folder


if __name__ == "__main__":
    print(fetch(Path(sys.argv[1])))
