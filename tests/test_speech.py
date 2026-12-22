"""Reading aloud: text to words, the voices, the cache, and the two doors to it. The model itself only runs where its files are."""

from __future__ import annotations

import json
import re
import wave
from pathlib import Path

import anyio
import numpy as np
import pytest
from fastapi.testclient import TestClient

from msmf import course, speech, voice_files
from msmf.api.app import create_app
from msmf.mcp_server import build_mcp


@pytest.mark.parametrize(("text", "words"), [
    ("Type **0.01**, then press Enter.", "Type 0 point 0 1, then press Enter."),
    ("Set `train.lr` to 1e-3", "Set train lr to 1 times 10 to the minus 3."),
    ("1,760 rows and 95.5%", "1760 rows and 95 point 5 percent."),
    ("## Batch size\n- one\n- two", "Batch size. one. two."),
    ("| Name | Units |\n|---|---|\n| first | 512 |", "Name, Units. first, 512."),
    ("See [the guide](https://example.com/a?b=c).", "See the guide."),
    ("TF-IDF, ReLU and macro F1", "T F I D F, rell-loo and macro F 1."),
    ("(3 × 0.8) + 1 - 2 = 1.4", "(3 times 0 point 8) plus 1 minus 2 equals 1 point 4."),
    ("from -1 to 1, or 3-5", "from minus 1 to 1, or 3 to 5."),
    ("```\nx = 1\n```", "There is some code here on the screen."),
])
def test_text_becomes_words(text, words):
    assert speech.say(text) == words


def test_pieces_are_short_and_lose_nothing():
    text = "One two three. " * 60 + "word, " * 200 + "x" * 700
    parts = speech.pieces(text)
    assert max(map(len, parts)) <= 262
    assert re.sub(r"\s", "", "".join(parts)) == re.sub(r"\s", "", text)


def test_every_lesson_can_be_read_aloud():
    odd = {}
    for id in course.load()[1]:
        for b in course.lesson(id)["blocks"]:
            assert b["say"].strip(), (id, b["type"])
            words = speech.say(b["say"])
            if bad := re.findall(r"[^\w\s.,;:!?'\"()&%-]|\\\w+", words):
                odd[id] = odd.get(id, set()) | set(bad)
    assert not odd, f"signs that no voice can read: {odd}"


@pytest.fixture()
def quick(fx, monkeypatch):
    """A speaker whose model is a tone, counted each time it runs."""
    runs = []

    def tone(self, words, voice, speed):
        runs.append((words, voice, speed))
        return np.sin(np.arange(2400) / 10).astype(np.float32) * 0.5

    monkeypatch.setattr(speech.Speaker, "_samples", tone)
    return runs


def test_people_and_agents_get_the_same_file_once(fx, quick):
    client = TestClient(create_app(fx.settings, fx))
    v = client.get("/api/speech/voices").json()
    assert v["default"] == "af_heart" and {x["group"] for x in v["voices"]} == set(speech.GROUPS.values())
    r = client.post("/api/speech", json={"text": "Hello there.", "voice": "bf_emma", "speed": 1.2})
    assert r.status_code == 200 and r.headers["content-type"] == "audio/wav" and r.content[:4] == b"RIFF"
    out = anyio.run(lambda: build_mcp(fx).call_tool("msmf_speak", {"text": "Hello **there**.", "voice": "bf_emma", "speed": 1.2, "include_audio": True}))
    data = out.structured_content or json.loads(out.content[0].text)
    assert Path(data["file"]).read_bytes() == r.content and data["seconds"] == 0.1 and data["content"]
    assert len(quick) == 1
    with wave.open(data["file"]) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (24000, 1, 2)


@pytest.mark.parametrize("body", [{"text": "Hi", "voice": "../x"}, {"text": "Hi", "speed": 9}, {"text": " ** "}, {"text": "a" * 5001}])
def test_what_cannot_be_read_is_refused_with_a_reason(fx, quick, body):
    r = TestClient(create_app(fx.settings, fx)).post("/api/speech", json=body)
    assert r.status_code == 400 and r.json()["detail"] and not quick


def test_old_speech_is_removed_first(fx, quick, monkeypatch):
    monkeypatch.setattr(speech, "KEEP_BYTES", 12_000)
    paths = [fx.speech(f"Sentence number {i}.") for i in range(5)]
    left = [p for p in paths if p.exists()]
    assert paths[-1] in left and 1 <= len(left) < 5


def test_without_the_voices_it_says_so_and_tries_again_later(fx, monkeypatch, tmp_path):
    monkeypatch.setenv("MSMF_VOICE_DIR", str(tmp_path / "none"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "models" / "huggingface"))
    asked = []

    def offline(folder):
        asked.append(folder)
        raise OSError("no network")

    monkeypatch.setattr(voice_files, "fetch", offline)
    assert not fx.voices()["ready"]
    for _ in range(2):
        with pytest.raises(ValueError, match="could not be downloaded"):
            fx.speech("Hello.")
    assert asked == [tmp_path / "models" / "kokoro"] * 2


def test_a_real_voice_speaks(fx):
    if not fx.voices()["ready"]:
        pytest.skip("the voice files are not here")
    for voice in ("af_heart", "bm_george"):
        slow, fast = (speech.seconds(fx.speech("The model takes a small step.", voice, s)) for s in (0.8, 1.6))
        assert 0.5 < fast < slow < 5
    assert set(speech.sounds("Judge how the choice goes", False)) <= set(fx.speaker._load()[1])


def test_a_dropped_connection_does_not_end_the_download(tmp_path, monkeypatch):
    tries = []

    def flaky(folder, name):
        tries.append(name)
        if tries.count(name) < 3:
            raise OSError("connection dropped")

    monkeypatch.setattr(voice_files, "_get", flaky)
    monkeypatch.setattr(voice_files.time, "sleep", lambda s: None)
    voice_files.fetch(tmp_path)
    assert all(tries.count(n) == 3 for n in voice_files.names())

    monkeypatch.setattr(voice_files, "_get", lambda folder, name: (_ for _ in ()).throw(OSError("no network")))
    with pytest.raises(OSError, match="no network"):
        voice_files.fetch(tmp_path)
