"""Reads text aloud with the Kokoro voices, on this computer and on the processor, so that the GPU stays free for training.

`say` turns Markdown and numbers into words, `sounds` turns words into Kokoro's phonemes, and Speaker turns those into a WAV file.
Finished files are kept in the workspace's speech folder, so the same sentence is never worked out twice.
"""

from __future__ import annotations

import functools
import hashlib
import json
import logging
import os
import re
import threading
import wave
from pathlib import Path

import numpy as np

from . import voice_files as files

log = logging.getLogger("msmf")
RATE = 24_000
DEFAULT = files.VOICES[0]
SLOWEST, FASTEST = 0.5, 2.0
LONGEST = 5_000  # characters in one request
KEEP_BYTES = 300_000_000  # about 100 minutes
GROUPS = {"af": "American women", "am": "American men", "bf": "British women", "bm": "British men"}


def voices() -> list[dict]:
    return [{"id": v, "name": v[3:].capitalize(), "group": GROUPS[v[:2]]} for v in files.VOICES]


# ---------------------------------------------------------------------------------------------- text to words
WORDS = {"%": " percent", "+": " plus ", "^": " to the power ", "×": " times ", "·": " times ", "÷": " divided by ", "=": " equals ", "≈": " is about ", "≤": " is at most ", "≥": " is at least ",
         "≠": " is not ", "→": " to ", "←": " becomes ", "&": " and ", "√": " the square root of ", "∑": " the sum of ", "∞": " infinity ", "°": " degrees ",
         "²": " squared", "³": " cubed", "±": " plus or minus ", "η": "eta", "σ": "sigma", "α": "alpha", "β": "beta", "λ": "lambda", "θ": "theta", "μ": "mu",
         "ε": "epsilon", "∇": "the gradient of ", "∂": "the change in ", "Δ": "delta ", "ŷ": "y hat"}
TERMS = {r"TF-?IDF": "T F I D F", r"ReLU": "rell-loo", r"GELU": "jell-loo", r"SiLU": "sigh-loo", r"AdamW": "Adam W", r"LoRA": "Laura", r"QLoRA": "Q Laura", r"MSMF": "M S M F",
         r"PyTorch": "pie torch", r"ONNX": "onyx", r"softmax": "soft max", r"JSONL": "jason L", r"JSON": "jason", r"CSV": "C S V", r"INT8": "int 8", r"fp(\d+)": r"F P \1",
         r"bf16": "B F 16", r"F1": "F 1", r"e\.g\.": "for example", r"i\.e\.": "that is", r"vs\.?": "versus", r"RAG": "rag", r"MCP": "M C P", r"GPUs": "G P Us"}


def _digits(m: re.Match) -> str:
    return f"{m[1] or '0'} point {' '.join(m[2])}"


def plain(markdown: str) -> str:
    """Markdown as sentences: no marks, and a stop after every heading, list item and table row."""
    out = []
    code = False
    for line in markdown.replace("\r\n", "\n").split("\n"):
        if line.lstrip().startswith("```"):
            code = not code
            if code:
                out.append("\nThere is some code here on the screen.\n")
            continue
        if code or re.fullmatch(r"\s*\|?[\s:|-]*-{2,}[\s:|-]*", line):
            continue
        row = line.strip()
        if row.startswith("|"):
            row = ", ".join(c.strip() for c in row.strip("|").split("|") if c.strip())
        item = re.match(r"(#{1,6}\s+|[-*]\s+|\d+\.\s+|>\s?)", row)
        whole = item or line.strip().startswith("|")
        row = row[item.end():] if item else row
        out.append(f"\n{row}\n" if whole else row or "\n")
    text = " ".join(out)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[`*]|(?<!\w)_|_(?!\w)", "", text)
    lines = [re.sub(r"\s+", " ", x).strip() for x in text.split("\n")]
    return " ".join(x if x[-1] in ".!?:;," else x + "." for x in lines if x)


def say(text: str) -> str:
    """The words to speak for a piece of text: 0.01 is "0 point 0 1", and `train.lr` is "train L R"."""
    text = plain(text)
    text = re.sub(r"https?://(\S+?)(?=[.,;:!?)]*(\s|$))", "a web address", text)
    text = text.replace("−", "-").replace("’", "'").replace("“", '"').replace("”", '"').replace("…", ". ")
    for a, b in TERMS.items():
        text = re.sub(rf"\b{a}" + ("" if a.endswith((".", "?")) else r"\b"), b, text)
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,760
    text = re.sub(r"(\d(?:\.\d+)?)e([-+]?)0*(\d+)", lambda m: f"{m[1]} times 10 to the {'minus ' if m[2] == '-' else ''}{m[3]}", text)
    text = re.sub(r"(?<![\w.])(\d*)\.(\d+)(?![\d.]*\w)", _digits, text)
    text = re.sub(r"(?<![\w)])-(?=\d)", "minus ", text)
    text = re.sub(r"(?<=[\w)])\s+[-–]\s+(?=[\w(])", " minus ", text)
    text = re.sub(r"(?<=\d)[-–](?=\d)", " to ", text)
    text = re.sub(r"(\d)\s*[x×]\s*(\d)", r"\1 times \2", text)
    text = re.sub(r"\s/\s", " divided by ", text)
    text = re.sub(r"(?<=[a-z])[._](?=[a-z])", " ", text)  # names of settings
    for a, b in WORDS.items():
        text = text.replace(a, b)
    text = re.sub(r"[#|<>{}\[\]\\~/]", " ", text)
    text = re.sub(r"\s+([,.;:!?])", r"\1", re.sub(r"\s+", " ", text))
    return text.strip()


def pieces(text: str, longest: int = 260) -> list[str]:
    """Whole sentences in pieces short enough for the model, which reads at most 510 sounds at a time."""
    out: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        parts = [sentence]
        if len(sentence) > longest:  # break a long one after a comma, or else between words
            parts, line = [], ""
            for bit in re.findall(r"[^,;:]+[,;:]*\s*", sentence):
                for word in [bit] if len(bit) <= longest else [w[i:i + longest] for w in re.findall(r"\S+\s*", bit) for i in range(0, len(w), longest)]:
                    if len(line) + len(word) > longest and line:
                        parts.append(line)
                        line = ""
                    line += word
            parts.append(line)
        for p in parts:
            if out and len(out[-1]) + len(p) < longest * 0.6:
                out[-1] += " " + p
            else:
                out.append(p)
    return [p.strip() for p in out if re.search(r"\w", p)]


# ---------------------------------------------------------------------------------------------- words to sounds
# espeak's signs for sounds, turned into the ones Kokoro was trained on (after misaki, Apache 2.0).
BOTH = (("a^ɪ", "I"), ("a^ʊ", "W"), ("d^ʒ", "ʤ"), ("e^ɪ", "A"), ("t^ʃ", "ʧ"), ("ɔ^ɪ", "Y"), ("ə^l", "ᵊl"), ("ʔˌn\u0329", "tᵊn"), ("ʔn", "tᵊn"), ("n\u0329", "ᵊn"),
        ("l\u0329", "ᵊl"), ("ʲ", ""), ("ɚ", "əɹ"), ("r", "ɹ"), ("x", "k"), ("ç", "k"), ("ɐ", "ə"), ("ɬ", "l"), ("\u0303", ""))
US = (("o^ʊ", "O"), ("ɜːɹ", "ɜɹ"), ("ɜː", "ɜɹ"), ("ɪə", "iə"), ("ː", ""), ("ɾ", "T"), ("ʔ", "t"), ("e", "A"), ("o", "ɔ"))
GB = (("e^ə", "ɛː"), ("iə", "ɪə"), ("ə^ʊ", "Q"), ("ʔ", "t"), ("ɾ", "t"), ("e", "A"), ("o", "ɔ"))
_speak = threading.Lock()  # espeak and the model take one request at a time


@functools.lru_cache(maxsize=2)
def _espeak(language: str):
    import espeakng_loader
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    logging.getLogger("phonemizer").setLevel(logging.ERROR)
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    return EspeakBackend(language, preserve_punctuation=True, with_stress=True, tie="^", language_switch="remove-flags")


def sounds(words: str, british: bool) -> str:
    try:
        speaker = _espeak("en-gb" if british else "en-us")
    except (OSError, RuntimeError) as e:  # espeak-ng loads a copy of itself from the temporary folder
        raise ValueError(f"The part that turns letters into sounds could not start. The temporary folder must allow programs to run: {e}") from e
    out = speaker.phonemize([words])[0].replace("͡", "^")
    for a, b in BOTH + (GB if british else US):
        out = out.replace(a, b)
    return re.sub(r"\s+", " ", out.replace("^", "")).strip()


# ---------------------------------------------------------------------------------------------- sounds to a file
class Speaker:
    def __init__(self, cache: Path):
        self.cache = cache
        self._engine = None
        self._styles: dict[str, np.ndarray] = {}

    @property
    def folder(self) -> Path:
        """The voices in the image, or a copy next to the other downloaded models."""
        own = Path(os.environ.get("MSMF_VOICE_DIR") or "/opt/kokoro")
        if files.complete(own):
            return own
        hub = os.environ.get("HF_HOME")
        return (Path(hub).parent if hub else self.cache.parent / "models") / "kokoro"

    def info(self) -> dict:
        return {"voices": voices(), "default": DEFAULT, "slowest": SLOWEST, "fastest": FASTEST, "ready": files.complete(self.folder)}

    def _load(self):
        if self._engine is None:
            import onnxruntime as ort

            folder = self.folder
            if not files.complete(folder):
                log.info("Downloading the Kokoro voices, about 340 MB, to %s", folder)
                try:
                    files.fetch(folder)
                except OSError as e:
                    raise ValueError(f"The voices could not be downloaded, so nothing can be read aloud yet: {e}") from e
            options = ort.SessionOptions()
            options.intra_op_num_threads = max(1, min(8, (os.cpu_count() or 2) // 2))
            options.log_severity_level = 3
            try:
                session = ort.InferenceSession(str(folder / files.MODEL), options, providers=["CPUExecutionProvider"])
                vocab = json.loads((folder / files.TOKENS).read_text(encoding="utf-8"))["model"]["vocab"]
            except Exception as e:  # damaged on disk: fetch it again next time, if it is ours to replace
                for name in (files.MODEL, files.TOKENS):
                    if os.access(folder / name, os.W_OK):
                        (folder / name).unlink(missing_ok=True)
                raise ValueError("The voice files are damaged. Try again to fetch them once more.") from e
            self._engine = session, vocab
        return self._engine

    def _samples(self, words: str, voice: str, speed: float) -> np.ndarray:
        session, vocab = self._load()
        if voice not in self._styles:
            self._styles[voice] = np.fromfile(self.folder / f"voices/{voice}.bin", dtype=np.float32).reshape(-1, 1, 256)
        ids = [vocab[c] for c in sounds(words, voice[0] == "b") if c in vocab][:509]
        if not ids:
            return np.zeros(0, np.float32)
        audio = session.run(None, {"input_ids": np.array([[0, *ids, 0]], np.int64), "style": self._styles[voice][len(ids)], "speed": np.array([speed], np.float32)})[0]
        return _trim(np.asarray(audio, np.float32).squeeze())

    def speak(self, text: str, voice: str | None = None, speed: float = 1.0) -> Path:
        """A WAV file of the text, made now or found from last time."""
        voice = voice or DEFAULT
        if voice not in files.VOICES:
            raise ValueError(f"There is no voice {voice!r}. Voices: {', '.join(files.VOICES)}.")
        if not SLOWEST <= speed <= FASTEST:
            raise ValueError(f"The speed goes from {SLOWEST:g} to {FASTEST:g}. 1 is normal.")
        if len(text) > LONGEST:
            raise ValueError(f"That is {len(text):,} characters. Send at most {LONGEST:,} at a time.")
        words = say(text)
        if not re.search(r"\w", words):
            raise ValueError("There is nothing to read aloud in this text.")
        path = self.cache / f"{hashlib.sha256(f'1|{voice}|{speed:.2f}|{words}'.encode()).hexdigest()[:24]}.wav"
        with _speak:
            if path.is_file() and path.stat().st_size > 44:
                path.touch()  # used last, so removed last
                return path
            pause = np.zeros(int(RATE * 0.18 / speed), np.float32)
            parts = [x for p in pieces(words) for x in (self._samples(p, voice, speed), pause)]
            audio = np.concatenate(parts[:-1])
            self.cache.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".part")
            with wave.open(str(tmp), "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(RATE)
                w.writeframes((np.clip(np.nan_to_num(audio), -1, 1) * 32767).astype("<i2").tobytes())
            tmp.replace(path)
            self._tidy(path)
        return path

    def _tidy(self, keep: Path) -> None:
        """Remove the files that were not listened to for longest, once there are too many."""
        found = sorted(((p.stat().st_mtime, p.stat().st_size, p) for p in self.cache.glob("*.wav")), reverse=True)
        total = 0
        for _, size, p in found:
            total += size
            if total > KEEP_BYTES and p != keep:
                p.unlink(missing_ok=True)


def seconds(path: Path) -> float:
    return round((path.stat().st_size - 44) / 2 / RATE, 2)


def _trim(audio: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """Without the silence at both ends."""
    loud = np.flatnonzero(np.abs(audio) > 0.01)
    if not len(loud):
        return audio
    m = int(RATE * margin)
    return audio[max(0, loud[0] - m):loud[-1] + m]
