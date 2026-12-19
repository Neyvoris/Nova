"""Nova chat bridge: text <-> tokens <-> the Nova engine process.

Starts `nova_serve.exe` (the Qwen4-35B-A3B Q8 engine, kept loaded) and serves
on http://127.0.0.1:18790:

  GET  /health                 -> {"status": "loading" | "ready" | "error",
                                   "phase": "loading" | "restoring" | "warming" | "ready" | "error", ...}
  POST /nova/prepare           -> restore the last chat + warm the first-call path in the background
       (latency round; requests are served in every phase once status is "ready")
  GET  /metrics                -> active and last inference metrics for the local monitor
  GET  /metrics/history?limit=N -> last N request records from logs/request_metrics.jsonl (Round 10)
  POST /nova/chat              -> streamed plain UTF-8 text (used by Nova Desktop)
       body: {"messages": [{"role": "user", "content": "..."}],
              "max_tokens": 512, "temperature": 0.7, "thinking": false}
  POST /v1/chat/completions    -> OpenAI-compatible (stream or not), for agents:
       tools / tool_calls / tool messages (Qwen XML calls <-> OpenAI tool_calls),
       reasoning_content when thinking is on (reasoning_effort or
       chat_template_kwargs.enable_thinking). Works with opencode, Hermes, etc.

Python 3.12 stdlib + `tokenizers` + `gguf`. Run with Start-Nova-Chat.cmd.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _nova_models_dir():
    """Models folder: NOVA_MODELS_DIR, else "models_dir" in nova.config.json
    (written by Install-Nova.cmd), else <repo>\\models."""
    import json as _json, os as _os
    from pathlib import Path as _Path
    env = _os.environ.get("NOVA_MODELS_DIR")
    if env:
        return _Path(env)
    repo = _Path(__file__).resolve().parents[1]
    try:
        cfg = _json.loads((repo / "nova.config.json").read_text(encoding="utf-8-sig"))
        if cfg.get("models_dir"):
            return _Path(cfg["models_dir"])
    except (OSError, ValueError):
        pass
    return repo / "models"


MODEL = Path(os.environ.get(
    "NOVA_MODEL",
    _nova_models_dir() / "Qwen4-35B-A3B-Uncensored" / "Qwen4-35B-A3B-Uncensored-Q8_0.gguf"))
ENGINE = Path(os.environ.get(
    "NOVA_ENGINE", ROOT / "target" / "engine" / "release" / "examples" / "nova_serve.exe"))
# Built by tools\build-engine.ps1 (Install-Nova.cmd). Start-Nova.cmd sets NOVA_ENGINE.
TOKENIZER_CACHE = HERE / "tokenizer.json"
# Pictures and videos (OpenAI image_url / video_url parts): resized here, encoded by
# the engine's vision encoder (the mmproj file next to the model).
MEDIA_DIR = Path(os.environ.get("NOVA_MEDIA_DIR", HERE / "media"))
IMAGE_MAX_TOKENS = int(os.environ.get("NOVA_IMAGE_MAX_TOKENS", "1024"))
VIDEO_MAX_FRAMES = int(os.environ.get("NOVA_VIDEO_MAX_FRAMES", "32"))
VIDEO_MAX_TOKENS = int(os.environ.get("NOVA_VIDEO_MAX_TOKENS", "4096"))
VIDEO_FPS = float(os.environ.get("NOVA_VIDEO_FPS", "2"))
MEDIA_KEEP_FILES = 200
MARK_A, MARK_B = "\ue000", "\ue001"
MEDIA: dict[str, dict] = {}
VIDEO_EXT = (".mp4", ".webm", ".mov", ".mkv", ".avi", ".m4v", ".mpg", ".mpeg", ".wmv")
PORT = int(os.environ.get("NOVA_CHAT_PORT", "18790"))
HOST = os.environ.get("NOVA_CHAT_HOST", "127.0.0.1")
API_MAX_TOKENS = int(os.environ.get("NOVA_API_MAX_TOKENS", "8192"))
CONTEXT = int(os.environ.get("NOVA_CHAT_CONTEXT", "8192"))
MODEL_NAME = "qwen4-35b-a3b-q8"
# Per-chat engine state snapshots: switching back to a chat (or restarting the
# engine) loads its state from disk instead of prefilling the whole history again.
STATES = Path(os.environ.get("NOVA_CHAT_STATES", HERE / "states"))
SNAP_MIN_TOKENS = int(os.environ.get("NOVA_CHAT_SNAP_MIN", "1024"))
SNAP_MAX_FILES = int(os.environ.get("NOVA_CHAT_SNAP_FILES", "8"))
SNAP_MAX_BYTES = int(os.environ.get("NOVA_CHAT_SNAP_GB", "16")) << 30
SNAP_IDLE_S = float(os.environ.get("NOVA_CHAT_SNAP_IDLE", "90"))
# After the engine loads, read this many tokens of a recent chat so the experts
# are in RAM before the first real message (0 = off). Latency round: only in
# NOVA_CHAT_WARMUP_MODE=legacy (or auto without a hot-expert list), and never
# ahead of a request (see Engine._prepare).
WARMUP_TOKENS = int(os.environ.get("NOVA_CHAT_WARMUP", "3000"))
# auto: restore the most recent chat snapshot, then a tiny decode probe that is
#       rewound afterwards (the engine already reads its hot experts into RAM
#       in the background at start); legacy: the old 3000-token prefill too;
#       off: nothing.
WARMUP_MODE = os.environ.get("NOVA_CHAT_WARMUP_MODE", "auto").lower()
# Snapshots older than this are not restored ahead of a request.
PREPARE_MAX_AGE_S = float(os.environ.get("NOVA_PREPARE_MAX_AGE_H", "24")) * 3600
# A request that arrives while the engine is still loading waits this long
# (streams get keep-alive events) instead of failing at once.
WAIT_READY_S = float(os.environ.get("NOVA_WAIT_READY_S", "300"))
# Background requests (an agent's self-review fork, explicit low priority):
# recognised by the start of their last user message (| separated), the
# X-Nova-Priority header or a "nova_priority" body field. They wait behind
# interactive requests and are cancelled when one arrives.
BACKGROUND_PATTERNS = [p for p in os.environ.get(
    "NOVA_BACKGROUND_PATTERNS", "Review the conversation above").split("|") if p.strip()]
PREEMPT_BACKGROUND = os.environ.get("NOVA_PREEMPT_BACKGROUND", "1") != "0"
# Prefer an in-engine checkpoint over a disk snapshot unless the snapshot
# reuses this many more tokens. A snapshot load takes ~0.3-0.7 s (real logs,
# 12-36K tokens) and a short prompt costs ~33 ms per token, so only a few
# tokens are worth the in-memory rewind.
CKPT_MARGIN = int(os.environ.get("NOVA_CKPT_MARGIN", "16"))
# Leaving an interactive chat for another that shares only a checkpoint (a new
# chat with the same system prompt): save the old one first when this many
# tokens of it would otherwise have to be read again later (~1 s to save,
# ~8 s to re-read a prompt tile).
SAVE_ABANDONED_MIN = int(os.environ.get("NOVA_SAVE_ABANDONED_MIN", "256"))
# After a background request, go back to the main chat (an in-engine rewind)
# and save it to disk once the engine has been idle this long (seconds), so a
# later unrelated request cannot lose it.
FG_RETURN_DELAY_S = float(os.environ.get("NOVA_FG_RETURN_DELAY", "20"))
# Sort tool definitions by name (a stable system prompt when a client lists
# its tools in a varying order). Off by default: the client's order is what
# the model sees; prompt fingerprints in the log show whether order changes.
STABLE_TOOL_ORDER = os.environ.get("NOVA_STABLE_TOOL_ORDER", "0") == "1"
# Set by a launcher (e.g. the media controller) when it starts restoring the
# text model: unix time in seconds. Reported as background_restore_ms.
RESTORE_STARTED = float(os.environ.get("NOVA_RESTORE_STARTED", "0") or 0)
INTERACTIVE, BACKGROUND, MAINTENANCE = 0, 1, 2
PRIORITY_NAMES = {INTERACTIVE: "interactive", BACKGROUND: "background", MAINTENANCE: "maintenance"}
# opencode system prompts differ a little per session; keep only the newest few.
SNAP_MAX_PINNED = int(os.environ.get("NOVA_CHAT_SNAP_PINNED", "2"))
# Same split as llama.cpp's LLAMA_VOCAB_PRE_TYPE_QWEN35.
PRE_PATTERN = (r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])"
               r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
               r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# Round 10: one JSON line of numbers per request (no prompt text, no output text,
# no tool arguments): logs/request_metrics.jsonl, rotated at NOVA_METRICS_MAX_MB
# into .1 .. .N (NOVA_METRICS_KEEP). NOVA_REQUEST_METRICS=0 turns it off.
METRICS_LOG = Path(os.environ.get("NOVA_METRICS_LOG", HERE / "logs" / "request_metrics.jsonl"))
METRICS_ON = os.environ.get("NOVA_REQUEST_METRICS", "1") not in ("0", "off")
METRICS_MAX_BYTES = int(float(os.environ.get("NOVA_METRICS_MAX_MB", "16")) * (1 << 20))
METRICS_KEEP = int(os.environ.get("NOVA_METRICS_KEEP", "4"))
# Fields of a request record. Text fields from the monitor view (tail, doing)
# are never written; engine done-line fields are numbers or short enums.
METRICS_TEXT_FIELDS = {"tail", "doing", "raw", "detail", "decode_steps"}
METRICS_ENUMS = {"source", "reason", "phase", "engine", "spec", "spec_mode", "dflash", "prefill_mode",
                 "priority", "reuse", "response_mode"}
DEFAULT_SYSTEM = ("Ты Nova, локальный ассистент на компьютере пользователя. "
                  "Отвечай кратко и по делу, на языке последнего сообщения.")


LOG_LOCK = threading.Lock()


class EngineLock:
    """The one engine, shared by priority (latency round). Lower numbers go
    first: interactive requests, then background requests, then maintenance
    (warmup, snapshot restore, idle saves); equal priorities in arrival order.
    A waiter that outranks the holder calls `on_preempt(waiter, holder)`
    once, which cancels a running generation of the holder. Drop-in for the
    threading.Lock the bridge used (acquire/release/locked/with)."""

    def __init__(self):
        self._cond = threading.Condition()
        self._owner = None
        self._queue = []
        self._seq = 0
        self._epoch = 0  # one per grant: a waiter preempts each holder once
        self.on_preempt = None

    def locked(self):
        return self._owner is not None

    def owner(self):
        return self._owner

    def waiting(self, upto=INTERACTIVE):
        with self._cond:
            return sum(1 for p, _ in self._queue if p <= upto)

    def acquire(self, blocking=True, timeout=-1, priority=INTERACTIVE, alive=None):
        with self._cond:
            if self._owner is None and not self._queue:
                self._owner = priority
                self._epoch += 1
                return True
            if not blocking:
                return False
            self._seq += 1
            me = (priority, self._seq)
            self._queue.append(me)
            deadline = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            preempted = 0
            try:
                while True:
                    if self._owner is None and min(self._queue) == me:
                        self._owner = priority
                        self._epoch += 1
                        return True
                    if (preempted != self._epoch and self._owner is not None and priority < self._owner
                            and self.on_preempt is not None):
                        preempted = self._epoch
                        threading.Thread(target=self.on_preempt, args=(priority, self._owner),
                                         daemon=True).start()
                    if alive is not None and not alive():
                        raise ClientGone("client disconnected while waiting for its turn")
                    wait = 0.25
                    if deadline is not None:
                        wait = min(wait, deadline - time.monotonic())
                        if wait <= 0:
                            return False
                    self._cond.wait(wait)
            finally:
                if me in self._queue:
                    self._queue.remove(me)
                self._cond.notify_all()

    def release(self):
        with self._cond:
            self._owner = None
            self._cond.notify_all()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


def log(*args):
    # One write per line, so lines of different threads never mix. A log that
    # cannot be written (console gone, disk full) must not stop the bridge.
    line = " ".join([time.strftime("%Y-%m-%d %H:%M:%S"), *map(str, args)]) + "\n"
    with LOG_LOCK:
        try:
            sys.stdout.write(line)
            sys.stdout.flush()
        except (OSError, ValueError):
            pass


# ---------------------------------------------------------------- lifecycle

LIFE_LOG = Path(os.environ.get("NOVA_LIFECYCLE_LOG", HERE / "logs" / "lifecycle.log"))
HEARTBEAT = LIFE_LOG.with_name("bridge_heartbeat.json")
OFF_FILE = HERE / "NOVA_OFF"
STOPPING = threading.Event()  # an intentional stop: the engine must not be restarted


def life(message):
    """Why and when things start and end: the normal log and logs/lifecycle.log."""
    log("lifecycle:", message)
    try:
        LIFE_LOG.parent.mkdir(parents=True, exist_ok=True)
        with LIFE_LOG.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} bridge pid={os.getpid()} {message}\n")
    except OSError:
        pass


def exit_reason(code):
    names = {0: "normal exit", 1: "exit code 1 (an engine error, or killed by taskkill/Stop-Process)",
             0xC0000005: "access violation", 0xC0000409: "abort / stack buffer overrun",
             0xC000013A: "Ctrl+C or console window closed", 0xC0000017: "not enough memory",
             0xC000012D: "commit limit reached", 0xC00000FD: "stack overflow",
             0xC0000142: "DLL initialisation failed (session closing)", 0x40010004: "killed by a debugger",
             101: "Rust panic", 0xFFFFFFFF: "killed from outside (exit code -1)"}
    return names.get(code & 0xFFFFFFFF, "unknown reason")


def _write_heartbeat(clean=None):
    e = ENGINE_STATE
    proc = e.proc if e else None
    state = {"bridge_pid": os.getpid(), "parent_pid": os.getppid(), "time": time.time(),
             "local_time": time.strftime("%Y-%m-%d %H:%M:%S"),
             "engine_pid": proc.pid if proc else None,
             "engine_alive": bool(proc and proc.poll() is None),
             "status": e.status if e else "starting", "busy": bool(e and e.lock.locked()),
             "clean_exit": clean}
    temp = HEARTBEAT.with_suffix(".tmp")
    try:
        HEARTBEAT.parent.mkdir(parents=True, exist_ok=True)
        temp.write_text(json.dumps(state), "utf-8")
        temp.replace(HEARTBEAT)
    except OSError:
        pass


def heartbeat():
    """Every 5 s: who is alive. A bridge that is killed cannot log that itself;
    the next start reports it from this file."""
    while not STOPPING.is_set():
        _write_heartbeat()
        STOPPING.wait(5)


def report_previous_run():
    try:
        last = json.loads(HEARTBEAT.read_text("utf-8"))
    except (OSError, ValueError):
        return
    if last.get("clean_exit"):
        return
    life(f"the previous bridge (pid {last.get('bridge_pid')}) ended WITHOUT a shutdown record: killed from outside, "
         f"power loss or a crash of Python. Last sign of life {last.get('local_time')}, status {last.get('status')}, "
         f"request running: {last.get('busy')}, engine pid {last.get('engine_pid')} alive then: {last.get('engine_alive')}")


def shutdown(reason):
    """Intentional end: record why, ask the engine to quit, stop it if it does not."""
    if STOPPING.is_set():
        return
    STOPPING.set()
    life(f"shutdown: {reason}")
    _write_heartbeat(clean=reason)
    proc = ENGINE_STATE.proc if ENGINE_STATE else None
    if proc is None or proc.poll() is not None:
        return
    try:
        ENGINE_STATE.write("cancel" if ENGINE_STATE.can_cancel else "")
        ENGINE_STATE.write("quit")
    except (OSError, ValueError):
        pass
    try:
        code = proc.wait(timeout=4)
        life(f"engine pid {proc.pid} ended, code {code}")
    except subprocess.TimeoutExpired:
        proc.terminate()
        life(f"engine pid {proc.pid} did not quit in 4 s, terminated")


def watch_console():
    """Record a closed console window, Ctrl+C, log-off and shutdown."""
    if os.name != "nt":
        return
    import ctypes
    names = {0: "Ctrl+C", 1: "Ctrl+Break", 2: "console window closed", 5: "user logged off", 6: "Windows shut down"}

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_uint)
    def handler(event):
        shutdown(names.get(event, f"console event {event}"))
        os._exit(0)

    watch_console.keep = handler  # the callback must outlive this call
    ctypes.windll.kernel32.SetConsoleCtrlHandler(handler, 1)


# ---------------------------------------------------------------- media

def _smart_resize(w, h, max_tokens, min_tokens=8, factor=32):
    import math
    wb, hb = max(factor, round(w / factor) * factor), max(factor, round(h / factor) * factor)
    if wb * hb > max_tokens * factor * factor:
        beta = math.sqrt(w * h / (max_tokens * factor * factor))
        wb = max(factor, math.floor(w / beta / factor) * factor)
        hb = max(factor, math.floor(h / beta / factor) * factor)
    elif wb * hb < min_tokens * factor * factor:
        beta = math.sqrt(min_tokens * factor * factor / (w * h))
        wb, hb = math.ceil(w * beta / factor) * factor, math.ceil(h * beta / factor) * factor
    return wb, hb


def _media_source(url):
    """-> (bytes or None, local path or None, mime) for a data:, file:// , http(s) URL or a path."""
    import base64
    import urllib.parse
    import urllib.request
    if url.startswith("data:"):
        head, _, body = url.partition(",")
        mime = head[5:].split(";")[0]
        data = base64.b64decode(body) if ";base64" in head else urllib.parse.unquote_to_bytes(body)
        return data, None, mime
    if url.startswith(("http://", "https://")):
        with urllib.request.urlopen(url, timeout=30) as reply:
            return reply.read(64 << 20), None, reply.headers.get_content_type()
    path = urllib.parse.unquote(url[7:].lstrip("/")) if url.startswith("file://") else url
    return None, path, ""


def _media_store(data, w, h, frames):
    key = hashlib.sha1(data + f"{w}x{h}x{frames}".encode()).hexdigest()[:16]
    if key not in MEDIA:
        MEDIA_DIR.mkdir(parents=True, exist_ok=True)
        path = MEDIA_DIR / f"{key}.rgb"
        if not path.exists():
            path.write_bytes(data)
            files = sorted(MEDIA_DIR.glob("*.rgb"), key=lambda f: f.stat().st_mtime)
            for old in files[:-MEDIA_KEEP_FILES]:
                old.unlink(missing_ok=True)
        MEDIA[key] = {"w": w, "h": h, "frames": frames, "path": str(path), "tokens": (w // 32) * (h // 32)}
    return key


def media_image(url):
    """Picture -> prompt text with its media marker."""
    from io import BytesIO
    from PIL import Image
    data, path, mime = _media_source(url)
    if (path or "").lower().endswith(VIDEO_EXT) or mime.startswith("video/"):
        return media_video(url)
    im = Image.open(BytesIO(data) if data is not None else path)
    im = im.convert("RGB")
    w, h = _smart_resize(*im.size, IMAGE_MAX_TOKENS)
    im = im.resize((w, h), Image.BICUBIC)
    key = _media_store(im.tobytes(), w, h, 1)
    return f"<|vision_start|>{MARK_A}{key}{MARK_B}<|vision_end|>"


def media_video(url):
    """Video -> frames at up to 2 per second, two frames per picture, each with its time."""
    import shutil
    import tempfile
    ffmpeg = shutil.which("ffmpeg") or r"C:\ffmpeg\bin\ffmpeg.exe"
    ffprobe = shutil.which("ffprobe") or r"C:\ffmpeg\bin\ffprobe.exe"
    data, path, _ = _media_source(url)
    temp = None
    if data is not None:
        temp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        temp.write(data)
        temp.close()
        path = temp.name
    try:
        probe = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height:format=duration", "-of", "json", path],
                               capture_output=True, text=True, timeout=60,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        info = json.loads(probe.stdout or "{}")
        stream = (info.get("streams") or [{}])[0]
        sw, sh = int(stream.get("width") or 0), int(stream.get("height") or 0)
        duration = float((info.get("format") or {}).get("duration") or 0)
        if not sw or not sh:
            raise RuntimeError(f"cannot read video {path}")
        fps = VIDEO_FPS
        if duration > 0 and duration * fps > VIDEO_MAX_FRAMES:
            fps = VIDEO_MAX_FRAMES / duration
        expected = max(2, round(duration * fps)) if duration > 0 else VIDEO_MAX_FRAMES
        groups = max(1, (min(expected, VIDEO_MAX_FRAMES) + 1) // 2)
        per_group = max(16, min(IMAGE_MAX_TOKENS, VIDEO_MAX_TOKENS // groups))
        w, h = _smart_resize(sw, sh, per_group)
        raw = subprocess.run([ffmpeg, "-v", "error", "-i", path, "-vf",
                              f"fps={fps:.6f},scale={w}:{h}:flags=bicubic", "-frames:v", str(VIDEO_MAX_FRAMES),
                              "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, timeout=600,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
    finally:
        if temp:
            os.unlink(temp.name)
    size = w * h * 3
    frames = [raw[i:i + size] for i in range(0, len(raw) - size + 1, size)]
    if not frames:
        raise RuntimeError("no frames in the video")
    if len(frames) % 2:
        frames.append(frames[-1])
    text = ""
    for g in range(0, len(frames), 2):
        key = _media_store(frames[g] + frames[g + 1], w, h, 2)
        stamp = (g + 0.5) / fps
        text += f"<{stamp:.1f} seconds><|vision_start|>{MARK_A}{key}{MARK_B}<|vision_end|>"
    return text


def content_text(content):
    """OpenAI message content (string or parts) -> prompt text; pictures become markers."""
    if not isinstance(content, list):
        return content or ""
    out = ""
    for part in content:
        if isinstance(part, str):
            out += part
            continue
        if not isinstance(part, dict):
            continue
        kind = part.get("type", "")
        if kind in ("text", "input_text"):
            out += part.get("text", "")
        elif kind in ("image_url", "image", "input_image", "video_url", "video"):
            value = part.get(kind) if kind in part else part.get("image_url") or part.get("url")
            url = value.get("url") if isinstance(value, dict) else value
            if not url:
                continue
            try:
                out += media_video(url) if kind.startswith("video") else media_image(url)
            except Exception as error:  # noqa: BLE001
                log("media failed:", error)
                out += f"[picture could not be read: {error}]"
        else:
            out += part.get("text", "")
    return out


def media_count(ids):
    return sum(MEDIA[i[1:]]["tokens"] if isinstance(i, str) and i[1:] in MEDIA else 1 for i in ids)


# ---------------------------------------------------------------- tokenizer

def build_tokenizer():
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers

    if TOKENIZER_CACHE.exists():
        return Tokenizer.from_file(str(TOKENIZER_CACHE))
    log("building tokenizer from", MODEL.name)
    from gguf import GGUFReader

    reader = GGUFReader(str(MODEL))

    def strings(key):
        field = reader.fields[key]
        return [bytes(field.parts[i]).decode("utf-8") for i in field.data]

    tokens = strings("tokenizer.ggml.tokens")
    merges = [tuple(m.split(" ", 1)) for m in strings("tokenizer.ggml.merges")]
    field = reader.fields["tokenizer.ggml.token_type"]
    types = [int(field.parts[i][0]) for i in field.data]
    vocab = {tok: i for i, tok in enumerate(tokens)}
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges, fuse_unk=False, byte_fallback=False))
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRE_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    # 3 = control, 4 = user defined: matched whole, never split by BPE.
    special = [AddedToken(t, special=True, normalized=False)
               for t, ty in zip(tokens, types) if ty in (3, 4)]
    tok.add_special_tokens(special)
    tok.save(str(TOKENIZER_CACHE))
    log(f"tokenizer: {len(tokens)} tokens, {len(merges)} merges, {len(special)} special")
    return tok


class StreamDecoder:
    """Incremental detokenizer (Round 7). Decoding the whole answer again for
    every new token costs O(n) per token, O(n^2) per answer. This decodes
    only a small window: the text of out[prefix:] minus the text of
    out[prefix:read] is what the newest tokens added. The window moves on once
    a piece is complete UTF-8, so pieces never split a character, and joined
    they equal tok.decode(out) for this byte-level BPE (checked against full
    decodes of real answers, see bench/stream_check.py)."""

    def __init__(self, tok, skip_special):
        self.tok = tok
        self.skip = skip_special
        self.ids = []
        self.prefix = 0
        self.read = 0

    def push(self, token):
        """Add one token id; returns the new text (may be "")."""
        self.ids.append(token)
        window = self.ids[self.prefix:]
        before = self.tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=self.skip) \
            if self.read > self.prefix else ""
        after = self.tok.decode(window, skip_special_tokens=self.skip)
        if after.endswith("\ufffd") or len(after) <= len(before):
            return ""  # wait for the rest of a UTF-8 character
        self.prefix, self.read = self.read, len(self.ids)
        return after[len(before):]


# ---------------------------------------------------------------- tools (OpenAI API)

TOOL_CALL = "<tool_call>"


def tool_name(tool):
    fn = tool.get("function", tool) if isinstance(tool, dict) else {}
    return str(fn.get("name", "")) if isinstance(fn, dict) else ""


def prompt_fingerprint(messages, tools):
    """Latency round: short hashes of the parts that make up the cached
    system prefix, so the log can say why a new chat missed it (system text,
    tool definitions, or only the order of the tools)."""
    def h(value):
        return hashlib.sha1(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:8]
    first = messages[0] if messages and messages[0].get("role") in ("system", "developer") else {}
    system = first.get("content") if isinstance(first.get("content"), str) else json.dumps(first.get("content"))
    tools = tools or []
    return {"system": h(system or ""), "tools": h(sorted((json.dumps(t, sort_keys=True) for t in tools))),
            "tool_order": h([tool_name(t) for t in tools]), "tool_count": len(tools)}


def render_tools(tools):
    """The tool block of the GGUF chat template (appended to the system message)."""
    out = ("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
           "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n")
    if STABLE_TOOL_ORDER:
        tools = sorted(tools, key=tool_name)
    for tool in tools:
        if isinstance(tool, dict) and tool.get("type") == "function" and "function" in tool:
            spec = tool
        elif isinstance(tool, dict) and "function" in tool:
            spec = {"type": "function", "function": tool["function"]}
        else:
            spec = {"type": "function", "function": tool}
        out += json.dumps(spec, ensure_ascii=False) + "\n"
    return out + ("</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                  "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                  "{parameter-value}\n</parameter>\n</function>\n</tool_call>")


def call_args(call):
    fn = call.get("function") if isinstance(call.get("function"), dict) else call
    name, args = fn.get("name", ""), fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError:
            args = {"input": args}
    return name, args if isinstance(args, dict) else {}


def render_tool_calls(calls):
    out = ""
    for call in calls:
        name, args = call_args(call)
        out += f"<tool_call>\n<function={name}>\n"
        for key, value in args.items():
            value = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
            out += f"<parameter={key}>\n{value}\n</parameter>\n"
        out += "</function>\n</tool_call>"
    return out


def turn_key(content, calls):
    """Identifies an assistant turn as clients send it back (stripped text + parsed calls)."""
    key = (content or "").strip()
    if calls:
        key += "\x1f" + json.dumps([call_args(c) for c in calls], ensure_ascii=False, sort_keys=True)
    return key


def turn_at(text, at):
    """Which chat turn of a rendered prompt holds character `at`."""
    start = text.rfind("<|im_start|>", 0, at + 1)
    if start < 0:
        return "before the first turn"
    role = text[start + len("<|im_start|>"):text.find("\n", start)]
    turns = text.count("<|im_start|>", 0, start)
    last = " (last turn)" if text.find("<|im_start|>", start + 1) < 0 else ""
    return f"turn {turns + 1} '{role}'{last}, {at - start} chars in"


def _squash(value):
    if isinstance(value, str):
        return " ".join(value.split())
    if isinstance(value, dict):
        return {k: _squash(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_squash(v) for v in value]
    return value


def loose_turn_key(content, calls):
    """Round 10.3: the same turn with all whitespace runs collapsed (in the
    text and in string arguments). Clients that re-indent or trim a reply
    still find its exact raw tail, so the engine state stays a prefix."""
    key = "\x1e" + " ".join((content or "").split())
    if calls:
        key += "\x1f" + json.dumps([_squash(call_args(c)) for c in calls], ensure_ascii=False, sort_keys=True)
    return key


def _schema_types(tools):
    types = {}
    for tool in tools or []:
        fn = tool.get("function", tool) if isinstance(tool, dict) else {}
        props = ((fn.get("parameters") or {}).get("properties") or {})
        types[fn.get("name")] = {k: (v or {}).get("type") for k, v in props.items() if isinstance(v, dict)}
    return types


def _coerce(value, kind):
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    if kind == "string":
        return value
    if kind is None and not value.strip().startswith(("{", "[")):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def parse_tool_calls(text, tools):
    """Splits a reply into (content, [(name, args)]). Accepts Qwen XML and JSON calls."""
    at = text.find(TOOL_CALL)
    if at < 0:
        return text, []
    types = _schema_types(tools)
    calls = []
    for block in re.finditer(r"<tool_call>(.*?)(?:</tool_call>|(?=<tool_call>)|$)", text[at:], re.S):
        body = block.group(1).strip()
        if body.startswith("{"):
            try:
                obj = json.loads(body)
                args = obj.get("arguments", obj.get("parameters", {}))
                if isinstance(args, str):
                    args = json.loads(args)
                calls.append((obj["name"], args if isinstance(args, dict) else {}))
            except (ValueError, KeyError, TypeError):
                pass
            continue
        fn = re.search(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", body, re.S)
        if not fn:
            continue
        name = fn.group(1).strip()
        args = {}
        for p in re.finditer(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", fn.group(2), re.S):
            key = p.group(1).strip()
            args[key] = _coerce(p.group(2), types.get(name, {}).get(key))
        calls.append((name, args))
    return text[:at], calls


class ReplySplitter:
    """Streams a raw reply as reasoning / content deltas, holding back tool calls."""

    def __init__(self, thinking):
        self.phase = "reasoning" if thinking else "content"
        self.raw = ""
        self.sent = 0  # chars of self.raw already emitted (or consumed)

    def feed(self, piece):
        self.raw += piece
        out = []
        while True:
            rest = self.raw[self.sent:]
            if self.phase == "reasoning":
                end = rest.find("</think>")
                if end >= 0:
                    if end:
                        out.append(("reasoning_content", rest[:end]))
                    self.sent += end + len("</think>")
                    self.phase = "content"
                    continue
                keep = self._partial(rest, "</think>")
                if len(rest) - keep:
                    out.append(("reasoning_content", rest[:len(rest) - keep]))
                    self.sent += len(rest) - keep
                return out
            if self.phase == "content":
                at = rest.find(TOOL_CALL)
                if at >= 0:
                    if at:
                        out.append(("content", rest[:at]))
                    self.sent += at
                    self.phase = "tools"
                    return out
                keep = self._partial(rest, TOOL_CALL)
                if len(rest) - keep:
                    out.append(("content", rest[:len(rest) - keep]))
                    self.sent += len(rest) - keep
            return out

    def flush(self):
        rest = self.raw[self.sent:]
        self.sent = len(self.raw)
        if rest and self.phase == "reasoning":
            return [("reasoning_content", rest)]
        if rest and self.phase == "content":
            return [("content", rest)]
        return []

    @staticmethod
    def _partial(text, tag):
        for n in range(min(len(tag) - 1, len(text)), 0, -1):
            if tag.startswith(text[-n:]):
                return n
        return 0


def split_reply(raw, thinking, tools):
    """-> (reasoning, content, calls) for a finished raw reply."""
    reasoning = ""
    if thinking:
        end = raw.find("</think>")
        if end >= 0:
            reasoning, raw = raw[:end], raw[end + len("</think>"):]
        else:
            reasoning, raw = raw, ""
    content, calls = parse_tool_calls(raw, tools)
    return reasoning.strip(), content, calls


# ---------------------------------------------------------------- engine

def _metric_value(key, value):
    """A number, or a short enum for known keys; anything else is dropped."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value
    if not isinstance(value, str):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    if key in METRICS_ENUMS and len(value) <= 32 and re.fullmatch(r"[A-Za-z0-9_.-]+", value):
        return value
    # Comma lists of numbers (histograms, per-length ratios).
    if len(value) <= 160 and re.fullmatch(r"[0-9.,-]+", value):
        return value
    return None


class RequestLog:
    """Append-only JSONL of per-request numbers with size rotation."""

    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def _rotate(self):
        try:
            if self.path.stat().st_size < METRICS_MAX_BYTES:
                return
        except OSError:
            return
        for i in range(METRICS_KEEP - 1, 0, -1):
            older = self.path.with_name(f"{self.path.name}.{i}")
            if older.exists():
                if i + 1 >= METRICS_KEEP:
                    older.unlink(missing_ok=True)
                else:
                    older.replace(self.path.with_name(f"{self.path.name}.{i + 1}"))
        self.path.replace(self.path.with_name(f"{self.path.name}.1"))

    def write(self, record):
        if not METRICS_ON:
            return
        clean = {}
        for key, value in record.items():
            if key in METRICS_TEXT_FIELDS:
                continue
            value = _metric_value(key, value)
            if value is not None:
                clean[key] = value
        line = json.dumps(clean, ensure_ascii=True, separators=(",", ":"))
        with self.lock:
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._rotate()
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(line + "\n")
            except OSError as error:
                log(f"metrics: cannot write {self.path}: {error}")

    def tail(self, limit):
        limit = max(1, min(int(limit), 5000))
        rows = deque(maxlen=limit)
        with self.lock:
            files = [self.path.with_name(f"{self.path.name}.1"), self.path]
            for path in files:
                try:
                    with path.open(encoding="utf-8") as f:
                        for line in f:
                            line = line.strip()
                            if line:
                                rows.append(line)
                except OSError:
                    continue
        out = []
        for line in rows:
            try:
                out.append(json.loads(line))
            except ValueError:
                continue
        return out


REQUEST_LOG = RequestLog(METRICS_LOG)


class ChatMetrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.sequence = 0
        self.active = None
        self.latest = None
        self.last_error = None
        self.steps = deque(maxlen=256)

    def begin(self, source, prompt_tokens, started, timing=None):
        """`started`: perf_counter when inference work began (after the
        queue); timing["received"]: when the HTTP request arrived. Latency
        fields (…_ms) are measured from `received` unless named otherwise."""
        with self.lock:
            self.sequence += 1
            self.started = started
            self.received = (timing or {}).get("received", started)
            self.first = self.previous = self.prefill_done_at = None
            self.decoded_steps = 0
            self.steps.clear()
            self.last_error = None
            self.active = {
                "id": self.sequence, "source": source, "phase": "prefill",
                "started_at": time.time(), "prompt_tokens": prompt_tokens, "decode_tokens": 0,
            }
            for key, value in (timing or {}).items():
                if key != "received":
                    self.active[key] = value

    def note(self, **fields):
        """Extra numbers for the active request (any thread)."""
        with self.lock:
            if self.active is not None:
                self.active.update(fields)

    def visible(self, sent=False):
        """The first content the user can see (not reasoning, not a held-back
        tool call) was produced (`sent=False`) or written to the socket."""
        now = time.perf_counter()
        key = "first_sse_content_ms" if sent else "first_visible_token_ms"
        with self.lock:
            if self.active is not None and key not in self.active:
                self.active[key] = round((now - self.received) * 1000, 1)

    def stage(self, key, **fields):
        """Round 15.2: a stage of the reply was reached (ms from the request's
        arrival), e.g. the end of hidden reasoning or the start of a tool call."""
        now = time.perf_counter()
        with self.lock:
            if self.active is not None and key not in self.active:
                self.active[key] = round((now - self.received) * 1000, 1)
                if self.first is not None:
                    self.active[key.replace("_ms", "_after_first_ms")] = round((now - self.first) * 1000, 1)
                self.active.update(fields)

    def _prefill(self, fields):
        if "prefill_ms" in fields:
            self.prefill_done_at = time.perf_counter()
        for key in ("rewind", "restore_ms", "checkpoint_ms", "prefix_match_ms", "matched"):
            if key in fields:
                self.active["engine_" + key if key in ("restore_ms", "checkpoint_ms", "prefix_match_ms") else key] = \
                    _metric_value(key, fields[key])
        if "reused" in fields:
            cached = int(fields["reused"])
            self.active.update(cached_tokens=cached,
                               prefill_tokens=self.active["prompt_tokens"] - cached)
        if "done" in fields and "ms" in fields:
            done, ms = int(fields["done"]), int(fields["ms"])
            total = self.active.get("prefill_tokens")
            tps = done * 1000 / ms if ms else None
            self.active.update(prefill_done=done, prefill_tps=tps,
                               prefill_eta_s=(total - done) / tps if tps and total else None)
        if "prefill_ms" in fields:
            ms = int(fields["prefill_ms"])
            new = self.active.get("prefill_tokens")
            self.active.update(prefill_ms=ms, prefill_tps=new * 1000 / ms if new and ms else None)

    def prefill(self, fields):
        with self.lock:
            self._prefill(fields)

    def token(self, is_output):
        now = time.perf_counter()
        with self.lock:
            if self.first is None:
                self.first = now
                # ttft_ms: from the start of inference work (Round 10 meaning);
                # first_token_ms: from the arrival of the request (queue,
                # engine start, snapshot restore and prefill included).
                self.active.update(phase="decode", ttft_ms=(now - self.started) * 1000,
                                   first_token_ms=round((now - self.received) * 1000, 1))
                if self.prefill_done_at is not None:
                    self.active["first_decode_ms"] = round((now - self.prefill_done_at) * 1000, 1)
            else:
                self.decoded_steps += 1
                self.steps.append((self.decoded_steps, (now - self.previous) * 1000))
                elapsed = now - self.first
                if elapsed > 0:
                    self.active["decode_tps"] = self.decoded_steps / elapsed
            self.previous = now
            self.active["decode_tokens"] += int(is_output)

    def text(self, full):
        """What the model is doing right now and the end of what it wrote (for the monitor)."""
        tool = full.rfind("<tool_call>")
        if tool > full.rfind("</tool_call>"):
            name = re.search(r"<function=([^>\s]+)", full[tool:])
            doing = f"writing a tool call ({name.group(1)})" if name else "writing a tool call"
        elif full.rfind("<think>") > full.rfind("</think>"):
            doing = "thinking"
        else:
            doing = "writing the answer"
        with self.lock:
            if self.active is not None:
                self.active.update(doing=doing, tail=full[-600:], output_chars=len(full))

    def finish(self, stats, error):
        with self.lock:
            if stats:
                self._prefill(stats)
                decode_ms = int(stats["decode_ms"])
                steps = int(stats["generated"]) - 1
                self.active.update(decode_ms=decode_ms, reason=stats["reason"],
                                   decode_tps=steps * 1000 / decode_ms if steps > 0 and decode_ms else None)
                # Round 9 engines report their build and speculative decoding
                # statistics (spec_*, effective_tok_s) in the done line.
                for key, value in stats.items():
                    if key.startswith("spec_") or key in (
                            "engine", "effective_tok_s", "spec", "gpu_expert_pct", "ram_expert_pct",
                            "ssd_expert_pct", "ssd_read_mib", "prefetch_useful_pct", "ram_shadows",
                            "vram_reserved_mib", "p50_ms", "p95_ms"):
                        self.active[key] = value
                # Round 10 engines add more fields (spec_lookup_*, spec_dflash_*,
                # dflash_*, ctl_*, prefill_mode, prefill_new); keep every
                # numeric/enum one for the history log.
                for key, value in stats.items():
                    if key.startswith(("spec_", "dflash", "ctl_", "prefill_", "prefetch", "ssd_", "p99", "prompt_ckpt")):
                        self.active.setdefault(key, value)
                self.latest = {**self.active, "phase": "done", "finished_at": time.time(),
                               "decode_steps": list(self.steps)}
                steps = [ms for _, ms in self.steps]
                record = {k: v for k, v in self.active.items() if k not in METRICS_TEXT_FIELDS}
                record.update(finished_at=round(time.time(), 3),
                              total_ms=round((time.perf_counter() - self.started) * 1000, 1),
                              total_request_ms=round((time.perf_counter() - self.received) * 1000, 1))
                self.latest["total_request_ms"] = record["total_request_ms"]
                if steps:
                    ordered = sorted(steps)
                    record.update(step_p50_ms=round(ordered[len(ordered) // 2], 2),
                                  step_p95_ms=round(ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))], 2),
                                  step_max_ms=round(ordered[-1], 2))
                REQUEST_LOG.write(record)
            else:
                self.last_error = {"id": self.active["id"], "source": self.active["source"],
                                   "phase": self.active["phase"], "detail": error or "Response closed"}
                preempted = "interactive request is waiting" in (error or "")
                record = {k: v for k, v in self.active.items()
                          if k not in METRICS_TEXT_FIELDS and (k.endswith("_ms") or k in (
                              "priority", "reuse", "cold", "first_after_start", "cached_tokens"))}
                record.update({"id": self.active["id"], "source": self.active["source"],
                               "phase": self.active["phase"], "reason": "preempted" if preempted else "error",
                               "prompt_tokens": self.active.get("prompt_tokens"),
                               "decode_tokens": self.active.get("decode_tokens"),
                               "finished_at": round(time.time(), 3),
                               "total_request_ms": round((time.perf_counter() - self.received) * 1000, 1)})
                REQUEST_LOG.write(record)
            self.active = None

    def snapshot(self):
        with self.lock:
            active = ({**self.active, "decode_steps": list(self.steps),
                       "elapsed_ms": (time.perf_counter() - self.started) * 1000} if self.active else None)
            return {"active": active, "latest": self.latest, "last_error": self.last_error}


class Engine:
    def __init__(self):
        self.status = "loading"
        self.detail = ""
        # Latency round: what the engine is doing beyond "loading"/"ready":
        # starting, loading, restoring (a chat snapshot), warming, ready, error.
        self.phase = "starting"
        self.ready_event = threading.Event()
        self.lock = EngineLock()
        self.lock.on_preempt = self._preempt
        self.metrics = ChatMetrics()
        # In-engine checkpoints (r10.4+), mapped to text: [{"pos", "text", "ids"}].
        self.ckpts: list[dict] = []
        self.ckpt_info: dict = {}
        # last_text/last_ids are exactly the engine's sequence (False after a
        # reply cut short: the engine then holds a few more tokens).
        self.exact = True
        # Who built the engine's current sequence, and the head of the last
        # interactive chat (kept safe from background requests).
        self.origin = INTERACTIVE
        self.fg: dict | None = None
        self.gen_running = False
        self.preempted = False
        self.timings: dict = {}
        self.prepare: dict = {"mode": WARMUP_MODE}
        self.proc = None
        self.tok = None
        self.last_text = ""
        self.last_ids: list[int] = []
        # Replies exactly as sampled, by their stripped text. Clients send them back stripped;
        # rendering it raw keeps the cached prefix (the hybrid model cannot
        # rewind its DeltaNet state, so any mismatch means a full prefill).
        self.raw_replies: dict[str, str] = {}
        # OpenAI API turns: turn_key(content, tool_calls) -> exact text after "<think>",
        # so agent loops (tool calls, reasoning) keep the cached prefix too.
        self.raw_turns: dict[str, str] = {}
        self.write_lock = threading.Lock()
        self.can_cancel = False
        self.snaps: dict[str, dict] = {}  # name -> {text, ids, used, bytes}
        self.stderr_tail = deque(maxlen=6)
        self.last_line_at = time.time()
        self.saved = True  # the engine state is on disk (or not worth saving)
        self.active_at = time.time()
        self._load_store()
        threading.Thread(target=self._start, daemon=True).start()
        threading.Thread(target=self._idle_saver, daemon=True).start()

    # ------------------------------------------------------------ snapshots

    def _load_store(self):
        try:
            STATES.mkdir(parents=True, exist_ok=True)
            replies = STATES / "replies.json"
            if replies.exists():
                self.raw_replies = json.loads(replies.read_text("utf-8"))
            turns = STATES / "turns.json"
            if turns.exists():
                self.raw_turns = json.loads(turns.read_text("utf-8"))
            for meta in STATES.glob("*.json"):
                if meta.name in ("replies.json", "turns.json"):
                    continue
                state = meta.with_suffix(".state")
                if not state.exists():
                    meta.unlink(missing_ok=True)
                    continue
                info = json.loads(meta.read_text("utf-8"))
                info["bytes"] = state.stat().st_size
                self.snaps[meta.stem] = info
            for stray in list(STATES.glob("*.tmp")) + list(STATES.glob("*.state")):
                if stray.suffix == ".tmp" or stray.stem not in self.snaps:
                    stray.unlink(missing_ok=True)
            log(f"snapshots: {len(self.snaps)} on disk in {STATES}")
        except Exception as error:  # noqa: BLE001
            log("snapshot store failed:", error)

    def write(self, line):
        """One command line to the engine (any thread)."""
        if line:
            with self.write_lock:
                self.proc.stdin.write(line + "\n")
                self.proc.stdin.flush()

    def _command(self, line, on_line=None, base=None):
        """One command and its answer. `base` = (text, ids) the engine's
        checkpoints are mapped against (default: the current sequence)."""
        self.write(line)
        while True:
            reply = self.proc.stdout.readline()
            if not reply:
                self.status, self.detail = "error", "engine exited"
                raise RuntimeError("engine exited")
            reply = reply.strip()
            self.last_line_at = time.time()
            if reply.startswith("ckpts "):
                self._on_ckpts(reply, *(base or (self.last_text, self.last_ids)))
                continue
            if reply.startswith(("done", "err")):
                return reply
            if on_line is not None:
                on_line(reply)

    # ------------------------------------------------------------ checkpoints

    def _on_ckpts(self, line, text, ids):
        """`ckpts list=<pos>:<turns>,...`: the engine's in-memory checkpoints.
        Each one sits right after the <turns>-th `<|im_end|>\\n` of the
        sequence; keep those that map exactly onto `text`/`ids` (a position
        that does not match, e.g. a picture counted differently, is left out:
        the bridge then never relies on it)."""
        fields = dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)
        self.ckpt_info = {k: v for k, v in fields.items() if k != "list"}
        mapped = []
        for item in (fields.get("list") or "-").split(","):
            if ":" not in item:
                continue
            try:
                pos, turns = (int(x) for x in item.split(":", 1))
            except ValueError:
                continue
            at = self._turn_end(text, ids, turns)
            if at is None:
                continue
            chars, index = at
            if media_count(ids[:index]) != pos:
                continue
            mapped.append({"pos": pos, "text": text[:chars], "ids": list(ids[:index])})
        self.ckpts = mapped

    def _turn_end(self, text, ids, turns):
        """(chars, ids index) just after the `turns`-th `<|im_end|>\\n`, or None."""
        if turns <= 0:
            return None
        chars, seen = -1, 0
        while seen < turns:
            chars = text.find("<|im_end|>\n", chars + 1)
            if chars < 0:
                return None
            seen += 1
        index, seen = -1, 0
        for i, token in enumerate(ids):
            if token == self.im_end:
                seen += 1
                if seen == turns:
                    index = i
                    break
        if index < 0 or index + 1 >= len(ids) or [ids[index + 1]] != self.newline:
            return None
        return chars + len("<|im_end|>\n"), index + 2

    def _best_ckpt(self, text):
        return max((c for c in self.ckpts if text.startswith(c["text"])),
                   key=lambda c: c["pos"], default=None)

    def _preempt(self, waiter, holder):
        """EngineLock: a request of higher priority waits. Cancel the running
        generation of a background or maintenance holder; interactive
        requests are never cancelled for another one."""
        if not PREEMPT_BACKGROUND or holder <= waiter or holder == INTERACTIVE:
            return
        self.preempted = True
        if self.gen_running and self.can_cancel:
            log(f"{PRIORITY_NAMES[waiter]} request waiting: cancelling the {PRIORITY_NAMES[holder]} generation")
            try:
                self.write("cancel")
            except (OSError, ValueError):
                pass

    def _rewind_to(self, target):
        """Go back to the in-engine checkpoint `target` ({"pos","text","ids"}).
        Caller holds the lock. True when the engine now holds exactly it."""
        started = time.perf_counter()
        reply = self._command(f"rewind {target['pos']}")
        if not reply.startswith("done"):
            log("rewind failed:", reply)
            if "reset" in reply:
                self.last_text, self.last_ids, self.exact, self.saved = "", [], True, True
                self.ckpts = []
            return False
        self.last_text, self.last_ids = target["text"], list(target["ids"])
        self.exact = True
        log(f"rewound to the checkpoint at {target['pos']} tokens in {(time.perf_counter() - started) * 1000:.0f} ms")
        return True

    def _persist_current(self):
        """Make sure the main (interactive) chat is on disk before the engine
        leaves it. Caller holds the lock. A background branch (an agent's
        self-review) is never saved: the engine goes back to the main chat's
        checkpoint first and saves that."""
        if self.origin == INTERACTIVE:
            if self.exact:
                self._save_current()
            else:
                self.saved = True
            return
        fg = self.fg
        if not fg or fg.get("saved") or not self.can_rewind():
            self.saved = True
            return
        target = next((c for c in self.ckpts if c["text"] == fg["text"]), None)
        if target is None:
            log("main chat: no checkpoint of its last turn is left in the engine, not saving the background branch")
            fg["saved"] = True
            self.saved = True
            return
        if self._rewind_to(target):
            self.origin = INTERACTIVE
            self.saved = False
            self._save_current()

    def can_rewind(self):
        return getattr(self, "engine_info", {}).get("ckpt") == "1"

    def _save_current(self, pin=False):
        """Writes the engine state of the current conversation to disk. Caller holds the lock."""
        if self.saved or not self.exact or not self.last_text or len(self.last_ids) < SNAP_MIN_TOKENS:
            return
        self.saved = True
        name = hashlib.sha1(self.last_text.encode("utf-8")).hexdigest()[:20]
        path = STATES / f"{name}.state"
        started = time.perf_counter()
        reply = self._command(f"save {path}")
        if not reply.startswith("done"):
            log("snapshot save failed:", reply)
            return
        self.timings["last_save_ms"] = round((time.perf_counter() - started) * 1000, 1)
        if self.fg and self.fg["text"] == self.last_text:
            self.fg["saved"] = True
        fields = dict(p.split("=", 1) for p in reply.split()[2:] if "=" in p)
        info = {"text": self.last_text, "ids": self.last_ids, "used": time.time(),
                "origin": PRIORITY_NAMES.get(self.origin, "interactive")}
        points = self._snapshot_points(fields.get("points", "-"))
        if points:
            info["points"] = points
        if pin:
            info["pin"] = True
        (STATES / f"{name}.json").write_text(json.dumps(info, ensure_ascii=False), "utf-8")
        (STATES / "replies.json").write_text(json.dumps(self.raw_replies, ensure_ascii=False), "utf-8")
        (STATES / "turns.json").write_text(json.dumps(self.raw_turns, ensure_ascii=False), "utf-8")
        info["bytes"] = int(fields.get("bytes", 0))
        # An older snapshot of the same chat is a prefix of this one: drop it.
        for old, other in list(self.snaps.items()):
            if old != name and not other.get("pin") and self.last_text.startswith(other["text"]):
                self._drop(old)
        self.snaps[name] = info
        pinned = sorted((n for n, s in self.snaps.items() if s.get("pin")),
                        key=lambda n: self.snaps[n]["used"])
        for old in pinned[:max(0, len(pinned) - SNAP_MAX_PINNED)]:
            self._drop(old)
        while len(self.snaps) > SNAP_MAX_FILES or \
                sum(s["bytes"] for s in self.snaps.values()) > SNAP_MAX_BYTES:
            self._drop(min(self.snaps, key=lambda n: (bool(self.snaps[n].get("pin")),
                                                      self.snaps[n]["used"])))
        log(f"snapshot saved: {fields.get('tokens')} tokens, "
            f"{info['bytes'] / 2**20:.0f} MiB in {fields.get('ms')} ms")

    def _drop(self, name):
        self.snaps.pop(name, None)
        for suffix in (".state", ".json"):
            (STATES / f"{name}{suffix}").unlink(missing_ok=True)

    def _snapshot_points(self, listed):
        """Round 11: the engine stored these in-memory checkpoints (engine
        positions) in the snapshot file. Keep the ones the bridge can map to
        an exact prefix of the saved text: {"pos", "chars", "n"}."""
        out = []
        for item in (listed or "-").split(","):
            try:
                pos = int(item)
            except ValueError:
                continue
            ck = next((c for c in self.ckpts if c["pos"] == pos), None)
            if ck is None or not self.last_text.startswith(ck["text"]) \
                    or list(self.last_ids[:len(ck["ids"])]) != list(ck["ids"]):
                continue
            out.append({"pos": pos, "chars": len(ck["text"]), "n": len(ck["ids"])})
        return out

    def can_load_points(self):
        return getattr(self, "engine_info", {}).get("snap_points", "0") not in ("0", "")

    def _snapshot_candidates(self, text):
        """Round 11: every saved point this request continues exactly:
        (tokens, name, engine pos or None for the whole snapshot, chars, n).
        Only exact prefixes (text and token ids come from the same render)."""
        out = []
        points_ok = self.can_load_points()
        for name, snap in self.snaps.items():
            if text.startswith(snap["text"]):
                out.append((media_count(snap["ids"]), name, None, len(snap["text"]), len(snap["ids"])))
                continue
            if not points_ok:
                continue
            for p in snap.get("points") or []:
                chars, n = int(p.get("chars", 0)), int(p.get("n", 0))
                if chars <= 0 or n <= 0 or chars > len(snap["text"]):
                    continue
                if text.startswith(snap["text"][:chars]):
                    out.append((int(p["pos"]), name, int(p["pos"]), chars, n))
        return out

    def _guarded(self, step, what):
        try:
            step()
        except RuntimeError:
            raise
        except Exception as error:  # noqa: BLE001
            log(f"{what} failed:", error)

    def _plan(self, text, timing):
        """Where this request starts. Caller holds the lock. Returns the
        (text, ids) prefix the engine holds or can go back to:
        * extend: the request continues the engine's sequence;
        * checkpoint (r10.4): it shares an in-engine checkpoint (an agent's
          background fork, a retry, an edited last message, a new chat with
          the same system prompt): the engine rewinds there by itself;
        * snapshot: the longest saved chat it continues is loaded from disk;
        * none: nothing usable, the whole prompt is read."""
        if self.exact and self.last_text and text.startswith(self.last_text):
            timing["reuse"] = "extend"
            return self.last_text, self.last_ids
        if self.exact:
            self._log_prefix_miss(text)
        started = time.perf_counter()
        ck = self._best_ckpt(text)
        cands = self._snapshot_candidates(text)
        pick = max(cands, key=lambda c: (c[0], c[2] is None), default=None)
        best = pick[1] if pick else None
        snap_tokens = pick[0] if pick else 0
        timing["snapshot_search_ms"] = round((time.perf_counter() - started) * 1000, 2)
        timing["snapshot_candidates"] = len(cands)
        if ck is not None and ck["pos"] + CKPT_MARGIN >= snap_tokens:
            # Leaving a long interactive chat for another one: keep it on disk.
            if (self.origin == INTERACTIVE and self.exact and not self.saved
                    and len(self.last_ids) - len(ck["ids"]) >= SAVE_ABANDONED_MIN
                    and len(self.last_ids) >= SNAP_MIN_TOKENS):
                saving = time.perf_counter()
                self._guarded(self._save_current, "snapshot save")
                timing["snapshot_save_ms"] = round((time.perf_counter() - saving) * 1000, 1)
            timing["reuse"] = "checkpoint"
            log(f"reusing the in-engine checkpoint at {ck['pos']} tokens"
                + (f" (a saved chat has {snap_tokens})" if best else ""))
            return ck["text"], ck["ids"]
        saving = time.perf_counter()
        self._guarded(self._persist_current, "snapshot save")
        if time.perf_counter() - saving > 0.05:
            timing["snapshot_save_ms"] = round((time.perf_counter() - saving) * 1000, 1)
        self._explain_snapshot_miss(text, best, pick)
        if best is None:
            timing["reuse"] = "none"
            return "", []
        snap = self.snaps[best]
        point, chars, n = pick[2], pick[3], pick[4]
        loading = time.perf_counter()
        self.ckpts = []  # replaced by the points the engine lists after the load
        command = f"load {STATES / (best + '.state')}" + (f" {point}" if point is not None else "")
        reply = self._command(command, base=(snap["text"], snap["ids"]))
        if not reply.startswith("done"):
            log("snapshot load failed:", reply)
            if point is None or "point" not in reply:
                self._drop(best)
            else:
                # The whole file is fine; only this point could not be used.
                snap["points"] = [p for p in snap.get("points") or [] if int(p.get("pos", -1)) != point]
            self.last_text, self.last_ids, self.exact, self.saved = "", [], True, True
            self.ckpts = []
            timing["reuse"] = "none"
            return "", []
        timing["snapshot_restore_ms"] = round((time.perf_counter() - loading) * 1000, 1)
        timing["reuse"] = "snapshot" if point is None else "snapshot_point"
        snap["used"] = time.time()
        try:
            (STATES / f"{best}.json").write_text(json.dumps(
                {k: snap[k] for k in ("text", "ids", "used", "pin", "origin") if k in snap},
                ensure_ascii=False), "utf-8")
        except OSError:
            pass
        self.last_text, self.last_ids = snap["text"][:chars], list(snap["ids"][:n])
        # A point load leaves the sequence shorter than the file: that state is
        # not on disk as such (the file still holds it as a point).
        self.exact, self.saved = True, True
        self.ckpts = [c for c in self.ckpts if self.last_text.startswith(c["text"])]
        self.origin = INTERACTIVE if snap.get("origin", "interactive") == "interactive" else BACKGROUND
        log(f"snapshot loaded: {reply}" + (f" (point {point} of {len(snap['ids'])} saved tokens)"
                                           if point is not None else ""))
        return self.last_text, self.last_ids

    def _explain_snapshot_miss(self, text, best, pick=None):
        """Round 10.3: when a longer saved chat shares most of this request
        but is not a prefix of it (so it cannot be loaded whole: the engine
        state cannot be cut back), log where and in which turn they part.
        Only exact prefixes (or, Round 11, exact stored points) are loaded."""
        used = pick[3] if pick else (len(self.snaps[best]["text"]) if best else 0)
        closest, at = None, used
        for name, snap in self.snaps.items():
            other = snap["text"]
            if len(other) <= used or text.startswith(other):
                continue
            limit = min(len(text), len(other))
            common = next((i for i in range(limit) if text[i] != other[i]), limit)
            if common > at:
                closest, at = name, common
        if closest is None:
            return
        other = self.snaps[closest]["text"]
        lo = max(0, at - 60)
        log(f"snapshot not usable: {len(self.snaps[closest]['ids'])} tokens saved, the request parts from it "
            f"at char {at} of {len(other)} ({turn_at(other, at)}); loaded {used} chars instead. "
            f"saved {other[lo:at + 60]!r} new {text[lo:at + 60]!r}")

    def _checkpoint_system(self, text, base_text, base_ids):
        """A new chat whose system turn (agent prompt + tools) is not cached:
        prefill just that turn and save it, so the next new chat with the same
        system prompt loads it from disk instead of reading it again (the
        engine also keeps an in-memory checkpoint there). Returns the new
        (text, ids) base."""
        end = text.find("<|im_end|>\n")
        if end < 0:
            return base_text, base_ids
        prefix = text[:end + len("<|im_end|>\n")]
        if len(text) <= len(prefix) + 1 or len(base_text) >= len(prefix):
            return base_text, base_ids
        ids = self._tokens(prefix)
        if len(ids) < SNAP_MIN_TOKENS:
            return base_text, base_ids
        started = time.perf_counter()
        # Show the system-prompt prefill on the monitor like a chat request.
        self.metrics.begin("system prompt", len(ids), started)

        def progress(line):
            if line.startswith(("prefill_start ", "prefill_end ", "prefill_progress ")):
                self.metrics.prefill(dict(field.split("=", 1) for field in line.split()[1:]))
            elif line.startswith("tok "):
                self.metrics.token(False)

        stats = None
        self.gen_running = True
        try:
            reply = self._command(f"gen 1 0 {' '.join(map(str, ids))}", progress, base=(prefix, ids))
            if reply.startswith("done"):
                stats = dict(p.split("=", 1) for p in reply.split()[2:] if "=" in p)
                stats["reason"] = reply.split()[1]
        finally:
            self.gen_running = False
            self.metrics.finish(stats, None if stats else "system prompt checkpoint failed")
        if not reply.startswith("done") or reply.split()[1] == "cancel":
            log("system checkpoint failed:", reply)
            self.last_text, self.last_ids, self.exact, self.saved = "", [], True, True
            return "", []
        self.last_text, self.last_ids, self.saved, self.exact = prefix, ids, False, True
        log(f"system checkpoint: {len(ids)} tokens in {time.perf_counter() - started:.1f} s")
        self._guarded(lambda: self._save_current(pin=True), "system checkpoint save")
        return prefix, ids

    # ------------------------------------------------------------ prepare

    def _set_phase(self, phase):
        if phase != self.phase:
            self.phase = phase
            log(f"phase: {phase}")

    def _prepare(self):
        """Latency round: replaces the blocking 3000-token warm-up. Runs at
        maintenance priority, so a request that arrives meanwhile goes first
        (a running warm-up generation is cancelled at its next prompt chunk
        or token; a snapshot load in progress is finished first).
          auto:   restore the most recent interactive chat (<= NOVA_PREPARE_MAX_AGE_H),
                  then a tiny decode probe (first-call CUDA setup) that is rewound;
                  the engine reads its hot experts into RAM by itself. Without a
                  hot-expert list, the legacy warm-up instead.
          legacy: the old NOVA_CHAT_WARMUP prefill (interruptible between chunks).
          off:    nothing."""
        mode = WARMUP_MODE
        hot = Path(os.environ.get("NOVA_HOT_EXPERTS", STATES / "hot-experts.bin"))
        if mode == "auto" and not hot.exists() and WARMUP_TOKENS > 0:
            mode = "legacy"
        self.prepare = {"mode": mode, "started_at": time.time()}
        began = time.perf_counter()
        try:
            if mode == "legacy":
                # The old behaviour (warm the experts, keep no chat), but at
                # maintenance priority: interruptible between prompt chunks.
                self._prepare_legacy()
            elif mode != "off":
                self._prepare_restore()
                self._prepare_probe()
        except Exception as error:  # noqa: BLE001
            log("prepare failed:", error)
            self.prepare["error"] = str(error)[:200]
        self.prepare["total_ms"] = round((time.perf_counter() - began) * 1000, 1)
        self.timings["prepare_ms"] = self.prepare["total_ms"]
        if self.status == "ready":
            self._set_phase("ready")
            self.timings["inference_ready_at"] = time.time()
            if RESTORE_STARTED:
                self.timings["background_restore_ms"] = round((time.time() - RESTORE_STARTED) * 1000, 1)
            log(f"prepare ({mode}) done in {self.prepare['total_ms'] / 1000:.1f} s: "
                + ", ".join(f"{k}={v}" for k, v in self.prepare.items() if k not in ("started_at", "mode")))

    def _maintenance(self):
        """Acquire the engine for a maintenance step only when no request
        waits or runs; False = skip it (the request is more important)."""
        if self.lock.waiting(upto=BACKGROUND) or self.lock.locked():
            return False
        return self.lock.acquire(blocking=False, priority=MAINTENANCE)

    def _prepare_restore(self):
        if self.last_text or not self.can_load_snapshots():
            return
        now = time.time()
        recent = [n for n, s in self.snaps.items()
                  if s.get("origin", "interactive") == "interactive" and not s.get("pin")
                  and now - s.get("used", 0) <= PREPARE_MAX_AGE_S]
        if not recent:
            self.prepare["restore"] = "none"
            return
        name = max(recent, key=lambda n: self.snaps[n]["used"])
        if not self._maintenance():
            self.prepare["restore"] = "skipped (request first)"
            return
        try:
            if self.last_text:
                return  # a request got there first
            self._set_phase("restoring")
            started = time.perf_counter()
            reply = self._command(f"load {STATES / (name + '.state')}")
            self.ckpts = []
            if not reply.startswith("done"):
                log("snapshot load failed:", reply)
                self._drop(name)
                self.last_text, self.last_ids, self.exact, self.saved = "", [], True, True
                self.prepare["restore"] = "failed"
                return
            snap = self.snaps[name]
            self.last_text, self.last_ids = snap["text"], list(snap["ids"])
            self.exact, self.saved, self.origin = True, True, INTERACTIVE
            self.fg = {"text": self.last_text, "ids": self.last_ids, "saved": True}
            ms = round((time.perf_counter() - started) * 1000, 1)
            self.prepare.update(restore="ok", restore_tokens=len(snap["ids"]), restore_ms=ms)
            self.timings["snapshot_restore_ms"] = ms
            log(f"prepare: restored the most recent chat ({len(snap['ids'])} tokens) in {ms / 1000:.1f} s")
        finally:
            self.lock.release()

    def can_load_snapshots(self):
        return bool(self.snaps)

    def _probe_gen(self, ids, base):
        """gen 1 0 <ids>; returns the done line (cancel when preempted)."""
        self.gen_running = True
        try:
            if self.preempted:
                return "done cancel"
            return self._command(f"gen 1 0 {' '.join(map(str, ids))}", base=base)
        finally:
            self.gen_running = False

    def _prepare_probe(self):
        """A few tokens through the engine, so the first real request does not
        pay for first-call setup (CUDA kernels, buffers). Rewound afterwards
        when a chat is loaded, so nothing of it stays in the sequence."""
        if not self._maintenance():
            self.prepare["probe"] = "skipped (request first)"
            return
        try:
            self.preempted = False
            self._set_phase("warming")
            started = time.perf_counter()
            tail = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think></think>"
            restored = bool(self.last_text) and self.exact
            if restored and not self.last_text.endswith("<|im_end|>\n"):
                restored = False
            if restored and self.can_rewind():
                # The engine keeps a checkpoint at the end of the chat when the
                # probe starts there; go back to it afterwards.
                head = {"pos": media_count(self.last_ids), "text": self.last_text, "ids": list(self.last_ids)}
                ids = self.last_ids + self._tokens(tail)
                reply = self._probe_gen(ids, (self.last_text + tail, ids))
                if any(c["pos"] == head["pos"] for c in self.ckpts):
                    if not self._rewind_to(head):
                        self.prepare["probe_rewind"] = "failed"
                else:
                    log("prepare: no checkpoint at the chat's end (short chat?), the probe resets it")
                    self.last_text, self.last_ids, self.exact, self.saved = "", [], True, True
            elif not self.last_text:
                text = f"<|im_start|>system\n{DEFAULT_SYSTEM}<|im_end|>\n" + tail
                ids = self._tokens(text)
                reply = self._probe_gen(ids, (text, ids))
                # The engine holds the probe now; the next request starts over.
                self.last_text, self.last_ids, self.exact, self.saved = text, ids, False, True
                self.origin = MAINTENANCE
            else:
                self.prepare["probe"] = "skipped (no checkpoints in this engine)"
                return
            self.prepare.update(probe=reply.split()[1] if reply.startswith("done") else "failed",
                                probe_ms=round((time.perf_counter() - started) * 1000, 1))
            self.timings["warmup_ms"] = self.prepare["probe_ms"]
        finally:
            self.lock.release()

    def _prepare_legacy(self):
        """The Round 8 warm-up: read WARMUP_TOKENS of the most recent chat so
        the experts are in RAM. Fed in pieces of one prompt tile so a request
        can interrupt it between pieces."""
        if WARMUP_TOKENS <= 0:
            return
        recent = sorted(self.snaps.values(), key=lambda s: s["used"], reverse=True)
        ids = [i for i in (recent[0]["ids"] if recent else []) if not isinstance(i, str)][:WARMUP_TOKENS]
        if len(ids) < 64:
            return
        if self.last_text:
            # A chat is loaded: warming would replace it. Its hot experts are
            # read by the engine anyway.
            self.prepare["legacy"] = "skipped (chat restored)"
            return
        if not self._maintenance():
            self.prepare["legacy"] = "skipped (request first)"
            return
        try:
            self.preempted = False
            self._set_phase("warming")
            started = time.perf_counter()
            reply = self._probe_gen(ids, ("", []))
            self.last_text, self.last_ids, self.exact, self.saved = "", [], True, True
            ms = round((time.perf_counter() - started) * 1000, 1)
            self.prepare.update(legacy=reply.split()[1] if reply.startswith("done") else "failed",
                                legacy_tokens=len(ids), legacy_ms=ms)
            self.timings["warmup_ms"] = ms
            log(f"warm-up: {len(ids)} tokens in {ms / 1000:.1f} s ({reply[:40]})")
        finally:
            self.lock.release()

    def request_prepare(self):
        """POST /nova/prepare (e.g. the media controller after it restored
        the text model): run the prepare step again in the background."""
        if self.status != "ready":
            return False
        if self.phase in ("restoring", "warming"):
            return True
        if self.prepare.get("started_at", 0) >= self.timings.get("engine_ready_at", 0) and "total_ms" in self.prepare:
            return True  # already done since this engine started
        threading.Thread(target=self._prepare, daemon=True).start()
        return True

    def _idle_saver(self):
        while True:
            time.sleep(2)
            if self.saved or self.status != "ready":
                continue
            idle = time.time() - self.active_at
            # A background branch on the engine: go back to the main chat and
            # save it soon; the main chat itself after SNAP_IDLE_S.
            wait = FG_RETURN_DELAY_S if self.origin != INTERACTIVE else SNAP_IDLE_S
            if idle < wait:
                continue
            if not self._maintenance():
                continue
            try:
                self._persist_current()
            except Exception as error:  # noqa: BLE001
                log("idle snapshot failed:", error)
            finally:
                self.lock.release()

    def _start(self):
        try:
            self.tok = build_tokenizer()
            self.im_end = self.tok.token_to_id("<|im_end|>")
            self.end_of_text = self.tok.token_to_id("<|endoftext|>")
            self.newline = self.tok.encode("\n", add_special_tokens=False).ids
            # Round 15.2: stage telemetry (reasoning end, start of a tool call).
            self.think_end = self.tok.token_to_id("</think>")
            self.tool_start = self.tok.token_to_id("<tool_call>")
            env = dict(os.environ)
            env.setdefault("NOVA_CUDA_BUDGET_MIB", "6400")
            # VRAM overflow for experts RAM evicts (used 4+ times); prompt scratch
            # VRAM is freed while answering so they fit. Realistic test: 13.6 -> 14.8 tok/s.
            env.setdefault("NOVA_VRAM_VICTIM", "4")
            env.setdefault("NOVA_RELEASE_PREFILL_VRAM", "1")
            # Most used experts, saved every 256 decode tokens and read back at start.
            env.setdefault("NOVA_HOT_EXPERTS", str(STATES / "hot-experts.bin"))
            env.setdefault("NOVA_LIFECYCLE_LOG", str(LIFE_LOG))
            for key in ("NOVA_PARALLEL_ATTENTION", "NOVA_PARALLEL_OUTPUT",
                        "NOVA_GROUPED_PREFILL", "NOVA_BATCHED_PREFILL"):
                env.setdefault(key, "1")
            cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.1\bin"
            env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
            log("starting engine", ENGINE)
            self.status, self.phase = "loading", "loading"
            self.ready_event.clear()
            self.ckpts, self.exact, self.fg = [], True, None
            started = time.time()
            self.timings = {"engine_spawn_at": started}
            self.proc = subprocess.Popen(
                [str(ENGINE), str(MODEL), str(CONTEXT), "512"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                env=env, cwd=str(ROOT), text=True, encoding="utf-8", bufsize=1,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            life(f"engine pid {self.proc.pid} started: {ENGINE}")
            threading.Thread(target=self._stderr, args=(self.proc,), daemon=True).start()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    code = self.proc.wait()
                    raise RuntimeError(f"engine exited while loading, code {code} (0x{code & 0xFFFFFFFF:08X}): "
                                       f"{exit_reason(code)}")
                line = line.strip()
                log("engine:", line)
                if line.startswith("load_phases "):
                    # r10.4: model_open_ms= forward_init_ms= dflash_ms= total_ms=
                    for key, value in (p.split("=", 1) for p in line.split()[1:] if "=" in p):
                        self.timings[key] = _metric_value(key, value)
                if line.startswith("ready"):
                    # Round 9: `ready ... engine=r9 spec=on spec_mode=lookup spec_len=4`
                    self.engine_info = dict(p.split("=", 1) for p in line.split()[1:] if "=" in p)
                    self._guarded(lambda: record_engine_profile(self.engine_info, env), "engine profile")
                    # Older engines would answer an unknown command with an extra line.
                    self.can_cancel = self.engine_info.get("cancel") == "1"
                    break
            self.timings["engine_load_ms"] = round((time.time() - started) * 1000, 1)
            self.timings["engine_ready_at"] = time.time()
            if RESTORE_STARTED:
                self.timings["model_swap_ms"] = round((time.time() - RESTORE_STARTED) * 1000, 1)
            self.last_text, self.last_ids, self.saved = "", [], True
            self.origin = INTERACTIVE
            self.status = "ready"
            self.detail = f"loaded in {time.time() - started:.0f} s"
            log("engine ready,", self.detail)
            self.first_request = True
            # Requests may run from here on; prepare (snapshot restore,
            # probe) only fills the time until the first one.
            self.ready_event.set()
            threading.Thread(target=self._watch, args=(self.proc,), daemon=True).start()
            self._prepare()
        except Exception as error:  # noqa: BLE001
            self.status = "error"
            self.phase = "error"
            self.detail = str(error)
            life(f"engine failed: {error}")

    def _watch(self, proc):
        """If the engine dies, log why and start it again, so clients
        (opencode, Capri) get answers again without a manual restart."""
        code = proc.wait()
        if self.proc is not proc:
            return
        if STOPPING.is_set():
            return
        life(f"engine pid {proc.pid} exited UNEXPECTEDLY with code {code} (0x{code & 0xFFFFFFFF:08X}): "
             f"{exit_reason(code)}; last engine lines: {' | '.join(self.stderr_tail) or 'none'}")
        if OFF_FILE.exists():
            self.status, self.detail = "error", "engine ended and chat\\NOVA_OFF exists: not restarting"
            life("not restarting: NOVA_OFF exists")
            return
        now = time.time()
        self.restarts = [t for t in getattr(self, "restarts", []) if now - t < 600] + [now]
        if len(self.restarts) > 5:
            self.status, self.detail = "error", f"engine keeps exiting (code {code})"
            life("not restarting: 6 exits in 10 minutes")
            return
        self.ready_event.clear()
        self.status, self.detail, self.phase = "loading", f"restarting after exit code {code}", "loading"
        with self.lock:
            self.last_text, self.last_ids, self.saved = "", [], True
            self.ckpts, self.exact, self.fg = [], True, None
        # 3 s, then longer after each further exit. Only this thread starts an
        # engine, and only after the old one ended, so there is never a second.
        if STOPPING.wait(min(60, 3 * 2 ** (len(self.restarts) - 1))) or OFF_FILE.exists():
            return
        life(f"restarting the engine (exit {len(self.restarts)} in 10 minutes)")
        self._start()

    def _stderr(self, proc):
        for line in proc.stderr:
            line = line.rstrip()
            if not line.startswith("stall "):
                self.stderr_tail.append(line[:300])
            log("engine stderr:", line)

    # Text turns follow the GGUF chat template, including its compact think tags.
    def render(self, messages, thinking, tools=None):
        text = ""
        messages = [{**m, "role": "system"} if m.get("role") == "developer" else m for m in messages]
        if not messages or messages[0].get("role") != "system":
            messages = [{"role": "system", "content": DEFAULT_SYSTEM}] + list(messages)
        stats = {"assistant_turns": 0, "assistant_raw_hits": 0, "client_reasoning_turns": 0}
        self.render_stats = stats
        for i, m in enumerate(messages):
            role, content = m.get("role", "user"), m.get("content") or ""
            if isinstance(content, list):
                content = content_text(content)
            if i == 0 and tools:
                content = (content + "\n\n" if content else "") + render_tools(tools)
            if role == "assistant":
                stats["assistant_turns"] += 1
                if m.get("reasoning_content") or m.get("reasoning"):
                    stats["client_reasoning_turns"] += 1
                calls = m.get("tool_calls") or []
                tail = self.raw_turns.get(turn_key(content, calls))
                if tail is None:
                    tail = self.raw_turns.get(loose_turn_key(content, calls))
                    if tail is not None:
                        log("assistant turn matched by its whitespace-insensitive key")
                if tail is None:
                    self._explain_turn_miss(content, calls, m)
                if tail is not None:
                    stats["assistant_raw_hits"] += 1
                    text += f"<|im_start|>assistant\n<think>{tail}<|im_end|>\n"
                    continue
                body = content.strip()
                body = self.raw_replies.get(body, body) + render_tool_calls(calls)
                text += f"<|im_start|>assistant\n<think></think>{body}<|im_end|>\n"
            elif role == "tool":
                text += f"<|im_start|>tool\n{content}\n<|im_end|>\n"
            else:
                text += f"<|im_start|>{role}\n{content}<|im_end|>\n"
        text += "<|im_start|>assistant\n"
        text += "<think>" if thinking else "<think></think>"
        return text

    def _explain_turn_miss(self, content, calls, message):
        """Round 11: an assistant turn the client sent back that does not map
        to a sampled reply. When the same visible text was sampled here (so it
        is our reply, changed on the way), log once what differs: the tool
        calls (names, argument keys or values) or the text. The turn is then
        rendered as the client sent it (never altered to hit the cache)."""
        content_key = "\x1e" + " ".join((content or "").split())
        seen = getattr(self, "_miss_logged", None)
        if seen is None:
            seen = self._miss_logged = set()
        sig = hashlib.sha1((content_key + json.dumps([call_args(c) for c in calls], ensure_ascii=False,
                                                     sort_keys=True, default=str)).encode()).hexdigest()
        if sig in seen or len(content_key) < 8:
            return
        for key in reversed(list(self.raw_turns)):
            if not (key == content_key or key.startswith(content_key + "\x1f")):
                continue
            seen.add(sig)
            ours = key[len(content_key) + 1:] if "\x1f" in key[len(content_key):] else ""
            try:
                ours_calls = json.loads(ours) if ours else []
            except ValueError:
                ours_calls = []
            theirs = [list(call_args(c)) for c in calls]
            sent = [(n, sorted(a)) for n, a in ours_calls]
            got = [(n, sorted(a)) for n, a in theirs]
            if sent != got:
                why = f"tool calls differ: sampled {sent} client {got}"
            else:
                diff = [f"{n}.{k}" for (n, a), (_, b) in zip(ours_calls, theirs) for k in a if _squash(a.get(k)) != _squash(b.get(k))]
                why = f"tool-call argument values differ ({', '.join(diff[:6]) or 'formatting'})"
            extra = [k for k in message if k not in ("role", "content", "tool_calls")]
            log(f"assistant turn not matched: {why}; client fields {extra}. The prefix after it is re-read.")
            return

    def encode(self, text):
        # Reuse the exact token ids of the previous turn (incl. the sampled
        # reply) so the engine only prefills what is new.
        if self.last_text and text.startswith(self.last_text):
            rest = text[len(self.last_text):]
            return self.last_ids + self._tokens(rest)
        self._log_prefix_miss(text)
        return self._tokens(text)

    def _log_prefix_miss(self, text):
        if self.last_text and not text.startswith(self.last_text):
            at = next((i for i, (a, b) in enumerate(zip(text, self.last_text)) if a != b),
                      min(len(text), len(self.last_text)))
            lo = max(0, at - 40)
            log(f"prefix miss at {at} of {len(self.last_text)} ({turn_at(self.last_text, at)}): "
                f"cached {self.last_text[lo:at + 40]!r} new {text[lo:at + 40]!r}")

    def _tokens(self, text):
        """Token ids; a picture marker becomes the item "m<key>" the engine expands."""
        if MARK_A not in text:
            return self.tok.encode(text, add_special_tokens=False).ids
        ids = []
        for i, piece in enumerate(re.split(f"{MARK_A}([0-9a-f]+){MARK_B}", text)):
            if i % 2:
                ids.append("m" + piece)
            elif piece:
                ids += self.tok.encode(piece, add_special_tokens=False).ids
        return ids

    def _send_media(self, ids):
        for key in dict.fromkeys(i[1:] for i in ids if isinstance(i, str)):
            m = MEDIA.get(key)
            if m is None:
                continue  # engine may still hold it from an earlier turn
            started = time.perf_counter()
            reply = self._command(f"media {key} {m['frames']} {m['w']} {m['h']} {m['path']}")
            if not reply.startswith("done"):
                raise RuntimeError(f"picture failed: {reply}")
            log(f"media {key}: {m['w']}x{m['h']}x{m['frames']}, {reply.split()[-2]} in "
                f"{time.perf_counter() - started:.1f} s")

    def remember_turn(self, key, tail, loose=None):
        while len(self.raw_turns) > 4000:
            self.raw_turns.pop(next(iter(self.raw_turns)))
        self.raw_turns[key] = tail
        if loose:
            self.raw_turns[loose] = tail

    def _wait_ready(self, alive, timing):
        """A request that arrives while the engine loads (or restarts) waits
        for it instead of failing (NOVA_WAIT_READY_S)."""
        if self.ready_event.is_set() and self.status == "ready":
            return
        began = time.perf_counter()
        deadline = began + WAIT_READY_S
        timing["cold"] = True
        while not self.ready_event.wait(0.25):
            if self.status == "error":
                raise RuntimeError(f"engine is {self.status}: {self.detail}")
            if not alive():
                raise ClientGone("client disconnected while the engine was loading")
            if time.perf_counter() > deadline:
                raise RuntimeError(f"engine is still {self.status} after {WAIT_READY_S:.0f} s: {self.detail}")
        timing["wait_ready_ms"] = round((time.perf_counter() - began) * 1000, 1)

    def _startup_timing(self, timing):
        """Engine start numbers for the first request after a (re)start, or
        for any request that waited for the engine."""
        if not (getattr(self, "first_request", False) or timing.get("cold")):
            return
        self.first_request = False
        t = self.timings
        timing["first_after_start"] = True
        for src, dst in (("engine_load_ms", "worker_startup_ms"), ("model_open_ms", "model_load_ms"),
                         ("forward_init_ms", "cuda_initialization_ms"), ("warmup_ms", "warmup_ms"),
                         ("model_swap_ms", "model_swap_ms"), ("background_restore_ms", "background_restore_ms"),
                         ("prepare_ms", "prepare_ms")):
            if t.get(src) is not None:
                timing[dst] = t[src]
        if t.get("snapshot_restore_ms") is not None and "snapshot_restore_ms" not in timing:
            timing["prepare_snapshot_restore_ms"] = t["snapshot_restore_ms"]

    def chat(self, messages, max_tokens=512, temperature=0.7, thinking=False, source="api",
             tools=None, raw=False, alive=lambda: True, priority=INTERACTIVE, timing=None):
        """Yields text pieces; the last item is a dict with stats. `alive()`
        false = the client is gone: the engine is told to stop. `priority`:
        INTERACTIVE or BACKGROUND (waits behind interactive requests and is
        cancelled by one: raises Preempted). `timing["received"]`: perf_counter
        when the HTTP request arrived (latency fields are measured from it)."""
        timing = dict(timing or {})
        timing.setdefault("received", time.perf_counter())
        timing["priority"] = PRIORITY_NAMES.get(priority, "interactive")
        self._wait_ready(alive, timing)
        queued = time.perf_counter()
        busy = self.lock.locked()
        self.lock.acquire(priority=priority, alive=alive)
        try:
            timing["request_queue_wait_ms"] = round((time.perf_counter() - queued) * 1000, 1)
            if busy:
                timing["queued_behind"] = 1
            if self.status != "ready":
                raise RuntimeError(f"engine is {self.status}: {self.detail}")
            if not alive():
                raise ClientGone("client disconnected while waiting for its turn")
            self.preempted = False
            self._startup_timing(timing)
            started = time.perf_counter()
            text = self.render(messages, thinking, tools)
            timing["prompt_render_ms"] = round((time.perf_counter() - started) * 1000, 2)
            timing.update(getattr(self, "render_stats", {}) or {})
            self._fingerprint(messages, tools)
            matching = time.perf_counter()
            base_text, base_ids = self._plan(text, timing)
            if timing.get("reuse") != "extend":
                base_text, base_ids = self._checkpoint_system(text, base_text, base_ids)
            timing["prefix_match_ms"] = round((time.perf_counter() - matching) * 1000, 1)
            if self.preempted and priority != INTERACTIVE:
                raise Preempted("an interactive request is waiting")
            tokenizing = time.perf_counter()
            ids = list(base_ids) + self._tokens(text[len(base_text):])
            timing["tokenization_ms"] = round((time.perf_counter() - tokenizing) * 1000, 2)
            timing["tokens_new_bridge"] = len(ids) - len(base_ids)
            count = media_count(ids)
            if count >= CONTEXT - 16:
                raise RuntimeError(f"сообщение не помещается в контекст: {count} токенов, "
                                   f"а контекст {CONTEXT}. Разбей его на части или приложи файлом.")
            max_tokens = max(1, min(int(max_tokens), CONTEXT - count - 1))
            temp = max(0, int(float(temperature) * 1000))
            self.metrics.begin(source, count, started, timing)
            stats = error = None
            try:
                stats = yield from self._generate(text, ids, max_tokens, temp, raw, alive, priority)
            except Exception as exc:
                error = str(exc)
                log("inference failed:", error)
                raise
            finally:
                self.metrics.finish(stats, error)
                self.active_at = time.time()
        finally:
            self.lock.release()
        yield stats

    def _fingerprint(self, messages, tools):
        """Log when the system prompt or the tool list of the client changes
        (each change costs a full prefill of the system turn)."""
        try:
            fp = prompt_fingerprint(messages, tools)
        except Exception:  # noqa: BLE001
            return
        last = getattr(self, "last_fp", None)
        if last and fp != last:
            changed = [k for k in fp if fp.get(k) != last.get(k)]
            log(f"prompt fingerprint changed ({', '.join(changed)}): {fp}")
        elif last is None:
            log(f"prompt fingerprint: {fp}")
        self.last_fp = fp

    def _generate(self, text, ids, max_tokens, temp, raw=False, alive=lambda: True, priority=INTERACTIVE):
        # raw: keep <think>/<tool_call> tags (special tokens) in the text for the OpenAI API.
        self._send_media(ids)
        self.gen_running = True
        self.write(f"gen {max_tokens} {temp} {' '.join(map(str, ids))}")
        if self.preempted and priority != INTERACTIVE and self.can_cancel:
            self.write("cancel")  # preempted between the plan and the gen line
        finished = threading.Event()
        threading.Thread(target=self._guard, args=(finished, alive), daemon=True).start()
        try:
            return (yield from self._read_answer(text, ids, raw, priority))
        finally:
            self.gen_running = False
            finished.set()

    def _guard(self, finished, alive):
        """While one request runs: cancel it when its client is gone, and say
        so in the log when the engine stays silent (hang diagnostics)."""
        cancelled, warned = False, 0
        self.last_line_at = time.time()
        while not finished.wait(0.5):
            if not cancelled and not alive():
                cancelled = True
                if self.can_cancel:
                    log("client disconnected: cancelling the request")
                    try:
                        self.write("cancel")
                    except (OSError, ValueError):
                        return
                else:
                    log("client disconnected: this engine cannot cancel, reading the answer to its end")
            silent = time.time() - self.last_line_at
            if silent > 120 * (warned + 1):
                warned += 1
                proc = self.proc
                life(f"engine pid {proc.pid} has printed nothing for {silent:.0f} s during a request "
                     f"(alive: {proc.poll() is None}); last engine lines: {' | '.join(self.stderr_tail) or 'none'}")

    def _read_answer(self, text, ids, raw, priority=INTERACTIVE):
        out: list[int] = []
        shown = ""
        # Round 15.2: where the time before the first visible word goes.
        thinking = text.endswith("<think>")
        stage = {"reasoning": thinking, "tool": False}
        stream = StreamDecoder(self.tok, not raw)
        while True:
            line = self.proc.stdout.readline()
            if not line:
                self.status, self.detail = "error", "engine exited"
                raise RuntimeError("engine exited")
            self.last_line_at = time.time()
            line = line.strip()
            if line.startswith("ckpts "):
                self._on_ckpts(line, text, ids)
            elif line.startswith(("prefill_start ", "prefill_end ", "prefill_progress ")):
                self.metrics.prefill(dict(field.split("=", 1) for field in line.split()[1:]))
            elif line.startswith("tok "):
                token = int(line[4:])
                self.metrics.token(token not in (self.im_end, self.end_of_text))
                if stage["reasoning"] and token == getattr(self, "think_end", None):
                    stage["reasoning"] = False
                    self.metrics.stage("reasoning_end_ms", reasoning_tokens=len(out) + 1)
                elif not stage["tool"] and token == getattr(self, "tool_start", None):
                    stage["tool"] = True
                    self.metrics.stage("tool_call_start_ms", tool_call_tokens_before=len(out))
                if token == self.im_end or (raw and token == self.end_of_text):
                    continue
                out.append(token)
                piece = stream.push(token)
                if piece:
                    yield piece
                    shown += piece
                    if len(out) % 4 == 0:
                        self.metrics.text(("<think>" if text.endswith("<think>") else "") + shown)
            elif line.startswith("done"):
                stats = dict(p.split("=", 1) for p in line.split()[2:] if "=" in p)
                stats["reason"] = line.split()[1]
                break
            elif line.startswith("err"):
                # The engine resets its sequence and checkpoints after a failed request.
                self.last_text, self.last_ids, self.exact, self.saved, self.ckpts = "", [], True, True, []
                raise RuntimeError(line[4:])
        reply = self.tok.decode(out, skip_special_tokens=not raw)
        if raw:
            reply = reply.replace("<|endoftext|>", "")
        stopped = stats.get("reason") == "stop"
        stats["raw"] = reply
        # The engine fed every sampled token except the final <|im_end|>
        # (r10.4 with NOVA_COMMIT_STOP feeds "<|im_end|>\n" right away; the
        # next request then reuses those two tokens instead of feeding them).
        self.origin = priority
        if stopped:
            self.last_text = text + reply + "<|im_end|>\n"
            self.last_ids = ids + out + [self.im_end] + self.newline
            self.exact, self.saved = True, False
            if priority == INTERACTIVE:
                self.fg = {"text": self.last_text, "ids": self.last_ids, "saved": False}
        else:
            # Cut short (length, cancel): the engine holds the prompt (or
            # part of it) and some reply tokens. Only its checkpoints can be
            # reused; the next request starts at one of them.
            self.last_text, self.last_ids = text, ids
            self.exact, self.saved = False, True
        if stopped and reply.strip() != reply:
            while len(self.raw_replies) > 2000:
                self.raw_replies.pop(next(iter(self.raw_replies)))
            self.raw_replies[reply.strip()] = reply
        if stats.get("reason") == "cancel" and self.preempted and priority != INTERACTIVE:
            log(f"background request cancelled after {stats.get('generated')} tokens: an interactive request goes first")
            raise Preempted("an interactive request is waiting")
        log(f"chat: prompt {stats.get('prompt')} (reused {stats.get('reused')}), "
            f"prefill {stats.get('prefill_ms')} ms, {stats.get('generated')} tokens "
            f"in {stats.get('decode_ms')} ms")
        return stats


ENGINE_STATE: Engine | None = None


# ---------------------------------------------------------------- http

class ClientGone(RuntimeError):
    pass


class Preempted(RuntimeError):
    """A background request gave way to an interactive one."""


# ---------------------------------------------------------------- Round 15.3 engine profile

PROFILE_FILE = STATES / "meta" / "engine-profile.json"


def engine_profile(info, env):
    """What a restored engine must match to reuse the saved chats exactly:
    build, model, context, runtime switches (NOVA_*), speculative mode,
    response mode. Written at every engine start."""
    switches = {k: v for k, v in sorted((env or {}).items())
                if k.startswith("NOVA_") and not k.startswith(("NOVA_RESTORE_STARTED", "NOVA_LIFECYCLE"))}
    return {"engine": str(ENGINE), "engine_version": info.get("engine"), "model": str(MODEL),
            "context": CONTEXT, "spec_mode": info.get("spec_mode"), "dflash": info.get("dflash"),
            "checkpoints": info.get("ckpt"), "snap_points": info.get("snap_points"),
            "response_mode": load_mode(), "switches": switches}


def record_engine_profile(info, env):
    """Round 15.3: after a model swap (Wan / Qwen Image) the text engine comes
    back with the same profile. Log what changed since the last start, so a
    different build or setting is visible (saved chats are only reused when
    the engine accepts them: an exact state file of the same model and layout)."""
    now = engine_profile(info, env)
    try:
        before = json.loads(PROFILE_FILE.read_text("utf-8"))
    except (OSError, ValueError):
        before = None
    if before:
        changed = [k for k in now if k != "switches" and before.get(k) != now.get(k)]
        sw_b, sw_n = before.get("switches") or {}, now["switches"]
        changed += [f"{k}={sw_b.get(k)}->{sw_n.get(k)}" for k in sorted(set(sw_b) | set(sw_n))
                    if sw_b.get(k) != sw_n.get(k)]
        if changed:
            log(f"engine profile changed since the last start: {', '.join(changed[:20])}")
    PROFILE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({**now, "started_at": time.time()}, ensure_ascii=False, indent=1), "utf-8")
    os.replace(tmp, PROFILE_FILE)


# ---------------------------------------------------------------- Round 15.2 response modes

RESPONSE_MODES = ("fast", "balanced", "deep")
MODE_FILE = STATES / "meta" / "response-mode.json"  # not *.json in STATES: those are snapshot records


def load_mode():
    """The user's response mode, kept across restarts (default balanced)."""
    try:
        mode = json.loads(MODE_FILE.read_text("utf-8")).get("mode", "balanced")
    except (OSError, ValueError, AttributeError):
        mode = os.environ.get("NOVA_RESPONSE_MODE", "balanced")
    return mode if mode in RESPONSE_MODES else "balanced"


def save_mode(mode):
    if mode not in RESPONSE_MODES:
        raise ValueError(f"mode must be one of {', '.join(RESPONSE_MODES)}")
    MODE_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = MODE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps({"mode": mode, "set_at": time.time()}), "utf-8")
    os.replace(tmp, MODE_FILE)


def apply_mode(mode, thinking, explicit):
    """-> thinking on/off for this request. The client's own explicit choice
    (enable_thinking / reasoning effort) always wins; the mode only fills in
    the default: fast = no hidden reasoning, deep = reasoning on, balanced =
    the bridge default (NOVA_API_THINKING). Nothing else changes (same model,
    same sampling, same context)."""
    if explicit:
        return thinking
    if mode == "fast":
        return False
    if mode == "deep":
        return True
    return thinking


def request_priority(headers, body, messages):
    """INTERACTIVE or BACKGROUND: the X-Nova-Priority header or a
    "nova_priority" body field (background/low or interactive/high), else
    the start of the last user message (NOVA_BACKGROUND_PATTERNS, e.g. the
    self-review fork Hermes runs after a turn)."""
    value = str((headers.get("X-Nova-Priority") if headers else None) or body.get("nova_priority") or "").lower()
    if value in ("background", "low", "bg"):
        return BACKGROUND
    if value in ("interactive", "high", "fg", "foreground"):
        return INTERACTIVE
    for m in reversed(messages or []):
        if m.get("role") != "user":
            continue
        content = m.get("content") or ""
        if isinstance(content, list):
            content = " ".join(p.get("text", "") for p in content if isinstance(p, dict))
        # Near the start (a client may put a short context note before it).
        start = str(content).lstrip()[:400]
        if any(p in start for p in BACKGROUND_PATTERNS):
            return BACKGROUND
        break
    return INTERACTIVE


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # A client that closes its connection is normal, not an error.
        error = sys.exc_info()[1]
        if isinstance(error, (ConnectionError, TimeoutError)):
            log(f"client {client_address[0]} closed the connection ({type(error).__name__})")
            return
        import traceback
        log("http handler failed:", traceback.format_exc())


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"

    def _alive(self):
        """False once the client closed its connection."""
        import select
        import socket
        try:
            readable, _, _ = select.select([self.connection], [], [], 0)
            return not readable or bool(self.connection.recv(1, socket.MSG_PEEK))
        except (OSError, ValueError):
            return False

    def log_message(self, fmt, *args):
        pass

    def _json(self, code, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        except ConnectionError as error:
            # WinError 10053/10054 or a broken pipe: the client left first.
            self.close_connection = True
            log(f"client left before its answer ({type(error).__name__}): {self.path.split('?', 1)[0]}")

    def _body(self):
        length = int(self.headers.get("Content-Length") or 0)
        return json.loads(self.rfile.read(length) or b"{}")

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.end_headers()

    def do_GET(self):
        e = ENGINE_STATE
        if self.path.split("?", 1)[0] == "/metrics/history":
            query = self.path.split("?", 1)[1] if "?" in self.path else ""
            params = dict(part.split("=", 1) for part in query.split("&") if "=" in part)
            try:
                limit = int(params.get("limit", "200"))
            except ValueError:
                limit = 200
            self._json(200, {"path": str(METRICS_LOG), "enabled": METRICS_ON,
                             "records": REQUEST_LOG.tail(limit)})
            return
        metrics = self.path.split("?", 1)[0] == "/metrics"
        if self.path.startswith("/health") or metrics:
            status, detail = e.status, e.detail
            if status == "ready" and (e.proc is None or e.proc.poll() is not None):
                status, detail = "error", "engine exited"
            state = {"status": status, "detail": detail, "model": MODEL_NAME, "context": CONTEXT,
                     "snapshots": len(e.snaps),
                     # Latency round: status stays loading/ready/error; phase
                     # tells restoring/warming apart (requests are served in
                     # every phase once status is ready).
                     "phase": "error" if status == "error" else e.phase,
                     "inference_ready": status == "ready",
                     "busy": e.lock.locked(),
                     "busy_priority": PRIORITY_NAMES.get(e.lock.owner()),
                     "waiting": e.lock.waiting(upto=MAINTENANCE)}
            if e.timings.get("engine_load_ms") is not None:
                state["load_ms"] = e.timings["engine_load_ms"]
            if metrics:
                pid = e.proc.pid if e.proc is not None and e.proc.poll() is None else None
                state.update(response_mode=load_mode())
                state.update(pid=pid, executable=ENGINE.name, engine_path=str(ENGINE),
                             engine_info=getattr(e, "engine_info", {}), **e.metrics.snapshot())
                state.update(timings={k: v for k, v in e.timings.items()}, prepare=dict(e.prepare),
                             checkpoints={"list": [c["pos"] for c in e.ckpts], **e.ckpt_info},
                             sequence={"tokens": media_count(e.last_ids) if e.last_ids else 0,
                                       "exact": e.exact, "origin": PRIORITY_NAMES.get(e.origin),
                                       "saved": e.saved,
                                       "main_chat_tokens": media_count(e.fg["ids"]) if e.fg else 0})
            self._json(200, state)
        elif self.path.split("?", 1)[0] == "/nova/mode":
            self._json(200, {"mode": load_mode(), "modes": list(RESPONSE_MODES)})
        elif self.path.startswith("/v1/models"):
            self._json(200, {"object": "list", "data": [{
                "id": MODEL_NAME, "object": "model", "owned_by": "nova", "created": 0,
                "context_length": CONTEXT, "max_model_len": CONTEXT}]})
        else:
            self._json(404, {"error": "not found"})

    def do_POST(self):
        # Latency is measured from here (before the body is read, before the
        # engine queue): request_received.
        self.received = time.perf_counter()
        self.received_wall = time.time()
        try:
            body = self._body()
        except Exception as error:  # noqa: BLE001
            return self._json(400, {"error": f"bad json: {error}"})
        if self.path == "/nova/prepare":
            if self.headers.get("Origin"):
                return self._json(403, {"error": "not from a web page"})
            # The media controller after it restored the text model: restore
            # the last chat and warm the first-call path in the background.
            started = ENGINE_STATE.request_prepare()
            return self._json(200 if started else 503, {"started": started, "phase": ENGINE_STATE.phase,
                                                        "status": ENGINE_STATE.status})
        if self.path == "/nova/stop":
            if self.headers.get("Origin"):
                return self._json(403, {"error": "not from a web page"})
            # Stop-Nova.cmd (the server listens on this computer only): end the
            # bridge and the engine in order, saving the open chat first.
            self._json(200, {"stopping": True})
            threading.Thread(target=stop_server, args=(self.server,), daemon=True).start()
            return None
        if self.path == "/nova/mode":
            origin = self.headers.get("Origin")
            if origin and origin not in (f"http://127.0.0.1:{MONITOR_PORT}", f"http://localhost:{MONITOR_PORT}"):
                return self._json(403, {"error": "not from a web page"})
            try:
                save_mode(str(body.get("mode", "")).lower())
            except ValueError as error:
                return self._json(400, {"error": str(error)})
            log(f"response mode: {load_mode()}")
            return self._json(200, {"mode": load_mode()})
        if self.path.startswith("/nova/chat"):
            return self._nova(body)
        if self.path.startswith("/v1/chat/completions"):
            return self._openai(body)
        self._json(404, {"error": "not found"})

    def _stream_writer(self):
        connected = True
        lock = threading.Lock()

        def send(piece):
            nonlocal connected
            with lock:
                send.last = time.time()
                if connected:
                    try:
                        self.wfile.write(piece)
                        self.wfile.flush()
                    except OSError:
                        # Keep reading through "done" so the next request starts on a clean response.
                        connected = False

        send.last = time.time()
        return send

    @staticmethod
    def _keepalive(send, ping, stop, every=10.0):
        """Long silent stretches (a big prompt read, or a tool call that writes a
        whole file, which is held back until it is complete) made opencode drop
        the stream ("SSE read timed out"). Send an empty event while waiting."""
        while not stop.wait(1.0):
            if time.time() - send.last >= every:
                ping()

    def _nova(self, body):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        send = self._stream_writer()
        messages = body.get("messages", [])
        metrics = ENGINE_STATE.metrics
        shown = False
        try:
            for piece in ENGINE_STATE.chat(messages, body.get("max_tokens", 512),
                                           body.get("temperature", 0.7), body.get("thinking", False),
                                           source="chat", alive=self._alive,
                                           priority=request_priority(self.headers, body, messages),
                                           timing=self._timing()):
                if isinstance(piece, str):
                    if not shown and piece.strip():
                        metrics.visible()
                    send(piece.encode("utf-8"))
                    if not shown and piece.strip():
                        shown = True
                        metrics.visible(sent=True)
        except Preempted:
            self.close_connection = True
        except Exception as error:  # noqa: BLE001
            send(f"\n[ошибка: {error}]".encode("utf-8"))

    def _timing(self):
        return {"received": getattr(self, "received", time.perf_counter()),
                "request_received_ms": int(getattr(self, "received_wall", time.time()) * 1000)}

    def _openai(self, body):
        tools = body.get("tools") or None
        kwargs = body.get("chat_template_kwargs") or {}
        effort = body.get("reasoning_effort") or (body.get("reasoning") or {}).get("effort")
        explicit = True
        if "enable_thinking" in kwargs:
            thinking = bool(kwargs["enable_thinking"])
        elif effort:
            thinking = effort not in ("off", "none", "minimal")
        else:
            thinking = os.environ.get("NOVA_API_THINKING", "0") == "1"
            explicit = False
        mode = str(body.get("nova_mode") or self.headers.get("X-Nova-Mode") or load_mode()).lower()
        mode = mode if mode in RESPONSE_MODES else "balanced"
        thinking = apply_mode(mode, thinking, explicit)
        max_tokens = body.get("max_tokens") or body.get("max_completion_tokens") or API_MAX_TOKENS
        temperature = body.get("temperature")
        temperature = 0.7 if temperature is None else temperature
        ident = f"chatcmpl-{int(time.time() * 1000)}"
        created = int(time.time())

        messages = body.get("messages", [])
        priority = request_priority(self.headers, body, messages)
        timing = self._timing()
        timing["response_mode"] = mode
        timing["thinking"] = bool(thinking)

        def run():
            return ENGINE_STATE.chat(messages, max_tokens, temperature, thinking,
                                     source="api" if priority == INTERACTIVE else "api-background",
                                     tools=tools, raw=True, alive=self._alive,
                                     priority=priority, timing=timing)

        def finish_turn(stats):
            """-> (reasoning, content, tool_calls, finish_reason); remembers the exact turn."""
            reasoning, content, calls = split_reply(stats.get("raw", ""), thinking, tools)
            tool_calls = [{"id": f"call_{os.urandom(12).hex()}", "type": "function",
                           "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
                          for name, args in calls]
            stopped = stats.get("reason") == "stop"
            if stopped:
                tail = ("" if thinking else "</think>") + stats.get("raw", "")
                ENGINE_STATE.remember_turn(turn_key(content, tool_calls), tail,
                                           loose_turn_key(content, tool_calls))
            finish = "tool_calls" if tool_calls else ("stop" if stopped else "length")
            return reasoning, content, tool_calls, finish

        def usage(stats):
            prompt, generated = int(stats.get("prompt", 0)), int(stats.get("generated", 0))
            return {"prompt_tokens": prompt, "completion_tokens": generated,
                    "total_tokens": prompt + generated,
                    "prompt_tokens_details": {"cached_tokens": int(stats.get("reused", 0))}}

        if not body.get("stream"):
            try:
                stats = list(run())[-1]
            except ClientGone as error:
                return log(error)
            except Preempted as error:
                # The client may retry later; an interactive request runs now.
                return self._json(503, {"error": {"message": f"preempted: {error}", "type": "server_busy"}})
            except Exception as error:  # noqa: BLE001
                return self._json(503, {"error": {"message": str(error), "type": "server_error"}})
            reasoning, content, tool_calls, finish = finish_turn(stats)
            message = {"role": "assistant", "content": content.strip() or (None if tool_calls else "")}
            if reasoning:
                message["reasoning_content"] = reasoning
            if tool_calls:
                message["tool_calls"] = tool_calls
            return self._json(200, {
                "id": ident, "object": "chat.completion", "created": created, "model": MODEL_NAME,
                "choices": [{"index": 0, "message": message, "finish_reason": finish}],
                "usage": usage(stats)})

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        send = self._stream_writer()

        def event(delta, finish=None, extra=None):
            chunk = {"id": ident, "object": "chat.completion.chunk", "created": created,
                     "model": MODEL_NAME, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            chunk.update(extra or {})
            send(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))

        stop = threading.Event()
        threading.Thread(target=self._keepalive, args=(send, lambda: event({}), stop),
                         daemon=True).start()
        metrics = ENGINE_STATE.metrics
        shown = False
        try:
            event({"role": "assistant", "content": ""})
            splitter = ReplySplitter(thinking)
            stats = {}
            for piece in run():
                if isinstance(piece, str):
                    for kind, text in splitter.feed(piece):
                        # First visible word: answer text, not reasoning and
                        # not a tool call (held back until it is complete).
                        visible = not shown and kind == "content" and text.strip()
                        if visible:
                            metrics.visible()
                        event({kind: text})
                        if visible:
                            shown = True
                            metrics.visible(sent=True)
                else:
                    stats = piece
            for kind, text in splitter.flush():
                event({kind: text})
            _, _, tool_calls, finish = finish_turn(stats)
            for i, call in enumerate(tool_calls):
                event({"tool_calls": [{"index": i, **call}]})
            event({}, finish)
            if (body.get("stream_options") or {}).get("include_usage"):
                chunk = {"id": ident, "object": "chat.completion.chunk", "created": created,
                         "model": MODEL_NAME, "choices": [], "usage": usage(stats)}
                send(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
        except Preempted:
            # End the stream without [DONE]: the client sees an interrupted
            # response (not a finished, truncated answer).
            stop.set()
            self.close_connection = True
            return
        except Exception as error:  # noqa: BLE001
            event({"content": f"\n[error: {error}]"}, "stop")
        finally:
            stop.set()
        send(b"data: [DONE]\n\n")


MONITOR_DIR = ROOT / "monitor"
MONITOR_PORT = int(os.environ.get("NOVA_MONITOR_PORT", "8765"))


def _port_open(port):
    import socket
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def _start_monitor():
    """Starts monitor/server.py hidden and detached, so it outlives the bridge."""
    log_file = open(MONITOR_DIR / "server.log", "ab")
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    for extra in (0x01000000, 0):  # CREATE_BREAKAWAY_FROM_JOB if the parent's job allows it
        try:
            subprocess.Popen([sys.executable, "-I", "-X", "faulthandler", str(MONITOR_DIR / "server.py")],
                             stdin=subprocess.DEVNULL, stdout=log_file, stderr=log_file,
                             cwd=str(MONITOR_DIR), creationflags=flags | extra, close_fds=True)
            return True
        except OSError:
            continue
    return False


def monitor_keeper():
    """Model launch -> status website: start the monitor if needed, open it once,
    then restart it if it dies while the bridge runs. NOVA_OPEN_MONITOR=0 turns it off."""
    if os.environ.get("NOVA_OPEN_MONITOR", "1") == "0" or not (MONITOR_DIR / "server.py").exists():
        return
    url = f"http://127.0.0.1:{MONITOR_PORT}"
    if not _port_open(MONITOR_PORT):
        log("starting monitor", url)
        _start_monitor()
        for _ in range(40):
            if _port_open(MONITOR_PORT):
                break
            time.sleep(0.25)
    try:
        os.startfile(url)  # default browser
        log("opened monitor", url)
    except OSError as error:
        log("could not open monitor:", error)
    while True:
        time.sleep(30)
        if not _port_open(MONITOR_PORT):
            log("monitor is down, restarting it")
            _start_monitor()


def stop_server(server):
    e = ENGINE_STATE
    if e.can_cancel and e.lock.locked():
        try:
            e.write("cancel")
        except (OSError, ValueError):
            pass
    if e.lock.acquire(timeout=20):
        try:
            if e.status == "ready":
                # The main chat, also when a background request ran last.
                e._persist_current()
        except Exception as error:  # noqa: BLE001
            log("snapshot before stopping failed:", error)
        finally:
            e.lock.release()
    server.shutdown()


def main():
    global ENGINE_STATE
    if _port_open(PORT):
        # Two bridges would load the model twice.
        log(f"port {PORT} is already in use: another bridge runs, not starting a second one")
        return 1
    server = Server((HOST, PORT), Handler)
    report_previous_run()
    life(f"bridge start, parent pid {os.getppid()}, context {CONTEXT}, port {PORT}")
    watch_console()
    threading.Thread(target=heartbeat, daemon=True).start()
    threading.Thread(target=monitor_keeper, daemon=True).start()
    ENGINE_STATE = Engine()
    log(f"Nova chat bridge on http://{HOST}:{PORT}")
    try:
        server.serve_forever()
        shutdown("stop request")
    except BaseException as error:
        shutdown(f"{type(error).__name__}: {error}")
        raise
    return 0


if __name__ == "__main__":
    if "--tokenizer-only" in sys.argv:
        t = build_tokenizer()
        print(t.encode("<|im_start|>user\nПривет, как дела?<|im_end|>\n", add_special_tokens=False).ids)
    else:
        sys.exit(main())
