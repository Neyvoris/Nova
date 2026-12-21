"""Round V16: live progress dashboard for the Wan video engine in the console that started it.

No extra window, no extra process, no browser. Stdlib only. Used by:
  * wan_bench.py (Nova-Video-Benchmark.cmd, Nova-Video-Bench-V15/V18.cmd): the engine runs as a child
    process whose output goes to the run's .log file; the parent draws this dashboard from the child's
    heartbeat (wan_live) in the same console;
  * wan_video.py when its stdout is a console (Wan-Chain.cmd, Wan-Animate.cmd, direct CLI): drawn in-process;
    log lines go to outputs/wan/logs/<job>.log and the last one is shown in the dashboard;
  * wan_demo.py (Nova-Video-Progress-Demo.cmd).

Modes (auto-detected, override with NOVA_LIVE=fancy|plain|off, NOVA_ASCII=1, NO_COLOR=1):
  fancy  console with virtual-terminal support (Windows Terminal, classic conhost on Windows 10+): the
         frame is redrawn in place every 0.5 s (cursor up + erase to end of line, one write per frame,
         no cls, nothing redrawn when nothing changed), cursor hidden while drawing and restored on exit
         or Ctrl+C. Unicode box/bars, ASCII fallback when the stream cannot encode them. A window narrower
         than 60 columns or too short for the full frame gets the compact layout.
  plain  stdout redirected (or no VT): one status line on every stage change and every 15 s.
  off    nothing.
"""
from __future__ import annotations

import atexit
import os
import re
import shutil
import sys
import threading
import time

import wan_live as wl

ANSI = {"green": "\x1b[92m", "cyan": "\x1b[96m", "gray": "\x1b[90m", "yellow": "\x1b[93m", "red": "\x1b[91m",
        "white": "\x1b[97m", "bold": "\x1b[1m", "dim": "\x1b[2m", "reset": "\x1b[0m"}
_ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
UNI = {"tl": "╔", "tr": "╗", "bl": "╚", "br": "╝", "h": "═", "v": "║", "ml": "╠", "mr": "╣", "full": "█",
       "empty": "░", "dot": "·", "pm": "±"}
ASC = {"tl": "+", "tr": "+", "bl": "+", "br": "+", "h": "-", "v": "|", "ml": "+", "mr": "+", "full": "#",
       "empty": ".", "dot": "-", "pm": "+/-"}
TITLE = "NOVA VIDEO ENGINE V16"


def visible_len(s: str) -> int:
    return len(_ANSI_RE.sub("", s))


# ------------------------------------------------------------------ capability detection
def enable_vt(stream) -> bool:
    """Turn on ANSI escape processing for a Windows console handle. False if not a console."""
    try:
        if not stream.isatty():
            return False
    except (AttributeError, ValueError):
        return False
    if os.name != "nt":
        return os.environ.get("TERM", "") != "dumb"
    try:
        import ctypes
        import msvcrt

        k32 = ctypes.windll.kernel32
        h = msvcrt.get_osfhandle(stream.fileno())
        mode = ctypes.c_uint32()
        if not k32.GetConsoleMode(h, ctypes.byref(mode)):
            return False
        if mode.value & 0x0004:
            return True
        return bool(k32.SetConsoleMode(h, mode.value | 0x0004))
    except Exception:
        return False


def can_unicode(stream) -> bool:
    if os.environ.get("NOVA_ASCII") == "1":
        return False
    enc = (getattr(stream, "encoding", None) or "ascii").lower()
    try:
        "╔═█░±·".encode(enc)
        return True
    except (UnicodeEncodeError, LookupError):
        return False


def detect_mode(stream) -> str:
    forced = (os.environ.get("NOVA_LIVE") or "").lower()
    if forced in ("off", "0", "no"):
        return "off"
    if forced == "plain":
        return "plain"
    vt = enable_vt(stream)
    if forced == "fancy":
        return "fancy" if vt else "plain"
    return "fancy" if vt else "plain"


# ------------------------------------------------------------------ view model
def _num(v, nd=2):
    try:
        return f"{float(v):.{nd}f}"
    except (TypeError, ValueError):
        return "--"


def _dur(s) -> str:
    if s is None:
        return ""
    s = float(s)
    if s < 60:
        return f"{s:.1f} s"
    return wl.fmt_hms(s)


def group_rows(hb: dict | None, now: float) -> list[tuple[str, str, str]]:
    """[(status DONE|RUN|WAIT|FAIL|STOP, label, time text)] for the 9 display groups."""
    rows = []
    life = (hb or {}).get("lifecycle") or "INITIALIZING"
    done = (hb or {}).get("stages_done") or {}
    since = (hb or {}).get("lifecycle_since") or now
    failed_in = (hb or {}).get("failed_in")
    cur = wl.INDEX.get(failed_in if life in ("FAILED", "CANCELLED") and failed_in else life, 0)
    for label, members in wl.GROUPS:
        lo = min(wl.INDEX[m] for m in members)
        hi = max(wl.INDEX[m] for m in members)
        spent = sum(float(done.get(m) or 0) for m in members)
        if life == "FINISHED":
            rows.append(("DONE", label, _dur(spent) if spent else "skipped"))
        elif life in ("FAILED", "CANCELLED"):
            if cur > hi:
                rows.append(("DONE", label, _dur(spent) if spent else "skipped"))
            elif lo <= cur <= hi:
                rows.append(("FAIL" if life == "FAILED" else "STOP", label, _dur(spent)))
            else:
                rows.append(("WAIT", label, ""))
        elif cur > hi:
            rows.append(("DONE", label, _dur(spent) if spent else "skipped"))
        elif lo <= cur <= hi:
            rows.append(("RUN", label, _dur(spent + max(now - float(since), 0))))
        else:
            rows.append(("WAIT", label, ""))
    return rows


def _bar(pct, width, ch) -> str:
    if pct is None:
        return ch["empty"] * width
    n = int(round(max(0.0, min(float(pct), 100.0)) / 100.0 * width))
    return ch["full"] * n + ch["empty"] * (width - n)


def _pct_text(pct) -> str:
    return "  --%" if pct is None else f"{float(pct):4.0f}%"


def build_lines(hb: dict | None, suite: dict | None = None, extra: dict | None = None, now: float | None = None,
                compact: bool = False, ch: dict = UNI, inner: int = 56) -> list[list[tuple[str, str]]]:
    """Logical lines as [(text, style)] (style: white|green|cyan|gray|yellow|red|dim|bold|'' ). Pure, testable."""
    now = now or time.time()
    extra = extra or {}
    hb = hb or {}
    L: list[list[tuple[str, str]]] = []
    life = hb.get("lifecycle") or "INITIALIZING"
    label = wl.LABELS.get(life, life)
    if hb.get("lifecycle_display") == "INTERRUPTED":
        label = "Interrupted"
    started = extra.get("launched_at") or hb.get("started_at") or now
    elapsed = (float(hb.get("heartbeat_at") or now) if life in wl.TERMINAL else now) - float(started)
    if hb.get("elapsed_s") is not None and life not in wl.TERMINAL and not extra.get("launched_at"):
        elapsed = float(hb["elapsed_s"]) + max(now - float(hb.get("heartbeat_at") or now), 0)
    profile = hb.get("profile_label") or hb.get("profile") or extra.get("profile") or "?"
    if hb.get("approximate"):
        profile += " (approximate)"
    w, h = hb.get("width") or extra.get("width"), hb.get("height") or extra.get("height")
    frames = hb.get("frames") or extra.get("frames")
    fps = hb.get("fps") or extra.get("fps")
    steps = hb.get("steps") if hb.get("steps") else extra.get("steps")
    bench_i = (suite or {}).get("index") or hb.get("bench_index") or extra.get("bench_index")
    bench_n = (suite or {}).get("total") or hb.get("bench_total") or extra.get("bench_total")
    bench_label = (suite or {}).get("label") or hb.get("bench_label") or extra.get("bench_label") or ""
    stage_pct = hb.get("stage_pct")
    overall = hb.get("progress_pct")
    if life == "FINISHED":
        overall = stage_pct = 100.0
    eta = hb.get("eta_s")
    err = hb.get("eta_err_s")
    conf = hb.get("eta_confidence") or ""
    life_style = {"FINISHED": "green", "FAILED": "red", "CANCELLED": "yellow"}.get(life, "cyan")
    if not hb:
        label = "Starting"
        life_style = "cyan"
    bar_w = max(10, min(30, inner - 26))

    if compact:
        head = f"{TITLE}{'  [DEMO]' if hb.get('demo') or extra.get('demo') else ''}"
        L.append([(head, "bold")])
        if bench_n:
            L.append([(f"Benchmark {bench_i}/{bench_n} ", "white"), (bench_label[:inner - 16], "gray")])
        L.append([("Overall ", "white"), (_bar(overall, bar_w, ch), "cyan"), (_pct_text(overall), "white")])
        L.append([("Stage   ", "white"), (_bar(stage_pct, bar_w, ch), life_style), (_pct_text(stage_pct), "white")])
        L.append([(label, life_style)])
        detail = _detail_line(hb, ch)
        if detail:
            L.append([(detail, "white")])
        L.append([(f"VRAM {_vram(hb)}  RAM {_num(_ram_used(hb), 1)}/{_num(hb.get('ram_total_gb'), 1)} GiB", "white")])
        L.append([(f"Elapsed {wl.fmt_hms(elapsed)}  Left {_eta_text(eta, err, ch, short=True)}", "white")])
        for wtxt, style in _warnings(hb, extra, now)[:1]:
            L.append([("! " + wtxt, style)])
        return L

    L.append([("Model       ", "gray"), (hb.get("model") or extra.get("model") or "Wan 2.2 I2V A14B", "white")])
    L.append([("Profile     ", "gray"), (profile, "yellow" if hb.get("approximate") else "white")])
    if hb.get("native_frames") and hb["native_frames"] != hb.get("output_frames"):
        L.append([("RIFE        ", "gray"), (f"{hb['native_frames']} native -> {hb['output_frames']} output", "white")])
    if hb.get("actual_density") is not None:
        L.append([("Attention   ", "gray"), (f"{hb['actual_density']:.1%} of dense pairs (cumulative)", "yellow")])
    opts = hb.get("optimizations") or []
    if opts:
        txt = "; ".join(opts)
        L.append([("Active      ", "gray"), ((txt[:inner - 15] + "...") if len(txt) > inner - 12 else txt, "dim")])
    vid = f"{w} x {h}" if w and h else "?"
    vid += f"  {ch['dot']}  {frames} frames" if frames else ""
    vid += f" @ {fps} FPS" if fps else ""
    vid += f"  {ch['dot']}  {steps} steps" if steps else ""
    L.append([("Video       ", "gray"), (vid, "white")])
    if bench_n:
        L.append([("Benchmark   ", "gray"), (f"{bench_i} / {bench_n}  ", "white"), (bench_label, "gray")])
    else:
        L.append([("Job         ", "gray"), (str(hb.get("job") or extra.get("job") or "-"), "white")])
    L.append([("--sep--", "")])
    L.append([("Overall     ", "white"), (_bar(overall, bar_w, ch), "cyan"), (" " + _pct_text(overall), "white")])
    L.append([("Current     ", "white"), (_bar(stage_pct, bar_w, ch),
                                          life_style if life in wl.TERMINAL else "cyan"), (" " + _pct_text(stage_pct), "white"), ("  " + label, life_style)])
    L.append([("", "")])
    for status, glabel, ttxt in group_rows(hb if hb else None, now):
        style = {"DONE": "green", "RUN": "cyan", "WAIT": "gray", "FAIL": "red", "STOP": "yellow"}[status]
        tag = {"DONE": "[DONE]", "RUN": "[RUN ]", "WAIT": "[WAIT]", "FAIL": "[FAIL]", "STOP": "[STOP]"}[status]
        pad = max(inner - 8 - len(glabel) - len(ttxt) - 1, 1)
        L.append([(tag + " ", style), (glabel, style if status != "DONE" else "white"), (" " * pad + ttxt, style)])
    L.append([("", "")])
    detail = _detail_line(hb, ch)
    L.append([("Progress    ", "gray"), (detail or "-", "white")])
    op = hb.get("operation") or ""
    if life in ("VAE_ENCODING", "VAE_DECODING") and hb.get("vae_tile") and \
            hb.get("vae_kind") in (None, "encode" if life == "VAE_ENCODING" else "decode"):
        op = f"tile {hb.get('vae_tile')}/{hb.get('vae_tiles')}, latent frame {hb.get('vae_chunk')}/{hb.get('vae_chunks')}"
    L.append([("Operation   ", "gray"), (op or (hb.get("child_stage") or "-"), "white")])
    gpu = f"{_num(hb.get('util_pct'), 0)} %" if hb.get("util_pct") is not None else "-- %"
    temp = f"{_num(hb.get('temp_c'), 0)} C" if hb.get("temp_c") is not None else "-- C"
    L.append([("GPU         ", "gray"), (f"{gpu:<8}{temp:<8}", "white"), ("VRAM ", "gray"), (_vram(hb), "white")])
    shared = hb.get("gpu_shared_gb")
    if hb.get("shared_baseline_gb") is not None:
        L.append([("Staging     ", "gray"), (f"baseline {_num(hb['shared_baseline_gb'])} GiB, "
                  f"growth {_num(hb.get('shared_growth_gb'))} GiB", "dim")])
    L.append([("Shared GPU  ", "gray"), (f"{_num(shared)} GiB".ljust(16), "yellow" if (shared or 0) > 1.3 else "white"),
              ("RAM  ", "gray"), (f"{_num(_ram_used(hb), 1)} / {_num(hb.get('ram_total_gb'), 1)} GiB",
                                  "yellow" if (hb.get("ram_avail_gb") or 99) < 2 else "white")])
    xf = hb.get("transfer") or {}
    cache = hb.get("cache") or {}
    if xf.get("h2d_gib") or cache:
        wt = f"{_num(xf.get('h2d_gib'), 1)} GiB / {_num(xf.get('h2d_host_s'), 1)} s" if xf.get("h2d_gib") else "-"
        row = [("Weights     ", "gray"), (wt.ljust(16), "white")]
        if xf.get("gpu_compute_s") is not None:
            row += [("GPU  ", "gray"), (f"{_num(xf['gpu_compute_s'], 0)} s, wait {_num(xf.get('gpu_wait_s'), 1)} s",
                                        "white")]
        elif cache:
            row += [("Cache ", "gray"), (", ".join(f"{k} {v}" for k, v in cache.items() if v) or "-", "white")]
        L.append(row)
    L.append([("Elapsed     ", "gray"), (wl.fmt_hms(elapsed).ljust(16), "white"), ("Left ", "gray"),
              (_eta_text(eta, err, ch) + (f" ({conf})" if conf and eta is not None and conf != "final" else ""),
               "white")])
    fin = wl.fmt_clock(hb.get("finish_at")) if eta is not None and life not in wl.TERMINAL else (
        wl.fmt_clock(hb.get("heartbeat_at")) if life in wl.TERMINAL else "Estimating...")
    suite_eta = (suite or {}).get("eta_s")
    row = [("Finish ETA  ", "gray"), (fin.ljust(16), "white")]
    if suite is not None:
        row += [("Suite ", "gray"), ((wl.fmt_hms(suite_eta) + f" ({suite.get('total')} runs)")
                                     if suite_eta is not None else "Estimating...", "white")]
    L.append(row)
    for wtxt, style in _warnings(hb, extra, now)[:2]:
        L.append([("! " + wtxt, style)])
    if extra.get("last_log"):
        L.append([("Last event  ", "gray"), (extra["last_log"], "dim")])
    return L


def _ram_used(hb):
    t, a = hb.get("ram_total_gb"), hb.get("ram_avail_gb")
    return (t - a) if isinstance(t, (int, float)) and isinstance(a, (int, float)) else None


def _vram(hb) -> str:
    total = hb.get("dev_total_gb") or (hb.get("smi_total_mb") / 1024 if hb.get("smi_total_mb") else None) or 8.0
    used = hb.get("gpu_dedicated_gb")
    if used is None:
        used = hb.get("reserved_gb")
    return f"{_num(used)} / {_num(total)} GiB"


def _eta_text(eta, err, ch, short=False) -> str:
    if eta is None:
        return "Estimating..."
    t = wl.fmt_hms(eta)
    if err and not short:
        e = int(round(float(err)))
        t += f" {ch['pm']}{e // 60}:{e % 60:02d}" if e >= 60 else f" {ch['pm']}{e}s"
    return t


def _detail_line(hb, ch) -> str:
    if hb.get("stage") == "interpolate":
        return hb.get("detail") or "RIFE interpolation"
    life = hb.get("lifecycle")
    if life in ("DENOISING_HIGH", "DENOISING_LOW") or (hb.get("step") and life in ("SWITCHING_EXPERTS",
                                                                                     "LOADING_LOW_EXPERT")):
        expert = "high-noise" if hb.get("expert") != "low" else "low-noise"
        txt = f"Diffusion step {hb.get('step')} / {hb.get('steps')} ({expert} expert)"
        if hb.get("block_display") and life in ("DENOISING_HIGH", "DENOISING_LOW"):
            txt += f"  {ch['dot']}  block {hb.get('block_display')} / {hb.get('blocks') or 40}"
        return txt
    if life in ("VAE_ENCODING", "VAE_DECODING"):
        kind = "encode" if life == "VAE_ENCODING" else "decode"
        if hb.get("vae_total") and hb.get("vae_kind") in (None, kind):
            return f"VAE {kind} call {hb.get('vae_done') or 0} / {hb.get('vae_total')}"
        return f"VAE {kind}: preparing"
    if life in wl.TERMINAL:
        res = hb.get("result") or {}
        if life == "FINISHED":
            return f"Done in {_dur(res.get('total_s'))}" if res.get("total_s") else "Done"
        return (hb.get("error") or res.get("error") or life.title())[:70]
    return hb.get("detail") or ""


def _warnings(hb, extra, now) -> list[tuple[str, str]]:
    out = []
    if hb and hb.get("lifecycle") not in wl.TERMINAL:
        age = now - float(hb.get("heartbeat_at") or now)
        if age > 15:
            out.append((f"No heartbeat for {int(age)} s (the process is still alive)", "yellow"))
    if hb.get("lifecycle") == "FAILED" and hb.get("error"):
        out.append((str(hb["error"])[:200], "red"))
    for wtxt in (hb.get("warnings") or [])[-2:]:
        out.append((str(wtxt), "yellow"))
    for wtxt in extra.get("warnings") or []:
        out.append((str(wtxt), "yellow"))
    return out


# ------------------------------------------------------------------ frame rendering
def render(hb: dict | None, suite: dict | None = None, extra: dict | None = None, cols: int = 80, rows: int = 30,
           unicode: bool = True, color: bool = True, now: float | None = None, force_compact: bool | None = None) -> list[str]:
    """Final printable lines (with ANSI colors if color), each at most cols-1 visible characters."""
    ch = UNI if unicode else ASC
    width = max(min(cols - 1, 80), 20)
    compact = force_compact if force_compact is not None else width < 58
    title_tag = "  [DEMO]" if (hb or {}).get("demo") or (extra or {}).get("demo") else ""

    def paint(segs) -> str:
        if not color:
            return "".join(t for t, _ in segs)
        return "".join((ANSI.get(st, "") + t + ANSI["reset"]) if st and t else t for t, st in segs)

    def clip(segs, n):
        out, used = [], 0
        for t, st in segs:
            if used >= n:
                break
            t = t[:n - used]
            out.append((t, st))
            used += len(t)
        return out, used

    if not compact:
        inner = width - 4
        logical = build_lines(hb, suite, extra, now, False, ch, inner)
        if len(logical) + 4 > rows:
            compact = True
    if compact:
        logical = build_lines(hb, suite, extra, now, True, ch, width - 2)
        out = []
        for segs in logical:
            segs, _ = clip(segs, width - 1)
            out.append(paint(segs))
        return out
    inner = width - 4
    border = "white"
    out = [paint([(ch["tl"] + ch["h"] * (width - 2) + ch["tr"], border)])]
    t = TITLE + title_tag
    left = (width - 2 - len(t)) // 2
    out.append(paint([(ch["v"], border), (" " * left, ""), (TITLE, "bold"), (title_tag, "yellow"),
                      (" " * (width - 2 - left - len(t)), ""), (ch["v"], border)]))
    out.append(paint([(ch["ml"] + ch["h"] * (width - 2) + ch["mr"], border)]))
    for segs in logical:
        if segs and segs[0][0] == "--sep--":
            out.append(paint([(ch["ml"] + ch["h"] * (width - 2) + ch["mr"], border)]))
            continue
        segs, used = clip(segs, inner)
        out.append(paint([(ch["v"] + " ", border)] + segs + [(" " * (inner - used) + " " + ch["v"], border)]))
    out.append(paint([(ch["bl"] + ch["h"] * (width - 2) + ch["br"], border)]))
    return out


def plain_line(hb: dict | None, suite: dict | None = None, now: float | None = None) -> str:
    hb = hb or {}
    now = now or time.time()
    life = hb.get("lifecycle") or "INITIALIZING"
    parts = [time.strftime("%H:%M:%S"), life]
    if suite and suite.get("total"):
        parts.append(f"bench {suite.get('index')}/{suite.get('total')}")
    d = _detail_line(hb, ASC)
    if d:
        parts.append(d)
    if hb.get("progress_pct") is not None:
        parts.append(f"overall {float(hb['progress_pct']):.0f}%")
    parts.append("ETA " + (wl.fmt_hms(hb["eta_s"]) if hb.get("eta_s") is not None else "estimating"))
    if hb.get("gpu_dedicated_gb") is not None:
        parts.append(f"VRAM {_num(hb.get('gpu_dedicated_gb'))} GiB shared {_num(hb.get('gpu_shared_gb'))}")
    if hb.get("ram_total_gb"):
        parts.append(f"RAM {_num(_ram_used(hb), 1)}/{_num(hb.get('ram_total_gb'), 1)} GiB")
    return " | ".join(parts)


# ------------------------------------------------------------------ driver
class LiveConsole:
    """Redraws the dashboard in place. source() -> (heartbeat or None, suite or None, extra dict)."""

    def __init__(self, source, stream=None, interval: float = 0.5, mode: str | None = None, plain_every_s: float = 15.0):
        self.source = source
        self.stream = stream or sys.stdout
        self.interval = max(interval, 0.2)
        self.mode = mode or detect_mode(self.stream)
        self.unicode = can_unicode(self.stream)
        self.color = self.mode == "fancy" and not os.environ.get("NO_COLOR")
        self.plain_every = plain_every_s
        self.lock = threading.RLock()
        self.n_lines = 0
        self.last_frame = None
        self.last_cols = None
        self.last_plain = (None, 0.0, None)
        self._stop = threading.Event()
        self._thread = None
        self._cursor_hidden = False
        self.frames_drawn = 0

    def start(self) -> "LiveConsole":
        if self.mode == "off":
            return self
        atexit.register(self._restore)
        self._thread = threading.Thread(target=self._loop, name="nova-live-console", daemon=True)
        self._thread.start()
        return self

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.draw()
            except Exception:
                pass
            self._stop.wait(self.interval)

    def _write(self, text: str) -> None:
        try:
            self.stream.write(text)
            self.stream.flush()
        except (OSError, ValueError, UnicodeEncodeError):
            pass

    def draw(self, final: bool = False) -> None:
        hb, suite, extra = self.source()
        now = time.time()
        with self.lock:
            if self.mode == "plain":
                key = ((hb or {}).get("lifecycle"), (hb or {}).get("step"), (suite or {}).get("index"))
                if final or key != self.last_plain[0] or now - self.last_plain[1] >= self.plain_every:
                    self._write(plain_line(hb, suite, now) + "\n")
                    self.last_plain = (key, now, None)
                return
            if self.mode != "fancy":
                return
            size = shutil.get_terminal_size((80, 30))
            frame = render(hb, suite, extra, size.columns, size.lines, self.unicode, self.color, now)
            if frame == self.last_frame and size.columns == self.last_cols and not final:
                return
            out = []
            if not self._cursor_hidden:
                out.append("\x1b[?25l")
                self._cursor_hidden = True
            if self.last_cols is not None and size.columns != self.last_cols and self.n_lines:
                out.append("\x1b[2J\x1b[H")          # window resized: old lines may have wrapped; start clean
            elif self.n_lines:
                out.append(f"\x1b[{self.n_lines}F")
            out.append("\n".join(line + "\x1b[K" for line in frame) + "\n\x1b[J")
            self._write("".join(out))
            self.n_lines = len(frame)
            self.last_frame = frame
            self.last_cols = size.columns
            self.frames_drawn += 1

    def print_above(self, lines) -> None:
        """Print persistent lines (run summaries) above the dashboard; the frame is redrawn below them."""
        if isinstance(lines, str):
            lines = [lines]
        with self.lock:
            if self.mode == "off":
                return
            if self.mode == "fancy" and self.n_lines:
                self._write(f"\x1b[{self.n_lines}F\x1b[J")
            text = "\n".join(lines)
            if not self.color:
                text = _ANSI_RE.sub("", text)
            self._write(text + "\n")
            self.n_lines = 0
            self.last_frame = None

    def stop(self, final_draw: bool = True) -> None:
        self._stop.set()
        if self._thread and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
        if final_draw and self.mode != "off":
            try:
                self.draw(final=True)
            except Exception:
                pass
        self._restore()

    def _restore(self) -> None:
        if self._cursor_hidden:
            self._write("\x1b[0m\x1b[?25h")
            self._cursor_hidden = False


def colorize(text: str, style: str, enabled: bool = True) -> str:
    return (ANSI.get(style, "") + text + ANSI["reset"]) if enabled and style else text


def box(lines: list[str], unicode: bool = True, color: bool = True, style: str = "green", width: int | None = None) -> list[str]:
    """A simple framed block (used for run summaries and ALL BENCHMARKS COMPLETED)."""
    ch = UNI if unicode else ASC
    cols = shutil.get_terminal_size((80, 30)).columns
    width = width or max(min(cols - 1, 80), 30)
    inner = width - 4
    out = [colorize(ch["tl"] + ch["h"] * (width - 2) + ch["tr"], style, color)]
    for line in lines:
        vis = visible_len(line)
        if vis > inner:
            line = _ANSI_RE.sub("", line)[:inner]
            vis = len(line)
        out.append(colorize(ch["v"], style, color) + " " + line + " " * (inner - vis) + " " + colorize(ch["v"], style, color))
    out.append(colorize(ch["bl"] + ch["h"] * (width - 2) + ch["br"], style, color))
    return out
