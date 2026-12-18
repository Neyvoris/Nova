"""Qwen4 text engine control through the existing Round 10.3 bridge (chat\\nova_chat.py).

Stopping goes through the bridge's own POST /nova/stop, which saves the open
chat's engine snapshot to chat\\states before exiting. Restarting uses the same
tools\\nova-start.ps1 launcher (and mode) the user runs; on the next request the
bridge loads the matching snapshot, so the Hermes conversation continues without
re-reading its whole context.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from common import NO_WINDOW, NOVA, kill_tree

SPEC_TO_MODE = {"off": "off", "none": "off", "lookup": "off", "dflash": "dflash", "auto": "auto"}


class TextManager:
    def __init__(self, cfg: dict, log, nova_off: Path | None = None):
        self.cfg = cfg
        self.url = cfg["text_url"].rstrip("/")
        self.log = log
        self.nova_off = nova_off or NOVA / "chat" / "NOVA_OFF"
        self.state = "unknown"          # ready | loading | stopped | stopping | starting | error | unknown
        self.mode = cfg.get("text_default_mode", "off")
        self.last_detail = ""
        self.last_load_seconds = None
        self.phase = "unknown"

    # ---------------------------------------------------------- probes
    def _get(self, path: str, timeout: float = 3.0):
        with urllib.request.urlopen(self.url + path, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def health(self) -> dict | None:
        try:
            return self._get("/health")
        except Exception:
            return None

    def is_up(self) -> bool:
        h = self.health()
        return bool(h and h.get("status") in ("ready", "loading", "busy"))

    def refresh(self) -> str:
        h = self.health()
        if h is None:
            if self.state not in ("starting", "stopping"):
                self.state = "stopped"
        else:
            self.state = "ready" if h.get("status") == "ready" else h.get("status", "unknown")
            self.phase = h.get("phase") or self.state
            self.last_detail = h.get("detail", "")
        return self.state

    def current_mode(self) -> str:
        try:
            info = self._get("/metrics").get("engine_info", {})
            return SPEC_TO_MODE.get(str(info.get("spec_mode", "off")).lower(), self.mode)
        except Exception:
            return self.mode

    # ---------------------------------------------------------- control
    def release(self) -> bool:
        """Stop Qwen4 (saving its chat snapshot). Returns True if it was running."""
        if not self.is_up():
            self.state = "stopped"
            return False
        self.mode = self.current_mode()
        self.log(f"text: stopping Qwen4 (mode {self.mode}) to free the GPU; the bridge saves the chat snapshot")
        self.state = "stopping"
        try:
            req = urllib.request.Request(self.url + "/nova/stop", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=10).read()
        except Exception as error:
            self.log("text: /nova/stop failed:", error)
        deadline = time.time() + self.cfg["text_stop_timeout"]
        while time.time() < deadline and self.health() is not None:
            time.sleep(0.5)
        self._kill_leftovers()
        self.state = "stopped"
        return True

    def _kill_leftovers(self):
        """An engine left without its bridge would keep ~7 GB of VRAM."""
        if os.name != "nt" or not self.cfg.get("kill_leftover_engine", True):
            return
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq nova_serve.exe", "/FO", "CSV", "/NH"],
                             capture_output=True, text=True, creationflags=NO_WINDOW).stdout
        for line in out.splitlines():
            parts = [p.strip('"') for p in line.split('","')]
            if len(parts) > 1 and parts[1].isdigit():
                self.log(f"text: killing leftover nova_serve.exe PID {parts[1]}")
                kill_tree(int(parts[1]))

    def restore(self, mode: str | None = None) -> bool:
        if self.is_up():
            self.state = "ready"
            return True
        if self.nova_off.exists():
            self.log("text: chat\\NOVA_OFF exists, not starting Qwen4")
            self.state = "stopped"
            return False
        mode = mode or self.mode
        cmd = [c.replace("{mode}", mode) for c in self.cfg["text_start"]]
        self.log(f"text: restoring Qwen4 ({mode})")
        self.state = "starting"
        t0 = time.time()
        env = dict(os.environ, NOVA_NO_PAUSE="1", NOVA_RESTORE_STARTED=str(t0))  # bridge reports swap time
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=self.cfg["text_start_timeout"],
                                  env=env, creationflags=NO_WINDOW, encoding="utf-8", errors="replace")
            ok = proc.returncode == 0
            if not ok:
                self.log("text: start failed:", (proc.stdout or "")[-600:], (proc.stderr or "")[-300:])
        except subprocess.TimeoutExpired:
            ok = False
            self.log("text: start timed out")
        deadline = time.time() + 30
        while ok and time.time() < deadline:
            h = self.health()
            if h and h.get("status") == "ready":
                break
            time.sleep(0.5)
        self.refresh()
        ok = self.state == "ready"
        if ok:
            self.prepare()
        self.last_load_seconds = round(time.time() - t0, 1)
        self.log(f"text: Qwen4 {'ready' if ok else 'NOT ready'} after {self.last_load_seconds} s")
        if not ok:
            self.state = "error"
        return ok

    def prepare(self) -> None:
        """Ask the bridge to restore the latest chat snapshot and warm up now (non-blocking endpoint;
        older bridges without it just load the snapshot on the next request)."""
        try:
            req = urllib.request.Request(self.url + "/nova/prepare", data=b"{}", method="POST",
                                         headers={"Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=5).read()
            self.log("text: /nova/prepare sent")
        except Exception:
            pass

    # ---------------------------------------------------------- prompt help
    def complete(self, system: str, user: str, max_tokens: int = 400, timeout: float = 120) -> str | None:
        """One short non-streaming request to Qwen4 (only while it is loaded)."""
        if not self.is_up():
            return None
        body = json.dumps({"model": "qwen4", "stream": False, "max_tokens": max_tokens, "temperature": 0.3,
                           "messages": [{"role": "system", "content": system},
                                        {"role": "user", "content": user}]}).encode("utf-8")
        req = urllib.request.Request(self.url + "/v1/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
        except (urllib.error.URLError, KeyError, ValueError, TimeoutError) as error:
            self.log("text: prompt helper failed:", error)
            return None
