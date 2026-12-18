"""Fake Nova chat bridge for model-free tests (no engine, no GPU).

  python fake_bridge.py serve --port P --dir D [--mode M]   run the fake bridge
  python fake_bridge.py start --port P --dir D --mode M     what nova-start.ps1 does: launch it, wait until ready

Behaves like chat\\nova_chat.py where the controller cares: /health, /metrics
(engine_info.spec_mode), /v1/chat/completions (canned JSON answer), POST /nova/stop
(refuses browser Origin; writes a chat snapshot file to D/states then exits).
Every call is appended to D/calls.jsonl, and a snapshot found in D/states at start
is "loaded" (moved to D/loaded) so tests can check the snapshot round trip.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def record(d: Path, **ev):
    with (d / "calls.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.time(), **ev}) + "\n")


def serve(port: int, d: Path, mode: str):
    d.mkdir(parents=True, exist_ok=True)
    (d / "states").mkdir(exist_ok=True)
    for snap in (d / "states").glob("*.snap"):
        (d / "loaded").mkdir(exist_ok=True)
        snap.replace(d / "loaded" / snap.name)
        record(d, ev="snapshot_loaded", name=snap.name)
    record(d, ev="start", mode=mode, pid=os.getpid())
    answer = os.environ.get("FAKE_BRIDGE_ANSWER", json.dumps(
        {"scene": "a red fox standing in fresh snow at dawn, cinematic", "motion": "the fox turns its head, snow falls"}))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                return self._send(200, {"status": "ready", "detail": "fake engine"})
            if self.path == "/metrics":
                return self._send(200, {"engine_info": {"spec_mode": mode}})
            self._send(404, {})

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/nova/stop":
                if self.headers.get("Origin"):
                    return self._send(403, {"error": "origin"})
                (d / "states" / f"chat-{int(time.time() * 1000)}.snap").write_text("kv", encoding="utf-8")
                record(d, ev="stop")
                self._send(200, {"stopping": True})
                threading.Thread(target=lambda: (time.sleep(0.2), os._exit(0)), daemon=True).start()
                return None
            if self.path == "/v1/chat/completions":
                record(d, ev="completion", user=body["messages"][-1]["content"][:200])
                return self._send(200, {"choices": [{"message": {"role": "assistant", "content": answer}}]})
            self._send(404, {})

    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


def start(port: int, d: Path, mode: str):
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(subprocess, "DETACHED_PROCESS", 0)
    subprocess.Popen([sys.executable, __file__, "serve", "--port", str(port), "--dir", str(d), "--mode", mode],
                     creationflags=flags, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                     stderr=subprocess.DEVNULL, close_fds=True)
    delay = float(os.environ.get("FAKE_BRIDGE_LOAD_SECONDS", "0"))
    time.sleep(delay)
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1).read()
            return 0
        except Exception:
            time.sleep(0.1)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["serve", "start"])
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--mode", default="off")
    a = ap.parse_args()
    if a.cmd == "serve":
        serve(a.port, Path(a.dir), a.mode)
    else:
        sys.exit(start(a.port, Path(a.dir), a.mode))
