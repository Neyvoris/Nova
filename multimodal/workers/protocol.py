"""Worker side of the controller <-> worker protocol (stdlib only).

The controller writes one JSON object per line on the worker's stdin:
  {"op": "run", "job": {...}}   run one job (the job carries "cancel_file")
  {"op": "exit"}                 leave the process (frees all RAM and VRAM)
The worker answers with lines on stdout that start with PREFIX; anything else
it prints (diffusers, tqdm, warnings) is only logged by the controller:
  ready | stage(stage, detail) | progress(step, steps) | preview(path) |
  done(outputs, meta) | error(error, kind: cancelled|oom|error)
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback

PREFIX = "@@NOVA@@ "
_out = sys.stdout


class Cancelled(Exception):
    pass


def emit(ev: str, **fields) -> None:
    fields["ev"] = ev
    fields["t"] = time.time()
    _out.write(PREFIX + json.dumps(fields, ensure_ascii=False) + "\n")
    _out.flush()


def make_job_api(job: dict):
    cancel_file = job.get("cancel_file")

    def cancelled() -> bool:
        return bool(cancel_file and os.path.exists(cancel_file))

    def check():
        if cancelled():
            raise Cancelled()

    def stage(name, detail=""):
        emit("stage", job=job["id"], stage=name, detail=detail)
        check()

    def progress(step, steps, stage_name=None):
        emit("progress", job=job["id"], step=step, steps=steps, stage=stage_name)
        check()

    return cancelled, check, stage, progress


def classify(error: BaseException) -> str:
    if isinstance(error, Cancelled) or type(error).__name__ in ("Cancelled", "BlockCancelled"):
        return "cancelled"
    if type(error).__name__ in ("InsufficientVram", "SharedMemoryOversubscribed", "AttentionUnavailable"):
        return "resources"   # Round V9: a retry with the same settings cannot succeed
    text = f"{type(error).__name__} {error}".lower()
    if "out of memory" in text or "outofmemory" in text or "cuda error: out of memory" in text:
        return "oom"
    return "error"


def serve(run_job) -> None:
    """Main loop: run_job(job, api) -> (outputs, meta)."""
    emit("ready", pid=os.getpid())
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if msg.get("op") == "exit":
            break
        if msg.get("op") != "run":
            continue
        job = msg["job"]
        api = make_job_api(job)
        try:
            outputs, meta = run_job(job, api)
            emit("done", job=job["id"], outputs=outputs, meta=meta or {})
        except BaseException as error:  # noqa: BLE001 - report everything, keep serving
            kind = classify(error)
            emit("error", job=job["id"], error=f"{type(error).__name__}: {error}", kind=kind,
                 trace=traceback.format_exc()[-2000:] if kind == "error" else "")
            if kind == "oom":
                break  # a fresh process is the only reliable way back from a CUDA OOM
            if isinstance(error, KeyboardInterrupt):
                break
    emit("bye")
