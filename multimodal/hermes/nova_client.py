"""Tiny client for the Nova multimodal controller, shared by the Hermes plugins
(copied next to each plugin by install_hermes.py). Stdlib only."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

URL = os.environ.get("NOVA_MM_URL", "http://127.0.0.1:18800").rstrip("/")
NOT_RUNNING = ("The Nova multimodal controller is not running. Start it with "
               "Start-Nova-Multimodal.cmd in the Nova folder (it also starts Qwen4).")


class NovaError(Exception):
    def __init__(self, message, kind="provider_error"):
        super().__init__(message)
        self.kind = kind


def _call(method: str, path: str, body=None, timeout: float = 10):
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(URL + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        try:
            detail = json.loads(error.read().decode("utf-8")).get("error", "")
        except Exception:
            detail = str(error)
        raise NovaError(detail or str(error), "invalid_request" if error.code == 400 else "provider_error")
    except (urllib.error.URLError, ConnectionError, TimeoutError) as error:
        raise NovaError(f"{NOT_RUNNING} ({error})", "provider_unavailable")


def available(timeout: float = 0.5) -> bool:
    try:
        return bool(_call("GET", "/v1/health", timeout=timeout).get("ok"))
    except NovaError:
        return False


def submit(job: dict) -> dict:
    return _call("POST", "/v1/jobs", job)


def job(jid: str) -> dict:
    return _call("GET", f"/v1/jobs/{jid}")


def cancel(jid: str) -> dict:
    return _call("POST", f"/v1/jobs/{jid}/cancel", {})


def status() -> dict:
    return _call("GET", "/v1/status")


def media(kind=None, limit=10) -> list:
    q = f"?limit={int(limit)}" + (f"&kind={kind}" if kind else "")
    return _call("GET", "/v1/media" + q)


def run(job_req: dict, *, timeout: float | None = None, poll: float | None = None, on_progress=None) -> dict:
    """Submit and wait until the job is finished AND Qwen4 is back (the controller marks a job
    done only after the text model is restored, so Hermes can continue right away)."""
    timeout = timeout or float(os.environ.get("NOVA_MM_TIMEOUT", "7000"))
    poll = poll or float(os.environ.get("NOVA_MM_POLL", "2"))
    j = submit(job_req)
    deadline = time.time() + timeout
    last = None
    misses = 0
    while True:
        time.sleep(poll)
        try:
            j = job(j["id"])
            misses = 0
        except NovaError:
            misses += 1
            if misses > 30:
                raise
            continue
        if on_progress and (j.get("stage"), j.get("step")) != last:
            last = (j.get("stage"), j.get("step"))
            try:
                on_progress(j)
            except Exception:
                pass
        if j["status"] in ("done", "failed", "cancelled"):
            return wait_text(j, deadline)
        if time.time() > deadline:
            try:
                cancel(j["id"])
            except NovaError:
                pass
            raise NovaError(f"Nova job {j['id']} did not finish within {int(timeout)} s and was cancelled", "timeout")


def wait_text(j: dict, deadline: float) -> dict:
    """Media is delivered as soon as it exists; Qwen4 then loads again in the background. Hermes'
    next turn needs Qwen4, so return only once the controller has finished restoring it."""
    if os.environ.get("NOVA_MM_WAIT_TEXT", "1") == "0":
        return j
    end = min(deadline, time.time() + float(os.environ.get("NOVA_MM_TEXT_WAIT", "600")))
    while time.time() < end:
        try:
            t = status().get("text", {})
        except NovaError:
            return j
        if not t.get("released_by_controller") and t.get("state") not in ("starting", "stopping"):
            j["text_restored"] = t.get("state") == "ready"
            return j
        time.sleep(1)
    return j
