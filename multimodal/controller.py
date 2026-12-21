"""Nova multimodal controller: one owner for the 8 GB GPU.

  text  -> Qwen4 (Round 10.3 engine through chat\\nova_chat.py, port 18790)
  image -> Qwen Image 2.1 Uncensored Omni worker   (multimodal\\workers\\image_worker.py)
  video -> Wan 2.2 I2V A14B Uncensored worker        (multimodal\\workers\\video_worker.py)

Jobs queue here; the scheduler gives the GPU to exactly one of them at a time.
Before a media job it stops Qwen4 through the bridge (which saves the chat
snapshot), runs the job in a worker process, and when the queue is empty ends
the worker (all its RAM/VRAM goes back to Windows) and starts Qwen4 again in
the same mode. The next request in the same chat reloads the saved snapshot.

HTTP API on 127.0.0.1:18800 (stdlib only, no model code in this process):
  GET  /v1/health | /v1/status | /v1/jobs | /v1/jobs/<id> | /v1/media | /v1/media/<id> | /v1/media/<id>/file
  POST /v1/jobs                {"kind": image|edit|video|chain, "prompt": ..., ...}
  POST /v1/jobs/<id>/cancel
  POST /v1/text/restore | /v1/text/release | /v1/shutdown
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import queue
import random
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prompts  # noqa: E402
WAN_TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(WAN_TOOLS))
import wan_live  # noqa: E402
from common import (DATA, NO_WINDOW, Log, atomic_write_json, decode_event, gpu, guess_aspect,  # noqa: E402
                    image_size, kill_tree, load_config, process_alive, ram, video_size)
from media import MediaStore  # noqa: E402
from textmgr import TextManager  # noqa: E402
import video_guard  # noqa: E402  (Round V9: crash-loop guard, heartbeat, stall detection)

KINDS = ("image", "edit", "video", "chain")
WORKER_FOR = {"image": "image", "edit": "image", "frame": "image", "video": "video"}
FINAL = ("done", "failed", "cancelled")


class JobError(Exception):
    def __init__(self, message, kind="error"):
        super().__init__(message)
        self.kind = kind


# =================================================================== workers
class Worker:
    """One worker process speaking the line protocol in workers\\protocol.py."""

    def __init__(self, kind: str, cmd: list[str], env: dict, log, log_dir: Path):
        self.kind, self.cmd, self.env, self.log = kind, cmd, env, log
        self.events: queue.Queue = queue.Queue()
        self.tail = deque(maxlen=60)
        self.log_path = log_dir / f"worker-{kind}.log"
        self.proc = None
        self.started = None
        self.ready_seconds = None

    def start(self, timeout: float) -> None:
        self.log(f"worker: starting {self.kind}: {' '.join(self.cmd[-2:])}")
        self.started = time.time()
        flags = NO_WINDOW | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        self.proc = subprocess.Popen(self.cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, env=self.env, creationflags=flags,
                                     text=True, encoding="utf-8", errors="replace", bufsize=1)
        threading.Thread(target=self._read, daemon=True, name=f"worker-{self.kind}-reader").start()
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                ev = self.events.get(timeout=0.5)
            except queue.Empty:
                if not self.alive():
                    raise JobError(f"{self.kind} worker exited while starting (code {self.proc.returncode}): "
                                   + " | ".join(list(self.tail)[-5:]), "crash")
                continue
            if ev.get("ev") == "ready":
                self.ready_seconds = round(time.time() - self.started, 1)
                self.log(f"worker: {self.kind} ready, PID {self.proc.pid}, {self.ready_seconds} s")
                return
        self.kill()
        raise JobError(f"{self.kind} worker did not start within {timeout} s", "timeout")

    def _read(self):
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} start {self.kind}\n")
            for line in self.proc.stdout:
                ev = decode_event(line)
                if ev is not None:
                    self.events.put(ev)
                    if ev.get("ev") in ("error",):
                        f.write(line)
                    continue
                text = line.rstrip()
                if text:
                    self.tail.append(text[-300:])
                    f.write(text + "\n")
                    f.flush()
        self.events.put({"ev": "_eof"})

    def alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    @property
    def pid(self):
        return self.proc.pid if self.proc else None

    def send(self, obj) -> None:
        self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
        self.proc.stdin.flush()

    def stop(self, grace: float = 20) -> None:
        if not self.alive():
            return
        try:
            self.send({"op": "exit"})
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=grace)
        except subprocess.TimeoutExpired:
            self.kill()
        self.log(f"worker: {self.kind} stopped")

    def kill(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.log(f"worker: killing {self.kind} PID {self.proc.pid} (process tree)")
            kill_tree(self.proc.pid)
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                pass


# =================================================================== controller
class Controller:
    def __init__(self, cfg: dict, data: Path = DATA, text: TextManager | None = None):
        self.cfg = cfg
        self.data = data
        data.mkdir(parents=True, exist_ok=True)
        (data / "logs").mkdir(exist_ok=True)
        self.log = Log(data / "logs" / "controller.log")
        self.media = MediaStore(data)
        self.text = text or TextManager(cfg, self.log)
        self.lock = threading.RLock()
        self.text_lock = threading.Lock()
        self.wake = threading.Condition(self.lock)
        self.jobs: dict[str, dict] = {}
        self.worker: Worker | None = None
        self.owner = "none"
        self.resources = {}
        self.stats = self._load_json(data / "stats.json", {})
        self.state = self._load_json(data / "state.json", {})
        self.stopping = False
        self.events = deque(maxlen=200)
        self.text_active = 0                 # chat requests passing through the proxy right now
        self.last_text_use = time.time()
        self.wake_lock = threading.Lock()    # one Qwen4 start for many waiting chat requests
        self._load_jobs()

    # ------------------------------------------------------------ persistence
    @staticmethod
    def _load_json(path: Path, default):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return default

    def _save(self):
        with self.lock:
            keep = sorted(self.jobs.values(), key=lambda j: j["created"])[-300:]
            atomic_write_json(self.data / "jobs.json", keep)
            atomic_write_json(self.data / "state.json", self.state)

    def _load_jobs(self):
        for job in self._load_json(self.data / "jobs.json", []):
            self.jobs[job["id"]] = job

    def note(self, text: str):
        self.events.append({"t": time.time(), "text": text})
        self.log(text)

    @staticmethod
    def _open_attempt(job, wkind):
        hist = job.setdefault("attempt_history", [])
        hist.append({"attempt": job.get("attempts"), "worker": wkind, "started": time.time(), "outcome": "running"})
        del hist[:-10]

    @staticmethod
    def _close_attempt(job, outcome, error=None, kind=None, extra=None):
        hist = job.get("attempt_history") or []
        if not hist or hist[-1].get("outcome") != "running":
            hist.append({"attempt": job.get("attempts"), "started": job.get("started"), "outcome": "running"})
            job["attempt_history"] = hist
        rec = hist[-1]
        rec.update(outcome=outcome, ended=time.time())
        if error:
            rec["error"] = str(error)[:500]
        if kind:
            rec["kind"] = kind
        if extra:
            rec.update(extra)

    # ------------------------------------------------------------ recovery
    def recover(self):
        """After a crash or restart: kill orphaned workers, requeue interrupted jobs, give Qwen4 back."""
        pid = self.state.get("worker_pid")
        if pid and process_alive(pid):
            self.note(f"recovery: killing orphaned {self.state.get('worker_kind')} worker PID {pid}")
            kill_tree(pid)
        self.state["worker_pid"] = None
        for job in self.jobs.values():
            if job["status"] == "finalizing":
                job.update(status="done", finished=time.time())
            elif job["status"] == "running":
                job["attempts"] = job.get("attempts", 0)
                decision = video_guard.recovery_decision(
                    job, self.cfg["max_attempts"],
                    allow_requeue=self.cfg.get("video", {}).get("requeue_after_restart", True)
                    if job["kind"] in ("video", "chain") else True)
                self._close_attempt(job, "interrupted", decision["reason"], decision["kind"],
                                    {"gpu_events": decision["events"][:10]} if decision["events"] else None)
                if decision["requeue"]:
                    job.update(status="queued", stage="requeued after controller restart", step=None)
                    self.note(f"recovery: job {job['id']} requeued")
                else:
                    job.update(status="failed", error=decision["reason"], error_kind=decision["kind"],
                               finished=time.time(), stage="failed")
                    self.note(f"recovery: job {job['id']} NOT requeued: {decision['reason']}")
        self._save()
        if self.state.get("text_released") and not self._pending():
            self.note("recovery: the controller had taken the GPU from Qwen4; restoring it")
            threading.Thread(target=self._restore_text, daemon=True).start()

    # ------------------------------------------------------------ jobs
    def _pending(self):
        return [j for j in self.jobs.values() if j["status"] == "queued"]

    def submit(self, req: dict) -> dict:
        job = self.validate(req)
        with self.lock:
            self.jobs[job["id"]] = job
            self._save()
            self.wake.notify_all()
        self.note(f"job {job['id']} queued: {job['kind']} '{job['prompt'][:60]}'")
        return job

    def validate(self, req: dict) -> dict:
        kind = str(req.get("kind", "")).lower()
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}")
        prompt = req.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt is required")
        if len(prompt) > 6000:
            raise ValueError("prompt is longer than 6000 characters")
        images = req.get("images") or []
        if isinstance(images, str):
            images = [images]
        if not isinstance(images, list) or len(images) > 4 or not all(isinstance(x, str) for x in images):
            raise ValueError("images must be a list of up to 4 references")
        if kind in ("edit", "video") and not images:
            raise ValueError(f"{kind} needs an input image (images[0]): a path, media id or 'last'")
        seed = req.get("seed")
        seed = random.randint(0, 2 ** 31 - 1) if seed in (None, "", -1) else int(seed)
        frames = int(req.get("frames") or self.cfg["video"]["frames"])
        if not 5 <= frames <= 129:
            raise ValueError("frames must be between 5 and 129")
        for key in ("width", "height"):
            if req.get(key) is not None and not 256 <= int(req[key]) <= 2048:
                raise ValueError(f"{key} must be between 256 and 2048")
        jid = time.strftime("%m%d-%H%M%S-") + uuid.uuid4().hex[:4]
        return {
            "id": jid, "kind": kind, "status": "queued", "prompt": prompt.strip(),
            "negative": req.get("negative") or "", "images": images, "aspect": req.get("aspect") or "",
            "resolution": req.get("resolution") or "", "width": req.get("width"), "height": req.get("height"),
            "seed": seed, "frames": frames, "fps": int(req.get("fps") or self.cfg["video"]["fps"]),
            "steps": req.get("steps"), "quality": req.get("quality") or "turbo",
            "speed_profile": self._speed_profile(req.get("speed_profile")),
            "quality_pref": req.get("quality_pref") if req.get("quality_pref") in ("exact", "balanced", "fast")
            else None,
            "enhance": req.get("enhance"), "source": req.get("source") or "api",
            "mock": req.get("mock"), "created": time.time(), "attempts": 0, "stage": "queued",
            "outputs": [], "media": [], "events": [],
        }

    SPEED_PROFILES = ("quality", "balanced", "turbo-fp8", "auto", "v19.1", "v19.1-exact",
                      "v19.2-native", "v19.2-highres", "v19.2-sparse", "v19.2-interpolation", "v19.2-turbo", "v19.2-auto", "v19.3-balanced", "v19.4-restore", "v19.4-control",
                      "v19.5-quality", "v19.5-balanced", "v19.5-fast")

    def _speed_profile(self, value):
        """Round V11: None -> config default at plan time; aliases as in tools\\wan_profiles.py."""
        if value in (None, ""):
            return None
        v = {"turbo": "turbo-fp8", "fp8": "turbo-fp8", "exact": "quality", "default": "quality",
             "v19": "v19.1", "v19-1": "v19.1", "v19_1": "v19.1"}.get(
            str(value).lower(), str(value).lower())
        if v not in self.SPEED_PROFILES:
            raise ValueError(f"speed_profile must be one of {self.SPEED_PROFILES}")
        return v

    def get(self, jid: str) -> dict | None:
        with self.lock:
            job = self.jobs.get(jid)
            return dict(job) if job else None

    def cancel(self, jid: str) -> dict:
        with self.lock:
            job = self.jobs.get(jid)
            if not job:
                raise KeyError(jid)
            if job["status"] == "queued":
                job.update(status="cancelled", finished=time.time(), stage="cancelled before start")
                self.note(f"job {jid} cancelled (was queued)")
            elif job["status"] == "running":
                job["cancel_requested"] = time.time()
                cf = job.get("cancel_file")
                if cf:
                    Path(cf).parent.mkdir(parents=True, exist_ok=True)
                    Path(cf).write_text("cancel", encoding="utf-8")
                self.note(f"job {jid} cancel requested")
            self._save()
            self.wake.notify_all()
            return dict(job)

    # ------------------------------------------------------------ scheduler
    def run_forever(self):
        self.recover()
        threading.Thread(target=self._sample_loop, daemon=True, name="resources").start()
        threading.Thread(target=self._idle_loop, daemon=True, name="idle-unload").start()
        while not self.stopping:
            with self.lock:
                pending = sorted(self._pending(), key=lambda j: j["created"])
                if not pending:
                    self.wake.wait(timeout=1.0)
                    continue
                job = pending[0]
                job.update(status="running", started=time.time(), stage="preparing")
                job["attempts"] = job.get("attempts", 0) + 1
                self._save()
            try:
                self._run(job)
            except Exception as error:  # never let one job kill the scheduler
                self.log("scheduler: unexpected error", repr(error))
                with self.lock:
                    job.update(status="failed", error=f"controller error: {error}", finished=time.time())
            self._after_job()

    def _after_job(self):
        """Deliver finished jobs at once; release the worker; give the GPU back to Qwen4 in the background
        when nothing else is queued (the Hermes client waits for Qwen4 itself, see nova_client.run)."""
        with self.lock:
            nxt = sorted(self._pending(), key=lambda j: j["created"])
            finished = [j for j in self.jobs.values() if j["status"] == "finalizing"]
            for j in finished:
                j.update(status="done" if j.get("outputs") else "failed", finished=time.time())
            self._save()
        nxt_kind = nxt[0]["kind"] if nxt else None
        need = WORKER_FOR["frame"] if nxt_kind == "chain" else WORKER_FOR.get(nxt_kind)
        if self.worker and need != self.worker.kind:
            self._stop_worker()
        if nxt:
            return  # more media work waits: Qwen4 stays unloaded
        if self.state.get("text_released"):
            ids = [j["id"] for j in finished]
            threading.Thread(target=self._restore_and_mark, args=(ids,), daemon=True, name="restore").start()
        else:
            self.owner = "text" if self.text.state == "ready" else "none"

    def _restore_and_mark(self, ids):
        ok = self._restore_text()
        with self.lock:
            for jid in ids:
                if jid in self.jobs:
                    self.jobs[jid]["text_restored"] = ok
            self._save()

    def _restore_text(self) -> bool:
        with self.text_lock:
            return self._restore_text_locked()

    def _restore_text_locked(self) -> bool:
        policy = self.cfg.get("restore_text", "if_was_running")
        if policy == "never":
            self.state["text_released"] = False
            return False
        self.owner = "text-loading"
        need = float(self.cfg.get("min_free_vram_gb", 0) or 0)
        if need and self.state.get("worker_kind") is None:
            free = video_guard.wait_vram_released(gpu, need, timeout=10)
            if free is not None and free < need:
                self.note(f"text: only {free} GB VRAM free 10 s after the media worker ended; starting Qwen4 anyway")
        ok = self.text.restore(self.state.get("text_mode"))
        self.state["text_released"] = False if ok or self.text.nova_off.exists() else True
        self.owner = "text" if ok else "none"
        self._save()
        return ok

    def _take_gpu(self, kind: str):
        if self.owner in ("image", "video"):
            return
        with self.text_lock:  # waits for a Qwen4 restore still in progress, then unloads it again
            self._take_gpu_locked(kind)

    def _take_gpu_locked(self, kind: str):
        was_up = self.text.release()
        if was_up or self.cfg.get("restore_text") == "always":
            self.state.update(text_released=True, text_mode=self.text.mode)
            self._save()
            if was_up:
                self.note(f"GPU: Qwen4 unloaded for {kind} (snapshot saved by the bridge)")
        need = float(self.cfg.get("min_free_vram_gb", 0) or 0)
        if need:
            deadline = time.time() + 30
            while True:
                g = gpu()
                if "error" in g or g.get("vram_free_gb", 99) >= need:
                    break
                if time.time() > deadline:
                    raise JobError(f"only {g.get('vram_free_gb')} GB VRAM free (another program holds the GPU); "
                                   f"{need} GB needed", "gpu_busy")
                time.sleep(2)

    def _ensure_worker(self, kind: str):
        if self.worker and self.worker.kind == kind and self.worker.alive():
            return self.worker
        self._stop_worker()
        cmd = self.cfg["workers"][kind]
        env = dict(os.environ, UV_CACHE_DIR=self.cfg["uv_cache"], PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8",
                   HF_HUB_OFFLINE="1")
        self.worker = Worker(kind, cmd, env, self.log, self.data / "logs")
        self.owner = f"{kind}-loading"
        self.worker.start(self.cfg["worker_start_timeout"])
        self.state.update(worker_pid=self.worker.pid, worker_kind=kind)
        self._save()
        self.owner = kind
        return self.worker

    def _stop_worker(self):
        if self.worker:
            self.worker.stop(self.cfg["cancel_grace"])
            self.worker = None
            self.state.update(worker_pid=None, worker_kind=None)
            self._save()
            self.owner = "none"

    # ------------------------------------------------------------ one job
    def _out_path(self, job, suffix, tag=""):
        day = time.strftime("%Y%m%d")
        return str(self.data / "media" / day / f"{job['id']}{tag}{suffix}")

    def _prepare(self, job):
        """Resolve inputs, pick sizes and (while Qwen4 is still loaded) let it write the generation prompts."""
        refs, ids = [], []
        want = "image"
        for ref in job["images"]:
            path, mid = self.media.resolve(ref, want)
            refs.append(path)
            if mid:
                ids.append(mid)
        job["resolved_images"], job["parents"] = refs, ids
        policy = job.get("enhance")
        if policy is None:
            policy = self.cfg["enhance_prompts"]
        policy = {True: "all", False: "off"}.get(policy, policy)
        text_up = self.text.is_up()
        job["frame_prompt"] = job["motion_prompt"] = job["prompt"]
        if job["kind"] == "chain" and policy in ("chain", "all") and text_up:
            job["stage"] = "Qwen4 writes scene and motion prompts"
            scene, motion, used = prompts.split_scene_motion(self.text, job["prompt"])
            job.update(frame_prompt=scene, motion_prompt=motion, prompt_by_qwen4=used)
        elif policy == "all" and text_up and prompts.needs_rewrite(job["prompt"]):
            job["stage"] = "Qwen4 rewrites the prompt"
            kind = {"chain": "video"}.get(job["kind"], job["kind"])
            new, used = prompts.rewrite(self.text, kind, job["prompt"])
            job.update(frame_prompt=new, motion_prompt=new, prompt_by_qwen4=used)
        aspect = job["aspect"] or guess_aspect(job["prompt"], "16:9" if job["kind"] in ("video", "chain") else "1:1")
        job["aspect"] = aspect
        if job["kind"] in ("video", "chain"):
            w, h = video_size(aspect, job["resolution"] or "480p")
            job["width"], job["height"] = int(job["width"] or w), int(job["height"] or h)

    def _image_task(self, job, kind, prompt, images, out, width=None, height=None):
        icfg = self.cfg["image"]
        turbo = job["quality"] != "full" and icfg["turbo"]
        task = {"kind": kind, "prompt": prompt, "negative": job["negative"], "images": images, "out": out,
                "seed": job["seed"], "turbo": turbo, "steps": job["steps"] or (icfg["steps"] if turbo else
                                                                               icfg["full_steps"]),
                "cfg": None if turbo else icfg["full_cfg"], "offload": job.get("offload") or icfg["mode"],
                "resolution": icfg["edit_resolution"] if images else icfg["resolution"], "mock": job.get("mock")}
        if width and height:
            task.update(width=width, height=height)
        elif not images:
            task["width"], task["height"] = image_size(job["aspect"], icfg["resolution"])
        return task

    def _plan(self, job):
        k = job["kind"]
        if k in ("image", "edit"):
            return [("image", self._image_task(job, k, job["frame_prompt"], job["resolved_images"],
                                               self._out_path(job, ".png")))]
        vcfg = self.cfg["video"]
        video = {"kind": "video", "prompt": job["motion_prompt"], "negative": job["negative"] or None,
                 "width": job["width"], "height": job["height"], "frames": job["frames"], "fps": job["fps"],
                 "seed": job["seed"], "lightx2v": job["quality"] != "full" and vcfg["lightx2v"],
                 "steps": job["steps"], "blocks_per_group": vcfg["blocks_per_group"],
                 "fp8_matmul": vcfg["fp8_matmul"], "out": self._out_path(job, ".mp4"), "mock": job.get("mock"),
                 "engine_args": list(vcfg.get("engine_args") or []),
                 "speed_profile": job.get("speed_profile") or vcfg.get("speed_profile", "quality"),
                 "quality_pref": job.get("quality_pref") or vcfg.get("quality_pref", "exact")}
        if k == "video":
            video["image"] = job["resolved_images"][0]
            return [("video", video)]
        frame = self._out_path(job, ".png", "-frame")
        video["image"] = frame
        return [("image", self._image_task(job, "frame", job["frame_prompt"], [], frame,
                                           job["width"], job["height"])), ("video", video)]

    def _run(self, job):
        t0 = time.time()
        try:
            self._prepare(job)
            plan = self._plan(job)
        except (ValueError, OSError) as error:
            job.update(status="failed", error=str(error), finished=time.time(), stage="invalid input")
            self.note(f"job {job['id']} failed: {error}")
            return
        job["plan"] = [kind for kind, _ in plan]
        attempt_mode = None
        try:
            for index, (wkind, task) in enumerate(plan):
                job["part"] = index + 1
                while True:
                    try:
                        if attempt_mode:
                            task["offload"] = attempt_mode
                        if job.get("cancel_requested"):
                            raise JobError("cancelled", "cancelled")
                        self._take_gpu(wkind)
                        outputs, meta = self._run_task(job, wkind, task)
                        self._close_attempt(job, "done")
                        break
                    except JobError as error:
                        if error.kind == "cancelled":
                            self._close_attempt(job, "cancelled")
                            raise
                        allowed, why, gev = video_guard.retry_allowed(
                            job, error.kind, (job.get("attempt_history") or [{}])[-1].get("started") or t0)
                        self._close_attempt(job, "failed", error, error.kind,
                                            {"gpu_events": gev[:10]} if gev else None)
                        if gev:
                            error.kind = "gpu_failure"
                        retry = (job["attempts"] < self.cfg["max_attempts"] and allowed
                                 and error.kind in ("oom", "crash", "error", "timeout"))
                        if not retry:
                            if why:
                                job["failure_reason"] = why
                                self.note(f"job {job['id']}: not retried: {why}")
                            raise
                        job["attempts"] += 1
                        if wkind == "image" and task.get("offload") != "sequential":
                            attempt_mode = "sequential"
                        self.note(f"job {job['id']}: {error.kind} ({error}); retrying"
                                  + (" with sequential offload" if attempt_mode else ""))
                        self._stop_worker()
                for out in outputs:
                    mkind = "video" if out.lower().endswith((".mp4", ".webm", ".mov")) else "image"
                    item = self.media.add(out, mkind, prompt=task["prompt"], job=job["id"],
                                          parents=job.get("parents", []), meta=meta)
                    if task.get("kind") == "frame":
                        job["frame"] = item["id"]
                        job["parents"] = [item["id"]]
                    else:
                        job["outputs"].append(out)
                        job["media"].append(item["id"])
                job.setdefault("meta", {})[wkind] = meta
            job.update(status="finalizing", stage="done", seconds=round(time.time() - t0, 1))
            self.note(f"job {job['id']} finished in {job['seconds']} s: {', '.join(job['media'])}")
            self._learn(job)
        except JobError as error:
            status = "cancelled" if error.kind == "cancelled" else "failed"
            job.update(status=status, error=None if status == "cancelled" else str(error),
                       error_kind=error.kind, finished=time.time(), stage=status)
            self.note(f"job {job['id']} {status}: {error}")
            if error.kind in ("cancelled", "oom", "crash", "timeout", "stall", "gpu_failure", "resources") \
                    and self.worker:
                self._stop_worker()
        finally:
            try:
                (self.data / "cancel" / f"{job['id']}.cancel").unlink()
            except OSError:
                pass
            self._save()

    def _run_task(self, job, wkind, task):
        task["id"] = job["id"]
        cancel_file = self.data / "cancel" / f"{job['id']}.cancel"
        job["cancel_file"] = task["cancel_file"] = str(cancel_file)
        if job.get("cancel_requested"):
            raise JobError("cancelled", "cancelled")
        w = self._ensure_worker(wkind)
        job.update(stage=f"{wkind}: starting", step=None, steps=None, stage_started=time.time())
        self._open_attempt(job, wkind)
        attempt_started = time.time()
        vcfg = self.cfg.get("video", {})
        hb_file = video_guard.heartbeat_path(task.get("out")) if wkind == "video" else None
        if hb_file:
            try:
                hb_file.unlink()          # a stale heartbeat of an earlier attempt must not count
            except OSError:
                pass
        next_hb = 0.0
        w.send({"op": "run", "job": task})
        timeout = self.cfg["job_timeout"].get(job["kind"], 3600)
        deadline = time.time() + timeout
        while True:
            try:
                ev = w.events.get(timeout=0.5)
            except queue.Empty:
                ev = None
            now = time.time()
            if hb_file and now >= next_hb:
                next_hb = now + 5
                hb = video_guard.read_heartbeat(hb_file)
                if hb:
                    with self.lock:
                        job["heartbeat"] = video_guard.summarize_heartbeat(hb)
                        job["block"], job["blocks"] = hb.get("block"), hb.get("blocks")
                why = video_guard.stall_reason(hb, attempt_started, now, float(vcfg.get("stall_seconds", 1200)),
                                               float(vcfg.get("no_heartbeat_seconds", 900)))
                if why and vcfg.get("stall_action", "kill") == "kill":
                    w.kill()
                    raise JobError(f"video worker stalled: {why}", "stall")
            if ev is None:
                if job.get("cancel_requested") and now - job["cancel_requested"] > self.cfg["cancel_grace"]:
                    w.kill()
                    raise JobError("cancelled (worker killed after the grace period)", "cancelled")
                if not w.alive():
                    raise JobError(f"{wkind} worker crashed (code {w.proc.returncode}): "
                                   + " | ".join(list(w.tail)[-4:]), "crash")
                if now > deadline:
                    w.kill()
                    raise JobError(f"{wkind} job exceeded {timeout} s", "timeout")
                continue
            kind = ev.get("ev")
            if kind == "_eof":
                continue
            with self.lock:
                if kind == "stage":
                    self._close_stage(job, now)
                    job.update(stage=f"{wkind}: {ev['stage']}", stage_key=f"{wkind}:{ev['stage']}",
                               stage_detail=ev.get("detail", ""), stage_started=now, step=None, steps=None)
                    job["events"].append({"t": now, "stage": ev["stage"], "detail": ev.get("detail", "")})
                elif kind == "progress":
                    if job.get("step") is None:
                        job["denoise_started"] = now
                    job.update(step=ev["step"], steps=ev["steps"], step_time=now)
                elif kind == "preview":
                    job["preview"] = ev.get("path")
                elif kind == "done":
                    self._close_stage(job, now)
                    return ev.get("outputs", []), ev.get("meta", {})
                elif kind == "error":
                    if ev.get("trace"):
                        self.log(f"job {job['id']} worker trace:\n{ev['trace']}")
                    raise JobError(ev.get("error", "worker error"), ev.get("kind", "error"))
                elif kind == "bye":
                    pass

    # ------------------------------------------------------------ estimates
    def _close_stage(self, job, now):
        key = job.get("stage_key")
        if key and job.get("stage_started"):
            job.setdefault("timings", {})[key] = round(now - job["stage_started"], 1)

    def _learn(self, job):
        for key, seconds in (job.get("timings") or {}).items():
            old = self.stats.get(key)
            self.stats[key] = round(seconds if old is None else 0.7 * old + 0.3 * seconds, 1)
        atomic_write_json(self.data / "stats.json", self.stats)

    def eta(self, job) -> float | None:
        if job["status"] != "running":
            return None
        now = time.time()
        rest = 0.0
        hb = job.get("heartbeat") or {}
        beta = video_guard.block_eta(job, job.get("heartbeat"), self.stats) if job.get("heartbeat") else None
        if hb.get("eta_s") is not None and str(job.get("stage", "")).startswith("video"):
            rest += float(hb["eta_s"])       # Round V15: the worker's own estimate (measured steps + VAE)
        elif beta is not None:
            rest += beta
        elif job.get("step") and job.get("steps") and job.get("denoise_started"):
            per = (job["step_time"] - job["denoise_started"]) / max(job["step"], 1)
            rest += per * (job["steps"] - job["step"])
        else:
            avg = self.stats.get(job.get("stage_key", ""))
            if avg:
                rest += max(avg - (now - job.get("stage_started", now)), 0)
        order = {"image": ["image:text_encoder", "image:load_transformer", "image:denoise"],
                 "video": ["video:text_encoder", "video:load_high", "video:denoise", "video:load_low",
                           "video:decode"]}
        seen = False
        for wkind in (job.get("plan") or [])[max(job.get("part", 1) - 1, 0):]:
            for key in order.get(wkind, []):
                if seen and key in self.stats:
                    rest += self.stats[key]
                if key == job.get("stage_key"):
                    seen = True
            seen = True
        return round(rest, 1) if rest else None

    # ------------------------------------------------------------ status
    def _sample_loop(self):
        while not self.stopping:
            if self.cfg.get("probe_resources", True):
                self.resources = {"ram": ram(), "gpu": gpu(), "t": time.time()}
            if self.owner in ("none", "text") and not self.worker:
                self.text.refresh()
                # Qwen4 may already be running when the controller starts (or be started by hand).
                self.owner = "text" if self.text.state == "ready" else "none"
            time.sleep(2)

    # ------------------------------------------------------------ idle unload / wake on request
    def _media_busy(self) -> bool:
        with self.lock:
            return any(j["status"] in ("queued", "running", "finalizing") for j in self.jobs.values())

    def _idle_loop(self):
        """Unload Qwen4 after idle_unload_seconds without chat traffic; a new chat request loads it again."""
        while not self.stopping:
            time.sleep(2)
            idle = float(self.cfg.get("idle_unload_seconds") or 0)
            if idle <= 0 or self.owner != "text" or self.text_active or self._media_busy():
                continue
            if self.state.get("text_released") or time.time() - self.last_text_use < idle:
                continue
            h = self.text.health() or {}
            if h.get("busy") or h.get("status") != "ready" or h.get("phase") not in (None, "ready"):
                self.last_text_use = time.time()   # the bridge is working (direct client, restore, warm-up)
                continue
            with self.text_lock:
                if self.text_active or self._media_busy() or time.time() - self.last_text_use < idle:
                    continue
                self.note(f"text: Qwen4 idle for {int(idle)} s, unloading it (chat snapshot saved); "
                          "the next chat request loads it again")
                if self.text.release():
                    self.state.update(idle_unloaded=True, text_mode=self.text.mode)
                    self.owner = "none"
                    self._save()

    def ensure_text(self, timeout: float = 7200) -> bool:
        """Called for each proxied chat request: wait for media work, then start Qwen4 if it is unloaded."""
        deadline = time.time() + timeout
        self.last_text_use = time.time()
        while self._media_busy() or self.owner.endswith("loading") or self.owner in ("image", "video"):
            if time.time() > deadline:
                return False
            time.sleep(0.5)
        if self.text.is_up():
            return True
        with self.wake_lock:
            if self.text.is_up():
                return True
            self.note("text: chat request arrived while Qwen4 was unloaded; loading it")
            with self.text_lock:
                self.state["text_released"] = True       # reuse the normal restore path (same mode)
                ok = self._restore_text_locked()
            self.state["idle_unloaded"] = not ok
            self._save()
            self.last_text_use = time.time()
            return ok

    def public_job(self, job, brief=False):
        keys = ("id", "kind", "status", "prompt", "stage", "stage_detail", "step", "steps", "created", "started",
                "finished", "seconds", "error", "error_kind", "outputs", "media", "frame", "aspect", "width",
                "height", "seed", "frames", "fps", "attempts", "source", "text_restored", "plan", "part",
                "frame_prompt", "motion_prompt", "prompt_by_qwen4", "preview", "timings", "block", "blocks",
                "heartbeat", "attempt_history", "failure_reason", "speed_profile", "quality_pref")
        out = {k: job.get(k) for k in keys if job.get(k) is not None}
        if job["status"] == "running":
            out["elapsed"] = round(time.time() - job.get("started", time.time()), 1)
            out["eta"] = self.eta(job)
            hb = job.get("heartbeat") or {}
            if hb.get("eta_err_s") is not None and str(job.get("stage", "")).startswith("video"):
                out["eta_err"] = hb["eta_err_s"]
        if brief:
            out.pop("heartbeat", None)
            out.pop("attempt_history", None)
            out.pop("timings", None)
            out.pop("frame_prompt", None)
            out.pop("motion_prompt", None)
        return out

    def status(self) -> dict:
        with self.lock:
            jobs = sorted(self.jobs.values(), key=lambda j: j["created"])
            running = [self.public_job(j) for j in jobs if j["status"] in ("running", "finalizing")]
            return {
                "owner": self.owner,
                "text": {"state": self.text.state, "mode": self.text.mode, "detail": self.text.last_detail,
                         "load_seconds": self.text.last_load_seconds,
                         "released_by_controller": bool(self.state.get("text_released")),
                         "idle_unloaded": bool(self.state.get("idle_unloaded")),
                         "idle_unload_seconds": self.cfg.get("idle_unload_seconds", 0),
                         "active_requests": self.text_active,
                         "idle_for": round(time.time() - self.last_text_use, 1)},
                "worker": None if not self.worker else {
                    "kind": self.worker.kind, "pid": self.worker.pid, "alive": self.worker.alive(),
                    "since": self.worker.started, "load_seconds": self.worker.ready_seconds,
                    "log_tail": list(self.worker.tail)[-6:]},
                "current": running[0] if running else None,
                "queue": [self.public_job(j, True) for j in jobs if j["status"] == "queued"],
                "recent": [self.public_job(j, True) for j in reversed(jobs) if j["status"] in FINAL][:15],
                "media": self.media.list(limit=8),
                "resources": self.resources,
                "stats": self.stats,
                "events": list(self.events)[-25:],
                "time": time.time(),
            }


# =================================================================== HTTP
def make_handler(ctl: Controller):
    port = ctl.cfg.get("port", 18800)
    origin_ok = {None, ctl.cfg.get("monitor_origin"), f"http://127.0.0.1:{port}", f"http://localhost:{port}"}
    page = Path(__file__).resolve().parent / "monitor.html"

    class Handler(BaseHTTPRequestHandler):
        server_version = "NovaMultimodal/1.0"

        def log_message(self, fmt, *args):
            pass

        def _send(self, code, obj=None, raw=None, ctype="application/json; charset=utf-8"):
            body = raw if raw is not None else json.dumps(obj, ensure_ascii=False, default=str).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", ctl.cfg.get("monitor_origin", "*"))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except OSError:
                pass

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", ctl.cfg.get("monitor_origin", "*"))
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n > 2 ** 20:
                raise ValueError("request too large")
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}") if n else {}

        def do_GET(self):
            path, _, qs = self.path.partition("?")
            q = dict(p.split("=", 1) for p in qs.split("&") if "=" in p)
            parts = [p for p in path.split("/") if p]
            if path in ("/", "/index.html", "/monitor"):
                return self._send(200, raw=page.read_bytes(), ctype="text/html; charset=utf-8")
            if path == "/v1/video/live":
                return self._send(200, wan_live.read_status())
            if path == "/wan_live_card.js":
                return self._send(200, raw=(WAN_TOOLS / "wan_live_card.js").read_bytes(),
                                  ctype="application/javascript; charset=utf-8")
            if path == "/v1/models":
                if ctl.text.is_up():
                    return self._proxy("GET")
                return self._send(200, {"object": "list", "data": [
                    {"id": "qwen4-35b-a3b-q8", "object": "model", "owned_by": "nova"}]})
            if path == "/v1/health":
                return self._send(200, {"ok": True, "owner": ctl.owner, "pid": os.getpid()})
            if path == "/v1/status":
                return self._send(200, ctl.status())
            if parts[:2] == ["v1", "jobs"]:
                if len(parts) == 2:
                    with ctl.lock:
                        jobs = sorted(ctl.jobs.values(), key=lambda j: j["created"], reverse=True)
                        return self._send(200, [ctl.public_job(j, True) for j in jobs[:int(q.get("limit", 30))]])
                job = ctl.jobs.get(parts[2])
                return self._send(200, ctl.public_job(job)) if job else self._send(404, {"error": "unknown job"})
            if parts[:2] == ["v1", "media"]:
                if len(parts) == 2:
                    return self._send(200, ctl.media.list(q.get("kind"), int(q.get("limit", 20))))
                item = ctl.media.get(parts[2])
                if not item:
                    return self._send(404, {"error": "unknown media id"})
                if len(parts) == 4 and parts[3] == "file":
                    p = Path(item["path"])
                    if not p.is_file():
                        return self._send(410, {"error": "file was deleted"})
                    return self._send(200, raw=p.read_bytes(),
                                      ctype=mimetypes.guess_type(p.name)[0] or "application/octet-stream")
                return self._send(200, item)
            self._send(404, {"error": "not found"})

        def _proxy(self, method):
            """OpenAI-compatible pass-through to the Qwen4 bridge that loads Qwen4 first when it is
            unloaded (idle or after media work). Streams the answer back unchanged."""
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else None
            if not ctl.ensure_text():
                return self._send(503, {"error": {"message": "Qwen4 could not be started (see the Nova multimodal "
                                                             "dashboard or chat\\NOVA_OFF)", "type": "unavailable"}})
            headers = {k: v for k, v in self.headers.items()
                       if k.lower() in ("content-type", "authorization", "accept", "user-agent")}
            req = urllib.request.Request(ctl.cfg["text_url"].rstrip("/") + self.path, data=raw, method=method,
                                         headers=headers)
            ctl.text_active += 1
            ctl.last_text_use = time.time()
            try:
                try:
                    resp = urllib.request.urlopen(req, timeout=ctl.cfg.get("proxy_timeout", 3600))
                except urllib.error.HTTPError as error:
                    resp = error
                self.send_response(resp.status if hasattr(resp, "status") else resp.code)
                for k, v in resp.headers.items():
                    if k.lower() in ("content-type", "cache-control"):
                        self.send_header(k, v)
                self.send_header("Connection", "close")
                self.end_headers()
                while True:
                    chunk = resp.read1(65536) if hasattr(resp, "read1") else resp.read(65536)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
                    ctl.last_text_use = time.time()
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError) as error:
                try:
                    self._send(502, {"error": {"message": f"Qwen4 bridge: {error}", "type": "bridge_error"}})
                except OSError:
                    pass
            finally:
                ctl.text_active -= 1
                ctl.last_text_use = time.time()
            self.close_connection = True

        def do_POST(self):
            if self.path.split("?", 1)[0] in ("/v1/chat/completions", "/v1/completions") \
                    and not self.headers.get("Origin"):
                return self._proxy("POST")
            if self.headers.get("Origin") not in origin_ok:
                return self._send(403, {"error": "origin not allowed"})
            path = self.path.split("?", 1)[0]
            parts = [p for p in path.split("/") if p]
            try:
                body = self._body()
                if path == "/v1/jobs":
                    job = ctl.submit(body)
                    return self._send(202, ctl.public_job(job))
                if parts[:2] == ["v1", "jobs"] and len(parts) == 4 and parts[3] == "cancel":
                    return self._send(200, ctl.public_job(ctl.cancel(parts[2])))
                if path == "/v1/text/restore":
                    threading.Thread(target=ctl._restore_text, daemon=True).start()
                    return self._send(202, {"restoring": True})
                if path == "/v1/text/release":
                    if ctl.owner not in ("none", "text"):
                        return self._send(409, {"error": f"GPU is owned by {ctl.owner}"})
                    was = ctl.text.release()
                    ctl.state.update(text_released=was, text_mode=ctl.text.mode)
                    ctl._save()
                    return self._send(200, {"released": was})
                if path == "/v1/shutdown":
                    self._send(200, {"stopping": True})
                    threading.Thread(target=shutdown, args=(ctl, self.server, body.get("restore_text", True)),
                                     daemon=True).start()
                    return None
            except KeyError:
                return self._send(404, {"error": "unknown job"})
            except (ValueError, TypeError) as error:
                return self._send(400, {"error": str(error)})
            self._send(404, {"error": "not found"})

    return Handler


def shutdown(ctl: Controller, server, restore_text=True):
    ctl.note("controller: shutting down")
    ctl.stopping = True
    with ctl.lock:
        for job in ctl.jobs.values():
            if job["status"] == "running":
                ctl.cancel(job["id"])
    time.sleep(1)
    if ctl.worker:
        ctl.worker.stop(ctl.cfg["cancel_grace"])
        if ctl.worker.alive():
            ctl.worker.kill()
    ctl.state.update(worker_pid=None)
    if restore_text and ctl.state.get("text_released"):
        ctl._restore_text()
    ctl._save()
    server.shutdown()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Nova multimodal controller")
    ap.add_argument("--config")
    ap.add_argument("--port", type=int)
    a = ap.parse_args(argv)
    cfg = load_config(Path(a.config) if a.config else None)
    if a.port:
        cfg["port"] = a.port
    ctl = Controller(cfg)
    server = ThreadingHTTPServer(("127.0.0.1", cfg["port"]), make_handler(ctl))
    server.daemon_threads = True
    (ctl.data / "controller.pid").write_text(str(os.getpid()))
    ctl.note(f"controller: listening on http://127.0.0.1:{cfg['port']} (PID {os.getpid()})")
    threading.Thread(target=ctl.run_forever, daemon=True, name="scheduler").start()
    try:
        server.serve_forever()
    finally:
        ctl.stopping = True
        try:
            (ctl.data / "controller.pid").unlink()
        except OSError:
            pass


if __name__ == "__main__":
    main()
