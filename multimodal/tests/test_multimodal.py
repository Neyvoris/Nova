"""Model-free tests for the Nova multimodal controller, workers protocol and Hermes plugins.

No model, no GPU, no real Nova: a fake bridge stands in for Qwen4 (tests/fake_bridge.py)
and workers/mock_worker.py stands in for Qwen Image and Wan. Run:
    python -m unittest discover -s multimodal\\tests -v
"""
from __future__ import annotations

import base64
import importlib.util
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
MM = HERE.parent
sys.path.insert(0, str(MM))

import common  # noqa: E402
import prompts  # noqa: E402
from common import decode_event, deep_merge, encode_event, guess_aspect, image_size, video_size  # noqa: E402
from controller import Controller, make_handler  # noqa: E402
from media import MediaStore  # noqa: E402
from textmgr import TextManager  # noqa: E402

PY = sys.executable
MOCK = [PY, str(MM / "workers" / "mock_worker.py")]
BRIDGE = str(HERE / "fake_bridge.py")
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def bridge_calls(d: Path) -> list[dict]:
    p = d / "calls.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def wait(pred, timeout=30, every=0.05):
    end = time.time() + timeout
    while time.time() < end:
        v = pred()
        if v:
            return v
        time.sleep(every)
    raise AssertionError("condition not reached in time")


# =================================================================== unit
class Units(unittest.TestCase):
    def test_sizes(self):
        w, h = image_size("16:9", 1024)
        self.assertEqual((w % 32, h % 32), (0, 0))
        self.assertAlmostEqual(w / h, 16 / 9, delta=0.05)
        self.assertEqual(image_size("square"), (1024, 1024))
        self.assertEqual(video_size("16:9"), (832, 480))
        self.assertEqual(video_size("portrait"), (480, 832))
        self.assertEqual(video_size("16:9", "720p"), (1280, 720))
        self.assertEqual(video_size("weird"), (832, 480))
        for w, h in common.VIDEO_SIZES.values():
            self.assertEqual((w % 16, h % 16), (0, 0))

    def test_guess_aspect_en_ru(self):
        self.assertEqual(guess_aspect("a vertical phone wallpaper of a city"), "9:16")
        self.assertEqual(guess_aspect("девушка в полный рост на улице"), "9:16")
        self.assertEqual(guess_aspect("cinematic wide shot of mountains"), "16:9")
        self.assertEqual(guess_aspect("панорама гор", "1:1"), "16:9")
        self.assertEqual(guess_aspect("a cat", "1:1"), "1:1")

    def test_events_and_merge(self):
        ev = {"ev": "progress", "step": 2, "text": "шаг"}
        self.assertEqual(decode_event(encode_event(ev) + "\r\n"), ev)
        self.assertIsNone(decode_event("100%|####| 4/4"))
        self.assertIsNone(decode_event(common.PREFIX + "{broken"))
        merged = deep_merge({"a": {"b": 1, "c": 2}, "d": 1}, {"a": {"b": 5}})
        self.assertEqual(merged, {"a": {"b": 5, "c": 2}, "d": 1})

    def test_media_store(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            store = MediaStore(root)
            with self.assertRaises(ValueError):
                store.resolve("last")
            f1, f2 = root / "a.png", root / "b.png"
            f1.write_bytes(PNG)
            f2.write_bytes(PNG)
            a = store.add(str(f1), "image", prompt="one")
            b = store.add(str(f2), "image", prompt="two", parents=[a["id"]])
            v = store.add(str(f2.with_suffix(".mp4")), "video")
            self.assertEqual((a["id"], b["id"], v["id"]), ("img-0001", "img-0002", "vid-0001"))
            self.assertEqual(store.resolve("last")[1], "img-0002")
            self.assertEqual(store.resolve("последнее изображение")[1], "img-0002")
            self.assertEqual(store.resolve("nova:img-0001")[1], "img-0001")
            self.assertEqual(store.resolve(str(f1))[1], "img-0001")
            self.assertEqual(store.resolve(f1.as_uri())[0], str(f1.resolve()))
            path, mid = store.resolve("data:image/png;base64," + base64.b64encode(PNG).decode())
            self.assertIsNone(mid)
            self.assertEqual(Path(path).read_bytes(), PNG)
            with self.assertRaises(ValueError):
                store.resolve("img-0099")
            with self.assertRaises(ValueError):
                store.resolve(str(root / "missing.png"))
            # the video file was never written: 'last video' must not pick a missing file
            with self.assertRaises(ValueError):
                store.resolve("последнее видео")
            self.assertEqual(MediaStore(root).get("img-0002")["parents"], ["img-0001"])  # persisted

    def test_prompt_helpers(self):
        class T:
            def __init__(self, answer):
                self.answer = answer

            def complete(self, *a, **k):
                return self.answer

        req = "котик бежит по снегу"
        self.assertTrue(prompts.needs_rewrite(req))
        self.assertFalse(prompts.needs_rewrite("a cat"))
        good = T('<think>hm</think>```json\n{"scene": "a cat in snow", "motion": "the cat runs"}\n```')
        self.assertEqual(prompts.split_scene_motion(good, req), ("a cat in snow", "the cat runs", True))
        self.assertEqual(prompts.split_scene_motion(T("no json here"), req), (req, req, False))
        self.assertEqual(prompts.split_scene_motion(T(None), req), (req, req, False))
        self.assertEqual(prompts.split_scene_motion(None, req), (req, req, False))
        self.assertEqual(prompts.rewrite(T('"a cat running in snow"'), "image", req), ("a cat running in snow", True))
        self.assertEqual(prompts.rewrite(T(""), "image", req), (req, False))


# =================================================================== controller harness
class Harness:
    """Controller + fake Qwen4 bridge + mock workers in a temp folder."""

    def __init__(self, *, text_running=True, mode="dflash", http=False, **overrides):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.bridge_dir = root / "bridge"
        self.data = root / "data"
        self.port = free_port()
        self.mode = mode
        cfg = deep_merge(common.DEFAULTS, {
            "text_url": f"http://127.0.0.1:{self.port}",
            "text_start": [PY, BRIDGE, "start", "--port", str(self.port), "--dir", str(self.bridge_dir),
                           "--mode", "{mode}"],
            "text_stop_timeout": 10, "text_start_timeout": 30, "kill_leftover_engine": False,
            "workers": {"image": MOCK, "video": MOCK}, "worker_start_timeout": 30, "cancel_grace": 2,
            "min_free_vram_gb": 0, "probe_resources": False, "uv_cache": str(root / "uv"),
            "idle_unload_seconds": 0,
            "job_timeout": {"image": 60, "edit": 60, "video": 60, "chain": 60},
        })
        self.cfg = deep_merge(cfg, overrides)
        if text_running:
            subprocess.run([PY, BRIDGE, "start", "--port", str(self.port), "--dir", str(self.bridge_dir),
                            "--mode", mode], check=True)
        self.nova_off = root / "NOVA_OFF"
        self.ctl = Controller(self.cfg, self.data,
                              text=TextManager(self.cfg, common.Log(self.data / "text.log"), nova_off=self.nova_off))
        self.thread = None
        self.server = None
        if http:
            self.http_port = free_port()
            self.server = ThreadingHTTPServer(("127.0.0.1", self.http_port), make_handler(self.ctl))
            threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def start(self):
        self.thread = threading.Thread(target=self.ctl.run_forever, daemon=True)
        self.thread.start()
        return self

    def wait_job(self, jid, statuses=("done", "failed", "cancelled"), timeout=60):
        return wait(lambda: (j := self.ctl.get(jid)) and j["status"] in statuses and j, timeout)

    def wait_restored(self, jid, timeout=30):
        wait(lambda: self.ctl.get(jid).get("text_restored") is not None, timeout)
        return self.ctl.get(jid)["text_restored"]

    def calls(self, ev=None):
        return [c for c in bridge_calls(self.bridge_dir) if ev in (None, c["ev"])]

    def close(self):
        self.ctl.stopping = True
        if self.ctl.worker:
            self.ctl.worker.kill()
        if self.server:
            self.server.shutdown()
        for t in threading.enumerate():  # a background Qwen4 restore may still be starting the fake bridge
            if t.name == "restore":
                t.join(30)
        if self.ctl.text.is_up():
            try:
                urllib.request.urlopen(urllib.request.Request(self.cfg["text_url"] + "/nova/stop", data=b"{}",
                                                              method="POST"), timeout=3).read()
            except Exception:
                pass
            wait(lambda: not self.ctl.text.is_up(), 10)
        time.sleep(0.3)
        self.tmp.cleanup()


class ControllerTests(unittest.TestCase):
    def setUp(self):
        self.h = None

    def tearDown(self):
        if self.h:
            self.h.close()

    def make(self, **kw):
        self.h = Harness(**kw)
        return self.h

    def png(self, name="in.png"):
        p = Path(self.h.tmp.name) / name
        p.write_bytes(PNG)
        return str(p)

    # ---------------------------------------------------------- swap cycle
    def test_image_swap_cycle_restores_qwen4_with_snapshot(self):
        h = self.make().start()
        job = h.ctl.submit({"kind": "image", "prompt": "a lighthouse at night", "mock": {"steps": 3}})
        done = h.wait_job(job["id"])
        self.assertEqual(done["status"], "done", done.get("error"))
        self.assertEqual(done["media"], ["img-0001"])
        self.assertTrue(Path(done["outputs"][0]).read_bytes().startswith(b"\x89PNG"))
        self.assertTrue(h.wait_restored(job["id"]))       # media first, Qwen4 back right after
        starts, stops = h.calls("start"), h.calls("stop")
        self.assertEqual(len(stops), 1)
        self.assertEqual([c["mode"] for c in starts], ["dflash", "dflash"])   # same mode back
        self.assertEqual(len(h.calls("snapshot_loaded")), 1)                   # chat snapshot reloaded
        self.assertLess(stops[0]["t"], h.calls("start")[1]["t"])
        self.assertTrue(h.ctl.text.is_up())
        self.assertIsNone(h.ctl.worker)                                        # worker gone: RAM/VRAM freed
        self.assertFalse(h.ctl.state.get("text_released"))
        self.assertEqual(h.ctl.owner, "text")
        self.assertIn("image:denoise", done["timings"])

    def test_queue_keeps_worker_and_restores_once(self):
        h = self.make()
        img = h.ctl.submit({"kind": "image", "prompt": "a red car", "mock": {"steps": 2}})
        edit = h.ctl.submit({"kind": "edit", "prompt": "make it blue", "images": ["last"], "mock": {"steps": 2}})
        h.start()
        # the edit's "last" must refer to the image produced just before it, so resolve happens at run time
        self.assertEqual(h.wait_job(img["id"])["status"], "done")
        e = h.wait_job(edit["id"])
        self.assertEqual(e["status"], "done", e.get("error"))
        self.assertEqual(h.ctl.media.get(e["media"][0])["parents"], ["img-0001"])
        self.assertTrue(h.wait_restored(edit["id"]))
        self.assertEqual(len(h.calls("stop")), 1)
        self.assertEqual(len(h.calls("start")), 2)          # initial + one restore after the queue
        log = (h.data / "logs" / "controller.log").read_text(encoding="utf-8")
        self.assertEqual(log.count("worker: starting image"), 1)

    def test_switch_worker_kind_between_jobs(self):
        h = self.make(text_running=False, restore_text="never")
        src = self.png()
        a = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {}})
        b = h.ctl.submit({"kind": "video", "prompt": "y", "images": [src], "mock": {}})
        h.start()
        self.assertEqual(h.wait_job(a["id"])["status"], "done")
        vb = h.wait_job(b["id"])
        self.assertEqual(vb["status"], "done", vb.get("error"))
        self.assertEqual(vb["media"], ["vid-0001"])
        self.assertEqual((vb["width"], vb["height"]), (832, 480))
        self.assertEqual(h.calls(), [])                     # Qwen4 was off and stays off

    def test_chain_uses_qwen4_before_the_swap(self):
        h = self.make().start()
        job = h.ctl.submit({"kind": "chain", "prompt": "лиса в снегу поворачивает голову", "mock": {},
                            "aspect": "9:16"})
        d = h.wait_job(job["id"])
        self.assertEqual(d["status"], "done", d.get("error"))
        self.assertTrue(d["prompt_by_qwen4"])
        self.assertIn("fox", d["frame_prompt"])
        self.assertIn("turns", d["motion_prompt"])
        self.assertEqual(d["plan"], ["image", "video"])
        self.assertEqual((d["width"], d["height"]), (480, 832))
        self.assertTrue(d["frame"].startswith("img-"))
        self.assertEqual(h.ctl.media.get(d["media"][0])["parents"], [d["frame"]])
        h.wait_restored(job["id"])
        comp, stop = h.calls("completion")[0], h.calls("stop")[0]
        self.assertLess(comp["t"], stop["t"])               # prompt written while Qwen4 was loaded

    def test_text_left_off_when_nova_off_marker(self):
        h = self.make()
        h.nova_off.write_text("")
        h.start()
        job = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {}})
        self.assertEqual(h.wait_job(job["id"])["status"], "done")
        time.sleep(1.5)
        self.assertEqual(len(h.calls("start")), 1)          # not restarted
        self.assertFalse(h.ctl.text.is_up())

    # ---------------------------------------------------------- cancel
    def test_cancel_queued_and_running(self):
        h = self.make()
        run = h.ctl.submit({"kind": "image", "prompt": "slow", "mock": {"steps": 200, "step_time": 0.05}})
        queued = h.ctl.submit({"kind": "image", "prompt": "never", "mock": {}})
        h.start()
        wait(lambda: (h.ctl.get(run["id"]).get("step") or 0) >= 2)
        self.assertEqual(h.ctl.cancel(queued["id"])["status"], "cancelled")
        h.ctl.cancel(run["id"])
        r = h.wait_job(run["id"])
        self.assertEqual(r["status"], "cancelled")
        self.assertLess(r.get("step", 0), 200)
        self.assertIsNone(h.ctl.get(queued["id"]).get("started"))
        wait(lambda: h.ctl.text.is_up(), 30)                # Qwen4 back after a cancel too
        self.assertFalse((h.data / "cancel" / f"{run['id']}.cancel").exists())

    def test_cancel_hung_worker_is_killed_after_grace(self):
        h = self.make(text_running=False)
        job = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {"fail": "hang", "fail_at": 1}})
        h.start()
        wait(lambda: h.ctl.worker and h.ctl.get(job["id"]).get("step") == 1)
        pid = h.ctl.worker.pid
        h.ctl.cancel(job["id"])
        r = h.wait_job(job["id"], timeout=20)
        self.assertEqual(r["status"], "cancelled")
        wait(lambda: not common.process_alive(pid), 10)

    # ---------------------------------------------------------- errors and recovery
    def test_oom_once_is_retried_in_fresh_worker(self):
        h = self.make(text_running=False)
        flag = Path(h.tmp.name) / "fail-once"
        flag.write_text("x")
        job = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {"fail_once_file": str(flag), "fail_at": 1}})
        h.start()
        r = h.wait_job(job["id"])
        self.assertEqual(r["status"], "done", r.get("error"))
        self.assertEqual(r["attempts"], 2)
        log = (h.data / "logs" / "controller.log").read_text(encoding="utf-8")
        self.assertIn("retrying with sequential offload", log)
        self.assertEqual(log.count("worker: starting image"), 2)

    def test_crash_and_persistent_error(self):
        h = self.make(text_running=False, max_attempts=2)
        crash = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {"fail": "crash"}})
        bad = h.ctl.submit({"kind": "image", "prompt": "y", "mock": {"fail": "error"}})
        ok = h.ctl.submit({"kind": "image", "prompt": "z", "mock": {}})
        h.start()
        c = h.wait_job(crash["id"])
        self.assertEqual((c["status"], c["error_kind"], c["attempts"]), ("failed", "crash", 2))
        b = h.wait_job(bad["id"])
        self.assertEqual((b["status"], b["error_kind"]), ("failed", "error"))
        self.assertIn("mock failure", b["error"])
        self.assertEqual(h.wait_job(ok["id"])["status"], "done")   # the queue survives failures

    def test_job_timeout_kills_worker(self):
        h = self.make(text_running=False, max_attempts=1, job_timeout={"image": 2})
        job = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {"fail": "hang", "fail_at": 0}})
        h.start()
        r = h.wait_job(job["id"], timeout=30)
        self.assertEqual((r["status"], r["error_kind"]), ("failed", "timeout"))

    def test_bad_input_fails_cleanly(self):
        h = self.make(text_running=False).start()
        job = h.ctl.submit({"kind": "edit", "prompt": "x", "images": ["img-0042"], "mock": {}})
        r = h.wait_job(job["id"])
        self.assertEqual(r["status"], "failed")
        self.assertIn("unknown media id", r["error"])
        self.assertIsNone(h.ctl.worker)

    def test_crash_recovery_after_controller_restart(self):
        h = self.make()
        # simulate a controller that died mid-job: Qwen4 stopped by it, a worker still alive, a job running
        h.ctl.text.release()
        orphan = subprocess.Popen([PY, "-c", "import time; time.sleep(120)"])
        h.ctl.state.update(text_released=True, text_mode="dflash", worker_pid=orphan.pid, worker_kind="image")
        job = h.ctl.validate({"kind": "image", "prompt": "resume me", "mock": {}})
        job.update(status="running", attempts=1)
        h.ctl.jobs[job["id"]] = job
        h.ctl._save()
        # new controller process reading the same data folder
        ctl2 = Controller(h.cfg, h.data, text=TextManager(h.cfg, common.Log(h.data / "t2.log"), nova_off=h.nova_off))
        h.ctl = ctl2
        h.start()
        r = h.wait_job(job["id"])
        self.assertEqual(r["status"], "done", r.get("error"))
        wait(lambda: orphan.poll() is not None, 10)
        self.assertTrue(h.wait_restored(job["id"]))
        self.assertEqual([c["mode"] for c in h.calls("start")], ["dflash", "dflash"])

    def test_recovery_restores_text_without_jobs(self):
        h = self.make()
        h.ctl.text.release()
        h.ctl.state.update(text_released=True, text_mode="dflash")
        h.ctl._save()
        ctl2 = Controller(h.cfg, h.data, text=TextManager(h.cfg, common.Log(h.data / "t2.log"), nova_off=h.nova_off))
        h.ctl = ctl2
        h.start()
        wait(lambda: ctl2.text.is_up(), 30)
        wait(lambda: not ctl2.state.get("text_released"), 10)

    def test_status_and_eta(self):
        h = self.make(text_running=False)
        h.ctl.stats = {"image:load": 0.5, "image:denoise": 4.0}
        job = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {"steps": 40, "step_time": 0.05}})
        h.start()
        wait(lambda: (h.ctl.get(job["id"]).get("step") or 0) >= 5)
        st = h.ctl.status()
        cur = st["current"]
        self.assertEqual(cur["id"], job["id"])
        self.assertEqual(st["owner"], "image")
        self.assertEqual(st["worker"]["kind"], "image")
        self.assertGreater(cur["eta"], 0)
        self.assertLess(cur["eta"], 5)
        self.assertEqual(h.wait_job(job["id"])["status"], "done")
        st = h.ctl.status()
        self.assertIsNone(st["current"])
        self.assertEqual(st["recent"][0]["id"], job["id"])
        self.assertEqual(st["media"][0]["id"], "img-0001")
        json.dumps(st)                                     # must be JSON-serialisable for the monitor

    # ---------------------------------------------------------- validation
    def test_validation(self):
        h = self.make(text_running=False)
        bad = [{}, {"kind": "image"}, {"kind": "image", "prompt": "  "}, {"kind": "paint", "prompt": "x"},
               {"kind": "edit", "prompt": "x"}, {"kind": "video", "prompt": "x"},
               {"kind": "image", "prompt": "x", "images": ["a"] * 5},
               {"kind": "chain", "prompt": "x", "frames": 500}, {"kind": "image", "prompt": "x", "width": 10},
               {"kind": "image", "prompt": "x" * 7000}]
        for req in bad:
            with self.assertRaises(ValueError, msg=req):
                h.ctl.validate(req)
        j = h.ctl.validate({"kind": "image", "prompt": "x", "seed": -1})
        self.assertTrue(0 <= j["seed"] < 2 ** 31)
        self.assertEqual(h.ctl.validate({"kind": "image", "prompt": "x", "seed": 7})["seed"], 7)


# =================================================================== HTTP API
class ApiTests(unittest.TestCase):
    def setUp(self):
        self.h = Harness(text_running=False, http=True).start()
        self.base = f"http://127.0.0.1:{self.h.http_port}"

    def tearDown(self):
        self.h.close()

    def call(self, method, path, body=None, headers=None):
        req = urllib.request.Request(self.base + path, method=method, headers=headers or {},
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if r.headers["Content-Type"].startswith("application/json")
                                  else raw)
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_api(self):
        self.assertEqual(self.call("GET", "/v1/health")[1]["ok"], True)
        self.assertEqual(self.call("POST", "/v1/jobs", {"kind": "image"})[0], 400)
        code, _ = self.call("POST", "/v1/jobs", {"kind": "image", "prompt": "x"},
                            headers={"Origin": "https://evil.example"})
        self.assertEqual(code, 403)
        code, job = self.call("POST", "/v1/jobs", {"kind": "image", "prompt": "api test", "mock": {}})
        self.assertEqual(code, 202)
        done = wait(lambda: (j := self.call("GET", f"/v1/jobs/{job['id']}")[1])["status"] == "done" and j)
        self.assertEqual(done["media"], ["img-0001"])
        self.assertEqual(self.call("GET", "/v1/jobs")[1][0]["id"], job["id"])
        self.assertEqual(self.call("GET", "/v1/media?kind=image")[1][0]["id"], "img-0001")
        code, raw = self.call("GET", "/v1/media/img-0001/file")
        self.assertEqual(code, 200)
        self.assertTrue(raw.startswith(b"\x89PNG"))
        self.assertEqual(self.call("GET", "/v1/media/img-0009")[0], 404)
        self.assertEqual(self.call("GET", "/v1/jobs/nope")[0], 404)
        self.assertEqual(self.call("POST", "/v1/jobs/nope/cancel", {})[0], 404)
        st = self.call("GET", "/v1/status")[1]
        self.assertIn("queue", st)
        # the monitor's own origin is allowed
        code, _ = self.call("POST", "/v1/jobs/" + job["id"] + "/cancel", {},
                            headers={"Origin": common.DEFAULTS["monitor_origin"]})
        self.assertEqual(code, 200)


# =================================================================== idle unload + wake on request
class IdleWakeTests(unittest.TestCase):
    def setUp(self):
        self.h = Harness(http=True, idle_unload_seconds=2).start()
        self.base = f"http://127.0.0.1:{self.h.http_port}"

    def tearDown(self):
        self.h.close()

    def chat(self, text="hi"):
        body = json.dumps({"model": "qwen4", "messages": [{"role": "user", "content": text}]}).encode()
        req = urllib.request.Request(self.base + "/v1/chat/completions", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, json.loads(r.read())

    def test_idle_unload_then_wake_on_prompt(self):
        h = self.h
        code, out = self.chat("first")                    # Qwen4 up: plain pass-through
        self.assertEqual(code, 200)
        self.assertIn("choices", out)
        self.assertEqual(len(h.calls("stop")), 0)
        wait(lambda: h.calls("stop"), 20)                  # ~2 s idle -> unloaded (snapshot saved)
        wait(lambda: not h.ctl.text.is_up(), 10)
        wait(lambda: h.ctl.status()["text"]["idle_unloaded"], 10)
        self.assertEqual(h.ctl.owner, "none")
        code, out = self.chat("second")                   # a new prompt loads Qwen4 again, then answers
        self.assertEqual(code, 200)
        self.assertEqual([c["mode"] for c in h.calls("start")], ["dflash", "dflash"])
        self.assertEqual(len(h.calls("snapshot_loaded")), 1)
        self.assertEqual([c["user"] for c in h.calls("completion")], ["first", "second"])
        self.assertFalse(h.ctl.status()["text"]["idle_unloaded"])

    def test_models_list_does_not_wake(self):
        h = self.h
        wait(lambda: h.calls("stop"), 20)
        wait(lambda: not h.ctl.text.is_up(), 10)
        with urllib.request.urlopen(self.base + "/v1/models", timeout=10) as r:
            self.assertEqual(json.loads(r.read())["data"][0]["id"], "qwen4-35b-a3b-q8")
        time.sleep(1)
        self.assertEqual(len(h.calls("start")), 1)

    def test_parallel_prompts_start_qwen4_once(self):
        h = self.h
        wait(lambda: h.calls("stop"), 20)
        wait(lambda: not h.ctl.text.is_up(), 10)
        results = []
        threads = [threading.Thread(target=lambda i=i: results.append(self.chat(f"p{i}")[0])) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(results, [200, 200, 200])
        self.assertEqual(len(h.calls("start")), 2)

    def test_no_unload_while_media_job_waits(self):
        h = self.h
        job = h.ctl.submit({"kind": "image", "prompt": "x", "mock": {"steps": 3}})
        self.assertEqual(h.wait_job(job["id"])["status"], "done")
        self.assertTrue(h.wait_restored(job["id"]))       # media swap restores Qwen4 as before
        wait(lambda: len(h.calls("stop")) == 2, 20)        # then the idle timer unloads it


# =================================================================== Hermes plugins
def fake_hermes_agent():
    """Minimal stand-ins for agent.image_gen_provider / agent.video_gen_provider."""
    agent = types.ModuleType("agent")
    img = types.ModuleType("agent.image_gen_provider")
    vid = types.ModuleType("agent.video_gen_provider")

    class Base:
        pass

    def success(**kw):
        return {"success": True, **{k: v for k, v in kw.items() if k != "extra"}, **(kw.get("extra") or {})}

    def error(**kw):
        return {"success": False, **kw}

    for m in (img, vid):
        m.success_response, m.error_response = success, error
    img.ImageGenProvider, vid.VideoGenProvider = type("ImageGenProvider", (Base,), {}), \
        type("VideoGenProvider", (Base,), {})
    sys.modules.update({"agent": agent, "agent.image_gen_provider": img, "agent.video_gen_provider": vid})


def load_plugin(kind):
    src = MM / "hermes" / kind / "nova-local" / "__init__.py"
    tmp = Path(tempfile.mkdtemp())
    (tmp / "__init__.py").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    (tmp / "nova_client.py").write_text((MM / "hermes" / "nova_client.py").read_text(encoding="utf-8"),
                                        encoding="utf-8")
    spec = importlib.util.spec_from_file_location(f"plugin_{kind}", tmp / "__init__.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class HermesPluginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fake_hermes_agent()

    def setUp(self):
        self.h = Harness(http=True).start()
        os.environ["NOVA_MM_URL"] = f"http://127.0.0.1:{self.h.http_port}"
        os.environ["NOVA_MM_POLL"] = "0.1"
        self.img = load_plugin("image_gen")
        self.vid = load_plugin("video_gen")

    def tearDown(self):
        self.h.close()

    def test_register_and_generate_edit_animate(self):
        reg = {}
        ctx = types.SimpleNamespace(
            register_image_gen_provider=lambda p: reg.setdefault("image", p),
            register_video_gen_provider=lambda p: reg.setdefault("video", p),
            register_tool=lambda **kw: reg.setdefault("tool", kw))
        self.img.register(ctx)
        self.vid.register(ctx)
        self.assertEqual((reg["image"].name, reg["video"].name), ("nova-local", "nova-local"))
        self.assertEqual(reg["tool"]["name"], "nova_media")
        ip, vp = reg["image"], reg["video"]

        r = ip.generate("a cozy cabin", "landscape")
        self.assertTrue(r["success"], r)
        self.assertEqual((r["media_id"], r["aspect_ratio"], r["provider"]), ("img-0001", "landscape", "nova-local"))
        self.assertTrue(Path(r["image"]).is_file())
        self.assertTrue(r["text_model_restored"])
        self.assertTrue(self.h.ctl.text.is_up())

        r = ip.generate("make it snowy", "square", image_url="last")
        self.assertTrue(r["success"], r)
        self.assertEqual(r["modality"], "image")
        self.assertEqual(self.h.ctl.media.get(r["media_id"])["parents"], ["img-0001"])

        r = vp.generate("smoke rises from the chimney", image_url=r["media_id"], duration=3, aspect_ratio="1:1")
        self.assertTrue(r["success"], r)
        self.assertEqual(r["media_id"], "vid-0001")
        self.assertEqual(self.h.ctl.get(r["job_id"])["frames"], 49)

        r = vp.generate("кот прыгает через забор")              # text-to-video chain
        self.assertTrue(r["success"], r)
        self.assertEqual(r["modality"], "text")
        self.assertTrue(r["first_frame_media_id"].startswith("img-"))
        self.assertTrue(r["scene_prompt"])

        out = json.loads(reg["tool"]["handler"]({"action": "list", "limit": 3}))
        self.assertEqual(len(out), 3)
        st = json.loads(reg["tool"]["handler"]({"action": "status"}))
        self.assertIn("queue", st)
        self.assertIn("error", json.loads(reg["tool"]["handler"]({"action": "cancel"})))

    def test_errors_reach_hermes_as_error_responses(self):
        r = self.img.NovaLocalImageProvider().generate("   ")
        self.assertFalse(r["success"])
        r = self.vid.NovaLocalVideoProvider().generate("x", image_url="img-0077")
        self.assertFalse(r["success"])                     # unknown media id fails the job, not Hermes
        self.assertIn("img-0077", r["error"])
        os.environ["NOVA_MM_URL"] = "http://127.0.0.1:9"     # controller not running
        off = load_plugin("image_gen")
        r = off.NovaLocalImageProvider().generate("x")
        self.assertFalse(r["success"])
        self.assertEqual(r["error_type"], "provider_unavailable")
        self.assertIn("Start-Nova-Multimodal", r["error"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
