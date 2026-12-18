"""Model-free tests for Round V9 (video_guard.py): crash-loop guard, stall detection, ETA.

    python -m unittest discover -s multimodal\\tests -p "test_video_guard.py" -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import video_guard as vg  # noqa: E402


class RecoveryTests(unittest.TestCase):
    def job(self, **kw):
        j = {"id": "x", "kind": "video", "status": "running", "attempts": 1, "started": 1000.0, "created": 990.0}
        j.update(kw)
        return j

    def test_incident_reboot_during_video_job_is_not_requeued(self):
        d = vg.recovery_decision(self.job(), max_attempts=2, now=5000, boot=2000.0, events=[])
        self.assertFalse(d["requeue"])
        self.assertEqual(d["kind"], "system_reset")
        self.assertIn("Windows restarted", d["reason"])

    def test_gpu_driver_error_blocks_requeue(self):
        ev = [{"provider": "nvlddmkm", "id": 153, "time": "2026-12-18T09:05:20Z"}]
        d = vg.recovery_decision(self.job(), max_attempts=2, now=5000, boot=1.0, events=ev)
        self.assertFalse(d["requeue"])
        self.assertEqual(d["kind"], "gpu_failure")
        self.assertIn("nvlddmkm 153", d["reason"])

    def test_clean_restart_requeues_within_attempts(self):
        d = vg.recovery_decision(self.job(), max_attempts=2, now=5000, boot=1.0, events=[])
        self.assertTrue(d["requeue"])
        d = vg.recovery_decision(self.job(attempts=2), max_attempts=2, now=5000, boot=1.0, events=[])
        self.assertFalse(d["requeue"])
        d = vg.recovery_decision(self.job(), max_attempts=2, now=5000, boot=1.0, events=[], allow_requeue=False)
        self.assertFalse(d["requeue"])

    def test_image_jobs_keep_old_behaviour(self):
        d = vg.recovery_decision(self.job(kind="image"), max_attempts=2, now=5000, boot=2000.0, events=[])
        self.assertTrue(d["requeue"])

    def test_retry_policy(self):
        ok, why, _ = vg.retry_allowed({"kind": "video"}, "stall", time.time())
        self.assertFalse(ok)
        ok, why, _ = vg.retry_allowed({"kind": "video"}, "resources", time.time())
        self.assertFalse(ok)
        ok, _, _ = vg.retry_allowed({"kind": "image"}, "crash", time.time())
        self.assertTrue(ok)

    def test_boot_time_and_event_query_do_not_crash(self):
        self.assertGreaterEqual(vg.boot_time(), 0)
        self.assertIsInstance(vg.gpu_events_since(time.time() - 60), list)


class HeartbeatTests(unittest.TestCase):
    def test_paths_match_wan_telemetry(self):
        p = vg.heartbeat_path(r"C:\x\media\1218-102400-e7f3.mp4")
        self.assertEqual(p.name, "1218-102400-e7f3.heartbeat.json")

    def test_stall_detection(self):
        now = 10_000.0
        self.assertIsNone(vg.stall_reason(None, now - 10, now, 1200, 900))
        self.assertIn("no heartbeat", vg.stall_reason(None, now - 1000, now, 1200, 900))
        hb = {"stage": "denoise", "step": 1, "steps": 4, "block": 7, "since_progress_s": 1300, "_age_s": 3}
        self.assertIn("block 7", vg.stall_reason(hb, now - 2000, now, 1200, 900))
        hb.update(since_progress_s=20)
        self.assertIsNone(vg.stall_reason(hb, now - 2000, now, 1200, 900))
        hb.update(_age_s=1000)
        self.assertIn("not updated", vg.stall_reason(hb, now - 2000, now, 1200, 900))

    def test_read_heartbeat_and_eta(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.heartbeat.json"
            p.write_text(json.dumps({"stage": "denoise", "block": 19, "blocks": 40}), encoding="utf-8")
            hb = vg.read_heartbeat(p)
            self.assertIn("_age_s", hb)
            job = {"steps": 4, "step": 1, "denoise_started": 0.0, "step_time": 100.0}
            # one step = 100 s; 3 steps left minus half of the current one
            self.assertEqual(vg.block_eta(job, hb, {}), 250.0)
            self.assertIsNone(vg.read_heartbeat(Path(d) / "missing.json"))


if __name__ == "__main__":
    unittest.main()
