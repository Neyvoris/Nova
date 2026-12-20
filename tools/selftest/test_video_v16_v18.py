"""V16-V18 model-free regression tests. Run with python -m unittest tools.selftest.test_video_v16_v18."""
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from http.server import ThreadingHTTPServer
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import wan_live
import wan_console
import wan_telemetry
import wan_memory

def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / file)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

class LiveTests(unittest.TestCase):
    def test_nested_stage_and_expert(self):
        tel = wan_telemetry.Telemetry(None, level="off", live=False)
        with tel.stage("denoise_total", gpu=False):
            with tel.stage("vae_encode", gpu=False):
                self.assertEqual(tel.lifecycle, "VAE_ENCODING")
            self.assertNotEqual(tel.state["stage"], "vae_encode")
            tel.step_begin(1, 4, "high")
            self.assertEqual(tel.lifecycle, "DENOISING_HIGH")
            self.assertNotEqual(tel.state["stage"], "vae_encode")

    def test_stale_and_reused_pid(self):
        heartbeat = {"pid": 42, "pid_created": 100, "heartbeat_at": 200,
                     "lifecycle": "DENOISING_HIGH"}
        with patch.object(wan_live, "process_created", return_value=100):
            self.assertEqual(wan_live.classify(heartbeat, 201), "running")
            self.assertEqual(wan_live.classify(heartbeat, 240), "stalled")
        with patch.object(wan_live, "process_created", return_value=400):
            self.assertEqual(wan_live.classify(heartbeat, 401), "interrupted")
        heartbeat["lifecycle"] = "FINISHED"
        self.assertEqual(wan_live.classify(heartbeat, 401), "finished")

    def test_narrow_console(self):
        hb = {"lifecycle": "DENOISING_HIGH", "step": 2, "steps": 4,
              "block_display": 15, "blocks": 40, "expert": "high", "elapsed_s": 12,
              "progress_pct": 35, "stage_pct": 20}
        for width in (40, 60, 100):
            lines = wan_console.render(hb, cols=width, rows=24, unicode=False, color=False)
            self.assertTrue(lines)
            self.assertTrue(all(len(line) < width for line in lines))

    def test_physical_budget(self):
        gpu = {"total_gb": 8, "others_gb": 4}
        self.assertLess(wan_memory.physical_budget(gpu), 4)
        self.assertFalse(wan_memory.pinned_allowed(1, 0.5))

    def test_v18_oom_residency_regression(self):
        import wan_residency as r
        # Observed incident: 3.42 GiB allocated before promotion, six
        # 0.356-GiB blocks then consumed the remaining headroom.
        common = dict(current=0, n_blocks=40, slots=2, block_gb=0.356,
                      budget_gb=6.44, peak_alloc_gb=3.42)
        self.assertEqual(r.rebalance_target_v2(**common, pressure="tight",
                                              device_free_gb=0.7,
                                              phys_budget_gb=6.44,
                                              peak_reserved_gb=6.19)[0], 0)
        self.assertEqual(r.rebalance_target_v2(**common, device_free_gb=0.7,
                                              phys_budget_gb=6.44,
                                              peak_reserved_gb=6.19)[0], 0)
        self.assertEqual(r.rebalance_target_v2(**common, device_free_gb=3,
                                              phys_budget_gb=6.44,
                                              peak_reserved_gb=4)[0], 1)
        self.assertEqual(r.rebalance_target_v2(**common, device_free_gb=3,
                                              phys_budget_gb=6.44)[0], 0)
        common["current"] = 1
        self.assertEqual(r.rebalance_target_v2(**common, pressure="critical",
                                              device_free_gb=2,
                                              phys_budget_gb=6.44,
                                              peak_reserved_gb=4)[0], 0)

    def test_monitor_endpoints(self):
        mon = load("nova_v18_monitor_test", "monitor/server.py")
        ctl = load("nova_v18_controller_test", "multimodal/controller.py")
        fake = SimpleNamespace(cfg={"port": 18800, "monitor_origin": "*"})
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, {"NOVA_WAN_LIVE_DIR": d}):
            for cls, api in [(mon.Handler, "/api/video"), (ctl.make_handler(fake), "/v1/video/live")]:
                server = ThreadingHTTPServer(("127.0.0.1", 0), cls)
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                base = f"http://127.0.0.1:{server.server_port}"
                def get(path):
                    with urlopen(base + path, timeout=3) as r:
                        return r.read()
                try:
                    self.assertEqual(json.loads(get(api))["state"], "idle")
                    self.assertIn(b"NovaVideoLive.mount", get("/"))
                    self.assertIn(b"window.NovaVideoLive", get("/wan_live_card.js"))
                    hb = {"pid": os.getpid(), "pid_created": wan_live.process_created(),
                          "heartbeat_at": time.time(), "lifecycle": "DENOISING_HIGH",
                          "step": 2, "steps": 4, "block": 14, "blocks": 40,
                          "expert": "high", "demo": True}
                    path = Path(d) / f"wan-{os.getpid()}.json"
                    path.write_text(json.dumps(hb))
                    result = json.loads(get(api))
                    self.assertEqual(result["state"], "running")
                    self.assertTrue(result["active"]["demo"])
                    path.unlink()
                finally:
                    server.shutdown()
                    server.server_close()
                    thread.join()

if __name__ == "__main__":
    unittest.main()
