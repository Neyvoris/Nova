"""Demo controller for looking at the dashboard without any model: fake Qwen4 bridge + mock
workers, data in a temp folder, port 18899 by default.
    python tests\\demo_controller.py [--port 18899]   then open http://127.0.0.1:18899/
"""
import argparse
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from test_multimodal import Harness  # noqa: E402

from controller import make_handler  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=18899)
a = ap.parse_args()
h = Harness(port=a.port, job_timeout={"image": 900, "edit": 900, "video": 900, "chain": 900})
h.ctl.cfg["probe_resources"] = True
server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(h.ctl))
threading.Thread(target=h.ctl.run_forever, daemon=True).start()
slow = {"steps": 40, "step_time": 1.5, "load_time": 3}
h.ctl.submit({"kind": "image", "prompt": "a lighthouse on a cliff at night, storm clouds", "mock": {"steps": 4}})
h.ctl.submit({"kind": "chain", "prompt": "лиса в снегу поворачивает голову, падает снег", "mock": slow})
h.ctl.submit({"kind": "video", "prompt": "the waves crash, the light turns", "images": ["last"], "mock": slow})
print(f"demo dashboard on http://127.0.0.1:{a.port}/", flush=True)
server.serve_forever()
