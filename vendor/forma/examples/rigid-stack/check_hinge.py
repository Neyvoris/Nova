"""Run and grade two native MCP workflows. Benchmark dependencies: numpy, Pillow, tiktoken."""
import argparse
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from PIL import Image
import tiktoken

from rigid_glb import read_glb, samples
from coordination import Operations
from stack import Client, ENGINES, HERE


def verify(folder, before, after):
    assert before["files"]["animated"] == after["files"]["animated"]
    assert after["ran"] == ["preview", "preview"]
    visual, original = read_glb(folder / before["files"]["visual"])
    doc, buf = read_glb(folder / before["files"]["animated"])
    assert buf.startswith(original)
    for material in visual["materials"]:
        if "occlusionTexture" in material:
            material["occlusionTexture"]["strength"] = 0
    for key in ("meshes", "materials", "textures", "images"):
        assert visual[key] == doc[key]
    assert len(doc["images"]) == 3
    nodes = doc["nodes"]
    roots = {nodes[i]["name"]: nodes[i] for i in doc["scenes"][0]["nodes"]}
    assert set(roots) == {"arm", "base"}
    for name, node in roots.items():
        assert node["children"] and all(nodes[i]["name"].startswith("UCX_" + name + "_")
                                        for i in node["children"])
    clip = doc["animations"][0]
    tracks = {}
    for channel in clip["channels"]:
        target = channel["target"]
        name = nodes[target["node"]]["name"]
        sampler = clip["samplers"][channel["sampler"]]
        times = np.asarray(samples(doc, buf, sampler["input"])).ravel()
        assert np.allclose(times, np.linspace(0, 1, 25))
        tracks[name, target["path"]] = np.array(samples(doc, buf, sampler["output"]))
    pivot = np.array([-.06, .05, 0])  # glTF Y-up metres
    tip = np.array([.086, .05, 0])
    arm_rot = tracks["arm", "rotation"]
    arm_pos = tracks["arm", "translation"]

    def transform(point):
        xyz = arm_rot[:, :3]
        return point + 2*np.cross(xyz, np.cross(xyz, point) + arm_rot[:, 3:] * point) + arm_pos

    pivot_error = float(np.linalg.norm(transform(pivot) - pivot, axis=1).max())
    assert pivot_error < 1e-6 and np.allclose(transform(tip)[0], tip, atol=1e-6)
    assert np.allclose(transform(tip)[-1], [-.06, .196, 0], atol=1e-6)
    assert np.allclose(tracks["base", "translation"], 0, atol=1e-6)
    assert np.allclose(tracks["base", "rotation"], [0, 0, 0, 1], atol=1e-6)
    mesh = doc["meshes"][roots["base"]["mesh"]]
    prim = mesh["primitives"][0]
    pos = np.array(samples(doc, buf, prim["attributes"]["POSITION"]))
    norms = np.array(samples(doc, buf, prim["attributes"]["NORMAL"]))
    idx = doc["accessors"][prim["indices"]]
    view = doc["bufferViews"][idx["bufferView"]]
    tris = np.frombuffer(buf, "<u4", idx["count"], view["byteOffset"]).reshape(-1, 3)
    top = tris[np.isclose(pos[tris, 1], .018, atol=1e-6).all(axis=1)]
    assert len(top) > 50
    tilt = np.degrees(np.arccos(norms[top, 1].clip(-1, 1)))
    assert tilt.max() < .1, f"plate-top normal tilted {tilt.max():.2f} degrees"
    expected_bounds = [[-.12, 0, -.08], [.12, .059, .08]]
    assert np.allclose([pos.min(axis=0), pos.max(axis=0)], expected_bounds, atol=1e-5)
    images = []
    for receipt in (before, after):
        for preview in receipt["previews"]:
            path = preview["path"]
            with Image.open(folder / path) as image:
                assert image.size == (480, 480)
                images.append(np.asarray(image.convert("RGB"), dtype=float))
    assert len(images) == 4 and all(np.abs(images[0] - im).mean() > 1 for im in images[1:])
    return {"top_corners": int(tilt.size), "max_top_tilt_deg": float(tilt.max()),
            "max_pivot_error_m": pivot_error, "textures": len(doc["images"])}


class Meter:
    def __init__(self, encoder):
        self.encoder = encoder
        self.calls = self.payload = self.schemas = 0

    def observe(self, method, params, result):
        def tokens(item):
            return len(self.encoder.encode(json.dumps(item, sort_keys=True, separators=(",", ":"))))
        if method == "tools/list":
            self.schemas += tokens(result["tools"])
        if method == "tools/call":
            self.calls += 1
            self.payload += tokens(params) + tokens(result)


def trial(gateway, output, encoder):
    run_dir = Path(tempfile.mkdtemp(prefix="gateway-" if gateway else "direct-", dir=output))
    meter = Meter(encoder)
    initial = dict(geometry=(HERE / "hinge.forma").read_text(), motion=(HERE / "hinge.bd").read_text(),
                   goals=["preview"], frames=[0, 24])
    camera_edit = dict(goals=["preview"], frames=[0, 24], revision=1, azimuth=-40)
    start = time.perf_counter()
    if gateway:
        client = Client([sys.executable, str(HERE / "stack.py"), "--output", str(run_dir)], run_dir,
                        meter.observe)
        try:
            client.request("tools/list", {})
            before = json.loads(client.call("achieve", **initial))
            after = json.loads(client.call("achieve", **camera_edit))
        finally:
            client.close()
        folder, = run_dir.glob("rigid-stack-*")
    else:
        # The direct baseline gets exactly the same pose adapter, cache and stage planner.
        stack = Operations(run_dir, lambda _, *event: meter.observe(*event))
        try:
            for engine in ENGINES:
                stack.client(engine).request("tools/list", {})
            before = stack.execute_request("achieve", initial)
            after = stack.execute_request("achieve", camera_edit)
        finally:
            stack.close()
        folder = run_dir
    elapsed = time.perf_counter() - start
    checks = verify(folder, before, after)
    return dict(interface="gateway" if gateway else "direct", calls=meter.calls,
                schema_tokens=meter.schemas, call_tokens=meter.payload,
                cold_tokens=meter.payload + meter.schemas, seconds=round(elapsed, 3),
                artifacts=str(folder), checks=checks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    encoder = tiktoken.get_encoding("o200k_base")
    rows = []
    for i in range(args.rounds):
        for gateway in ((False, True) if i % 2 == 0 else (True, False)):
            row = trial(gateway, args.output.resolve(), encoder)
            rows.append(row)
            print(json.dumps(row), flush=True)
    print("Median seconds", {arm: statistics.median(r["seconds"] for r in rows if r["interface"] == arm)
                             for arm in ("gateway", "direct")})
