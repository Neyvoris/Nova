"""Verify a published rigid asset and summarize the evidence for its revision."""
import hashlib
import math
from pathlib import Path
import struct

from rigid_glb import read_glb, samples
from stack import validate_animated_asset


def image_digests(doc, data):
    result = []
    for image in doc["images"]:
        view = doc["bufferViews"][image["bufferView"]]
        start = view.get("byteOffset", 0)
        result.append(hashlib.sha256(data[start:start + view["byteLength"]]).digest())
    return result


def pose_tracks(doc, data):
    clip, = doc["animations"]
    tracks = {}
    for channel in clip["channels"]:
        target = channel["target"]
        name = doc["nodes"][target["node"]]["name"]
        sampler = clip["samplers"][channel["sampler"]]
        key = (name, target["path"])
        if key in tracks:
            raise ValueError(f"duplicate animation track {key}")
        tracks[key] = (samples(doc, data, sampler["input"]), samples(doc, data, sampler["output"]))
    return tracks


def verify_asset(directory, files):
    path = lambda key: directory / files[key]
    validate_animated_asset(path("cad"), path("animated"))
    doc, data = read_glb(path("animated"))
    visual, pixels = read_glb(path("visual"))
    if image_digests(doc, data) != image_digests(visual, pixels):
        raise ValueError("embedded maps differ from the conditioned asset")
    tracks = pose_tracks(doc, data)
    if not tracks or tracks != pose_tracks(*read_glb(path("motion"))):
        raise ValueError("embedded pose samples differ from the supplied BoneDry clip")
    nodes = doc["nodes"]
    roots = [nodes[i] for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    times = next(iter(tracks.values()))[0]
    if not times or any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError("pose times must increase")
    hulls = {}
    for root in roots:
        name = root["name"]
        hulls[name] = sum(nodes[i]["name"].startswith("UCX_") for i in root["children"])
        for prop in ("translation", "rotation"):
            stamps, values = tracks[name, prop]
            if stamps != times or len(values) != len(times) or not all(
                    math.isfinite(x) for row in values for x in row):
                raise ValueError(f"invalid sampled pose on {name}")
            if prop == "rotation" and any(abs(sum(x*x for x in q)-1) > 1e-5 for q in values):
                raise ValueError(f"invalid quaternion on {name}")
    return {"maps_preserved": len(doc["images"]), "attached_hulls": hulls,
            "samples_matching_motion_per_link": len(times)}


def verify_preview(path, log):
    with Path(path).open("rb") as stream:
        header = stream.read(24)
    if (header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR"
            or struct.unpack(">II", header[16:24]) != (480, 480) or "strict=PASS" not in log):
        raise ValueError(f"missing strict 480x480 render at {path}")
