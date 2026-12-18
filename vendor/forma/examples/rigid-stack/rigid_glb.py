"""Bind baked BoneDry rigid tracks to an unquantized Hullyeah visual GLB."""

import copy
import json
import math
import re
import struct


def read_glb(path):
    data = path.read_bytes()
    magic, version, total, size, kind = struct.unpack_from("<4sIII4s", data)
    if (magic, version, total, kind) != (b"glTF", 2, len(data), b"JSON"):
        raise ValueError(f"invalid GLB header in {path}")
    doc = json.loads(data[20:20 + size])
    bin_size, kind = struct.unpack_from("<I4s", data, 20 + size)
    binary = data[28 + size:]
    if kind != b"BIN\0" or len(binary) != bin_size:
        raise ValueError(f"invalid GLB binary chunk in {path}")
    return doc, binary


def write_glb(path, doc, binary):
    doc["buffers"] = [{"byteLength": len(binary)}]
    header = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    header += b" " * (-len(header) % 4)
    binary += b"\0" * (-len(binary) % 4)
    path.write_bytes(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(header) + len(binary),
                                 len(header), b"JSON") + header
                     + struct.pack("<I4s", len(binary), b"BIN\0") + binary)


def samples(doc, binary, index):
    acc = doc["accessors"][index]
    if acc["componentType"] != 5126 or acc["type"] not in ("SCALAR", "VEC3", "VEC4"):
        raise ValueError("expected floating point BoneDry track")
    row = struct.Struct("<" + "f" * {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[acc["type"]])
    view = doc["bufferViews"][acc["bufferView"]]
    start = view.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return [row.unpack_from(binary, start + i * view.get("byteStride", row.size))
            for i in range(acc["count"])]


def bind_clip(visual, motion, output):
    doc, source = read_glb(visual)
    rig, keys = read_glb(motion)
    if rig.get("skins") or len(rig.get("animations", [])) != 1:
        raise ValueError("expected one baked rigid clip")
    clip = copy.deepcopy(rig["animations"][0])
    nodes = doc["nodes"]
    ids = {node["name"]: i for i, node in enumerate(nodes)}
    # Hullyeah's unquantized exporter writes world-space vertices and flat identity nodes.
    if len(ids) != len(nodes) or any(set(n) - {"mesh", "name"} for n in nodes):
        raise ValueError("expected unique, flat, unquantized Hullyeah mesh nodes")
    tracks = {}
    times = None
    for channel in clip["channels"]:
        target = channel["target"]
        link = rig["nodes"][target["node"]]
        name, prop = link["name"], target["path"]
        if name not in ids or prop not in ("translation", "rotation"):
            raise ValueError(f"unmatched rigid channel {name}/{prop}")
        if (link.get("translation") != [0, 0, 0] or link.get("rotation") != [0, 0, 0, 1]
                or link.get("scale") != [1, 1, 1]):
            raise ValueError(f"unexpected BoneDry bind frame on {name}")
        target["node"] = ids[name]
        sampler = clip["samplers"][channel["sampler"]]
        stamps = [row[0] for row in samples(rig, keys, sampler["input"])]
        if times is not None and stamps != times:
            raise ValueError("rigid tracks have different sample times")
        times = stamps
        values = samples(rig, keys, sampler["output"])
        if len(values) != len(times):
            raise ValueError(f"incomplete track on {name}")
        tracks.setdefault(name, {})[prop] = values

    children = {owner: [] for owner in tracks}
    if not tracks or any(set(fields) != {"translation", "rotation"} for fields in tracks.values()):
        raise ValueError("expected translation and rotation for each rigid link")
    for name, idx in ids.items():
        if name in tracks:
            continue
        owners = [owner for owner in tracks if re.fullmatch(
            rf"(?:UCX_{re.escape(owner)}(?:_\d+)?|{re.escape(owner)}_LOD\d+)", name)]
        if len(owners) != 1:
            raise ValueError(f"cannot resolve one moving owner for {name}")
        owner = owners[0]
        nodes[ids[owner]].setdefault("children", []).append(idx)
        children[owner].append(name)
    doc["scenes"][doc.get("scene", 0)]["nodes"] = [ids[name] for name in tracks]

    # Append only animation samples. The original mesh, UV and texture bytes stay identical.
    combined = bytearray(source)
    copied = {}
    for sampler in clip["samplers"]:
        for field in ("input", "output"):
            idx = sampler[field]
            if idx not in copied:
                acc = rig["accessors"][idx].copy()
                view = rig["bufferViews"][acc["bufferView"]].copy()
                start = view.get("byteOffset", 0)
                combined.extend(b"\0" * (-len(combined) % 4))
                view["byteOffset"] = len(combined)
                combined.extend(keys[start:start + view["byteLength"]])
                acc["bufferView"] = len(doc["bufferViews"])
                doc["bufferViews"].append(view)
                copied[idx] = len(doc["accessors"])
                doc["accessors"].append(acc)
            sampler[field] = copied[idx]
    # A bake of the complete rest assembly includes shadows from other moving links.
    # Keep the packed ORM image and its roughness/metallic bindings for every pose.
    for material in doc.get("materials", []):
        if "occlusionTexture" in material:
            material["occlusionTexture"]["strength"] = 0
    doc["animations"] = [clip]
    write_glb(output, doc, combined)
    return tracks, children, times


def pose_code(tracks, children, frame):
    """Jolteon consumes world-space Z-up transforms, BoneDry emits glTF Y-up keys."""
    lines = []
    for link, fields in tracks.items():
        x, y, z, w = fields["rotation"][frame]
        x, y, z = x, -z, y
        pitch = max(-1, min(1, 2 * (w*y - z*x)))
        if abs(pitch) >= 1 - 1e-7:
            angles = (0, math.copysign(math.pi/2, pitch), 2 * math.atan2(z, w))
        else:
            angles = (math.atan2(2*(w*x+y*z), 1-2*(x*x+y*y)), math.asin(pitch),
                      math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z)))
        tx, ty, tz = fields["translation"][frame]
        rotation = ",".join(f"{math.degrees(a):.9f}" for a in angles)
        shift = f"{tx:.9f},{-tz:.9f},{ty:.9f}"
        for name in [link, *children[link]]:
            if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                raise ValueError(f"Jolteon needs an identifier for the rigid part {name!r}")
            lines.append(f"{name} | rot({rotation}) | move({shift})")
    return "\n".join(lines)
