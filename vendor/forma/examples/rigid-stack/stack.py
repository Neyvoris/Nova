"""Native rigid assembly gateway, shared engine clients and recipe. Python 3.10+."""
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys

from rigid_glb import bind_clip, pose_code, read_glb

HERE = Path(__file__).resolve().parent
CONDITION = ("| weld(preserve_parts=true) | fix_normals() | uv_pack() "
             "| bake_maps(res=128) | decompose(per_part=true,max_hulls=6)")
LIGHTS = ('env("studio_3point",ev=0.45,rot=25)'
          ' + area_light("key",size=(2.8,1.8),ev=4,temp=5500) | aim(az=38,el=42,dist=5.5)'
          ' + area_light("rim",size=(1.4,2.4),ev=3.4,temp=7200) | aim(az=-138,el=28,dist=4.6)')
ENGINES = ("forma", "hullyeah", "bonedry", "jolteon")


def schema(name, description, properties):
    return {"name": name, "description": description, "inputSchema": {
        "type": "object", "properties": properties, "additionalProperties": False}}


TOOLS = [
    schema("run", "Build or revise a rigid assembly. First supply Forma geometry and BoneDry motion "
           "(input variable assembly). Later send only changed fields. Frame numbers start at zero.",
           {"geometry": {"type": "string"}, "condition": {"type": "string", "pattern": r"^\s*\|",
            "description": "Optional Hullyeah pipe override. Omit for baked PBR maps and per-part hulls. Lighting and camera settings belong outside this field."},
            "motion": {"type": "string"}, "frames": {"type": "array", "minItems": 1,
            "items": {"type": "integer", "minimum": 0}}, "azimuth": {"type": "number"},
            "revision": {"type": "integer", "description": "Expected current revision"}}),
    schema("inspect", "Show current paths, parts, frame times and renderer diagnostics on demand.",
           {"stage": {"enum": ["files", "motion", "render", "forma", "hullyeah", "bonedry"]}}),
]


class Client:
    def __init__(self, command, cwd, observe=None):
        self.command = command
        self.p = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, encoding="utf-8")
        self.seq = 0
        self.observe = observe
        self.request("initialize", {"protocolVersion": "2024-11-05", "capabilities": {},
                                    "clientInfo": {"name": "rigid-stack", "version": "1"}})
        self.send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def send(self, msg):
        self.p.stdin.write(json.dumps(msg, separators=(",", ":")) + "\n")
        self.p.stdin.flush()

    def request(self, method, params):
        self.seq += 1
        self.send({"jsonrpc": "2.0", "id": self.seq, "method": method, "params": params})
        while line := self.p.stdout.readline():
            response = json.loads(line)
            if response.get("id") != self.seq:
                continue
            if "error" in response:
                raise ValueError(str(response["error"]))
            result = response["result"]
            if self.observe:
                self.observe(method, params, result)
            return result
        raise ValueError(f"{self.command[0]} closed its MCP connection")

    def call(self, name, /, **arguments):
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        body = "\n".join(b["text"] for b in result["content"] if b["type"] == "text")
        if result.get("isError"):
            raise ValueError(f"{Path(self.command[0]).name}: {body}")
        return body

    def close(self):
        self.p.stdin.close()
        try:
            self.p.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        self.p.stdout.close()


def command_for(engine):
    binary = engine if engine in ("bonedry", "rootcause") else engine + "-mcp"
    repos = Path(os.environ.get("STACK_REPOS", HERE.parents[2]))
    local = repos / engine / "target" / "release" / binary
    command = str(local) if local.is_file() else shutil.which(binary)
    if not command:
        raise ValueError(f"build {binary} in {repos / engine} or put it on PATH")
    return [command, "mcp"] if engine in ("bonedry", "rootcause") else [command]


class ConditioningError(ValueError):
    """The conditioning pipe or its exported asset failed the assembly contract."""


def validate_baked_material(doc, binary, material, multimaterial):
    """Check the texture slots actually used to shade a conditioned visual mesh."""
    pbr = material.get("pbrMetallicRoughness", {})
    slots = [(material, "normalTexture"), (material, "occlusionTexture")]
    if multimaterial:
        slots.extend([(pbr, "baseColorTexture"), (pbr, "metallicRoughnessTexture")])
    images = {}
    for owner, slot in slots:
        try:
            texture = owner[slot]["index"]
            image = doc["textures"][texture]["source"]
            descriptor = doc["images"][image]
            view_index = descriptor["bufferView"]
            view = doc["bufferViews"][view_index]
            start, size = view.get("byteOffset", 0), view["byteLength"]
            valid = (min(texture, image, view_index, start) >= 0 and view["buffer"] == 0
                     and descriptor["mimeType"] == "image/png" and size >= 8
                     and start + size <= len(binary) and binary[start:start+8] == b"\x89PNG\r\n\x1a\n")
        except (IndexError, KeyError, TypeError):
            valid = False
        if not valid:
            raise ConditioningError(f"missing embedded {slot}; omit condition to use the default bake")
        images[slot] = image
    if (len(set(images.values())) != (3 if multimaterial else 2)
            or (multimaterial and images["occlusionTexture"] != images["metallicRoughnessTexture"])):
        raise ConditioningError("invalid baked map bindings; omit condition to use the default bake")


def validate_animated_asset(cad_path, animated_path):
    """Verify the delivery contract against the source assembly before committing its revision."""
    cad, _ = read_glb(cad_path)
    doc, binary = read_glb(animated_path)
    source_parts = {node["name"] for node in cad["nodes"] if "mesh" in node}
    source_materials = {p.get("material") for mesh in cad["meshes"] for p in mesh["primitives"]}
    nodes = doc["nodes"]
    roots = [nodes[i] for i in doc["scenes"][doc.get("scene", 0)]["nodes"]]
    root_names = {node["name"] for node in roots}
    # Hullyeah names a single visual mesh after the conditioning assignment.
    single_asset = len(source_parts) == 1 and root_names == {"asset"}
    if root_names != source_parts and not single_asset:
        raise ConditioningError("conditioning changed the named assembly parts; omit condition to preserve them")
    checked = set()
    for node in roots:
        name = node["name"]
        hull_name = re.compile(rf"UCX_{re.escape(name)}(?:_\d+)?")
        if not any("mesh" in nodes[i] and hull_name.fullmatch(nodes[i]["name"])
                   for i in node.get("children", [])):
            raise ConditioningError(f"{name} has no attached collision hull; omit condition or include decompose(per_part=true)")
        for prim in doc["meshes"][node["mesh"]]["primitives"]:
            if "TEXCOORD_0" not in prim["attributes"] or "material" not in prim:
                raise ConditioningError(f"{name} has no textured material; omit condition to use the default bake")
            index = prim["material"]
            if index not in checked:
                validate_baked_material(doc, binary, doc["materials"][index], len(source_materials) > 1)
                checked.add(index)


class Stack:
    def __init__(self, directory, observe=None):
        self.directory = directory
        self.clients = {}
        self.observe = observe
        self.revision = 0
        self.config = {}
        self.files = {}
        self.logs = {}
        self.clip = None
        self.loaded = None

    def client(self, engine):
        if engine not in self.clients:
            listener = None if self.observe is None else (
                lambda method, params, result: self.observe(engine, method, params, result))
            self.clients[engine] = Client(command_for(engine), self.directory, listener)
        return self.clients[engine]

    def close(self):
        for client in self.clients.values():
            client.close()

    def run(self, revision=None, **changes):
        if revision is not None and revision != self.revision:
            raise ValueError(f"current revision is {self.revision}")
        config = {"condition": CONDITION, "frames": [0], "azimuth": 32, **self.config, **changes}
        for key in ("geometry", "motion", "condition"):
            if not isinstance(config.get(key), str) or not config[key].strip():
                raise ValueError(f"supply {key} source")
        if not config["condition"].lstrip().startswith("|"):
            raise ValueError("condition must start with | and contain Hullyeah pipe stages. "
                             "Omit condition to use the default bake and per-part hulls.")
        frames = config["frames"]
        if not isinstance(frames, list) or not frames or any(type(f) != int or f < 0 for f in frames):
            raise ValueError("frames must be a nonempty array of nonnegative integer indices")
        if type(config["azimuth"]) not in (int, float) or not math.isfinite(config["azimuth"]):
            raise ValueError("azimuth must be finite")
        if changes.keys() - {"geometry", "condition", "motion", "frames", "azimuth"}:
            raise ValueError("unknown run argument")
        if config == self.config:
            return self.receipt([])
        new = self.revision + 1
        folder = self.directory / f"r{new}"
        folder.mkdir()
        files = self.files.copy()
        logs = self.logs.copy()
        built = []
        clip = self.clip
        try:
            if config["geometry"] != self.config.get("geometry"):
                cad = self.client("forma")
                cad.call("tx", action="reset")
                files["cad"] = f"r{new}/cad.glb"
                logs["forma"] = cad.call("eval", code=config["geometry"], strict=True,
                                         scene=True, out=[files["cad"]])
                if not (self.directory / files["cad"]).is_file():
                    cad.call("export", scene=True, path=files["cad"])
                built.append("forma")
            if built or config["condition"] != self.config.get("condition"):
                hull = self.client("hullyeah")
                source = f'asset = load("{files["cad"]}") {config["condition"]}'
                logs["hullyeah"] = hull.call("eval", code=source, strict=True)
                files["visual"] = f"r{new}/visual.glb"
                hull.call("export", path=files["visual"])
                built.append("hullyeah")
            if built or config["motion"] != self.config.get("motion"):
                bones = self.client("bonedry")
                bones.call("tx", action="reset")
                source = f'assembly = load("{files["visual"]}")\n{config["motion"]}'
                files["motion"] = f"r{new}/motion.glb"
                logs["bonedry"] = bones.call("eval", code=source, strict=True, out=[files["motion"]])
                files["animated"] = f"r{new}/animated.glb"
                clip = bind_clip(*(self.directory / files[key] for key in ("visual", "motion", "animated")))
                validate_animated_asset(self.directory / files["cad"], self.directory / files["animated"])
                built.append("bonedry")
            tracks, children, times = clip
            if max(frames) >= len(times):
                raise ValueError(f"clip has frames 0..{len(times)-1}")
            renderer = self.client("jolteon")
            if self.loaded != files["visual"]:
                self.loaded = None
                renderer.call("tx", action="reset")
                source = f'import("{files["animated"]}",as="stack-visual")\ncamera(fov=36) | frame(fill=0.62)\n{LIGHTS}'
                renderer.call("eval", code=source, strict=True)
                renderer.call("tx", action="checkpoint", tag="rest")
                self.loaded = files["visual"]
            files["previews"] = {}
            logs["render"] = {}
            for frame in dict.fromkeys(frames):
                renderer.call("tx", action="rollback", tag="rest")
                # Set camera before applying the pose so its framing is fixed across frames.
                source = (f'camera(fov=36) | frame(fill=0.62,az={config["azimuth"]},el=25)\n'
                          + pose_code(tracks, children, frame)
                          + '\nrender(engine="fast",res=(480,480),tone="agx")')
                logs["render"][frame] = renderer.call("eval", code=source, strict=True)
                path = f"r{new}/f{frame}.png"
                renderer.call("export", path=path)
                files["previews"][frame] = path
            built.append("jolteon")
        except Exception:
            self.loaded = None
            shutil.rmtree(folder)
            raise
        self.config, self.files, self.logs = config, files, logs
        self.revision, self.clip = new, clip
        return self.receipt(built)

    def receipt(self, built):
        return {"revision": self.revision, "ran": built, "animated": self.files["animated"],
                "previews": self.files["previews"]}

    def inspect(self, stage="files"):
        if not self.revision:
            raise ValueError("run a scene first")
        if stage == "files":
            return {"directory": str(self.directory), **self.files}
        if stage == "motion":
            _, children, times = self.clip
            return {"attachments": children, "frame_seconds": times}
        return self.logs[stage]


def serve(stack):
    serve_tools(TOOLS, {"run": stack.run, "inspect": stack.inspect})


def serve_tools(tools, actions):
    for line in sys.stdin:
        body = {"jsonrpc": "2.0", "id": None}
        try:
            msg = json.loads(line)
            if "id" not in msg:
                continue
            body["id"] = msg["id"]
            method = msg["method"]
            if method == "initialize":
                result = {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
                          "serverInfo": {"name": "goal-planner", "version": "1"}}
            elif method == "tools/list":
                result = {"tools": tools}
            elif method == "ping":
                result = {}
            elif method == "tools/call":
                params = msg["params"]
                try:
                    action = actions[params["name"]]
                    value = action(**params.get("arguments", {}))
                    result = {"content": [{"type": "text", "text": json.dumps(value, separators=(",", ":"))}]}
                except (KeyError, ValueError, TypeError, OSError) as e:
                    result = {"content": [{"type": "text", "text": str(e)}], "isError": True}
            else:
                raise LookupError(method)
            body["result"] = result
        except (LookupError, ValueError, TypeError) as e:
            body["error"] = {"code": -32601 if isinstance(e, LookupError) else -32600, "message": str(e)}
        print(json.dumps(body, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    from coordination import main

    main()
