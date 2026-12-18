"""Plan native producers backwards from a set of named deliverables."""
import hashlib
import json
from pathlib import Path
import re
import struct

from stack import command_for


ENGINES = ("forma", "hullyeah", "bonedry", "jolteon", "rootcause")
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*")
REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_-]*)(?::([A-Za-z0-9_-]+))?\}")
PRODUCER = {
    "type": "object", "required": ["engine"], "additionalProperties": False,
    "properties": {
        "engine": {"enum": list(ENGINES)},
        "png_size": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "integer", "minimum": 1},
                     "description": "Require these actual PNG dimensions. For Jolteon set render(res=(width,height)) in code too."},
        "kind": {"type": "string", "description": "Artifact kind, such as cad, conditioned or skinned."},
        "requires": {"type": "object", "additionalProperties": {"type": "string"},
                     "description": "Required artifact kind for referenced goals, keyed by goal name."},
        "code": {"type": "string", "description": "Native script. An output filename triggers export."},
        "calls": {"type": "array", "items": {"type": "object", "required": ["tool"],
                  "properties": {"tool": {"type": "string"}, "args": {"type": "object"}}},
                  "description": "Ordered native tool calls in one engine session, instead of code."},
        "output": {"oneOf": [{"type": "string"}, {"type": "object", "additionalProperties": {"type": "string"}}],
                   "description": "Relative file or named files. Omit for the last native text result."}
    }
}
GRAPH_FIELDS = {
    "products": {"type": "object", "additionalProperties": {"oneOf": [PRODUCER, {"type": "array", "minItems": 1, "items": PRODUCER}]},
                 "description": "Named producers or ordered alternatives. Use ${goal} or ${goal:slot} for upstream files or text."},
    "inputs": {"type": "object", "additionalProperties": {"oneOf": [{"type": "string"}, {
        "type": "object", "required": ["path", "kind"], "additionalProperties": False,
        "properties": {"path": {"type": "string"}, "kind": {"type": "string"}}}]},
               "description": "Named existing file paths, absolute or relative to gateway launch."},
    "plan_only": {"type": "boolean", "description": "Return the selected dependency plan without execution or revision changes."},
    "receipt": {"enum": ["all", "changed"], "description": "Use changed when the caller retains earlier receipts."},
    "refresh": {"type": "boolean", "description": "Rebuild reachable native products even if cached."},
    "catalog": {"enum": ["planner", *ENGINES], "description": "Use by itself for planner examples or one engine's native tool schemas."},
}


EXAMPLE = {"goals": ["solid"], "products": {"solid": {
    "engine": "forma", "code": "part = box(1,2,3)", "output": "part.glb"}}}
USAGE = "Example: " + json.dumps(EXAMPLE, separators=(",", ":")) + '. For examples use {"catalog":"planner"}.'


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def map_strings(value, transform):
    if isinstance(value, str):
        return transform(value)
    if isinstance(value, list):
        return [map_strings(item, transform) for item in value]
    if isinstance(value, dict):
        return {key: map_strings(item, transform) for key, item in value.items()}
    return value


def references(spec):
    refs = {}
    def collect(text):
        for ref in REF.finditer(text):
            refs[ref.groups()] = None
        return text
    map_strings(spec.get("code", spec.get("calls")), collect)
    return list(refs)


def dependencies(spec):
    return list(dict.fromkeys(name for name, _ in references(spec)))


def output_files(spec):
    value = spec.get("output", {})
    if isinstance(value, str):
        value = {"file": value}
    if not isinstance(value, dict):
        raise ValueError("output must name a file or map slots to files")
    for slot, filename in value.items():
        if not re.fullmatch(r"[A-Za-z0-9_-]+", slot) or not isinstance(filename, str):
            raise ValueError("invalid output slot or filename")
        path = Path(filename)
        if not path.parts or path.is_absolute() or ".." in path.parts or "${" in filename:
            raise ValueError(f"output must be a relative product file: {filename}")
    return value


def validate(spec):
    if not isinstance(spec, dict) or spec.get("engine") not in ENGINES:
        raise ValueError(f"producer requires an engine from {ENGINES}")
    if set(spec) - {"engine", "code", "calls", "output", "png_size", "kind", "requires"} or ("code" in spec) == ("calls" in spec):
        raise ValueError("provide either native code or native calls for each product")
    files = output_files(spec)
    if "png_size" in spec:
        size = spec["png_size"]
        if not files or not isinstance(size, list) or len(size) != 2 or any(type(x) is not int or x < 1 for x in size):
            raise ValueError("png_size requires a declared file and two positive integer dimensions")
    if "code" in spec:
        if not isinstance(spec["code"], str) or not spec["code"].strip():
            raise ValueError("code must be a nonempty native script")
        if files and spec["engine"] == "rootcause":
            raise ValueError("use native eval/export calls to select the RootCause asset and formats")
    else:
        calls = spec["calls"]
        if not isinstance(calls, list) or not calls:
            raise ValueError("calls must be a nonempty list")
        for call in calls:
            if (not isinstance(call, dict) or not isinstance(call.get("tool"), str)
                    or set(call) - {"tool", "args"} or not isinstance(call.get("args", {}), dict)):
                raise ValueError("expected a native tool name and optional args object")

    if "kind" in spec and (not files or not valid_kind(spec["kind"])):
        raise ValueError("kind requires an output file and an artifact kind name")
    required = spec.get("requires", {})
    if (not isinstance(required, dict) or set(required) - set(dependencies(spec))
            or not all(valid_kind(v) for v in required.values())):
        raise ValueError("requires must map referenced goal names to artifact kinds")


def valid_kind(value):
    return isinstance(value, str) and NAME.fullmatch(value) is not None


def input_path(spec):
    return spec["path"] if isinstance(spec, dict) else spec


def native_calls(spec):
    if "calls" in spec:
        return spec["calls"]
    engine = spec["engine"]
    args = {"script" if engine == "rootcause" else "code": spec["code"]}
    calls = [{"tool": "eval", "args": args}]
    paths = list(output_files(spec).values())
    if paths and engine == "forma":
        args.update(scene=True, strict=True, out=paths)
    elif paths and engine == "bonedry":
        args.update(strict=True, out=paths)
    else:
        calls.extend({"tool": "export", "args": {"path": path}} for path in paths)
    return calls


def file_result(files):
    result = {"files": {key: str(path) for key, path in files.items()},
              "sha256": {key: digest(path) for key, path in files.items()}}
    for slot, path in files.items():
        with path.open("rb") as stream:
            head = stream.read(24)
        if len(head) == 24 and head.startswith(b"\x89PNG\r\n\x1a\n") and head[12:16] == b"IHDR":
            result.setdefault("png_size", {})[slot] = list(struct.unpack(">II", head[16:24]))
    return result


class ProductPlan:
    def __init__(self, job, state, products, inputs, recipe_names, refresh):
        self.job = job
        self.definitions, self.inputs, self.cache = (dict(x) for x in state)
        self.recipe_names = recipe_names
        self.refresh = refresh
        self.results = {}
        self.selected = {}
        self.used_recipe = False
        self.ran = []
        for updates, table in ((products, self.definitions), (inputs, self.inputs)):
            if not isinstance(updates, dict):
                raise ValueError("products and inputs must be keyed by goal name")
            for name, value in updates.items():
                if not NAME.fullmatch(name):
                    raise ValueError(f"invalid goal name {name!r}")
                if table is self.definitions:
                    choices = value if isinstance(value, list) else [value]
                    if not choices:
                        raise ValueError("a goal needs at least one producer")
                    for spec in choices:
                        validate(spec)
                elif isinstance(value, dict):
                    if (set(value) != {"path", "kind"} or not valid_kind(value["kind"])
                            or not isinstance(value["path"], str) or not value["path"]):
                        raise ValueError("a typed input requires path and kind")
                elif not isinstance(value, str) or not value:
                    raise ValueError("an input requires a file path")
                table[name] = value
        if self.definitions.keys() & self.inputs.keys():
            raise ValueError("an input and a producer cannot have the same name")

    def resolve(self, goals):
        """Choose the first satisfiable producer for each goal, in dependency order."""
        if not isinstance(goals, list) or not goals or not all(isinstance(g, str) for g in goals):
            raise ValueError("supply a nonempty array of goal names")
        def check_kind(name, kind, required):
            if required is not None and kind != required:
                raise ValueError(f"{name} requires kind {required!r}, got {kind or 'undeclared'!r}")

        def check_output(name, spec, required, slot, dependency):
            source = spec or self.inputs.get(name)
            check_kind(name, source.get("kind") if isinstance(source, dict) else None, required)
            if spec is not None and dependency:
                slots = output_files(spec)
                if (slot is not None and slot not in slots) or (slot is None and len(slots) > 1):
                    raise ValueError(f"select an output of {name} from {list(slots)}")
            elif name in self.inputs and slot not in (None, "file"):
                raise ValueError(f"input {name} has one slot named file")

        def resolve_requests(pending, selected):
            # Only branch when there is a choice. A branch succeeds after *all*
            # remaining consumers have checked the producer's kind and slots.
            while pending:
                name, ancestors, required, slot = pending.pop()
                if name in ancestors:
                    raise ValueError("dependency cycle: " + " -> ".join((*ancestors, name)))
                if name in selected:
                    check_output(name, selected[name], required, slot, ancestors)
                    continue
                if name not in self.definitions:
                    check_output(name, None, required, slot, ancestors)
                    if name in self.inputs:
                        if not Path(input_path(self.inputs[name])).is_file():
                            raise ValueError(f"missing input file for {name}")
                    elif name in self.recipe_names:
                        self.check_recipe(name)
                    else:
                        raise ValueError(f"no input or producer for goal {name!r}. {USAGE}")
                    selected[name] = None
                    continue

                choices = self.definitions[name]
                options = choices if isinstance(choices, list) else [choices]
                failures = []
                for spec in options:
                    try:
                        check_output(name, spec, required, slot, ancestors)
                        command_for(spec["engine"])
                        deps = [(dep, (*ancestors, name), spec.get("requires", {}).get(dep), dep_slot)
                                for dep, dep_slot in reversed(references(spec))]
                        if len(options) > 1:
                            return resolve_requests(pending + deps, {**selected, name: spec})
                        selected[name] = spec
                        pending.extend(deps)
                        break
                    except ValueError as error:
                        failures.append(str(error))
                else:
                    raise ValueError(f"cannot produce {name}: " + "; ".join(failures))
            return selected

        try:
            choices = resolve_requests([(goal, (), None, None) for goal in reversed(goals)], {})

            def schedule(name):
                if name not in self.selected:
                    spec = choices[name]
                    if spec is not None:
                        for dep in dependencies(spec):
                            schedule(dep)
                    self.selected[name] = spec

            for goal in goals:
                schedule(goal)
        except RecursionError as error:
            raise ValueError("product dependency nesting exceeds the interpreter limit") from error

    def check_recipe(self, name):
        if name in self.job.files:
            return
        source = {"cad": "geometry", "animated": "motion", "world": "world_source"}.get(name)
        for dep in self.recipe_names[name]:
            self.check_recipe(dep)
        if source:
            self.job.source(source)

    def describe(self):
        plan = []
        for name, spec in self.selected.items():
            if spec is not None:
                plan.append({"goal": name, "engine": spec["engine"], "needs": dependencies(spec)})
            else:
                plan.append({"goal": name, "source": "input" if name in self.inputs else "recipe"})
        return plan

    def lookup(self, ref):
        name, slot = ref.groups()
        result = self.results[name]
        if slot is None and "text" in result:
            return result["text"]
        files = result.get("files", {})
        if slot is None and len(files) == 1:
            return next(iter(files.values()))
        if slot not in files:
            raise ValueError(f"select an output of {name} from {list(files)}")
        return files[slot]

    def produce(self, name):
        spec = self.selected[name]
        deps = {dep: self.results[dep] for dep in dependencies(spec)}
        key = json.dumps([spec, deps], sort_keys=True)
        cached = self.cache.get(name)
        if not self.refresh and cached and cached[0] == key:
            result = cached[1]
            if all(Path(p).is_file() and digest(Path(p)) == result["sha256"][k]
                   for k, p in result.get("files", {}).items()):
                return result
        calls = map_strings(native_calls(spec), lambda s: REF.sub(self.lookup, s))
        directory = self.job.folder / "products" / name
        directory.mkdir(parents=True)
        files = {key: directory / filename for key, filename in output_files(spec).items()}
        for path in files.values():
            path.parent.mkdir(parents=True, exist_ok=True)
        client = self.job.stack.product_client(spec["engine"], directory)
        try:
            for call in calls:
                text = client.call(call["tool"], **call.get("args", {}))
        finally:
            client.close()
        for path in files.values():
            if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file() or path.stat().st_size == 0:
                raise ValueError(f"{name} did not produce a nonempty file at {path.name}")
        result = file_result(files) if files else {"text": text}
        if "png_size" in spec:
            actual = result.get("png_size", {})
            if not actual or any(size != spec["png_size"] for size in actual.values()):
                raise ValueError(f"{name} PNG sizes {actual}, expected {spec['png_size']}. "
                                 "For Jolteon use render(res=(width,height)) before export.")
        self.cache[name] = (key, result)
        self.ran.append(name)
        return result

    def achieve(self, goals, options):
        for name in self.selected:
            if name in self.definitions:
                result = self.produce(name)
            elif name in self.inputs:
                result = file_result({"file": Path(input_path(self.inputs[name])).resolve()})
            else:
                self.used_recipe = True
                start = len(self.job.built)
                self.job.plan([name], **options)
                self.ran.extend(self.job.built[start:])
                if name in ("preview", "scene_preview"):
                    files = {str(frame): self.job.stack.directory / path
                             for (_, frame, world), path in self.job.previews.items()
                             if world == (name == "scene_preview")}
                else:
                    files = {"file": self.job.stack.directory / self.job.files[name]}
                result = file_result(files)
            self.results[name] = result
        return {g: self.results[g] for g in goals}
