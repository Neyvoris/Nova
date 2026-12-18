"""Plan named products across native engines. Includes the rigid assembly recipe."""
import argparse
import ast
import math
import sys
import shutil
from pathlib import Path
import tempfile

from rigid_glb import bind_clip, pose_code
from stack import Client, command_for, ConditioningError, CONDITION, HERE, LIGHTS, Stack, schema, serve as serve_recipe, serve_tools
from verification import verify_asset, verify_preview

sys.path.insert(0, str(HERE.parent / "goal-planner"))
from product_plan import ENGINES as PRODUCT_ENGINES, GRAPH_FIELDS, ProductPlan, EXAMPLE, USAGE


class VerifiedStack(Stack):
    def run(self, revision=None, **changes):
        # Stack.run publishes a revision just before it calls receipt(). Restore
        # the previous revision if the extra on-disk evidence check rejects it.
        previous = self.revision, self.config, self.files, self.logs, self.clip
        try:
            return super().run(revision=revision, **changes)
        except Exception:
            if self.revision != previous[0]:
                rejected = self.directory / f"r{self.revision}"
                self.revision, self.config, self.files, self.logs, self.clip = previous
                self.loaded = None
                shutil.rmtree(rejected)
            raise

    def receipt(self, built):
        result = super().receipt(built)
        checks = verify_asset(self.directory, self.files)
        for frame, relative in self.files["previews"].items():
            verify_preview(self.directory / relative, self.logs["render"][frame])
        return {**result, "directory": str(self.directory), "verified": checks}


# Native operations are shared by the goal planner and programmable interface.
# Edges describe what must exist before an operation can execute.
DEPENDENCIES = {"cad": (), "visual": ("cad",), "animated": ("visual",), "preview": ("animated",),
                "world": (), "scene_preview": ("animated", "world")}
SOURCE_FIELDS = {"geometry": {"type": "string"}, "motion": {"type": "string"},
                 "revision": {"type": "integer", "minimum": 0, "description": "Expected current revision, if supplied."},
                 "world_source": {"type": "string", "description": "Optional RootCause script assigning the asset world."},
                 "world_offset": {"type": "array", "items": {"type": "number"}, "description": "World asset offset in Jolteon Z-up metres."},
                 "preferred_condition": {"type": "string", "description": "Optional Hullyeah pipe starting with |. Omit to bake maps and attach per-part hulls."}}
PLANNER = schema("achieve", "Plan named outputs across engines. " + USAGE +
                 ' Load upstream files with "${solid}" in native code. For size-specific renders set png_size:[w,h] and Jolteon render(res=(w,h)). '
                 'Use {"catalog":"jolteon"} for Jolteon tool schemas. Optional assembly recipe goals: '
                 'cad, visual, animated, preview, world, scene_preview.',
                 {**GRAPH_FIELDS, **SOURCE_FIELDS, "goals": {"type": "array", "minItems": 1, "items": {"type": "string"}},
                  "azimuth": {"type": "number"}, "frames": {"type": "array", "items": {"type": "integer", "minimum": 0}}})
PLANNER["inputSchema"]["oneOf"] = [{"required": ["goals"]}, {"required": ["catalog"]}]
PROGRAM = schema("execute", "Execute a bounded program over persistent native operations. Send geometry and motion "
                 "as source strings on first use. Use cad(), visual(), animated(), preview(azimuth,frame) in dependency "
                 "order. For optional scenery call world() then scene_preview(azimuth,frame). Supports for loops over literal lists, variables, and if available('animated'). "
                 "Artifacts and verified paths return automatically. Repeat calls reuse valid outputs.", {
                     **SOURCE_FIELDS, "program": {"type": "string"}})
PROGRAM["inputSchema"]["required"] = ["program"]


class Operations(Stack):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.product_state = ({}, {}, {})

    def product_client(self, engine, directory):
        listener = None if self.observe is None else lambda m, p, r: self.observe(engine, m, p, r)
        return Client(command_for(engine), directory, listener)

    def execute_request(self, method, arguments):
        options = dict(arguments)
        if method == "achieve" and "catalog" in options:
            engine = options.pop("catalog")
            if options or engine not in ("planner", *PRODUCT_ENGINES):
                raise ValueError('Use {"catalog":"planner"} for planner examples or {"catalog":"forma"} for native tools.')
            if engine == "planner":
                return {"example": EXAMPLE, "handoff": {"engine": "hullyeah",
                        "code": 'asset = load("${solid}") | weld(preserve_parts=true) | fix_normals()', "output": "clean.glb"},
                        "usage": "Add the handoff under products.clean and request goals=[clean]. "
                                 "No engine order is required. Products persist across requests.",
                        "engines": PRODUCT_ENGINES}
            return self.client(engine).request("tools/list", {})
        if "revision" in options:
            expected = options.pop("revision")
            if type(expected) is not int or expected != self.revision:
                raise ValueError(f"current revision is {self.revision}")
        sources = self.config.copy()
        files = self.files.copy()
        for field, invalidate in (("geometry", ("cad", "visual", "animated", "motion")),
                                  ("motion", ("animated", "motion")),
                                  ("world_source", ("world",)),
                                  ("preferred_condition", ("visual", "animated", "motion"))):
            if field not in options:
                continue
            text = options.pop(field)
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"expected nonempty {field} source")
            if sources.get(field) != text:
                sources[field] = text
                for key in invalidate:
                    files.pop(key, None)
        if "world_offset" in options:
            offset = options.pop("world_offset")
            if (not isinstance(offset, list) or len(offset) != 3
                    or any(type(x) not in (float, int) or not math.isfinite(x) for x in offset)):
                raise ValueError("world_offset must contain three finite coordinates")
            sources["world_offset"] = offset
        folder = Path(tempfile.mkdtemp(prefix="work-", dir=self.directory))
        job = Request(self, folder, sources, files)
        graph = None
        try:
            if method == "achieve":
                if "goals" not in options:
                    raise ValueError(USAGE)
                goals = options.pop("goals")
                graph = ProductPlan(job, self.product_state, options.pop("products", {}), options.pop("inputs", {}),
                                    DEPENDENCIES, options.pop("refresh", False))
                plan_only = options.pop("plan_only", False)
                receipt = options.pop("receipt", "all")
                if receipt not in ("all", "changed"):
                    raise ValueError("receipt must be all or changed")
                if type(plan_only) is not bool or type(graph.refresh) is not bool:
                    raise ValueError("plan_only and refresh must be booleans")
                if options.keys() - {"azimuth", "frames"}:
                    raise ValueError("unknown planner option. " + USAGE)
                graph.resolve(goals)
                if plan_only:
                    folder.rmdir()
                    return {"revision": self.revision, "plan": graph.describe()}
                outputs = graph.achieve(goals, options)
                if graph.used_recipe:
                    result = job.receipt()
                else:
                    result = {"directory": str(self.directory), "ran": []}
                result["ran"] = graph.ran
                if any(g in graph.definitions or g in graph.inputs for g in goals):
                    if receipt == "changed":
                        outputs = {g: entry for g, entry in outputs.items()
                                   if g in graph.ran or g in graph.inputs}
                    result["products"] = outputs
            elif method == "execute":
                job.program(**options)
                result = job.receipt()
            else:
                raise ValueError(f"unknown action {method}")
        except Exception:
            shutil.rmtree(folder)
            self.loaded = None
            raise
        if graph is not None:
            self.product_state = graph.definitions, graph.inputs, graph.cache
        self.config, self.files, self.clip = sources, files, job.clip
        self.revision += 1
        return {**result, "revision": self.revision}


class Request:
    def __init__(self, stack, folder, sources, files):
        self.stack, self.folder, self.sources, self.files = stack, folder, sources, files
        self.clip = stack.clip if "animated" in files else None
        self.previews = {}
        self.repairs = []
        self.built = []
        self.checks = None
        self.steps = 0

    def path(self, name):
        return str((self.folder / name).relative_to(self.stack.directory))

    def run(self, goal, *args):
        self.steps += 1
        if self.steps > 128:
            raise ValueError("program exceeded 128 operations")
        if goal not in ("preview", "scene_preview") and args:
            raise ValueError(f"{goal} takes no arguments")
        if goal in self.files:
            return
        missing = [dep for dep in DEPENDENCIES[goal] if dep not in self.files]
        if missing:
            raise ValueError(f"{goal} requires {', '.join(missing)}")
        getattr(self, "make_" + goal)(*args)
        self.built.append(goal)

    def source(self, field):
        if field not in self.sources:
            raise ValueError(f"supply {field} source for this goal")
        return self.sources[field]

    def make_cad(self):
        geometry = self.source("geometry")
        engine = self.stack.client("forma")
        path = self.path("cad.glb")
        engine.call("tx", action="reset")
        engine.call("eval", code=geometry, scene=True, strict=True, out=[path])
        if not (self.stack.directory / path).is_file():
            engine.call("export", scene=True, path=path)
        self.files["cad"] = path

    def make_visual(self):
        path = self.path("visual.glb")
        engine = self.stack.client("hullyeah")
        condition = self.sources.get("preferred_condition", CONDITION)
        if not condition.lstrip().startswith("|"):
            raise ConditioningError("conditioning preference must start with a Hullyeah pipe")
        try:
            engine.call("eval", code=f'asset = load("{self.files["cad"]}") {condition}', strict=True)
        except ValueError as error:
            raise ConditioningError(str(error)) from error
        engine.call("export", path=path)
        self.files["visual"] = path

    def make_animated(self):
        motion_source = self.source("motion")
        motion, output = self.path("motion.glb"), self.path("animated.glb")
        engine = self.stack.client("bonedry")
        engine.call("tx", action="reset")
        engine.call("eval", code=f'assembly = load("{self.files["visual"]}")\n{motion_source}',
                    strict=True, out=[motion])
        root = self.stack.directory
        self.clip = bind_clip(root / self.files["visual"], root / motion, root / output)
        published = dict(self.files, motion=motion, animated=output)
        self.checks = verify_asset(root, published)
        self.files.update(published)

    def make_world(self):
        world_source = self.source("world_source")
        engine = self.stack.client("rootcause")
        engine.call("tx", op="reset")
        engine.call("eval", script=world_source, out=["glb"], out_dir=str(self.folder))
        candidates = list(self.folder.rglob("world.glb"))
        if len(candidates) != 1:
            raise ValueError("expected one world.glb from RootCause")
        self.files["world"] = str(candidates[0].relative_to(self.stack.directory))

    def make_scene_preview(self, azimuth, frame):
        self.make_preview(azimuth, frame, world=self.files["world"])

    def make_preview(self, azimuth, frame, *, world=None):
        if type(azimuth) not in (float, int) or not math.isfinite(azimuth):
            raise ValueError("expected finite numeric azimuth")
        tracks, children, times = self.clip
        if type(frame) != int or not 0 <= frame < len(times):
            raise ValueError(f"frame must be in 0..{len(times)-1}")
        engine = self.stack.client("jolteon")
        animated = self.files["animated"]
        offset = tuple(self.sources.get("world_offset", (0, 0, 0))) if world else ()
        if self.stack.loaded != (animated, world, offset):
            engine.call("tx", action="reset")
            scenery = f'import("{world}",as="environment")\n' if world else ""
            if world and any(offset):
                scenery += f'world | move({offset[0]},{offset[1]},{offset[2]})\n'
            engine.call("eval", code=scenery + f'import("{animated}",as="stack-visual")\ncamera(fov=36) | frame(fill=0.62)\n{LIGHTS}', strict=True)
            engine.call("tx", action="checkpoint", tag="rest")
            self.stack.loaded = (animated, world, offset)
        key = (azimuth, frame, bool(world))
        if key in self.previews:
            return
        engine.call("tx", action="rollback", tag="rest")
        source = (f'camera(fov=36) | frame(fill=0.62,az={azimuth},el=25)\n'
                  + pose_code(tracks, children, frame) + '\nrender(engine="fast",res=(480,480),tone="agx")')
        log = engine.call("eval", code=source, strict=True)
        path = self.path(f"view-{len(self.previews)}.png")
        engine.call("export", path=path)
        verify_preview(self.stack.directory / path, log)
        self.previews[key] = path

    def plan(self, goals, azimuth=None, frames=None):
        if not isinstance(goals, list) or not goals or len(goals) > 8:
            raise ValueError("supply 1–8 product goals")
        frames = self.sources.get("frames", [0]) if frames is None else frames
        azimuth = self.sources.get("azimuth", 32) if azimuth is None else azimuth
        if (not isinstance(frames, list) or not 1 <= len(frames) <= 64
                or any(type(f) is not int or f < 0 for f in frames)):
            raise ValueError("supply 1–64 nonnegative integer frames")
        if type(azimuth) not in (float, int) or not math.isfinite(azimuth):
            raise ValueError("expected finite numeric azimuth")
        if any(goal in ("preview", "scene_preview") for goal in goals):
            self.sources.update(frames=frames, azimuth=azimuth)


        def obtain(goal):
            if goal not in DEPENDENCIES:
                raise ValueError(f"unsupported product {goal}")
            if goal in self.files:
                return
            for dep in DEPENDENCIES[goal]:
                obtain(dep)
            if goal in ("preview", "scene_preview"):
                for frame in frames:
                    self.run(goal, azimuth, frame)
            else:
                self.run(goal)
        for goal in goals:
            try:
                obtain(goal)
            except ConditioningError as error:
                preference = self.sources.get("preferred_condition", CONDITION)
                if preference == CONDITION:
                    raise
                self.repairs.append({"failed_condition": preference, "reason": str(error)[:180]})
                self.sources["preferred_condition"] = CONDITION
                for key in ("visual", "animated", "motion"):
                    self.files.pop(key, None)
                obtain(goal)

    def program(self, program):
        if not isinstance(program, str) or not 0 < len(program) <= 8192:
            raise ValueError("expected a program of 1–8192 characters")
        try:
            tree = ast.parse(program)
        except SyntaxError as e:
            raise ValueError(str(e)) from e
        if sum(1 for _ in ast.walk(tree)) > 160:
            raise ValueError("program exceeds 160 syntax nodes")
        variables = {}
        def value(expr):
            if isinstance(expr, ast.Constant) and type(expr.value) in (int, float, str):
                return expr.value
            if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
                return -value(expr.operand)
            if isinstance(expr, ast.Name) and expr.id in variables:
                return variables[expr.id]
            raise ValueError("expected a literal or loop variable")
        def statements(body):
            for statement in body:
                self.steps += 1
                if self.steps > 128:
                    raise ValueError("program exceeded its step budget")
                if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
                    call = statement.value
                    if not isinstance(call.func, ast.Name) or call.func.id not in DEPENDENCIES or call.keywords:
                        raise ValueError("expected cad(), visual(), animated(), or preview(azimuth,frame)")
                    self.run(call.func.id, *(value(arg) for arg in call.args))
                elif (isinstance(statement, ast.For) and isinstance(statement.target, ast.Name)
                      and isinstance(statement.iter, (ast.List, ast.Tuple)) and not statement.orelse):
                    for item in statement.iter.elts:
                        variables[statement.target.id] = value(item)
                        statements(statement.body)
                elif isinstance(statement, ast.If):
                    test = statement.test
                    negated = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
                    if negated:
                        test = test.operand
                    if not (isinstance(test, ast.Call) and isinstance(test.func, ast.Name) and
                            test.func.id == "available" and len(test.args) == 1 and not test.keywords):
                        raise ValueError("use if available('product') or if not available('product')")
                    exists = value(test.args[0]) in self.files
                    statements(statement.body if exists != negated else statement.orelse)
                else:
                    raise ValueError("unsupported statement in bounded program")
        statements(tree.body)

    def receipt(self):
        if "animated" in self.files and self.checks is None:
            self.checks = verify_asset(self.stack.directory, self.files)
        return {"directory": str(self.stack.directory), "files": self.files,
                "previews": [{"azimuth": a, "frame": f, "world": w, "path": p} for (a, f, w), p in self.previews.items()],
                "verified": self.checks, "ran": self.built, "repairs": self.repairs}


def serve(mode, stack):
    if mode == "receipt":
        serve_recipe(stack)
        return
    tool = PLANNER if mode == "planner" else PROGRAM
    name = tool["name"]
    serve_tools([tool], {name: lambda **args: stack.execute_request(name, args)})


def main(prefix="rigid-stack-"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="planner", choices=("planner", "sdk", "receipt"),
                        help="planner (default), bounded scripting, or the run/inspect interface")
    parser.add_argument("--output", type=Path, default=Path.cwd(), help="parent for isolated session outputs")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=prefix, dir=args.output.resolve()))
    stack = VerifiedStack(directory) if args.mode == "receipt" else Operations(directory)
    try:
        serve(args.mode, stack)
    finally:
        stack.close()


if __name__ == "__main__":
    main()
